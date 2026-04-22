from datetime import datetime
import time
import base64
import io
import re
from flask import Flask, render_template, request, redirect, url_for, session, jsonify, flash
from db.db import get_db, close_db, init_db
from ai.vision import analyze_frame
from models.face_monitor import detect_face_events
from models.head_pose import detect_head_pose_events

app = Flask(__name__)
app.config["SECRET_KEY"] = "dev-secret-key"
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10MB upload cap

# Initialize database at startup
init_db()
app.teardown_appcontext(close_db)


@app.context_processor
def inject_cache_bust():
    return {"cache_bust": int(time.time())}

EXAM_DURATION_SECONDS = 30 * 60
QUESTIONS_PER_EXAM = 10

SAMPLE_QUESTIONS = [
    {
        "question_text": "What is the capital of France?",
        "options": {"A": "Paris", "B": "Berlin", "C": "Madrid", "D": "Rome"},
        "correct_option": "A",
    },
    {
        "question_text": "2 + 2 = ?",
        "options": {"A": "3", "B": "4", "C": "5", "D": "22"},
        "correct_option": "B",
    },
    {
        "question_text": "What does HTTP stand for?",
        "options": {
            "A": "Hyperlink Transfer Protocol",
            "B": "HyperText Transfer Protocol",
            "C": "High Transfer Text Protocol",
            "D": "HyperText Transmission Process",
        },
        "correct_option": "B",
    },
]

INTERVIEW_PROMPTS = [
    "Tell me about yourself.",
    "Describe a time you solved a tough problem.",
    "Why are you interested in this role?",
]

DEDUCTION_RULES = {
    "no_face": 10,
    "multiple_faces": 15,
    "looking_away": 8,
    "tab_switched": 10,
    "copy_attempt": 12,
    "paste_attempt": 12,
    "webcam_inactive": 20,
    "offscreen_attention": 10,
    "silence_inactivity": 8,
    "fullscreen_exit": 20,
    "speech_detected": 3,
    "prolonged_speech": 10,
    "repeated_speech": 8,
    "speech_without_interaction": 8,
    "suspicious_voice_pattern": 15,
    "suspicious_response_delay": 10,
    "prolonged_inactivity": 10,
}

SUSPICIOUS_EVENTS = set(DEDUCTION_RULES.keys())
# Only these events count toward the 3-warning auto-submit
WARNING_EVENTS = {
    "fullscreen_exit",
}
DEFAULT_WARNING_THRESHOLD = 0.5


def insert_question(db, question_text: str, options: dict, correct_option: str):
    db.execute(
        "INSERT INTO questions (question_text, correct_option, created_at) VALUES (?, ?, ?)",
        (question_text, correct_option, datetime.utcnow().isoformat()),
    )
    question_id = db.execute("SELECT last_insert_rowid()").fetchone()[0]
    for label, text in options.items():
        db.execute(
            "INSERT INTO choices (question_id, option_label, option_text) VALUES (?, ?, ?)",
            (question_id, label, text),
        )
    return question_id


def seed_sample_questions():
    db = get_db()
    count = db.execute("SELECT COUNT(*) AS c FROM questions").fetchone()["c"]
    if count > 0:
        return
    for q in SAMPLE_QUESTIONS:
        insert_question(db, q["question_text"], q["options"], q["correct_option"])
    db.commit()


def get_settings():
    db = get_db()
    row = db.execute("SELECT exam_duration_seconds, questions_per_exam FROM settings WHERE id = 1").fetchone()
    if not row:
        return {"exam_duration_seconds": EXAM_DURATION_SECONDS, "questions_per_exam": QUESTIONS_PER_EXAM}
    return {
        "exam_duration_seconds": row["exam_duration_seconds"] or EXAM_DURATION_SECONDS,
        "questions_per_exam": row["questions_per_exam"] or QUESTIONS_PER_EXAM,
    }


def parse_questions_from_text(raw_text: str):
    questions = []
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    current = None

    question_re = re.compile(r"^(Q\s*\d+[\).:-]?|\d+[\).:-])\s*", re.IGNORECASE)
    option_re = re.compile(r"^([A-E])[\).:-]\s*(.+)$", re.IGNORECASE)
    answer_re = re.compile(r"^(Answer|Ans|Correct|Correct Option)\s*[:\-]?\s*(Option\s*)?([A-E])", re.IGNORECASE)
    inline_options_re = re.compile(r"(?:^|\s)([A-E])[\).:-]\s*([^A-E]+)(?=(\s[A-E][\).:-]|$))", re.IGNORECASE)

    for line in lines:
        if question_re.match(line):
            if current:
                questions.append(current)
            q_text = question_re.sub("", line).strip()
            current = {"question_text": q_text, "options": {}, "correct_option": None}
            continue

        if current is None:
            continue

        # Inline options in a single line like "A) ... B) ... C) ... D) ..."
        inline = inline_options_re.findall(line)
        if inline:
            for match in inline:
                label = match[0].upper()
                text = match[1].strip()
                if label and text:
                    current["options"][label] = text
            continue

        opt_match = option_re.match(line)
        if opt_match:
            label = opt_match.group(1).upper()
            text = opt_match.group(2).strip()
            current["options"][label] = text
            continue

        ans_match = answer_re.match(line)
        if ans_match:
            current["correct_option"] = ans_match.group(3).upper()
            continue

        # If it's a continuation of question text, append it.
        if current and not current["options"]:
            current["question_text"] += " " + line

    if current:
        questions.append(current)

    # Keep only valid MCQs with 2+ options and a correct answer
    valid = [
        q for q in questions
        if q["question_text"] and len(q["options"]) >= 2 and q["correct_option"] in q["options"]
    ]
    return valid


def parse_questions_from_pdf(file_stream):
    try:
        from PyPDF2 import PdfReader
    except Exception as exc:  # pragma: no cover - runtime dependency check
        raise RuntimeError("PyPDF2 is required to parse PDF files.") from exc

    reader = PdfReader(file_stream)
    text_parts = []
    for page in reader.pages:
        text_parts.append(page.extract_text() or "")
    raw_text = "\n".join(text_parts)
    return parse_questions_from_text(raw_text)


def get_risk_level(score: int) -> str:
    if score >= 80:
        return "Low"
    if score >= 50:
        return "Medium"
    return "High"


def update_trust_score(session_id: int, event_type: str):
    db = get_db()
    deduct = DEDUCTION_RULES.get(event_type, 5)

    row = db.execute("SELECT trust_score FROM sessions WHERE id = ?", (session_id,)).fetchone()
    current_score = row["trust_score"] if row else 100
    new_score = max(0, current_score - deduct)
    risk_level = get_risk_level(new_score)

    db.execute(
        "UPDATE sessions SET trust_score = ?, risk_level = ? WHERE id = ?",
        (new_score, risk_level, session_id),
    )
    db.commit()


def terminate_session(session_id: int, reason: str):
    db = get_db()
    db.execute(
        "UPDATE sessions SET status = ?, end_time = ?, end_reason = ? WHERE id = ?",
        ("terminated", datetime.utcnow().isoformat(), reason, session_id),
    )
    db.commit()


def increment_warning(session_id: int):
    db = get_db()
    row = db.execute(
        "SELECT warnings_count, status FROM sessions WHERE id = ?",
        (session_id,),
    ).fetchone()
    if not row:
        return 0, False
    if row["status"] and row["status"] != "active":
        return row["warnings_count"], True

    new_count = (row["warnings_count"] or 0) + 1
    db.execute(
        "UPDATE sessions SET warnings_count = ? WHERE id = ?",
        (new_count, session_id),
    )
    db.commit()

    return new_count, False


def build_report_summary(session_id: int):
    db = get_db()
    events = db.execute(
        "SELECT event_type FROM suspicious_events WHERE session_id = ?",
        (session_id,),
    ).fetchall()
    total_events = len(events)
    voice_events = {
        "speech_detected",
        "prolonged_speech",
        "repeated_speech",
        "speech_without_interaction",
        "suspicious_voice_pattern",
        "suspicious_response_delay",
        "prolonged_inactivity",
    }
    suspicious_voice_events = {
        "prolonged_speech",
        "repeated_speech",
        "speech_without_interaction",
        "suspicious_voice_pattern",
        "suspicious_response_delay",
        "prolonged_inactivity",
    }
    total_voice = sum(1 for e in events if e["event_type"] in voice_events)
    total_suspicious_voice = sum(1 for e in events if e["event_type"] in suspicious_voice_events)

    session_row = db.execute(
        "SELECT trust_score, risk_level, warnings_count, status, end_reason FROM sessions WHERE id = ?",
        (session_id,),
    ).fetchone()

    answers = db.execute(
        "SELECT is_correct FROM responses WHERE session_id = ?",
        (session_id,),
    ).fetchall()
    total_answered = len(answers)
    correct = sum(1 for a in answers if a["is_correct"])

    status = session_row["status"] if session_row else "unknown"
    reason = session_row["end_reason"] if session_row else ""

    summary_parts = [
        f"Status: {status}.",
        f"Total suspicious events: {total_events}.",
        f"Voice events: {total_voice}.",
        f"Suspicious voice events: {total_suspicious_voice}.",
        f"Warnings: {session_row['warnings_count'] if session_row else 0}/3.",
    ]
    if total_answered:
        summary_parts.append(f"Score: {correct}/{total_answered} correct.")
    if reason:
        summary_parts.append(f"End reason: {reason}.")

    summary = " ".join(summary_parts)
    return summary, total_events, session_row, correct, total_answered


def create_report(session_id: int):
    db = get_db()
    summary, total_events, session_row, _, _ = build_report_summary(session_id)

    db.execute(
        "INSERT INTO reports (session_id, summary, total_events, trust_score, risk_level) VALUES (?, ?, ?, ?, ?)",
        (
            session_id,
            summary,
            total_events,
            session_row["trust_score"] if session_row else 100,
            session_row["risk_level"] if session_row else "Low",
        ),
    )
    db.commit()
    return db.execute("SELECT last_insert_rowid()").fetchone()[0]


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip()

        if not name or not email:
            return render_template("login.html", error="Name and email are required.")

        db = get_db()
        db.execute("INSERT INTO users (name, email) VALUES (?, ?)", (name, email))
        db.commit()

        user_id = db.execute("SELECT last_insert_rowid()").fetchone()[0]
        session["user_id"] = user_id
        session["user_name"] = name
        return redirect(url_for("mode_select"))

    return render_template("login.html")


@app.route("/mode")
def mode_select():
    if "user_id" not in session:
        return redirect(url_for("login"))
    return render_template("mode.html")


def create_session(mode: str) -> int:
    db = get_db()
    settings = get_settings()
    db.execute(
        "INSERT INTO sessions (user_id, mode, start_time, trust_score, risk_level, status, warnings_count, duration_seconds) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            session["user_id"],
            mode,
            datetime.utcnow().isoformat(),
            100,
            "Low",
            "active",
            0,
            settings["exam_duration_seconds"],
        ),
    )
    db.commit()
    return db.execute("SELECT last_insert_rowid()").fetchone()[0]


def terminate_session_with_event(session_id: int, reason: str, event_details: str):
    db = get_db()
    db.execute(
        "INSERT INTO suspicious_events (session_id, event_type, event_details, timestamp) VALUES (?, ?, ?, ?)",
        (session_id, "fullscreen_exit", event_details, datetime.utcnow().isoformat()),
    )
    terminate_session(session_id, reason)
    report_id = create_report(session_id)
    db.commit()
    return report_id


def assign_questions_to_session(session_id: int):
    db = get_db()
    settings = get_settings()
    existing = db.execute(
        "SELECT COUNT(*) AS c FROM session_questions WHERE session_id = ?",
        (session_id,),
    ).fetchone()["c"]
    if existing > 0:
        return

    total = db.execute("SELECT COUNT(*) AS c FROM questions").fetchone()["c"]
    if total == 0:
        seed_sample_questions()
        total = db.execute("SELECT COUNT(*) AS c FROM questions").fetchone()["c"]

    take = min(settings["questions_per_exam"], total)
    rows = db.execute(
        "SELECT id FROM questions ORDER BY RANDOM() LIMIT ?",
        (take,),
    ).fetchall()

    for idx, row in enumerate(rows, start=1):
        db.execute(
            "INSERT INTO session_questions (session_id, question_id, display_order) VALUES (?, ?, ?)",
            (session_id, row["id"], idx),
        )
    db.commit()


def fetch_session_questions(session_id: int):
    db = get_db()
    rows = db.execute(
        """
        SELECT q.id, q.question_text, q.correct_option
        FROM session_questions sq
        JOIN questions q ON q.id = sq.question_id
        WHERE sq.session_id = ?
        ORDER BY sq.display_order ASC
        """,
        (session_id,),
    ).fetchall()

    questions = []
    for row in rows:
        options = db.execute(
            "SELECT option_label, option_text FROM choices WHERE question_id = ? ORDER BY option_label ASC",
            (row["id"],),
        ).fetchall()
        questions.append(
            {
                "id": row["id"],
                "question_text": row["question_text"],
                "correct_option": row["correct_option"],
                "options": options,
            }
        )
    return questions


@app.route("/exam")
def exam():
    if "user_id" not in session:
        return redirect(url_for("login"))

    # Always start a fresh exam session to avoid reusing stale warnings/timers
    if "session_id" in session and session.get("mode") == "exam":
        db = get_db()
        row = db.execute(
            "SELECT status FROM sessions WHERE id = ?",
            (session["session_id"],),
        ).fetchone()
        if row and row["status"] == "active":
            db.execute(
                "UPDATE sessions SET status = ?, end_time = ?, end_reason = ? WHERE id = ?",
                ("terminated", datetime.utcnow().isoformat(), "new_session_started", session["session_id"]),
            )
            db.commit()

    session["mode"] = "exam"
    session["session_id"] = create_session("exam")

    assign_questions_to_session(session["session_id"])
    questions = fetch_session_questions(session["session_id"])

    row = get_db().execute(
        "SELECT start_time, duration_seconds, warnings_count FROM sessions WHERE id = ?",
        (session["session_id"],),
    ).fetchone()

    return render_template(
        "exam.html",
        questions=questions,
        duration_seconds=row["duration_seconds"] or get_settings()["exam_duration_seconds"],
        start_time=row["start_time"],
        warnings_count=row["warnings_count"] or 0,
        session_id=session["session_id"],
    )


@app.route("/interview")
def interview():
    if "user_id" not in session:
        return redirect(url_for("login"))

    if "session_id" not in session or session.get("mode") != "interview":
        session["mode"] = "interview"
        session["session_id"] = create_session("interview")

    return render_template("interview.html", prompts=INTERVIEW_PROMPTS, session_id=session["session_id"])


@app.route("/log_event", methods=["POST"])
def log_event():
    if "session_id" not in session:
        return jsonify({"ok": False, "error": "No active session"}), 400
    row = get_db().execute(
        "SELECT status FROM sessions WHERE id = ?",
        (session["session_id"],),
    ).fetchone()
    if row and row["status"] and row["status"] != "active":
        return jsonify({"ok": False, "terminated": True, "error": "Session terminated"}), 403

    data = request.get_json() or {}
    event_type = data.get("event_type", "unknown")
    details = data.get("event_details", "")
    probability = data.get("probability")
    warning_threshold = data.get("warning_threshold", DEFAULT_WARNING_THRESHOLD)
    duration_ms = data.get("duration_ms")
    event_time = data.get("timestamp") or datetime.utcnow().isoformat()

    try:
        warning_threshold = float(warning_threshold)
    except (TypeError, ValueError):
        warning_threshold = DEFAULT_WARNING_THRESHOLD

    parsed_probability = None
    if probability is not None:
        try:
            parsed_probability = float(probability)
            parsed_probability = max(0.0, min(1.0, parsed_probability))
        except (TypeError, ValueError):
            parsed_probability = None

    if parsed_probability is not None:
        prob_tag = f"probability={parsed_probability:.2f}"
        details = f"{details} | {prob_tag}" if details else prob_tag

    if duration_ms is not None:
        details = f"{details} | duration_ms={duration_ms}" if details else f"duration_ms={duration_ms}"

    db = get_db()
    db.execute(
        "INSERT INTO suspicious_events (session_id, event_type, event_details, timestamp) VALUES (?, ?, ?, ?)",
        (session["session_id"], event_type, details, event_time),
    )
    db.commit()

    update_trust_score(session["session_id"], event_type)

    warnings_count = None
    terminated = False
    report_id = None
    is_warning_event = event_type in WARNING_EVENTS or (
        parsed_probability is not None and parsed_probability >= warning_threshold
    )
    if is_warning_event:
        warnings_count, terminated = increment_warning(session["session_id"])
        if warnings_count >= 3 and not terminated:
            terminate_session(session["session_id"], "max_warnings_exceeded")
            report_id = create_report(session["session_id"])
            terminated = True

    row = db.execute(
        "SELECT trust_score, risk_level, warnings_count FROM sessions WHERE id = ?",
        (session["session_id"],),
    ).fetchone()

    warning_remaining = None
    if warnings_count is not None:
        warning_remaining = max(0, 3 - warnings_count)

    warning_timeline_rows = db.execute(
        "SELECT event_type, timestamp FROM suspicious_events WHERE session_id = ? ORDER BY timestamp ASC",
        (session["session_id"],),
    ).fetchall()
    warning_timeline = [{"event": r["event_type"], "time": r["timestamp"]} for r in warning_timeline_rows]

    return jsonify(
        {
            "ok": True,
            "trust_score": row["trust_score"],
            "risk_level": row["risk_level"],
            "warnings_count": row["warnings_count"],
            "warning_remaining": warning_remaining,
            "terminated": terminated,
            "report_id": report_id,
            "is_warning_event": is_warning_event,
            "warning_number": warnings_count,
            "warning_event": event_type,
            "warning_time": event_time,
            "warning_timeline": warning_timeline,
            "probability": parsed_probability,
            "warning_threshold": warning_threshold,
        }
    )


@app.route("/analyze_frame", methods=["POST"])
def analyze_frame_route():
    if "session_id" not in session:
        return jsonify({"ok": False, "error": "No active session"}), 400

    row = get_db().execute(
        "SELECT status FROM sessions WHERE id = ?",
        (session["session_id"],),
    ).fetchone()
    if row and row["status"] and row["status"] != "active":
        report_row = get_db().execute(
            "SELECT id FROM reports WHERE session_id = ? ORDER BY id DESC LIMIT 1",
            (session["session_id"],),
        ).fetchone()
        return jsonify({"ok": False, "terminated": True, "report_id": report_row["id"] if report_row else None}), 403

    data = request.get_json() or {}
    image_b64 = data.get("image", "")
    mode = data.get("mode", "exam")
    threshold = data.get("warning_threshold", DEFAULT_WARNING_THRESHOLD)
    try:
        threshold = float(threshold)
    except (TypeError, ValueError):
        threshold = DEFAULT_WARNING_THRESHOLD

    if not image_b64:
        return jsonify({"ok": False, "error": "Missing image"}), 400

    try:
        header, encoded = image_b64.split(",", 1)
        image_bytes = base64.b64decode(encoded)
    except ValueError:
        image_bytes = base64.b64decode(image_b64)

    events, meta = analyze_frame(image_bytes, mode)
    meta["warning_threshold"] = threshold
    mapped_events = []
    mapped_events.extend(detect_face_events(meta, threshold=threshold))
    mapped_events.extend(detect_head_pose_events(meta, threshold=threshold))
    mapped_events.extend(events)
    return jsonify({"ok": True, "events": mapped_events, "meta": meta})


@app.route("/end_session", methods=["POST"])
def end_session():
    if "session_id" not in session:
        return redirect(url_for("home"))

    # TEMP: block auto-submit (require explicit allow flag)
    if request.form.get("allow_submit") != "1":
        return redirect(url_for("exam"))

    db = get_db()
    # Store answers
    q_rows = db.execute(
        "SELECT question_id FROM session_questions WHERE session_id = ?",
        (session["session_id"],),
    ).fetchall()
    for row in q_rows:
        qid = row["question_id"]
        selected = request.form.get(f"q_{qid}")
        correct = db.execute(
            "SELECT correct_option FROM questions WHERE id = ?",
            (qid,),
        ).fetchone()
        is_correct = 1 if selected and correct and selected == correct["correct_option"] else 0
        db.execute(
            "INSERT INTO responses (session_id, question_id, selected_option, is_correct) VALUES (?, ?, ?, ?)",
            (session["session_id"], qid, selected, is_correct),
        )

    db.execute(
        "UPDATE sessions SET end_time = ?, status = ? WHERE id = ?",
        (datetime.utcnow().isoformat(), "completed", session["session_id"]),
    )

    report_id = create_report(session["session_id"])
    db.commit()

    session.pop("session_id", None)
    session.pop("mode", None)
    return redirect(url_for("report", report_id=report_id))


@app.route("/report/<int:report_id>")
def report(report_id):
    db = get_db()
    report_row = db.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
    if not report_row:
        return redirect(url_for("home"))

    session_row = db.execute(
        "SELECT * FROM sessions WHERE id = ?",
        (report_row["session_id"],),
    ).fetchone()

    events = db.execute(
        "SELECT event_type, event_details, timestamp FROM suspicious_events WHERE session_id = ? ORDER BY timestamp ASC",
        (report_row["session_id"],),
    ).fetchall()
    voice_events = {
        "speech_detected",
        "prolonged_speech",
        "repeated_speech",
        "speech_without_interaction",
        "suspicious_voice_pattern",
        "suspicious_response_delay",
        "prolonged_inactivity",
    }
    suspicious_voice_events = {
        "prolonged_speech",
        "repeated_speech",
        "speech_without_interaction",
        "suspicious_voice_pattern",
        "suspicious_response_delay",
        "prolonged_inactivity",
    }
    voice_summary = {
        "total_voice_events": sum(1 for e in events if e["event_type"] in voice_events),
        "suspicious_voice_events": sum(1 for e in events if e["event_type"] in suspicious_voice_events),
    }

    _, _, _, correct, total_answered = build_report_summary(report_row["session_id"])

    return render_template(
        "report.html",
        report=report_row,
        session=session_row,
        events=events,
        correct=correct,
        total_answered=total_answered,
        voice_summary=voice_summary,
    )


@app.route("/admin")
def admin():
    db = get_db()
    settings = get_settings()
    sessions = db.execute(
        "SELECT sessions.*, users.name, users.email FROM sessions JOIN users ON sessions.user_id = users.id ORDER BY sessions.id DESC"
    ).fetchall()

    events = db.execute(
        "SELECT suspicious_events.*, sessions.mode FROM suspicious_events JOIN sessions ON suspicious_events.session_id = sessions.id ORDER BY suspicious_events.id DESC"
    ).fetchall()

    reports = db.execute(
        "SELECT * FROM reports ORDER BY id DESC"
    ).fetchall()

    return render_template("admin.html", sessions=sessions, events=events, reports=reports, settings=settings)


@app.route("/admin/questions/upload", methods=["POST"])
def upload_questions():
    file = request.files.get("file")
    replace = request.form.get("replace") == "on"
    duration_minutes = request.form.get("duration_minutes", "").strip()
    questions_per_exam = request.form.get("questions_per_exam", "").strip()

    if not file or not file.filename:
        flash("Please choose a PDF file to upload.")
        return redirect(url_for("admin"))

    if not file.filename.lower().endswith(".pdf"):
        flash("Only PDF files are supported for question upload.")
        return redirect(url_for("admin"))

    if replace:
        active = get_db().execute(
            "SELECT COUNT(*) AS c FROM sessions WHERE status = 'active'"
        ).fetchone()["c"]
        if active > 0:
            flash("Cannot replace questions while an exam is active.")
            return redirect(url_for("admin"))

    # Update settings if provided
    if duration_minutes.isdigit():
        mins = max(1, int(duration_minutes))
        get_db().execute(
            "UPDATE settings SET exam_duration_seconds = ? WHERE id = 1",
            (mins * 60,),
        )
    if questions_per_exam.isdigit():
        qty = max(1, int(questions_per_exam))
        get_db().execute(
            "UPDATE settings SET questions_per_exam = ? WHERE id = 1",
            (qty,),
        )

    file_stream = io.BytesIO(file.read())
    try:
        parsed = parse_questions_from_pdf(file_stream)
    except Exception as exc:
        flash(f"Failed to parse PDF: {exc}")
        return redirect(url_for("admin"))

    if not parsed:
        flash("No valid MCQs found. Please check the PDF format.")
        return redirect(url_for("admin"))

    db = get_db()
    if replace:
        db.execute("DELETE FROM choices")
        db.execute("DELETE FROM questions")
        db.execute("DELETE FROM session_questions")
        db.execute("DELETE FROM responses")

    for q in parsed:
        insert_question(db, q["question_text"], q["options"], q["correct_option"])
    db.commit()

    flash(f"Uploaded {len(parsed)} questions successfully.")
    return redirect(url_for("admin"))


@app.route("/terminate_session", methods=["POST"])
def terminate_session_route():
    if "session_id" not in session:
        return jsonify({"ok": False, "error": "No active session"}), 400

    row = get_db().execute(
        "SELECT status FROM sessions WHERE id = ?",
        (session["session_id"],),
    ).fetchone()
    if row and row["status"] and row["status"] != "active":
        return jsonify({"ok": False, "error": "Session already closed"}), 400

    report_id = terminate_session_with_event(
        session["session_id"],
        "fullscreen_exit",
        "User exited fullscreen mode",
    )
    return jsonify({"ok": True, "report_id": report_id})


if __name__ == "__main__":
    app.run(debug=True)
