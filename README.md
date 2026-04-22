# TrustScreen: AI-Powered Exam and Interview Integrity Monitoring

This is a Flask-based hackathon MVP for monitoring integrity in **online exams** and **online interviews**.

## Features
- Candidate login and mode selection
- Exam monitoring (questions + timer + webcam)
- Interview monitoring (prompts + webcam)
- Face detection and basic head pose detection with MediaPipe
- Tab switch detection, copy/paste detection
- Suspicious event logging with trust score
- Final integrity report
- Admin dashboard

## Tech Stack
- Python Flask
- SQLite
- OpenCV + MediaPipe
- HTML/CSS/Bootstrap/JS

## Setup (Windows PowerShell)
`powershell
cd trustscreen
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
`

Then open http://127.0.0.1:5000 in your browser.

## Notes
- Webcam access requires HTTPS in some browsers, but localhost usually works.
- This is a demo MVP with simple heuristics for head pose and placeholders for emotion/silence detection.
