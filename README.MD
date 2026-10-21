# Hall Roll Call

Face-based roll call for hostel attendance. A student enters their matric number, looks at the
camera, turns their head when asked, and the server verifies the face against their registered
template and records the time.

Prototype status: core flow, liveness check and admin page work locally. The hostel Wi-Fi lock is
not built yet.

## How it works

- **1:1 verification.** The student gives a matric number, and the server compares the live face to
  that one student's stored template (no searching through everyone, no retraining for new students).
- **Embeddings.** OpenCV's YuNet detects the face and SFace turns it into a 128-number vector.
  Registration averages 3 photos. Matching uses cosine similarity.
- **Liveness.** Each sign-in gets a one-time random challenge (turn left or right). The tablet sends
  10 frames; the server checks one straight-on frame and one turned frame, and that both match.
  This stops still photos. It does not stop a video of the student turning both ways.
- **Storage.** SQLite (`rollcall.db`), created on first run.

## Project layout

```
main.py                 FastAPI server
requirements.txt
static/index.html       Student roll call + staff registration
static/admin.html       Admin dashboard (/admin)
face_detection_yunet_2023mar.onnx    (download, not in repo)
face_recognition_sface_2021dec.onnx  (download, not in repo)
```

## Setup (Windows)

1. Install Python 3.12. If `pip` is blocked on your machine, use `python -m pip` instead.
2. Install dependencies:
   ```
   python -m pip install -r requirements.txt
   ```
3. Download the two models into the project folder (same folder as `main.py`):
   - https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
   - https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
4. Set an admin key and run:
   ```
   set ADMIN_KEY=choose-a-long-secret
   python main.py
   ```
5. Open http://localhost:8000 (students) and http://localhost:8000/admin (staff).

## Usage

1. **Register** (staff): on the page, open *Register (staff)*, enter the admin key, matric number,
   and name, take 3 photos, and save. Registration is staff-only so nobody can enrol a face under
   someone else's matric number.
2. **Roll call:** the student enters their matric number, taps *Sign roll call*, looks at the camera,
   then turns their head the way the page says.
3. **Admin:** `/admin` shows who has signed and who hasn't for any date, plus CSV export and removal
   of a student.

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `ADMIN_KEY` | `change-me` | Staff key. Always change it. |
| `MATCH_THRESHOLD` | `0.40` | Minimum cosine similarity to accept. Calibrate with real users. |
| `FRONTAL_MAX` | `0.12` | How straight the "looking ahead" frame must be. |
| `TURN_MIN` | `0.20` | How far the head must turn. |

## Using it from other devices

Browsers only allow camera access on HTTPS or localhost, so tablets need HTTPS. Create a local
certificate (for example with mkcert), save it as `cert.pem` and `key.pem` next to `main.py`, and
the server starts on port 8443 with HTTPS. Never commit those files.

## Roadmap

- Hostel Wi-Fi lock (server-side subnet check) and restricting `/admin` to staff machines
- Production hosting on the school network
- More liveness challenges (blink, smile)
- Consent notice and data-retention policy

## Privacy

This app stores biometric data. Keep the database out of version control, restrict access to the
server and admin page, and get written consent and school approval before real use (see Nigeria's
Data Protection Act 2023).