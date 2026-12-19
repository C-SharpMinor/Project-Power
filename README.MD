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
security.py             Rate limiting and security headers
requirements.txt        Runtime dependencies
requirements-dev.txt    Test dependencies
tests/                  Security regression tests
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

## Demo values and simulation

`demo.env.example` shows safe demo settings for a local run. The demo student network is
`192.168.1.0/24` and the demo staff network is `10.0.0.0/24`, with `127.0.0.1/32` added so a local
browser can reach both. These are placeholders, not school ranges. Replace them, the admin key,
and any other settings before real use.

Run the deterministic simulation with fake faces, demo network ranges, and a temporary database:

```powershell
.\.venv\Scripts\python.exe scripts\simulate_demo.py
```

The simulation checks student, staff, and outside network access, registration, challenge, roll
call, admin summary, and CSV export. It does not replace the camera test on a tablet.

For a manual local demo, set the same values in PowerShell, then start the server:

```powershell
$env:ADMIN_KEY = "demo-admin-key-change-before-real-use"
$env:APP_ENV = "production"
$env:ALLOWED_CLIENT_NETWORKS = "127.0.0.1/32,192.168.1.0/24"
$env:ALLOWED_STAFF_NETWORKS = "127.0.0.1/32,10.0.0.0/24"
.\.venv\Scripts\python.exe main.py
```

Only requests from those ranges are accepted while the network variables are set. To test from a
phone or tablet, add its address range to the demo values or use a range already listed.

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `ADMIN_KEY` | none | Required. Long random staff key; there is no default. |
| `APP_ENV` | `development` | Set to `production` to disable `/docs`, `/redoc`, and `/openapi.json`. |
| `MATCH_THRESHOLD` | `0.40` | Minimum cosine similarity to accept. Calibrate with real users. |
| `FRONTAL_MAX` | `0.12` | How straight the "looking ahead" frame must be. |
| `TURN_MIN` | `0.20` | How far the head must turn. |
| `MAX_UPLOAD_BYTES` | `5242880` | Largest accepted image upload. |
| `MAX_IMAGE_PIXELS` | `4000000` | Largest accepted decoded image. |
| `MAX_REGISTRATION_FILES` | `10` | Most photos accepted in one registration. |
| `ALLOWED_CLIENT_NETWORKS` | none | Comma-separated IP/CIDR ranges allowed to use the app. Staff ranges are also allowed. Empty allows any client. |
| `ALLOWED_STAFF_NETWORKS` | none | Comma-separated IP/CIDR ranges allowed to open `/admin` and admin APIs. Empty uses the client rule only. |

## Security baseline

- Admin requests must send `X-Admin-Key`; the key is rejected in query strings.
- Challenge, roll-call, registration, and admin endpoints are rate-limited per client IP.
- Challenge and roll-call are also limited per matric number.
- Errors do not reveal whether a matric number is registered or what scores were obtained.
- Every response carries CSP, frame, referrer, and permissions headers.
- `ALLOWED_CLIENT_NETWORKS` and `ALLOWED_STAFF_NETWORKS` enforce server-side IP/CIDR allowlists. Admin routes require a staff range when one is set, even with a valid admin key.
- Set `APP_ENV=production` when serving outside localhost. Use HTTPS; the app adds HSTS on HTTPS requests.

Run the regression tests:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## Using it from other devices

Browsers only allow camera access on HTTPS or localhost, so tablets need HTTPS. Create a local
certificate (for example with mkcert), save it as `cert.pem` and `key.pem` next to `main.py`, and
the server starts on port 8443 with HTTPS. Never commit those files.

## Roadmap

- Set the school subnet ranges in `ALLOWED_CLIENT_NETWORKS` and `ALLOWED_STAFF_NETWORKS`
- Production hosting on the school network
- More liveness challenges (blink, smile)
- Consent notice and data-retention policy

## Privacy

This app stores biometric data. Keep the database out of version control, restrict access to the
server and admin page, and get written consent and school approval before real use (see Nigeria's
Data Protection Act 2023).