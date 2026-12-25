# Hall Roll Call

Face-based curfew roll call for hostel attendance. A student connects to the hostel Wi-Fi, enters
their matric number, looks straight at the camera, and follows a random head-turn prompt. The
server verifies the live face 1:1 against their registered template and logs their check-in time.

## How it works

- **1:1 verification:** Students enter their matric number and the server compares the live face
  only against that student's stored template (no 1:N database search, no model retraining when
  new students register).
- **Embeddings:** OpenCV's YuNet detects the face and SFace generates a 128-number normalized
  vector. Registration averages 3 photos; verification uses cosine similarity.
- **Chronological liveness:** Each check-in issues a one-time 30-second challenge token bound to
  the requester's IP with a random direction (`left` or `right`). The browser captures a burst of
  straight-ahead frames followed by head-turn frames; the server verifies straight-then-turned
  order and matches both poses against the stored embedding.
- **Network & curfew enforcement:** Server-side CIDR allowlists restrict student access to hall
  Wi-Fi subnets and staff/admin routes to staff subnets. Server-side curfew hours reject check-ins
  outside the active window (including overnight windows like `22:00`–`00:30`).
- **Storage:** SQLite (`rollcall.db`, WAL mode), created automatically on first run.

## Project layout

```text
main.py                              FastAPI server (roll call, liveness, admin API)
security.py                          CIDR network locks, trusted proxy parsing, rate limits, curfew window, headers
.env.example                         Configuration template (copy to .env)
requirements.txt                     Runtime Python packages
requirements-dev.txt                 Test packages (pytest, httpx)
tests/test_security.py               Security and regression test suite
static/index.html                    Student roll-call page (/)
static/admin.html                    Staff dashboard + student registration (/admin)
face_detection_yunet_2023mar.onnx    (downloaded locally, not in git)
face_recognition_sface_2021dec.onnx  (downloaded locally, not in git)
```

## Teammate Quickstart (Local Development on Windows)

1. **Install Python 3.12 (64-bit)** with *"Add python.exe to PATH"* checked.
2. **Clone the repo and create a virtual environment:**
   ```powershell
   git clone <your-repo-url>
   cd Project-Power
   python -m venv venv
   .\venv\Scripts\activate
   ```
3. **Install all required packages** (Python's equivalent of `npm install`):
   ```powershell
   python -m pip install -r requirements.txt
   ```
4. **Download the two ONNX face models** into the project root (same folder as `main.py`):
   ```powershell
   Invoke-WebRequest -Uri "[https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx](https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx)" -OutFile "face_detection_yunet_2023mar.onnx"
   Invoke-WebRequest -Uri "[https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx](https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx)" -OutFile "face_recognition_sface_2021dec.onnx"
   ```
5. **Create your local `.env` file:**
   ```powershell
   Copy-Item .env.example .env
   ```
   Open `.env` and set:
   - `ADMIN_KEY` to any 16+ character secret.
   - `APP_ENV=development`
   - Leave `ALLOWED_CLIENT_NETWORKS`, `ALLOWED_STAFF_NETWORKS`, `CURFEW_START`, and `CURFEW_END` blank for unrestricted local testing.
6. **Run the server:**
   ```powershell
   python main.py
   ```
7. **Open in browser:**
   - Student roll call: `http://localhost:8000`
   - Staff dashboard & student registration: `http://localhost:8000/admin`

## Usage

1. **Register a student (staff only):** Open `/admin`, enter the `ADMIN_KEY`, click **Load**, start
   the camera under *Register student*, enter the student's matric number and full name, take 3
   photos, and click **Save registration**.
2. **Sign roll call (student):** Open `/`, enter the matric number, click **Sign roll call**, look
   straight at the camera for Step 1, then turn your head in the prompted direction for Step 2.
3. **Review & export (staff):** Open `/admin` to filter present/absent students by name or matric,
   remove records, inspect live network diagnostics, or download a date-stamped CSV report.

## Demo values and simulation

`demo.env.example` shows safe demo settings for a local run. The demo student network is
`192.168.1.0/24` and the demo staff network is `10.0.0.0/24`, with `127.0.0.1/32` added so a local
browser can reach both. These are placeholders, not school ranges. Replace them, the admin key,
and any other settings before real use.

Run the deterministic simulation with fake faces, demo network ranges, a disabled curfew, and a
temporary database:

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
$env:CURFEW_START = ""
$env:CURFEW_END = ""
.\.venv\Scripts\python.exe main.py
```

Only requests from those ranges are accepted while the network variables are set. To test from a
phone or tablet, add its address range to the demo values or use a range already listed.

## Campus IT Deployment Guide (Plug-and-Play)

No code changes are required to lock the app to specific hostel Wi-Fi networks.

1. **Host inside the campus network** where the server can see internal hall client IPs (do not
   host on an external public cloud if halls and departments share one public NAT IP).
2. **Copy `.env.example` to `.env`** and fill in:
   - `ADMIN_KEY`: strong random secret (32+ characters).
   - `APP_ENV=production` (disables `/docs`, `/redoc`, and `/openapi.json`).
   - `ALLOWED_CLIENT_NETWORKS`: comma-separated CIDR range(s) for the hostel Wi-Fi VLAN(s)
     (e.g., `10.20.1.0/24,10.20.2.0/24`).
   - `ALLOWED_STAFF_NETWORKS`: comma-separated CIDR range(s) for staff/porter devices
     (e.g., `10.20.99.0/24,127.0.0.1/32`). Staff subnets automatically have access to `/` too.
   - `TRUSTED_PROXY_NETWORKS`: **leave blank** if students connect directly to this server. Only
     set this to the reverse proxy's IP (e.g., `127.0.0.1/32`) if Nginx/Apache/IIS sits in front
     of `main.py`.
   - `CURFEW_START`, `CURFEW_END`, `APP_TIMEZONE` (e.g., `21:30`, `23:00`, `Africa/Lagos`).
3. **Enable HTTPS (required for phone cameras):** Browsers block `getUserMedia` over plain HTTP on
   any address other than `localhost`. Place `cert.pem` and `key.pem` next to `main.py` (never
   commit them), and the server automatically serves HTTPS on port `8443`—or terminate TLS in
   Nginx/Caddy in front of port `8000`.
4. **Verify NAT behavior:** Connect two phones to the hall Wi-Fi and check **`Your detected IP`**
   in the `/admin` diagnostics bar (or server logs). If every student in a hall shares a single
   NATted gateway IP, raise `CHALLENGE_IP_LIMIT` and `ROLLCALL_IP_LIMIT` in `.env` (e.g., `200`).
   Per-matric rate limits remain strict regardless.

## Configuration (`.env` / Environment Variables)

Shell environment variables override values set in `.env`.

| Variable | Default | Meaning |
| :--- | :--- | :--- |
| `ADMIN_KEY` | *(required)* | Long random staff secret (minimum 16 characters recommended). |
| `APP_ENV` | `development` | Set to `production` to disable OpenAPI docs and log missing subnet warnings. |
| `ALLOWED_CLIENT_NETWORKS` | *(empty)* | Comma-separated hall Wi-Fi CIDR ranges. Empty allows any IP. |
| `ALLOWED_STAFF_NETWORKS` | *(empty)* | Comma-separated staff CIDR ranges required for `/admin`, `/api/admin/*`, `/api/register`, and `/api/attendance.csv`. |
| `TRUSTED_PROXY_NETWORKS` | *(empty)* | Reverse proxy IPs trusted to supply `X-Forwarded-For`. Ignored from all other hosts. |
| `CURFEW_START` | *(empty)* | Roll-call opening time in 24-hour `HH:MM`. Leave both start/end empty to disable. |
| `CURFEW_END` | *(empty)* | Roll-call closing time in 24-hour `HH:MM`. Overnight windows (e.g. `22:00`–`00:30`) are supported. |
| `APP_TIMEZONE` | `Africa/Lagos` | IANA timezone name (or fixed offset like `+01:00`). |
| `CHALLENGE_IP_LIMIT` | `20` | Max `/api/challenge` requests per IP per minute (raise if hall Wi-Fi uses shared NAT). |
| `ROLLCALL_IP_LIMIT` | `20` | Max `/api/rollcall` requests per IP per minute (raise if hall Wi-Fi uses shared NAT). |
| `MATCH_THRESHOLD` | `0.40` | Minimum cosine similarity for face match. Calibrate on real students. |
| `FRONTAL_MAX` | `0.12` | Maximum nose-offset ratio allowed for the straight-ahead frame. |
| `TURN_MIN` | `0.20` | Minimum nose-offset ratio required for the head-turn frame. |
| `DB_PATH` | `rollcall.db` | Path to the SQLite database file. |
| `MAX_UPLOAD_BYTES` | `5242880` | Maximum upload size per image (5 MB). |
| `MAX_IMAGE_PIXELS` | `4000000` | Maximum decoded pixel count per image. |
| `MAX_REGISTRATION_FILES` | `10` | Maximum photos accepted in one registration request. |

## Running the Tests

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## Security & Privacy

- All staff endpoints (`/admin`, `/api/register`, `/api/admin/*`, `/api/attendance.csv`) require
  `X-Admin-Key` (rejected in query strings) and enforce `ALLOWED_STAFF_NETWORKS`.
- Error messages never disclose whether a matric number is registered or what similarity score was
  produced.
- Every response includes strict CSP, `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`,
  `Referrer-Policy: no-referrer`, `Permissions-Policy`, and HSTS on HTTPS.
- This app stores facial biometric embeddings. Keep `rollcall.db` and `.env` out of version
  control, restrict server access, and obtain written student consent and school approval before
  live deployment (in accordance with the Nigeria Data Protection Act 2023).