"""Face roll-call server: 1:1 SFace verification + chronological head-turn liveness.

Run:  copy .env.example to .env, fill in ADMIN_KEY and subnets, then:  python main.py
"""
import csv, io, logging, os, random, secrets, sqlite3, threading, time
from contextlib import asynccontextmanager

import cv2
import numpy as np
import uvicorn

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from security import (
    SECURITY_HEADERS,
    CurfewWindow,
    NetworkPolicy,
    RateLimiter,
    client_ip as resolve_client_ip,
    is_admin_path,
    load_env_file,
)

HERE = os.path.dirname(os.path.abspath(__file__))

# Auto-load .env next to main.py unless ENV_FILE is explicitly set (set ENV_FILE="" in tests)
_env_file = os.getenv("ENV_FILE")
if _env_file is None:
    load_env_file(os.path.join(HERE, ".env"))
elif _env_file.strip():
    load_env_file(_env_file.strip())

ADMIN_KEY = os.getenv("ADMIN_KEY", "").strip()
APP_ENV = os.getenv("APP_ENV", "development").strip().lower()
PRODUCTION = APP_ENV in {"production", "prod"}
THRESHOLD = float(os.getenv("MATCH_THRESHOLD", "0.40"))  # CALIBRATE on your own students
FRONTAL_MAX = float(os.getenv("FRONTAL_MAX", "0.12"))    # how straight the "looking ahead" frame must be
TURN_MIN = float(os.getenv("TURN_MIN", "0.20"))          # how far the head must turn
DB = os.getenv("DB_PATH", "rollcall.db")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(5 * 1024 * 1024)))
MAX_IMAGE_PIXELS = int(os.getenv("MAX_IMAGE_PIXELS", str(4_000_000)))
MAX_REGISTRATION_FILES = int(os.getenv("MAX_REGISTRATION_FILES", "10"))
CHALLENGE_IP_LIMIT = int(os.getenv("CHALLENGE_IP_LIMIT", "20"))
ROLLCALL_IP_LIMIT = int(os.getenv("ROLLCALL_IP_LIMIT", "20"))

NETWORK_POLICY = NetworkPolicy.from_env()
CURFEW_WINDOW = CurfewWindow.from_env()

DETECTOR_LOCK = threading.Lock()
RECOGNIZER_LOCK = threading.Lock()
CHALLENGE_LOCK = threading.Lock()

detector = cv2.FaceDetectorYN.create(
    os.path.join(HERE, "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.8, 0.3, 5000)
recognizer = cv2.FaceRecognizerSF.create(
    os.path.join(HERE, "face_recognition_sface_2021dec.onnx"), "")

log = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not ADMIN_KEY:
        raise RuntimeError("ADMIN_KEY must be set to a long random value.")
    if len(ADMIN_KEY) < 16:
        log.warning("ADMIN_KEY is shorter than 16 characters.")
    if PRODUCTION and not NETWORK_POLICY.client_networks:
        log.warning(
            "APP_ENV=production but ALLOWED_CLIENT_NETWORKS is empty — app is open to all IPs."
        )
    log.info(
        "Roll-call startup | env=%s | curfew=%s | client_nets=%s | staff_nets=%s | proxies=%s",
        APP_ENV,
        CURFEW_WINDOW.label,
        NETWORK_POLICY.summary()["client_networks"] or ["ANY"],
        NETWORK_POLICY.summary()["staff_networks"] or ["SAME_AS_CLIENT"],
        NETWORK_POLICY.summary()["trusted_proxies"] or ["NONE"],
    )
    yield


app = FastAPI(
    docs_url=None if PRODUCTION else "/docs",
    redoc_url=None if PRODUCTION else "/redoc",
    openapi_url=None if PRODUCTION else "/openapi.json",
    lifespan=lifespan,
)

CHALLENGE_IP_LIMITER = RateLimiter()
CHALLENGE_MATRIC_LIMITER = RateLimiter()
ROLLCALL_IP_LIMITER = RateLimiter()
ROLLCALL_MATRIC_LIMITER = RateLimiter()
REGISTER_LIMITER = RateLimiter()
ADMIN_LIMITER = RateLimiter()

AUTH_ERROR = "Not authorised."
CHALLENGE_ERROR = "Could not start roll call. Check the matric number and try again."
ROLLCALL_ERROR = "Roll call could not be verified. Try again in better light."


def client_ip(request: Request) -> str:
    return resolve_client_ip(request, NETWORK_POLICY.trusted_proxies)


def is_admin(*keys) -> bool:
    if not ADMIN_KEY:
        return False
    return any(
        secrets.compare_digest(str(key).encode(), ADMIN_KEY.encode())
        for key in keys
        if key
    )


def enforce_rate(limiter, key, limit, window=60.0):
    if not limiter.allow(key, limit, window):
        raise HTTPException(
            429,
            "Too many requests. Try again shortly.",
            headers={"Retry-After": str(int(window))},
        )


def enforce_curfew():
    if not CURFEW_WINDOW.is_open():
        raise HTTPException(
            403,
            f"Roll call is closed. Active hours: {CURFEW_WINDOW.label}.",
        )


def read_upload(upload: UploadFile) -> bytes:
    data = upload.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image is too large.")
    return data


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    host = client_ip(request)
    allowed = (
        NETWORK_POLICY.allows_admin(host)
        if is_admin_path(request.url.path)
        else NETWORK_POLICY.allows_client(host)
    )
    if not allowed:
        response = JSONResponse(
            {"detail": "Not available from this network."}, status_code=403
        )
    else:
        response = await call_next(request)
    for name, value in SECURITY_HEADERS.items():
        response.headers.setdefault(name, value)
    if request.url.scheme == "https":
        response.headers.setdefault(
            "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
        )
    return response


@app.exception_handler(RequestValidationError)
async def bad_request(request: Request, exc: RequestValidationError):
    return JSONResponse(
        {"detail": "Incomplete request. Refresh the page (Ctrl+F5) and try again."},
        status_code=422,
    )


@app.exception_handler(Exception)
async def server_error(request: Request, exc: Exception):
    log.exception("Unhandled error")
    return JSONResponse({"detail": "Server error. Please try again."}, status_code=500)


CHALLENGES = {}  # token -> {matric, dir, ip, exp}; in memory, cleared on restart


def sql(query, args=()):
    con = sqlite3.connect(DB, timeout=15.0)
    try:
        con.execute("PRAGMA busy_timeout=15000")
        rows = con.execute(query, args).fetchall()
        con.commit()
        return rows
    finally:
        con.close()


def init_db():
    con = sqlite3.connect(DB, timeout=15.0)
    try:
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA busy_timeout=15000")
        con.execute(
            "CREATE TABLE IF NOT EXISTS students(matric TEXT PRIMARY KEY, name TEXT, emb BLOB)"
        )
        con.execute(
            """CREATE TABLE IF NOT EXISTS attendance(
                matric TEXT, day TEXT, ts TEXT, score REAL, UNIQUE(matric, day))"""
        )
        con.commit()
    finally:
        con.close()


init_db()


def find_face(data: bytes):
    """Image bytes -> (image, face row) if exactly one face is visible, else None."""
    if not data or len(data) > MAX_UPLOAD_BYTES:
        return None
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    try:
        h, w = img.shape[:2]
        if h * w > MAX_IMAGE_PIXELS:
            return None
        with DETECTOR_LOCK:
            detector.setInputSize((w, h))
            _, faces = detector.detect(img)
    except cv2.error:
        return None
    if faces is None or len(faces) != 1:
        return None
    return img, faces[0].copy()


def vec(img, face) -> np.ndarray:
    with RECOGNIZER_LOCK:
        aligned = recognizer.alignCrop(img, face)
        v = recognizer.feature(aligned).flatten().astype(np.float32)
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        raise HTTPException(422, "Could not extract face features. Check the light.")
    return v / norm


def yaw(face):
    """Nose offset from the eye midpoint, relative to eye distance (0 = facing camera).
    Positive = nose shifted to the right of the raw camera image. Returns None if invalid."""
    re_x, le_x, nose_x = float(face[4]), float(face[6]), float(face[8])
    eye_dist = abs(le_x - re_x)
    if eye_dist < 1e-3:
        return None
    return float((nose_x - (re_x + le_x) / 2.0) / eye_dist)


def embed(data: bytes) -> np.ndarray:
    r = find_face(data)
    if r is None:
        raise HTTPException(422, "Need exactly one clear face in the photo. Check the light.")
    return vec(*r)


@app.post("/api/register")
def register(
    request: Request,
    x_admin_key: str = Header(""),
    key: str = Form(""),
    matric: str = Form(...),
    name: str = Form(...),
    files: list[UploadFile] = File(...),
):
    ip = client_ip(request)
    enforce_rate(REGISTER_LIMITER, f"ip:{ip}", 5)
    if not is_admin(x_admin_key, key):
        log.warning("Registration auth failed from %s", ip)
        raise HTTPException(401, AUTH_ERROR)
    clean_matric = matric.strip().upper()
    clean_name = name.strip()
    if not clean_matric or not clean_name:
        raise HTTPException(400, "Matric number and full name are required.")
    if len(files) < 2 or len(files) > MAX_REGISTRATION_FILES:
        raise HTTPException(400, f"Send between 2 and {MAX_REGISTRATION_FILES} photos.")
    data = [read_upload(f) for f in files]
    mean = np.mean([embed(item) for item in data], axis=0)
    mean /= np.linalg.norm(mean)
    sql(
        "INSERT OR REPLACE INTO students VALUES (?,?,?)",
        (clean_matric, clean_name, mean.astype(np.float32).tobytes()),
    )
    log.info("Student registration updated for %s from %s", clean_matric, ip)
    return {"ok": True, "name": clean_name}


@app.post("/api/challenge")
def challenge(request: Request, matric: str = Form(...)):
    ip = client_ip(request)
    m = matric.strip().upper()
    enforce_rate(CHALLENGE_IP_LIMITER, f"ip:{ip}", CHALLENGE_IP_LIMIT)
    enforce_rate(CHALLENGE_MATRIC_LIMITER, f"matric:{m}", 5)
    enforce_curfew()
    if not sql("SELECT 1 FROM students WHERE matric=?", (m,)):
        raise HTTPException(400, CHALLENGE_ERROR)
    now = time.time()
    token = secrets.token_urlsafe(16)
    direction = random.choice(["left", "right"])
    with CHALLENGE_LOCK:
        for k in [k for k, v in CHALLENGES.items() if v["exp"] < now]:
            del CHALLENGES[k]
        CHALLENGES[token] = {"matric": m, "dir": direction, "ip": ip, "exp": now + 30}
    return {"token": token, "direction": direction}


@app.post("/api/rollcall")
def rollcall(
    request: Request,
    matric: str = Form(...),
    token: str = Form(...),
    frames: list[UploadFile] = File(...),
):
    ip = client_ip(request)
    m = matric.strip().upper()
    enforce_rate(ROLLCALL_IP_LIMITER, f"ip:{ip}", ROLLCALL_IP_LIMIT)
    enforce_rate(ROLLCALL_MATRIC_LIMITER, f"matric:{m}", 10)
    enforce_curfew()
    if len(frames) > 15:
        raise HTTPException(400, ROLLCALL_ERROR)
    with CHALLENGE_LOCK:
        ch = CHALLENGES.pop(token, None)  # one use only
    if not ch or ch["matric"] != m or ch["ip"] != ip or ch["exp"] < time.time():
        raise HTTPException(400, ROLLCALL_ERROR)
    row = sql("SELECT name, emb FROM students WHERE matric=?", (m,))
    if not row:
        raise HTTPException(400, ROLLCALL_ERROR)
    name, emb = row[0]
    stored = np.frombuffer(emb, np.float32)

    found = []
    for idx, f in enumerate(frames):
        r = find_face(read_upload(f))
        if r:
            y = yaw(r[1])
            if y is not None:
                found.append((idx, y, r))
    if len(found) < 4:
        raise HTTPException(422, ROLLCALL_ERROR)

    sign = 1 if ch["dir"] == "left" else -1  # flip if left/right feel reversed
    frontal_candidates = [t for t in found if abs(t[1]) <= FRONTAL_MAX]
    if not frontal_candidates:
        log.info("Liveness rejected for %s (no frontal frame)", m)
        raise HTTPException(403, ROLLCALL_ERROR)

    earliest_front_idx = frontal_candidates[0][0]
    turned_candidates = [
        t for t in found if t[0] > earliest_front_idx and sign * t[1] >= TURN_MIN
    ]
    if not turned_candidates:
        log.info("Liveness rejected for %s (no valid %s turn after frontal)", m, ch["dir"])
        raise HTTPException(403, ROLLCALL_ERROR)

    turned = max(turned_candidates, key=lambda t: sign * t[1])
    frontal = min(
        (t for t in frontal_candidates if t[0] < turned[0]),
        key=lambda t: abs(t[1]),
    )

    s_front = float(np.dot(vec(*frontal[2]), stored))
    s_turn = float(np.dot(vec(*turned[2]), stored))
    if s_front < THRESHOLD or s_turn < THRESHOLD - 0.15:
        log.info("Face match rejected for %s (scores %.2f / %.2f)", m, s_front, s_turn)
        raise HTTPException(403, ROLLCALL_ERROR)

    now_dt = CURFEW_WINDOW.now()
    day = CURFEW_WINDOW.rollcall_day(now_dt)
    now_iso = now_dt.isoformat(timespec="seconds")
    sql("INSERT OR IGNORE INTO attendance VALUES (?,?,?,?)", (m, day, now_iso, s_front))
    first = sql("SELECT ts FROM attendance WHERE matric=? AND day=?", (m, day))[0][0]
    return {"name": name, "time": first}


@app.get("/api/attendance.csv")
def export(request: Request, day: str = "", x_admin_key: str = Header("")):
    enforce_rate(ADMIN_LIMITER, f"ip:{client_ip(request)}", 30)
    if not is_admin(x_admin_key):
        raise HTTPException(401, AUTH_ERROR)
    day = day or CURFEW_WINDOW.rollcall_day()
    rows = sql(
        """SELECT a.matric, s.name, a.ts, ROUND(a.score,3) FROM attendance a
           JOIN students s USING(matric) WHERE a.day=? ORDER BY a.ts""",
        (day,),
    )
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["matric", "name", "time", "match_score"])
    w.writerows(rows)
    return Response(
        out.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=rollcall_{day}.csv"},
    )


@app.get("/")
def index():
    return FileResponse("static/index.html")


@app.get("/admin")
def admin_page():
    return FileResponse("static/admin.html")


@app.get("/api/admin/summary")
def summary(request: Request, day: str = "", x_admin_key: str = Header("")):
    ip = client_ip(request)
    enforce_rate(ADMIN_LIMITER, f"ip:{ip}", 30)
    if not is_admin(x_admin_key):
        raise HTTPException(401, AUTH_ERROR)
    day = day or CURFEW_WINDOW.rollcall_day()
    present = sql(
        """SELECT a.matric, s.name, a.ts, ROUND(a.score,3) FROM attendance a
           JOIN students s USING(matric) WHERE a.day=? ORDER BY a.ts""",
        (day,),
    )
    absent = sql(
        """SELECT matric, name FROM students WHERE matric NOT IN
           (SELECT matric FROM attendance WHERE day=?) ORDER BY name""",
        (day,),
    )
    return {
        "day": day,
        "present": present,
        "absent": absent,
        "diagnostics": {
            "your_ip": ip,
            "curfew_window": CURFEW_WINDOW.label,
            "curfew_open": CURFEW_WINDOW.is_open(),
            **NETWORK_POLICY.summary(),
        },
    }


@app.delete("/api/admin/student/{matric}")
def remove_student(request: Request, matric: str, x_admin_key: str = Header("")):
    enforce_rate(ADMIN_LIMITER, f"ip:{client_ip(request)}", 30)
    if not is_admin(x_admin_key):
        raise HTTPException(401, AUTH_ERROR)
    sql("DELETE FROM attendance WHERE matric=?", (matric.upper(),))
    sql("DELETE FROM students WHERE matric=?", (matric.upper(),))
    return {"ok": True}


app.mount("/static", StaticFiles(directory="static"), name="static")

if __name__ == "__main__":
    # Camera on other devices needs HTTPS: put cert.pem and key.pem next to this file.
    ssl = os.path.exists("cert.pem") and os.path.exists("key.pem")
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8443 if ssl else 8000,
        ssl_certfile="cert.pem" if ssl else None,
        ssl_keyfile="key.pem" if ssl else None,
    )