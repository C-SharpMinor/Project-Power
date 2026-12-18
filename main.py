"""Face roll-call prototype: 1:1 SFace verification + random head-turn liveness.

Run:  set ADMIN_KEY=yoursecret   then   python main.py
"""
import csv, datetime as dt, io, os, random, secrets, sqlite3, time
from contextlib import asynccontextmanager

import cv2
import numpy as np
import uvicorn
import logging

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from security import (
    SECURITY_HEADERS,
    NetworkPolicy,
    RateLimiter,
    client_ip,
    is_admin_path,
)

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
HERE = os.path.dirname(os.path.abspath(__file__))
NETWORK_POLICY = NetworkPolicy.from_env()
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
    return JSONResponse({"detail": "Incomplete request. Refresh the page (Ctrl+F5) and try again."},
                        status_code=422)


@app.exception_handler(Exception)
async def server_error(request: Request, exc: Exception):
    log.exception("Unhandled error")
    return JSONResponse({"detail": "Server error. Please try again."}, status_code=500)

CHALLENGES = {}  # token -> {matric, dir, exp}; in memory, cleared on restart


def sql(query, args=()):
    con = sqlite3.connect(DB)
    try:
        rows = con.execute(query, args).fetchall()
        con.commit()
        return rows
    finally:
        con.close()


sql("CREATE TABLE IF NOT EXISTS students(matric TEXT PRIMARY KEY, name TEXT, emb BLOB)")
sql("""CREATE TABLE IF NOT EXISTS attendance(
        matric TEXT, day TEXT, ts TEXT, score REAL, UNIQUE(matric, day))""")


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
        detector.setInputSize((w, h))
        _, faces = detector.detect(img)
    except cv2.error:
        return None
    if faces is None or len(faces) != 1:
        return None
    return img, faces[0]


def vec(img, face) -> np.ndarray:
    v = recognizer.feature(recognizer.alignCrop(img, face)).flatten().astype(np.float32)
    return v / np.linalg.norm(v)


def yaw(face) -> float:
    """Nose offset from the eye midpoint, relative to eye distance (0 = facing camera).
    Positive = nose shifted to the right of the raw camera image."""
    re_x, le_x, nose_x = face[4], face[6], face[8]
    return float((nose_x - (re_x + le_x) / 2) / abs(le_x - re_x))


def embed(data: bytes) -> np.ndarray:
    r = find_face(data)
    if r is None:
        raise HTTPException(422, "Need exactly one clear face in the photo. Check the light.")
    return vec(*r)


@app.post("/api/register")
def register(request: Request, key: str = Form(...), matric: str = Form(...),
             name: str = Form(...), files: list[UploadFile] = File(...)):
    ip = client_ip(request)
    enforce_rate(REGISTER_LIMITER, f"ip:{ip}", 5)
    if not is_admin(key):
        log.warning("Registration auth failed from %s", ip)
        raise HTTPException(401, AUTH_ERROR)
    if len(files) < 2 or len(files) > MAX_REGISTRATION_FILES:
        raise HTTPException(400, f"Send between 2 and {MAX_REGISTRATION_FILES} photos.")
    data = [read_upload(f) for f in files]
    mean = np.mean([embed(item) for item in data], axis=0)
    mean /= np.linalg.norm(mean)
    sql("INSERT OR REPLACE INTO students VALUES (?,?,?)",
        (matric.strip().upper(), name.strip(), mean.astype(np.float32).tobytes()))
    log.info("Student registration changed from %s", ip)
    return {"ok": True, "name": name.strip()}


@app.post("/api/challenge")
def challenge(request: Request, matric: str = Form(...)):
    ip = client_ip(request)
    m = matric.strip().upper()
    enforce_rate(CHALLENGE_IP_LIMITER, f"ip:{ip}", 20)
    enforce_rate(CHALLENGE_MATRIC_LIMITER, f"matric:{m}", 5)
    if not sql("SELECT 1 FROM students WHERE matric=?", (m,)):
        raise HTTPException(400, CHALLENGE_ERROR)
    now = time.time()
    for k in [k for k, v in CHALLENGES.items() if v["exp"] < now]:
        del CHALLENGES[k]
    token = secrets.token_urlsafe(16)
    direction = random.choice(["left", "right"])
    CHALLENGES[token] = {"matric": m, "dir": direction, "exp": now + 30}
    return {"token": token, "direction": direction}


@app.post("/api/rollcall")
def rollcall(request: Request, matric: str = Form(...), token: str = Form(...),
             frames: list[UploadFile] = File(...)):
    ip = client_ip(request)
    m = matric.strip().upper()
    enforce_rate(ROLLCALL_IP_LIMITER, f"ip:{ip}", 20)
    enforce_rate(ROLLCALL_MATRIC_LIMITER, f"matric:{m}", 10)
    if len(frames) > 15:
        raise HTTPException(400, ROLLCALL_ERROR)
    ch = CHALLENGES.pop(token, None)  # one use only
    if not ch or ch["matric"] != m or ch["exp"] < time.time():
        raise HTTPException(400, ROLLCALL_ERROR)
    row = sql("SELECT name, emb FROM students WHERE matric=?", (m,))
    if not row:
        raise HTTPException(400, ROLLCALL_ERROR)
    name, emb = row[0]
    stored = np.frombuffer(emb, np.float32)

    found = []
    for f in frames:
        r = find_face(read_upload(f))
        if r:
            found.append((yaw(r[1]), r))
    if len(found) < 4:
        raise HTTPException(422, ROLLCALL_ERROR)

    sign = 1 if ch["dir"] == "left" else -1  # flip if left/right feel reversed
    frontal = min(found, key=lambda t: abs(t[0]))
    turned = max(found, key=lambda t: sign * t[0])
    if abs(frontal[0]) > FRONTAL_MAX or sign * turned[0] < TURN_MIN:
        log.info("Liveness rejected for %s (straight %.2f, turn %.2f)",
                 m, frontal[0], turned[0])
        raise HTTPException(403, ROLLCALL_ERROR)

    s_front = float(np.dot(vec(*frontal[1]), stored))
    s_turn = float(np.dot(vec(*turned[1]), stored))
    if s_front < THRESHOLD or s_turn < THRESHOLD - 0.15:
        log.info("Face match rejected for %s (scores %.2f / %.2f)", m, s_front, s_turn)
        raise HTTPException(403, ROLLCALL_ERROR)

    day = dt.date.today().isoformat()
    now = dt.datetime.now().isoformat(timespec="seconds")
    sql("INSERT OR IGNORE INTO attendance VALUES (?,?,?,?)", (m, day, now, s_front))
    first = sql("SELECT ts FROM attendance WHERE matric=? AND day=?", (m, day))[0][0]
    return {"name": name, "time": first}


@app.get("/api/attendance.csv")
def export(request: Request, day: str = "", x_admin_key: str = Header("")):
    enforce_rate(ADMIN_LIMITER, f"ip:{client_ip(request)}", 30)
    if not is_admin(x_admin_key):
        raise HTTPException(401, AUTH_ERROR)
    day = day or dt.date.today().isoformat()
    rows = sql("""SELECT a.matric, s.name, a.ts, ROUND(a.score,3) FROM attendance a
                  JOIN students s USING(matric) WHERE a.day=? ORDER BY a.ts""", (day,))
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["matric", "name", "time", "match_score"])
    w.writerows(rows)
    return Response(out.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=rollcall_{day}.csv"})


@app.get("/")
def index():
    return FileResponse("static/index.html")


@app.get("/admin")
def admin_page():
    return FileResponse("static/admin.html")


@app.get("/api/admin/summary")
def summary(request: Request, day: str = "", x_admin_key: str = Header("")):
    enforce_rate(ADMIN_LIMITER, f"ip:{client_ip(request)}", 30)
    if not is_admin(x_admin_key):
        raise HTTPException(401, AUTH_ERROR)
    day = day or dt.date.today().isoformat()
    present = sql("""SELECT a.matric, s.name, a.ts, ROUND(a.score,3) FROM attendance a
                     JOIN students s USING(matric) WHERE a.day=? ORDER BY a.ts""", (day,))
    absent = sql("""SELECT matric, name FROM students WHERE matric NOT IN
                    (SELECT matric FROM attendance WHERE day=?) ORDER BY name""", (day,))
    return {"day": day, "present": present, "absent": absent}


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
    uvicorn.run(app, host="0.0.0.0", port=8443 if ssl else 8000,
                ssl_certfile="cert.pem" if ssl else None,
                ssl_keyfile="key.pem" if ssl else None)