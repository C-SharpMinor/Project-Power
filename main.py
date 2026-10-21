"""Face roll-call prototype: 1:1 SFace verification + random head-turn liveness.

Run:  set ADMIN_KEY=yoursecret   then   python main.py
"""
import csv, datetime as dt, io, os, random, secrets, sqlite3, time

import cv2
import numpy as np
import uvicorn
import logging

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

ADMIN_KEY = os.getenv("ADMIN_KEY", "change-me")
THRESHOLD = float(os.getenv("MATCH_THRESHOLD", "0.40"))  # CALIBRATE on your own students
FRONTAL_MAX = float(os.getenv("FRONTAL_MAX", "0.12"))    # how straight the "looking ahead" frame must be
TURN_MIN = float(os.getenv("TURN_MIN", "0.20"))          # how far the head must turn
DB = "rollcall.db"
HERE = os.path.dirname(os.path.abspath(__file__))
detector = cv2.FaceDetectorYN.create(
    os.path.join(HERE, "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.8, 0.3, 5000)
recognizer = cv2.FaceRecognizerSF.create(
    os.path.join(HERE, "face_recognition_sface_2021dec.onnx"), "")

app = FastAPI()
log = logging.getLogger("uvicorn.error")


def is_admin(*keys) -> bool:
    return any(secrets.compare_digest(k.encode(), ADMIN_KEY.encode()) for k in keys if k)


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
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    try:
        h, w = img.shape[:2]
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
def register(key: str = Form(...), matric: str = Form(...), name: str = Form(...),
             files: list[UploadFile] = File(...)):
    if key != ADMIN_KEY:
        raise HTTPException(401, "Wrong admin key")
    if len(files) < 2:
        raise HTTPException(400, "Send at least 2 photos")
    mean = np.mean([embed(f.file.read()) for f in files], axis=0)
    mean /= np.linalg.norm(mean)
    sql("INSERT OR REPLACE INTO students VALUES (?,?,?)",
        (matric.strip().upper(), name.strip(), mean.astype(np.float32).tobytes()))
    return {"ok": True, "name": name.strip()}


@app.post("/api/challenge")
def challenge(matric: str = Form(...)):
    if not sql("SELECT 1 FROM students WHERE matric=?", (matric.strip().upper(),)):
        raise HTTPException(404, "Matric number is not registered. Please see the roll-call desk.")
    now = time.time()
    for k in [k for k, v in CHALLENGES.items() if v["exp"] < now]:
        del CHALLENGES[k]
    token = secrets.token_urlsafe(16)
    direction = random.choice(["left", "right"])
    CHALLENGES[token] = {"matric": matric.strip().upper(), "dir": direction, "exp": now + 30}
    return {"token": token, "direction": direction}


@app.post("/api/rollcall")
def rollcall(matric: str = Form(...), token: str = Form(...),
             frames: list[UploadFile] = File(...)):
    m = matric.strip().upper()
    if len(frames) > 15:
        raise HTTPException(400, "Too many frames sent.")
    ch = CHALLENGES.pop(token, None)  # one use only
    if not ch or ch["matric"] != m or ch["exp"] < time.time():
        raise HTTPException(400, "Challenge expired. Please try again.")
    row = sql("SELECT name, emb FROM students WHERE matric=?", (m,))
    if not row:
        raise HTTPException(404, "Matric number is not registered")
    name, emb = row[0]
    stored = np.frombuffer(emb, np.float32)

    found = []
    for f in frames:
        r = find_face(f.file.read())
        if r:
            found.append((yaw(r[1]), r))
    if len(found) < 4:
        raise HTTPException(422, "Your face was not clearly visible. Try again in better light.")

    sign = 1 if ch["dir"] == "left" else -1  # flip if left/right feel reversed
    frontal = min(found, key=lambda t: abs(t[0]))
    turned = max(found, key=lambda t: sign * t[0])
    if abs(frontal[0]) > FRONTAL_MAX or sign * turned[0] < TURN_MIN:
        raise HTTPException(403, f"Liveness check failed (straight {frontal[0]:+.2f}, "
                                 f"turn {turned[0]:+.2f}). Look at the camera, then turn "
                                 f"your head to your {ch['dir']}.")

    s_front = float(np.dot(vec(*frontal[1]), stored))
    s_turn = float(np.dot(vec(*turned[1]), stored))
    if s_front < THRESHOLD or s_turn < THRESHOLD - 0.15:
        raise HTTPException(403, f"Face does not match this matric number "
                                 f"(scores {s_front:.2f} / {s_turn:.2f})")

    day = dt.date.today().isoformat()
    now = dt.datetime.now().isoformat(timespec="seconds")
    sql("INSERT OR IGNORE INTO attendance VALUES (?,?,?,?)", (m, day, now, s_front))
    first = sql("SELECT ts FROM attendance WHERE matric=? AND day=?", (m, day))[0][0]
    return {"name": name, "time": first, "score": round(s_front, 3)}


@app.get("/api/attendance.csv")
def export(day: str = "", key: str = "", x_admin_key: str = Header("")):
    if not is_admin(key, x_admin_key):
        raise HTTPException(401, "Wrong admin key")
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
def summary(day: str = "", x_admin_key: str = Header("")):
    if not is_admin(x_admin_key):
        raise HTTPException(401, "Wrong admin key")
    day = day or dt.date.today().isoformat()
    present = sql("""SELECT a.matric, s.name, a.ts, ROUND(a.score,3) FROM attendance a
                     JOIN students s USING(matric) WHERE a.day=? ORDER BY a.ts""", (day,))
    absent = sql("""SELECT matric, name FROM students WHERE matric NOT IN
                    (SELECT matric FROM attendance WHERE day=?) ORDER BY name""", (day,))
    return {"day": day, "present": present, "absent": absent}


@app.delete("/api/admin/student/{matric}")
def remove_student(matric: str, x_admin_key: str = Header("")):
    if not is_admin(x_admin_key):
        raise HTTPException(401, "Wrong admin key")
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