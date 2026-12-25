"""Run a deterministic demo of registration, roll call, and admin access.

This uses demo network ranges and fake face data so the whole flow can be
checked without a camera or any real biometric information. It is not a
substitute for the on-device camera test.
"""
import importlib
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEMO_ADMIN_KEY = "demo-admin-key-change-before-real-use"
DEMO_CLIENT_NETWORK = "127.0.0.1/32,192.168.1.0/24"
DEMO_STAFF_NETWORK = "127.0.0.1/32,10.0.0.0/24"
STUDENT_IP = "192.168.1.20"
STAFF_IP = "10.0.0.5"
OUTSIDE_IP = "203.0.113.10"
DEMO_VECTOR = np.array([1.0, 0.0, 0.0], dtype=np.float32)


def fake_find_face(data):
    """Treat the first byte of each fake frame as the head turn value."""
    return b"", (data[0] - 128) / 100.0


def fake_vec(_img, _face):
    return DEMO_VECTOR


def fake_embed(_data):
    return DEMO_VECTOR


@contextmanager
def request_from(ip):
    with patch.object(main, "client_ip", return_value=ip):
        yield


def main_flow(client):
    with request_from(STUDENT_IP):
        assert client.get("/").status_code == 200, "demo student should open the app"
    with request_from(STAFF_IP):
        assert client.get("/").status_code == 200, "demo staff should open the app"
        assert client.get("/docs").status_code == 404, "production should hide docs"
    with request_from(OUTSIDE_IP):
        response = client.get("/")
        assert response.status_code == 403, "outside address must be blocked"
    with request_from(STUDENT_IP):
        response = client.get("/admin")
        assert response.status_code == 403, "student network must not open admin"
        response = client.get(
            "/api/admin/summary", headers={"X-Admin-Key": DEMO_ADMIN_KEY}
        )
        assert response.status_code == 403, "student network must not use admin API"
    with request_from(STAFF_IP):
        response = client.get("/api/admin/summary")
        assert response.status_code == 401, "admin API must require the key"
        response = client.get("/admin")
        assert response.status_code == 200, "staff network should open admin"

    with request_from(STAFF_IP):
        response = client.post(
            "/api/register",
            data={
                "key": DEMO_ADMIN_KEY,
                "matric": "DEMO001",
                "name": "Demo Student",
            },
            files=[
                ("files", ("a.jpg", b"demo-a", "image/jpeg")),
                ("files", ("b.jpg", b"demo-b", "image/jpeg")),
            ],
        )
        assert response.status_code == 200, "staff registration should pass"

    with request_from(STUDENT_IP):
        response = client.post("/api/challenge", data={"matric": "DEMO001"})
        assert response.status_code == 200, "demo student should get a challenge"
        payload = response.json()
        assert payload["direction"] == "left", "simulation expects the left turn"
        frames = [bytes([value]) for value in (128, 128, 160, 160, 160)]
        response = client.post(
            "/api/rollcall",
            data={
                "matric": "DEMO001",
                "token": payload["token"],
            },
            files=[("frames", (f"frame-{i}.jpg", data, "image/jpeg"))
                   for i, data in enumerate(frames)],
        )
        assert response.status_code == 200, "demo roll call should pass"
        assert response.json()["name"] == "Demo Student"

    with request_from(STAFF_IP):
        response = client.get(
            "/api/admin/summary", headers={"X-Admin-Key": DEMO_ADMIN_KEY}
        )
        assert response.status_code == 200
        summary = response.json()
        assert any(row[0] == "DEMO001" for row in summary["present"])
        response = client.get(
            "/api/attendance.csv", headers={"X-Admin-Key": DEMO_ADMIN_KEY}
        )
        assert response.status_code == 200
        assert "DEMO001,Demo Student" in response.text

    print("Demo network policy: student, staff, and outside addresses behave as expected.")
    print("Demo flow: registration, challenge, roll call, admin summary, and CSV passed.")


if __name__ == "__main__":
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    demo_workdir = tempfile.TemporaryDirectory()
    os.environ.update(
        {
            "ENV_FILE": "",
            "ADMIN_KEY": DEMO_ADMIN_KEY,
            "APP_ENV": "production",
            "DB_PATH": os.path.join(demo_workdir.name, "rollcall-demo.db"),
            "ALLOWED_CLIENT_NETWORKS": DEMO_CLIENT_NETWORK,
            "ALLOWED_STAFF_NETWORKS": DEMO_STAFF_NETWORK,
            "TRUSTED_PROXY_NETWORKS": "",
            "CURFEW_START": "",
            "CURFEW_END": "",
        }
    )
    import main

    main = importlib.reload(main)
    from fastapi.testclient import TestClient

    with (
        patch.object(main, "embed", fake_embed),
        patch.object(main, "find_face", fake_find_face),
        patch.object(main, "vec", fake_vec),
        patch.object(main, "yaw", lambda face: face),
        patch.object(main.random, "choice", lambda _choices: "left"),
        TestClient(main.app) as client,
    ):
        main_flow(client)
    demo_workdir.cleanup()
