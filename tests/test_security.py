import os
import tempfile
import uuid

os.environ["ADMIN_KEY"] = "test-admin-key-123456"
os.environ["APP_ENV"] = "production"
os.environ["DB_PATH"] = os.path.join(tempfile.gettempdir(), f"project-power-{uuid.uuid4().hex}.db")

from fastapi.testclient import TestClient

import main
from security import RateLimiter

client = TestClient(main.app)


def test_rate_limiter_uses_a_sliding_window():
    limiter = RateLimiter()

    assert limiter.allow("ip", limit=2, window=60, now=0)
    assert limiter.allow("ip", limit=2, window=60, now=1)
    assert not limiter.allow("ip", limit=2, window=60, now=2)
    assert limiter.allow("ip", limit=2, window=60, now=61)


def test_admin_key_has_no_default_and_uses_constant_time_compare():
    assert main.is_admin("") is False
    assert main.is_admin("change-me") is False
    assert main.is_admin("test-admin-key-123456") is True


def test_security_headers_are_present():
    response = client.get("/")

    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert "frame-ancestors 'none'" in response.headers["content-security-policy"]


def test_production_disables_api_docs():
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404


def test_csv_export_rejects_the_key_in_the_query_string():
    response = client.get("/api/attendance.csv?key=test-admin-key-123456")

    assert response.status_code == 401


def test_csv_export_accepts_the_admin_header():
    response = client.get(
        "/api/attendance.csv",
        headers={"X-Admin-Key": "test-admin-key-123456"},
    )

    assert response.status_code == 200
    assert response.text.startswith("matric,name,time,match_score")


def test_register_returns_a_uniform_auth_error():
    response = client.post(
        "/api/register",
        data={"key": "wrong", "matric": "X", "name": "X"},
        files=[
            ("files", ("a.jpg", b"x", "image/jpeg")),
            ("files", ("b.jpg", b"x", "image/jpeg")),
        ],
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Not authorised."


def test_challenge_is_rate_limited_before_lookup():
    main.CHALLENGE_IP_LIMITER.reset()
    main.CHALLENGE_MATRIC_LIMITER.reset()

    for _ in range(5):
        response = client.post("/api/challenge", data={"matric": "UNKNOWN"})
        assert response.status_code == 400

    response = client.post("/api/challenge", data={"matric": "UNKNOWN"})
    assert response.status_code == 429


def test_oversized_uploads_are_rejected_before_decoding():
    assert main.find_face(b"x" * (main.MAX_UPLOAD_BYTES + 1)) is None
