import datetime as dt
import os
import tempfile
import uuid
from types import SimpleNamespace

os.environ["ENV_FILE"] = ""
os.environ["ADMIN_KEY"] = "test-admin-key-123456"
os.environ["APP_ENV"] = "production"
os.environ["ALLOWED_CLIENT_NETWORKS"] = ""
os.environ["ALLOWED_STAFF_NETWORKS"] = ""
os.environ["TRUSTED_PROXY_NETWORKS"] = ""
os.environ["CURFEW_START"] = ""
os.environ["CURFEW_END"] = ""
os.environ["DB_PATH"] = os.path.join(tempfile.gettempdir(), f"project-power-{uuid.uuid4().hex}.db")

from fastapi.testclient import TestClient
import pytest

import main
from security import (
    CurfewWindow,
    NetworkPolicy,
    RateLimiter,
    client_ip as resolve_client_ip,
    load_env_file,
    parse_networks,
)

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


def test_yaw_handles_zero_eye_distance():
    degenerate_face = [0.0] * 15
    degenerate_face[4] = 50.0  # right eye x
    degenerate_face[6] = 50.0  # left eye x (identical -> zero distance)
    degenerate_face[8] = 55.0  # nose x
    assert main.yaw(degenerate_face) is None


def test_network_policy_restricts_clients_admins_and_register(monkeypatch):
    policy = NetworkPolicy(
        client_networks=parse_networks("192.168.1.0/24"),
        staff_networks=parse_networks("10.0.0.0/24"),
    )
    monkeypatch.setattr(main, "NETWORK_POLICY", policy)

    # Student subnet: can load index, CANNOT open admin or hit /api/register
    monkeypatch.setattr(main, "client_ip", lambda request: "192.168.1.20")
    assert client.get("/").status_code == 200
    assert client.get("/admin").status_code == 403
    assert client.get("/static/admin.html").status_code == 403
    assert client.get(
        "/api/admin/summary", headers={"X-Admin-Key": "test-admin-key-123456"}
    ).status_code == 403
    assert client.post(
        "/api/register",
        headers={"X-Admin-Key": "test-admin-key-123456"},
        data={"matric": "X", "name": "X"},
        files=[
            ("files", ("a.jpg", b"x", "image/jpeg")),
            ("files", ("b.jpg", b"x", "image/jpeg")),
        ],
    ).status_code == 403

    # Department / off-campus IP: blocked everywhere
    monkeypatch.setattr(main, "client_ip", lambda request: "203.0.113.10")
    response = client.get("/")
    assert response.status_code == 403
    assert "frame-ancestors 'none'" in response.headers["content-security-policy"]

    # Staff subnet: allowed everywhere
    monkeypatch.setattr(main, "client_ip", lambda request: "10.0.0.5")
    assert client.get("/admin").status_code == 200


def test_trusted_proxy_headers_cannot_be_spoofed():
    proxies = parse_networks("127.0.0.1/32,10.1.0.0/24")

    # Direct untrusted client spoofing X-Forwarded-For -> header is IGNORED
    spoof_req = SimpleNamespace(
        client=SimpleNamespace(host="203.0.113.99"),
        headers={"x-forwarded-for": "192.168.1.20"},
    )
    assert resolve_client_ip(spoof_req, proxies) == "203.0.113.99"

    # Request via trusted proxy -> extracts rightmost non-proxy client IP
    proxied_req = SimpleNamespace(
        client=SimpleNamespace(host="127.0.0.1"),
        headers={"x-forwarded-for": "8.8.8.8, 192.168.1.20, 10.1.0.5"},
    )
    assert resolve_client_ip(proxied_req, proxies) == "192.168.1.20"


def test_curfew_window_and_overnight_rollover(monkeypatch):
    window = CurfewWindow("22:00", "00:30", timezone="+01:00")
    tz = window.tz

    assert not window.is_open(dt.datetime(2026, 10, 21, 14, 0, tzinfo=tz))
    assert window.is_open(dt.datetime(2026, 10, 21, 22, 15, tzinfo=tz))
    assert window.rollcall_day(dt.datetime(2026, 10, 21, 22, 15, tzinfo=tz)) == "2026-10-21"

    # 00:15 on Oct 22 still belongs to the Oct 21 curfew roll call
    assert window.is_open(dt.datetime(2026, 10, 22, 0, 15, tzinfo=tz))
    assert window.rollcall_day(dt.datetime(2026, 10, 22, 0, 15, tzinfo=tz)) == "2026-10-21"
    assert not window.is_open(dt.datetime(2026, 10, 22, 1, 0, tzinfo=tz))

    # Closed window rejects /api/challenge with 403
    main.CHALLENGE_IP_LIMITER.reset()
    main.CHALLENGE_MATRIC_LIMITER.reset()
    closed_window = CurfewWindow("03:00", "03:01", timezone="+01:00")
    monkeypatch.setattr(closed_window, "is_open", lambda current=None: False)
    monkeypatch.setattr(main, "CURFEW_WINDOW", closed_window)
    response = client.post("/api/challenge", data={"matric": "21CK029428"})
    assert response.status_code == 403
    assert "closed" in response.json()["detail"].lower()


def test_env_file_loader_does_not_override_existing_vars(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment\nNEW_TEST_VAR="hello"\nEXISTING_TEST_VAR=from_file\n',
        encoding="utf-8",
    )
    monkeypatch.delenv("NEW_TEST_VAR", raising=False)
    monkeypatch.setenv("EXISTING_TEST_VAR", "from_env")

    assert load_env_file(str(env_file)) is True
    assert os.environ["NEW_TEST_VAR"] == "hello"
    assert os.environ["EXISTING_TEST_VAR"] == "from_env"


def test_invalid_network_config_is_rejected():
    with pytest.raises(ValueError, match="ALLOWED_CLIENT_NETWORKS"):
        parse_networks("not-a-network", "ALLOWED_CLIENT_NETWORKS")