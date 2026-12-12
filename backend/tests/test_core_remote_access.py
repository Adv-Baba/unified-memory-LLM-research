"""Remote (LAN) access: loopback trusted, LAN clients need the studio pairing token."""

from __future__ import annotations

import stat

from fastapi.testclient import TestClient


def test_loopback_trusted_and_lan_needs_token(app, settings):
    local = TestClient(app)
    token = local.get("/api/remote").json()["token"]
    assert token.startswith("tts-")
    assert local.get("/api/sessions").status_code == 200
    assert stat.S_IMODE((settings.data_dir / "studio_token").stat().st_mode) == 0o600

    lan = TestClient(app, client=("192.168.1.50", 50000))
    assert lan.get("/health").status_code == 200
    assert lan.get("/api/sessions").status_code == 401
    assert lan.get("/api/sessions", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert lan.get("/api/sessions", headers={"Authorization": f"Bearer {token}"}).status_code == 200
    assert lan.get("/api/sessions", headers={"X-Studio-Token": token}).status_code == 200
    r = lan.get(f"/api/sessions?token={token}")
    assert r.status_code == 200 and "tt_studio_token" in r.headers.get("set-cookie", "")
    # pairing info is never served to LAN clients, even authenticated ones
    assert lan.get("/api/remote", headers={"Authorization": f"Bearer {token}"}).status_code == 403


def test_rotate_invalidates_old_token(app):
    local = TestClient(app)
    old = local.get("/api/remote").json()["token"]
    new = local.post("/api/remote/rotate").json()["token"]
    assert new != old

    lan = TestClient(app, client=("10.0.0.7", 1))
    assert lan.get("/api/sessions", headers={"Authorization": f"Bearer {old}"}).status_code == 401
    assert lan.get("/api/sessions", headers={"Authorization": f"Bearer {new}"}).status_code == 200
