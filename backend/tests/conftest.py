"""Shared fixtures for CORE tests. Always mock engine, temp data dir — never loads a real model."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.config import AppSettings
from backend.main import create_app


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AppSettings:
    monkeypatch.setenv("TT_MOCK_ENGINE", "1")
    monkeypatch.setenv("TT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("TT_MODELS_ROOT", str(tmp_path / "models"))
    monkeypatch.setenv("TT_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("TT_API_PORT", "18765")
    s = AppSettings()
    s.frontend_dist = tmp_path / "no-dist"
    return s


@pytest.fixture
def app(settings: AppSettings):
    return create_app(settings, optional_subsystems=False)


@pytest.fixture
def container(app):
    return app.state.container


@pytest.fixture
def client(app):
    with TestClient(app) as c:
        yield c


@pytest.fixture
def loaded(client, container):
    r = client.post("/api/models/load", json={"model_id": "mock-moe-4p1", "options": {}})
    assert r.status_code == 200, r.text
    return container.engine_manager.current()


def parse_sse(text: str) -> list[dict]:
    out = []
    for block in text.split("\n\n"):
        block = block.strip()
        if not block.startswith("data:"):
            continue
        payload = block[5:].strip()
        if payload == "[DONE]":
            out.append({"type": "[DONE]"})
            continue
        out.append(json.loads(payload))
    return out


@pytest.fixture
def sse():
    return parse_sse
