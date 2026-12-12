import asyncio
import json

import pytest

from backend.config import AppSettings
from backend.core.engine_manager import EngineManager, EngineNotLoaded
from backend.core.inference_queue import InferenceQueue
from backend.core.model_repository import ModelRepository
from backend.core.providers import MockProvider, clamp_max_um_gb


def make_em(tmp_path, monkeypatch):
    monkeypatch.setenv("TT_MOCK_ENGINE", "1")
    s = AppSettings()
    s.models_root = tmp_path
    return EngineManager(s, queue=InferenceQueue(), model_repository=ModelRepository(tmp_path, include_mock=True))


def test_singleton_load_unload(tmp_path, monkeypatch):
    em = make_em(tmp_path, monkeypatch)

    async def main():
        with pytest.raises(EngineNotLoaded):
            em.require()
        st = await em.load("mock-moe-4p1", {"context_length": 8192})
        assert st["loaded"] and st["model_id"] == "mock-moe-4p1" and st["options"]["context_length"] == 8192
        first = em.current()
        assert isinstance(first, MockProvider) and first.context_length == 8192
        await em.load("mock-moe-4p1", {})
        second = em.current()
        assert second is not first and first.closed and not second.closed  # previous closed first
        assert em.load_count == 2
        # concurrent loads serialize on the singleton lock -> exactly one live provider
        await asyncio.gather(em.load("mock-moe-4p1", {}), em.load("mock-moe-4p1", {}))
        assert second.closed and em.load_count == 4
        await em.unload()
        assert em.current() is None and not em.status()["loaded"]
        await em.queue.stop()

    asyncio.run(main())


def test_reset_warmth_never_reloads(tmp_path, monkeypatch):
    em = make_em(tmp_path, monkeypatch)

    async def main():
        await em.load("mock-moe-4p1", {})
        p = em.current()
        assert em.reset_context_warmth() is True
        assert await em.areset_context_warmth() is True
        assert p.reset_warmth_calls == 2 and em.current() is p and em.load_count == 1
        await em.queue.stop()

    asyncio.run(main())


def test_unsupported_bits_rejected(tmp_path, monkeypatch):
    d = tmp_path / "m-3p1"
    d.mkdir()
    (d / "experts_3p1bit_k16.bin").write_bytes(b"x")
    em = make_em(tmp_path, monkeypatch)

    async def main():
        with pytest.raises(ValueError, match="3p1"):
            await em.load("m-3p1", {})
        await em.queue.stop()

    asyncio.run(main())


def test_memory_guard_clamp():
    clamped, limit = clamp_max_um_gb(40.0, int(6e9), 20.0)
    assert limit == pytest.approx(0.85 * 20 - 6)
    assert clamped == pytest.approx(limit)
    assert clamp_max_um_gb(5.0, int(6e9), 20.0)[0] == 5.0
    assert clamp_max_um_gb(5.0, 0, None) == (5.0, 5.0)


def test_engine_routes(client, container):
    assert client.get("/api/engine/status").json()["loaded"] is False
    r = client.post("/api/chat/stream", json={"session_id": "nope", "content": "x"})
    assert r.status_code == 404
    assert client.post("/api/models/load", json={"model_id": "does-not-exist"}).status_code == 404
    assert client.post("/api/models/load", json={"model_id": "mock-moe-4p1"}).status_code == 200
    st = client.get("/api/engine/status").json()
    assert st["loaded"] and st["model_id"] == "mock-moe-4p1"
    assert client.post("/api/engine/reset-warmth").json()["reset"] is True
    assert client.post("/api/engine/flush-cache").json()["flushed"] is True
    assert container.engine_manager.current().flush_calls == 1
    models = client.get("/api/models").json()
    assert any(m["id"] == "mock-moe-4p1" and m["loaded"] for m in models)
    res = client.get("/api/resources").json()
    for k in ("decode_tps", "prefill_tps", "reuse_pct", "ssd_mb_per_token", "loaded_experts", "total_experts",
              "slab_gb", "active_metal_gb", "metal_limit_gb", "metal_pct", "rss_gb", "cpu_load", "context_used",
              "context_max", "model_id", "bits", "queue_depth", "busy"):
        assert k in res
    assert res["model_id"] == "mock-moe-4p1"
    assert client.post("/api/models/unload").json()["loaded"] is False


def test_model_repository_detection(tmp_path):
    a = tmp_path / "qwen-4p1"
    a.mkdir()
    (a / "experts_4p1bit_k16.bin").write_bytes(b"\0" * 1024)
    (a / "dense_weights.safetensors").write_bytes(b"\0" * 512)
    (a / "ple_iq4nl.gguf").write_bytes(b"\0" * 10)
    (a / "config.json").write_text(json.dumps({"model_type": "qwen4_moe", "vision_config": {"patch_size": 16}}))
    b = tmp_path / "olmoe-2p1"
    b.mkdir()
    (b / "experts_2p1bit_k16.bin").write_bytes(b"x")
    (b / "ple_table.bin").write_bytes(b"x")
    (tmp_path / "not-a-model").mkdir()
    c = tmp_path / "x-16p1"
    c.mkdir()
    (c / "experts_16p1bit_k16.bin").write_bytes(b"x")

    repo = ModelRepository(tmp_path)
    models = {m["id"]: m for m in repo.list()}
    assert set(models) == {"qwen-4p1", "olmoe-2p1", "x-16p1"}
    q = models["qwen-4p1"]
    assert q["bits"] == "4p1" and q["bpw"] == 3.0 and q["model_type"] == "qwen4_moe"
    # config declares vision but the (fake) dense file has no vision tensors -> not offered
    assert not q["has_vision"] and q["vision_declared_without_weights"]
    assert q["has_ple"] and q["ple_format"] == "IQ4_NL"
    kinds = {f["name"]: f["kind"] for f in q["files"]}
    assert kinds["experts_4p1bit_k16.bin"] == "experts" and kinds["dense_weights.safetensors"] == "dense"
    assert kinds["ple_iq4nl.gguf"] == "ple"
    assert models["olmoe-2p1"]["ple_format"] == "BF16" and models["olmoe-2p1"]["bpw"] == 2.0
    assert not models["olmoe-2p1"]["has_vision"]
    assert models["x-16p1"]["bpw"] == 9.0
    assert repo.get("../etc") is None
    assert repo.delete("olmoe-2p1") and not b.exists()


def test_delete_loaded_model_refused(client, settings):
    d = settings.models_root / "fake-4p1"
    d.mkdir(parents=True)
    (d / "experts_4p1bit_k16.bin").write_bytes(b"x")
    assert client.post("/api/models/load", json={"model_id": "fake-4p1"}).status_code == 200  # mock provider
    assert client.delete("/api/models/fake-4p1").status_code == 409
    client.post("/api/models/unload")
    assert client.delete("/api/models/fake-4p1").status_code == 200
    assert not d.exists()
