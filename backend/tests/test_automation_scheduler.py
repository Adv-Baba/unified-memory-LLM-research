"""AutomationScheduler triggers (interval, once, cron, file, webhook) and the Automation REST routes."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from .plugins_automation_fakes import FakeChatService, build_app, make_container


def run(coro):
    return asyncio.run(coro)


def _wf(name, trigger, steps=None):
    return {"name": name, "trigger": trigger, "steps": steps if steps is not None else [
        {"id": "o", "kind": "output", "config": {"action": "file", "path": "log.txt", "mode": "append",
                                                 "content": "{{trigger.kind}} {{now}}"}}]}


def test_interval_trigger_fires_repeatedly(tmp_path):
    c = make_container(tmp_path, tick=0.02)

    async def go():
        await c.plugins.start()
        await c.automation.start()
        wf = c.automation.create_workflow(_wf("tick", {"kind": "interval", "config": {"seconds": 0.1}}))
        assert wf["next_run_at"] is not None and wf["next_run_at"] > time.time() - 1
        await asyncio.sleep(0.6)
        runs = c.automation.list_runs(wf["id"])
        assert len(runs) >= 3, runs
        await asyncio.sleep(0.15)
        assert all(r["status"] in ("success", "running") for r in runs)
        assert {r["trigger"] for r in runs} == {"interval"}
        log = (Path(c.settings.workspace_root) / "automations" / wf["id"] / "log.txt").read_text()
        assert log.count("interval") >= 3
        # pause stops scheduling
        paused = c.automation.pause(wf["id"])
        assert paused["enabled"] is False and paused["next_run_at"] is None
        await asyncio.sleep(0.2)
        n = len(c.automation.list_runs(wf["id"]))
        await asyncio.sleep(0.3)
        assert len(c.automation.list_runs(wf["id"])) == n
        resumed = c.automation.resume(wf["id"])
        assert resumed["enabled"] is True and resumed["next_run_at"] is not None
        await c.automation.stop()
        await c.plugins.stop()

    run(go())


def test_once_and_cron_and_tick(tmp_path):
    c = make_container(tmp_path)

    async def go():
        await c.plugins.start()
        # no background loop: drive tick() manually with explicit times
        once = c.automation.create_workflow(_wf("once", {"kind": "once", "config": {"at": time.time() + 100}}))
        cron = c.automation.create_workflow(_wf("cron", {"kind": "cron", "config": {"expression": "*/5 * * * *"}}))
        manual = c.automation.create_workflow(_wf("manual", {"kind": "manual", "config": {}}))
        assert manual["next_run_at"] is None
        assert abs(once["next_run_at"] - (time.time() + 100)) < 2
        assert cron["next_run_at"] is not None and int(cron["next_run_at"]) % 300 == 0
        assert await c.automation.tick(now=time.time()) == []
        started = await c.automation.tick(now=time.time() + 400)
        assert len(started) == 2
        for rid in started:
            assert (await c.automation.wait_run(rid))["status"] == "success"
        assert c.automation.get_workflow(once["id"]).next_run_at is None  # one-shot is done
        assert c.automation.get_workflow(cron["id"]).next_run_at > time.time() + 400
        await c.automation.stop()
        await c.plugins.stop()

    run(go())


def test_file_trigger(tmp_path):
    c = make_container(tmp_path)
    watched = Path(c.settings.workspace_root) / "inbox"
    watched.mkdir(parents=True)

    async def go():
        await c.plugins.start()
        wf = c.automation.create_workflow(_wf("files", {"kind": "file", "config": {
            "path": str(watched), "pattern": "*.csv", "poll_seconds": 0}}, steps=[
            {"id": "o", "kind": "output", "config": {"action": "file", "path": "seen.txt",
                                                     "content": "{{trigger.payload.changed}}"}}]))
        assert await c.automation.tick() == []  # baseline
        (watched / "notes.txt").write_text("ignored")
        assert await c.automation.tick() == []
        (watched / "data.csv").write_text("a,b")
        started = await c.automation.tick()
        assert len(started) == 1
        r = await c.automation.wait_run(started[0])
        assert r["status"] == "success" and r["payload"]["changed"] == ["data.csv"]
        assert (Path(c.settings.workspace_root) / "automations" / wf["id"] / "seen.txt").read_text() == '["data.csv"]'
        assert await c.automation.tick() == []
        await c.automation.stop()
        await c.plugins.stop()

    run(go())
    # watched folders must be inside the allowed roots
    try:
        c.automation.create_workflow(_wf("bad", {"kind": "file", "config": {"path": "/etc"}}))
        raise AssertionError("expected validation error")
    except ValueError as exc:
        assert "outside the allowed folders" in str(exc)


def test_automation_routes_end_to_end(tmp_path):
    c = make_container(tmp_path, chat=FakeChatService(script=["hello from llm"] * 10))
    app = build_app(c)
    with TestClient(app) as client:
        body = {"name": "Hook", "description": "webhook flow",
                "trigger": {"kind": "webhook", "config": {"token": "t0k"}},
                "steps": [{"id": "gen", "kind": "llm", "config": {"prompt": "Payload: {{trigger.payload}}"}},
                          {"id": "c", "kind": "condition", "config": {"expression": "{{trigger.payload.ok}} == true"}},
                          {"id": "o", "kind": "output", "config": {"action": "file", "path": "out.txt",
                                                                   "content": "{{steps.gen.output}} / {{trigger.payload.msg}}"}}]}
        r = client.post("/api/automations", json=body)
        assert r.status_code == 200, r.text
        wf = r.json()
        assert set(wf) >= {"id", "name", "description", "enabled", "trigger", "steps", "created_at", "updated_at",
                           "next_run_at", "last_run_status"}
        assert client.get("/api/automations").json()[0]["id"] == wf["id"]
        assert client.get(f"/api/automations/{wf['id']}").json()["name"] == "Hook"
        assert client.get("/api/automations/nope").status_code == 404
        assert client.post("/api/automations", json={"name": "x", "steps": [{"id": "a", "kind": "bogus"}]}).status_code == 400

        # webhook: token enforced, body -> trigger.payload
        assert client.post(f"/api/webhooks/{wf['id']}", json={"ok": True}).status_code == 401
        r = client.post(f"/api/webhooks/{wf['id']}", json={"ok": True, "msg": "hi"}, headers={"X-Webhook-Token": "t0k"})
        assert r.status_code == 200
        run_id = r.json()["run_id"]
        run_ = _wait(client, run_id)
        assert run_["status"] == "success", run_
        assert run_["trigger"] == "webhook" and run_["payload"] == {"ok": True, "msg": "hi"}
        assert set(run_["steps"][0]) >= {"step_id", "status", "input", "output", "tokens", "duration_ms", "error"}
        out = Path(c.settings.workspace_root) / "automations" / wf["id"] / "out.txt"
        assert out.read_text() == "hello from llm / hi"
        assert '"ok": true' in c.chat_service.calls[0]["messages"][-1].content

        r = client.post(f"/api/webhooks/{wf['id']}?token=t0k", json={"ok": False})
        run2 = _wait(client, r.json()["run_id"])
        assert [s["status"] for s in run2["steps"]] == ["success", "success", "skipped"]

        runs = client.get(f"/api/automations/{wf['id']}/runs").json()
        assert len(runs) == 2
        retry = client.post(f"/api/runs/{run_id}/retry").json()
        assert _wait(client, retry["run_id"])["status"] == "success"
        assert client.post("/api/runs/nope/retry").status_code == 404
        assert client.get("/api/runs/nope").status_code == 404
        assert client.post(f"/api/runs/{run_id}/cancel").json()["cancelled"] is False

        # manual run, update, pause/resume
        manual = client.post(f"/api/automations/{wf['id']}/run").json()
        assert _wait(client, manual["run_id"])["trigger"] == "manual"
        r = client.put(f"/api/automations/{wf['id']}", json={"description": "changed"})
        assert r.status_code == 200 and r.json()["description"] == "changed" and len(r.json()["steps"]) == 3
        assert client.post(f"/api/automations/{wf['id']}/pause").json()["enabled"] is False
        assert client.post(f"/api/webhooks/{wf['id']}", json={}, headers={"X-Webhook-Token": "t0k"}).status_code == 409
        assert client.post(f"/api/automations/{wf['id']}/resume").json()["enabled"] is True

        # export json / yaml and import both
        rj = client.get(f"/api/automations/{wf['id']}/export?format=json")
        assert rj.status_code == 200 and "attachment" in rj.headers["content-disposition"]
        exported = json.loads(rj.text)
        assert "id" not in exported and exported["steps"][0]["id"] == "gen"
        ry = client.get(f"/api/automations/{wf['id']}/export?format=yaml")
        assert ry.status_code == 200 and "kind: \"webhook\"" in ry.text
        assert client.get(f"/api/automations/{wf['id']}/export?format=xml").status_code == 400
        imp1 = client.post("/api/automations/import", json={"content": rj.text}).json()
        imp2 = client.post("/api/automations/import", json={"content": ry.text}).json()
        for imp in (imp1, imp2):
            assert imp["id"] != wf["id"] and imp["steps"] == exported["steps"] and imp["trigger"] == exported["trigger"]
        assert client.post("/api/automations/import", json={"content": "{{{ nope"}).status_code == 400

        # non-webhook workflow rejects webhook calls
        man = client.post("/api/automations", json={"name": "m", "trigger": {"kind": "manual", "config": {}}, "steps": []}).json()
        assert client.post(f"/api/webhooks/{man['id']}", json={}).status_code == 409
        assert client.delete(f"/api/automations/{wf['id']}").status_code == 200
        assert client.delete(f"/api/automations/{wf['id']}").status_code == 404


def _wait(client, run_id, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/api/runs/{run_id}").json()
        if r["status"] != "running":
            return r
        time.sleep(0.03)
    raise AssertionError(f"run {run_id} did not finish")
