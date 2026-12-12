"""PluginRegistry: policies, approvals, built-in tools, workspace confinement, secrets, local plugins."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from ..core.interfaces import ToolContext
from ..plugins.approvals import ApprovalBroker
from ..plugins.builtins import ToolError, resolve_in_workspace
from ..plugins.manifest import ManifestError, validate_manifest
from ..plugins.registry import PluginRegistry
from ..plugins.secrets import SecretStore
from .plugins_automation_fakes import make_db, make_settings


def run(coro):
    return asyncio.run(coro)


@pytest.fixture()
def env(tmp_path):
    settings = make_settings(tmp_path)
    db = make_db()
    broker = ApprovalBroker()
    reg = PluginRegistry(settings, db, broker)
    ws = tmp_path / "workspaces" / "proj"
    ws.mkdir(parents=True)
    return reg, broker, ToolContext(workspace=str(ws), caller="chat"), ws


async def _started(reg):
    await reg.start()
    return reg


# ------------------------------------------------------------------------------------------- policies
def test_default_policies_and_listing(env):
    reg, _, _, _ = env

    async def go():
        await reg.start()
        plugins = {p["id"]: p for p in reg.list_plugins()}
        assert {"filesystem", "terminal", "git", "http_client", "database"} <= set(plugins)
        fs_pol = {t["name"]: t["policy"] for t in plugins["filesystem"]["tools"]}
        assert fs_pol["read_file"] == "auto" and fs_pol["list_dir"] == "auto" and fs_pol["grep"] == "auto"
        assert fs_pol["write_file"] == "ask" and fs_pol["edit_file"] == "ask"
        assert {t["policy"] for t in plugins["terminal"]["tools"]} == {"ask"}
        git_pol = {t["name"]: t["policy"] for t in plugins["git"]["tools"]}
        assert git_pol["git_status"] == git_pol["git_diff"] == git_pol["git_log"] == "auto"
        assert git_pol["git_commit"] == "ask"
        assert {t["policy"] for t in plugins["http_client"]["tools"]} == {"ask"}
        assert {t["policy"] for t in plugins["database"]["tools"]} == {"auto"}
        assert plugins["filesystem"]["kind"] == "builtin"
        names = {t.name for t in reg.list_tools()}
        assert {"read_file", "run_command", "git_status", "http_request", "sql_query"} <= names
        assert {t.name for t in reg.list_tools(["git"])} == {"git_status", "git_diff", "git_branch", "git_commit", "git_log"}
        assert {t.name for t in reg.list_tools(["read_file", "terminal"])} == {"read_file", "run_command"}
        assert reg.list_tools()[0].openai_schema()["type"] == "function"
        await reg.stop()

    run(go())


def test_auto_policy_runs_without_approval(env):
    reg, broker, ctx, ws = env
    (ws / "a.txt").write_text("hello\nworld\n")

    async def go():
        await reg.start()
        events = []

        async def on_event(e):
            events.append(e)

        res = await reg.execute("read_file", {"path": "a.txt"}, ctx, on_event=on_event)
        assert res.ok, res.error
        assert res.output["content"] == "hello\nworld\n"
        assert events == [] and broker.list_pending() == []

    run(go())


def test_ask_policy_approve_and_deny(env):
    reg, broker, ctx, ws = env

    async def go():
        await reg.start()
        events = []
        sub = broker.open_subscription()

        async def on_event(e):
            events.append(e)
            # simulate the UI approving
            asyncio.get_running_loop().call_soon(broker.resolve, e["approval_id"], True)

        res = await reg.execute("write_file", {"path": "new.txt", "content": "x"}, ctx, on_event=on_event)
        assert res.ok, res.error
        assert (ws / "new.txt").read_text() == "x"
        assert events[0]["type"] == "approval_required" and events[0]["name"] == "write_file"
        assert events[0]["arguments"] == {"path": "new.txt", "content": "x"}
        first = await asyncio.wait_for(sub.get(), 1)
        assert first["type"] == "approval_required"
        second = await asyncio.wait_for(sub.get(), 1)
        assert second["type"] == "approval_resolved" and second["approved"] is True

        async def deny(e):
            asyncio.get_running_loop().call_soon(broker.resolve, e["approval_id"], False)

        res = await reg.execute("write_file", {"path": "denied.txt", "content": "x"}, ctx, on_event=deny)
        assert not res.ok and res.error == "denied by user"
        assert not (ws / "denied.txt").exists()
        sub.close()

    run(go())


def test_ask_policy_timeout_and_pending_listing(env):
    reg, broker, ctx, ws = env

    async def go():
        await reg.start()
        seen = []

        async def on_event(e):
            seen.append(broker.list_pending())

        res = await reg.execute("run_command", {"command": "echo hi"}, ctx, on_event=on_event, approval_timeout=0.1)
        assert not res.ok and res.error == "approval timed out"
        assert seen and seen[0][0]["tool"] == "run_command" and seen[0][0]["caller"] == "chat"
        assert broker.list_pending() == []
        assert broker.resolve("nope", True) is False

    run(go())


def test_disabled_policy_and_disabled_plugin(env):
    reg, broker, ctx, ws = env
    (ws / "a.txt").write_text("hi")

    async def go():
        await reg.start()
        reg.set_policy("filesystem", "disabled", tool="read_file")
        res = await reg.execute("read_file", {"path": "a.txt"}, ctx)
        assert not res.ok and res.error == "disabled"
        assert "read_file" not in {t.name for t in reg.list_tools()}
        # plugin-level policy resets tool overrides
        reg.set_policy("filesystem", "auto")
        res = await reg.execute("write_file", {"path": "b.txt", "content": "auto"}, ctx)
        assert res.ok and (ws / "b.txt").read_text() == "auto"
        assert all(t["policy"] == "auto" for t in reg.get_plugin("filesystem")["tools"])
        reg.set_enabled("filesystem", False)
        res = await reg.execute("read_file", {"path": "a.txt"}, ctx)
        assert not res.ok and res.error == "disabled"
        assert not any(t.plugin_id == "filesystem" for t in reg.list_tools())
        reg.set_enabled("filesystem", True)
        assert (await reg.execute("read_file", {"path": "a.txt"}, ctx)).ok
        unknown = await reg.execute("nope_tool", {}, ctx)
        assert not unknown.ok and "unknown tool" in unknown.error
        with pytest.raises(ValueError):
            reg.set_policy("filesystem", "sometimes")
        with pytest.raises(KeyError):
            reg.set_policy("nope", "auto")

    run(go())


def test_policies_persist_across_registry_instances(tmp_path):
    settings = make_settings(tmp_path)
    db = make_db()

    async def go():
        r1 = PluginRegistry(settings, db, ApprovalBroker())
        await r1.start()
        r1.set_policy("terminal", "auto", tool="run_command")
        r1.set_enabled("database", False)
        r2 = PluginRegistry(settings, db, ApprovalBroker())
        await r2.start()
        assert r2.get_policy("terminal", "run_command") == "auto"
        assert r2.is_enabled("database") is False

    run(go())


# ------------------------------------------------------------------------------------------- workspace confinement
def test_workspace_escape_rejected(env, tmp_path):
    reg, _, ctx, ws = env
    outside = tmp_path / "secret.txt"
    outside.write_text("top secret")
    (ws / "link").symlink_to(outside)
    (ws / "dirlink").symlink_to(tmp_path)

    async def go():
        await reg.start()
        reg.set_policy("filesystem", "auto")
        reg.set_policy("terminal", "auto")
        for args in ({"path": "../secret.txt"}, {"path": str(outside)}, {"path": "link"}, {"path": "dirlink/secret.txt"}):
            res = await reg.execute("read_file", args, ctx)
            assert not res.ok and "escapes workspace" in res.error, args
        res = await reg.execute("write_file", {"path": "../../evil.txt", "content": "x"}, ctx)
        assert not res.ok and "escapes workspace" in res.error
        res = await reg.execute("list_dir", {"path": ".."}, ctx)
        assert not res.ok
        res = await reg.execute("glob", {"pattern": "../*"}, ctx)
        assert not res.ok
        res = await reg.execute("run_command", {"command": "pwd", "cwd": ".."}, ctx)
        assert not res.ok and "escapes workspace" in res.error
        res = await reg.execute("sql_query", {"database": "../x.db", "query": "select 1"}, ctx)
        assert not res.ok and "escapes workspace" in res.error

    run(go())
    with pytest.raises(ToolError):
        resolve_in_workspace(ws, "a/../../b")
    assert resolve_in_workspace(ws, "a/../b") == (ws / "b").resolve()


def test_filesystem_tools(env):
    reg, _, ctx, ws = env

    async def go():
        await reg.start()
        reg.set_policy("filesystem", "auto")
        assert (await reg.execute("write_file", {"path": "src/app.py", "content": "def f():\n    return 1\n"}, ctx)).ok
        assert (await reg.execute("write_file", {"path": "src/util.py", "content": "X = 1\nY = 1\n"}, ctx)).ok
        res = await reg.execute("edit_file", {"path": "src/app.py", "search": "return 1", "replace": "return 2"}, ctx)
        assert res.ok and "return 2" in (ws / "src/app.py").read_text()
        res = await reg.execute("edit_file", {"path": "src/util.py", "search": "1", "replace": "2"}, ctx)
        assert not res.ok and "occurs 2 times" in res.error
        res = await reg.execute("edit_file", {"path": "src/util.py", "search": "1", "replace": "2", "replace_all": True}, ctx)
        assert res.ok and res.output["replacements"] == 2
        res = await reg.execute("list_dir", {"path": "src"}, ctx)
        assert [e["name"] for e in res.output["entries"]] == ["app.py", "util.py"]
        res = await reg.execute("glob", {"pattern": "**/*.py"}, ctx)
        assert res.output["matches"] == ["src/app.py", "src/util.py"]
        res = await reg.execute("grep", {"pattern": r"return \d", "glob": "*.py"}, ctx)
        assert res.output["matches"] == [{"path": "src/app.py", "line": 2, "text": "    return 2"}]
        res = await reg.execute("read_file", {"path": "src/app.py", "offset": 2, "limit": 1}, ctx)
        assert res.output["content"] == "    return 2\n" and res.output["total_lines"] == 2

    run(go())


# ------------------------------------------------------------------------------------------- terminal
def test_terminal_run_and_timeout(env):
    reg, _, ctx, ws = env
    (ws / "sub").mkdir()

    async def go():
        await reg.start()
        reg.set_policy("terminal", "auto")
        res = await reg.execute("run_command", {"command": "echo out; echo err 1>&2; pwd; exit 3", "cwd": "sub"}, ctx)
        assert res.ok
        assert res.output["exit_code"] == 3
        assert res.output["stdout"].splitlines()[0] == "out"
        assert res.output["stdout"].strip().endswith("sub")
        assert res.output["stderr"].strip() == "err"
        t0 = asyncio.get_running_loop().time()
        res = await reg.execute("run_command", {"command": "sleep 5; echo never", "timeout": 0.5}, ctx)
        elapsed = asyncio.get_running_loop().time() - t0
        assert not res.ok and "timed out" in res.error
        assert res.output["timed_out"] is True and "never" not in res.output["stdout"]
        assert elapsed < 4
        res = await reg.execute("run_command", {"command": "python3 -c \"print('x'*100000)\""}, ctx)
        assert res.ok and "truncated" in res.output["stdout"]

    run(go())


# ------------------------------------------------------------------------------------------- git
def test_git_tools_in_temp_repo(env):
    reg, _, ctx, ws = env
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=ws, check=True)
    (ws / "README.md").write_text("hello\n")

    async def go():
        await reg.start()
        reg.set_policy("git", "auto")
        st = await reg.execute("git_status", {}, ctx)
        assert st.ok, st.error
        assert st.output["files"] == [{"status": "??", "path": "README.md"}] and not st.output["clean"]
        c1 = await reg.execute("git_commit", {"message": "initial"}, ctx)
        assert c1.ok, c1.error
        assert len(c1.output["commit"]) == 40
        (ws / "README.md").write_text("hello\nworld\n")
        diff = await reg.execute("git_diff", {}, ctx)
        assert diff.ok and "+world" in diff.output["diff"]
        br = await reg.execute("git_branch", {"name": "feature"}, ctx)
        assert br.ok, br.error
        c2 = await reg.execute("git_commit", {"message": "add world"}, ctx)
        assert c2.ok
        lst = await reg.execute("git_branch", {}, ctx)
        assert lst.output["current"] == "feature" and set(lst.output["branches"]) == {"main", "feature"}
        log = await reg.execute("git_log", {"n": 5}, ctx)
        assert [c["subject"] for c in log.output["commits"]] == ["add world", "initial"]
        assert (await reg.execute("git_status", {}, ctx)).output["clean"] is True
        bad = await reg.execute("git_diff", {"ref": "--output=/tmp/x"}, ctx)
        assert not bad.ok

    run(go())


# ------------------------------------------------------------------------------------------- http + secrets
class _Echo(BaseHTTPRequestHandler):
    def log_message(self, *a):  # silence
        pass

    def _reply(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length).decode() if length else ""
        payload = json.dumps({"method": self.command, "path": self.path, "auth": self.headers.get("Authorization"),
                              "body": body}).encode()
        self.send_response(404 if self.path == "/missing" else 200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    do_GET = do_POST = _reply


@pytest.fixture()
def http_server():
    srv = HTTPServer(("127.0.0.1", 0), _Echo)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_http_client_secret_substitution_and_redaction(env, http_server):
    reg, _, ctx, _ = env

    async def go():
        await reg.start()
        reg.secrets.set("API_TOKEN", "s3cr3t-value-123")
        reg.set_policy("http_client", "auto")
        res = await reg.execute("http_request", {
            "method": "POST", "url": http_server + "/graphql",
            "headers": {"Authorization": "Bearer {{secret:API_TOKEN}}"},
            "json": {"query": "{ viewer { login } }"}}, ctx)
        assert res.ok, res.error
        echoed = res.output["json"]
        # the server really received the secret, but the tool output is redacted
        assert echoed["auth"] == "Bearer ***"
        assert "s3cr3t-value-123" not in json.dumps(res.output)
        assert json.loads(echoed["body"]) == {"query": "{ viewer { login } }"}
        missing = await reg.execute("http_request", {"url": http_server + "/x",
                                                     "headers": {"X": "{{secret:NOPE}}"}}, ctx)
        assert not missing.ok and "unknown secret: NOPE" in missing.error
        notfound = await reg.execute("http_request", {"url": http_server + "/missing"}, ctx)
        assert not notfound.ok and notfound.error == "HTTP 404" and notfound.output["status"] == 404
        bad = await reg.execute("http_request", {"url": "file:///etc/passwd"}, ctx)
        assert not bad.ok

    run(go())


def test_secret_store_obfuscated_at_rest(tmp_path):
    db = make_db()
    store = SecretStore(db, tmp_path / "keys")
    store.set("GH_TOKEN", "ghp_abcdef123456")
    raw = db.query_one("SELECT value FROM plugin_secrets WHERE name='GH_TOKEN'")["value"]
    assert "ghp_abcdef123456" not in raw and raw.startswith("v1:")
    assert store.get("GH_TOKEN") == "ghp_abcdef123456"
    assert [s["name"] for s in store.list_names()] == ["GH_TOKEN"]
    assert "value" not in store.list_names()[0]
    assert store.redact({"x": ["token=ghp_abcdef123456"]}) == {"x": ["token=***"]}
    assert store.substitute("Bearer {{ secret:GH_TOKEN }}") == "Bearer ghp_abcdef123456"
    assert oct((tmp_path / "keys" / ".secret_key").stat().st_mode & 0o777) == "0o600"
    # a second store with the same key dir can decode
    assert SecretStore(db, tmp_path / "keys").get("GH_TOKEN") == "ghp_abcdef123456"
    with pytest.raises(ValueError):
        store.set("bad name!", "x")
    assert store.delete("GH_TOKEN") and store.get("GH_TOKEN") is None


# ------------------------------------------------------------------------------------------- database
def test_database_read_only(env):
    reg, _, ctx, ws = env
    conn = sqlite3.connect(ws / "app.db")
    conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT)")
    conn.executemany("INSERT INTO users(name) VALUES (?)", [("ann",), ("bob",)])
    conn.commit()
    conn.close()

    async def go():
        await reg.start()
        res = await reg.execute("sql_query", {"database": "app.db", "query": "SELECT id, name FROM users ORDER BY id"}, ctx)
        assert res.ok, res.error
        assert res.output["columns"] == ["id", "name"] and res.output["rows"] == [[1, "ann"], [2, "bob"]]
        res = await reg.execute("sql_query", {"database": "app.db", "query": "PRAGMA table_info(users)"}, ctx)
        assert res.ok and res.output["row_count"] == 2
        res = await reg.execute("sql_query", {"database": "app.db", "query": "select * from users where name = ?",
                                              "params": ["bob"]}, ctx)
        assert res.output["rows"] == [[2, "bob"]]
        for q in ("DELETE FROM users", "UPDATE users SET name='x'", "DROP TABLE users",
                  "SELECT 1; DELETE FROM users", "PRAGMA journal_mode=DELETE",
                  "WITH x AS (SELECT 1) INSERT INTO users(name) SELECT 'z'"):
            r = await reg.execute("sql_query", {"database": "app.db", "query": q}, ctx)
            assert not r.ok, q
        res = await reg.execute("sql_query", {"database": "app.db", "query": "SELECT count(*) FROM users"}, ctx)
        assert res.output["rows"] == [[2]]

    run(go())


# ------------------------------------------------------------------------------------------- local plugins
def test_manifest_validation():
    m = validate_manifest({"id": "git-tools", "name": "Git Manager", "version": "1.0.0", "entry": "main.py",
                           "permissions": ["filesystem.read", "process.exec"], "approval_mode": "ask",
                           "tools": ["git_status"]})
    assert m.id == "git-tools" and m.tools == ["git_status"]
    for bad in ({"id": "Bad Id"}, {"id": "x", "entry": "../evil.py"}, {"id": "x", "permissions": ["root"]},
                {"id": "x", "approval_mode": "yolo"}, {"id": "x", "tools": [1]}, []):
        with pytest.raises(ManifestError):
            validate_manifest(bad)


def test_local_plugin_subprocess(tmp_path):
    settings = make_settings(tmp_path)
    pdir = settings.plugins_dir / "greeter"
    pdir.mkdir(parents=True)
    (pdir / "plugin.json").write_text(json.dumps({
        "id": "greeter", "name": "Greeter", "version": "0.2.0", "entry": "main.py",
        "permissions": ["filesystem.read"], "approval_mode": "auto", "tools": ["greet", "crash", "slow", "where"]}))
    (pdir / "main.py").write_text(
        "import asyncio, os\n"
        "TOOLS = [\n"
        " {'name': 'greet', 'description': 'Say hi', 'parameters': {'type': 'object', 'properties': {'who': {'type': 'string'}}}},\n"
        " {'name': 'crash', 'description': 'boom'},\n"
        " {'name': 'slow', 'description': 'sleeps'},\n"
        " {'name': 'where', 'description': 'cwd'},\n"
        " {'name': 'hidden', 'description': 'not listed in manifest'},\n"
        "]\n"
        "async def run(tool, arguments, context):\n"
        "    print('noise on stdout must not break the protocol')\n"
        "    if tool == 'greet':\n"
        "        return {'msg': 'hi ' + arguments.get('who', '?'), 'caller': context['caller']}\n"
        "    if tool == 'crash':\n"
        "        raise RuntimeError('kaput')\n"
        "    if tool == 'slow':\n"
        "        await asyncio.sleep(10)\n"
        "    if tool == 'where':\n"
        "        return os.getcwd()\n")
    bad = settings.plugins_dir / "broken"
    bad.mkdir()
    (bad / "plugin.json").write_text("{not json")
    ws = tmp_path / "workspaces" / "w"
    ws.mkdir(parents=True)

    async def go():
        reg = PluginRegistry(settings, make_db(), ApprovalBroker())
        await reg.start()
        p = reg.get_plugin("greeter")
        assert p["kind"] == "local" and p["version"] == "0.2.0" and p["approval_mode"] == "auto"
        assert {t["name"] for t in p["tools"]} == {"greet", "crash", "slow", "where"}
        assert any("broken" in e["path"] for e in reg.load_errors)
        ctx = ToolContext(workspace=str(ws), caller="agent")
        res = await reg.execute("greet", {"who": "bob"}, ctx)
        assert res.ok and res.output == {"msg": "hi bob", "caller": "agent"}
        res = await reg.execute("crash", {}, ctx)
        assert not res.ok and "kaput" in res.error
        res = await reg.execute("where", {}, ctx)
        assert Path(res.output).resolve() == ws.resolve()
        reg._entries["greeter"].executor.manifest.timeout = 0.5
        res = await reg.execute("slow", {}, ctx)
        assert not res.ok and "timed out" in res.error

    run(go())

