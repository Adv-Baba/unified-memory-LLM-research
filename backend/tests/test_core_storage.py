from backend.storage.database import Database
from backend.storage.repositories import Repositories


def make_repos() -> Repositories:
    db = Database(":memory:")
    db.migrate()
    return Repositories(db)


def test_ensure_schema_and_queries():
    db = Database(":memory:")
    db.ensure_schema("CREATE TABLE IF NOT EXISTS t (id TEXT PRIMARY KEY, v INTEGER);")
    db.execute("INSERT INTO t (id, v) VALUES (?, ?)", ("a", 1))
    assert db.query_one("SELECT * FROM t WHERE id=?", ("a",)) == {"id": "a", "v": 1}
    assert db.query("SELECT * FROM t") == [{"id": "a", "v": 1}]
    assert db.query_one("SELECT * FROM t WHERE id='zz'") is None


def test_sessions_messages_roundtrip():
    r = make_repos()
    s = r.sessions.create(title="Hello", folder="Work", system_prompt="be brief", tags=["x"])
    assert s["tags"] == ["x"] and s["pinned"] is False and s["message_count"] == 0
    m1 = r.messages.add(s["id"], "user", "hi", attachments=[{"name": "a.txt", "content": "A"}])
    m2 = r.messages.add(s["id"], "assistant", "yo", reasoning="think", tool_calls=[{"id": "1", "name": "t"}],
                        metrics={"tokens_generated": 2}, parent_id=m1["id"])
    msgs = r.messages.list(s["id"])
    assert [m["id"] for m in msgs] == [m1["id"], m2["id"]]
    assert msgs[1]["tool_calls"][0]["name"] == "t" and msgs[1]["metrics"]["tokens_generated"] == 2
    r.sessions.update(s["id"], pinned=True, tags=["a", "b"], title="T2")
    s2 = r.sessions.get(s["id"])
    assert s2["pinned"] is True and s2["tags"] == ["a", "b"] and s2["title"] == "T2" and s2["message_count"] == 2
    assert [x["id"] for x in r.sessions.list("yo")] == [s["id"]]
    assert r.messages.delete_from(s["id"], m2["id"]) == 1
    assert len(r.messages.list(s["id"])) == 1
    assert r.sessions.delete(s["id"]) and r.sessions.get(s["id"]) is None


def test_api_keys_hash_only_and_revoke():
    r = make_repos()
    rec = r.api_keys.create("ci", 10)
    key = rec["key"]
    assert key.startswith("tt-") and rec["prefix"] == key[:10]
    row = r.db.query_one("SELECT * FROM api_keys WHERE id=?", (rec["id"],))
    assert key not in str(row)  # stored as sha256 only
    assert r.api_keys.verify(key)["id"] == rec["id"]
    assert r.api_keys.verify("tt-wrong") is None
    r.api_keys.revoke(rec["id"])
    assert r.api_keys.verify(key) is None
    assert "key" not in r.api_keys.list()[0]


def test_settings_kv():
    r = make_repos()
    assert r.settings.get("missing", 5) == 5
    r.settings.set("k", {"a": 1})
    r.settings.set("k", {"a": 2})
    assert r.settings.get("k") == {"a": 2}
