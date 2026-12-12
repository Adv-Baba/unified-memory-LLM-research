"""CORE repositories (one class per aggregate, SRP). Other subsystems add their own repos with their own DDL."""

from __future__ import annotations

import hashlib
import json
import secrets
import time
import uuid
from typing import Any

from .database import Database


def new_id() -> str:
    return uuid.uuid4().hex


def _dumps(v: Any) -> str:
    return json.dumps(v, ensure_ascii=False)


def _loads(v: str | None, default: Any) -> Any:
    if v is None or v == "":
        return default
    try:
        return json.loads(v)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------- sessions
class SessionRepository:
    def __init__(self, db: Database):
        self.db = db

    @staticmethod
    def _row(r: dict | None) -> dict | None:
        if r is None:
            return None
        r = dict(r)
        r["pinned"] = bool(r.get("pinned"))
        r["tags"] = _loads(r.get("tags"), [])
        return r

    def create(self, title: str | None = None, folder: str | None = None, system_prompt: str = "",
               tags: list[str] | None = None) -> dict:
        sid, now = new_id(), time.time()
        self.db.execute(
            "INSERT INTO sessions (id,title,folder,pinned,tags,system_prompt,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?)",
            (sid, title or "New Chat", folder, 0, _dumps(tags or []), system_prompt or "", now, now),
        )
        return self.get(sid)  # type: ignore[return-value]

    def get(self, session_id: str) -> dict | None:
        r = self.db.query_one(
            "SELECT s.*, (SELECT COUNT(*) FROM messages m WHERE m.session_id=s.id) AS message_count "
            "FROM sessions s WHERE s.id=?",
            (session_id,),
        )
        return self._row(r)

    def list(self, q: str | None = None) -> list[dict]:
        sql = ("SELECT s.*, (SELECT COUNT(*) FROM messages m WHERE m.session_id=s.id) AS message_count "
               "FROM sessions s")
        params: tuple = ()
        if q:
            like = f"%{q}%"
            sql += (" WHERE s.title LIKE ? OR s.tags LIKE ? OR s.folder LIKE ? OR EXISTS "
                    "(SELECT 1 FROM messages m WHERE m.session_id=s.id AND m.content LIKE ?)")
            params = (like, like, like, like)
        sql += " ORDER BY s.pinned DESC, s.updated_at DESC"
        return [self._row(r) for r in self.db.query(sql, params)]  # type: ignore[misc]

    def update(self, session_id: str, **fields: Any) -> dict | None:
        allowed = {"title", "folder", "pinned", "tags", "system_prompt"}
        sets, params = [], []
        for k, v in fields.items():
            if k not in allowed or v is None:
                continue
            if k == "tags":
                v = _dumps(list(v))
            elif k == "pinned":
                v = 1 if v else 0
            sets.append(f"{k}=?")
            params.append(v)
        sets.append("updated_at=?")
        params.append(time.time())
        params.append(session_id)
        self.db.execute(f"UPDATE sessions SET {', '.join(sets)} WHERE id=?", params)
        return self.get(session_id)

    def touch(self, session_id: str) -> None:
        self.db.execute("UPDATE sessions SET updated_at=? WHERE id=?", (time.time(), session_id))

    def delete(self, session_id: str) -> bool:
        if not self.get(session_id):
            return False
        self.db.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
        self.db.execute("DELETE FROM sessions WHERE id=?", (session_id,))
        return True


# ---------------------------------------------------------------------------- messages
class MessageRepository:
    JSON_FIELDS = {"tool_calls": [], "images": [], "attachments": []}

    def __init__(self, db: Database):
        self.db = db

    @classmethod
    def _row(cls, r: dict | None) -> dict | None:
        if r is None:
            return None
        r = dict(r)
        for k, default in cls.JSON_FIELDS.items():
            r[k] = _loads(r.get(k), list(default))
        r["metrics"] = _loads(r.get("metrics"), None)
        return r

    def add(self, session_id: str, role: str, content: str, *, reasoning: str | None = None,
            tool_calls: list | None = None, images: list | None = None, attachments: list | None = None,
            metrics: dict | None = None, parent_id: str | None = None, message_id: str | None = None,
            created_at: float | None = None) -> dict:
        mid = message_id or new_id()
        seq_row = self.db.query_one("SELECT COALESCE(MAX(seq), 0) AS s FROM messages WHERE session_id=?", (session_id,))
        seq = int(seq_row["s"] if seq_row else 0) + 1
        self.db.execute(
            "INSERT INTO messages (id,session_id,seq,role,content,reasoning,tool_calls,images,attachments,metrics,parent_id,created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (mid, session_id, seq, role, content or "", reasoning, _dumps(tool_calls or []), _dumps(images or []),
             _dumps(attachments or []), _dumps(metrics) if metrics is not None else None, parent_id,
             created_at or time.time()),
        )
        self.db.execute("UPDATE sessions SET updated_at=? WHERE id=?", (time.time(), session_id))
        return self.get(mid)  # type: ignore[return-value]

    def get(self, message_id: str) -> dict | None:
        return self._row(self.db.query_one("SELECT * FROM messages WHERE id=?", (message_id,)))

    def list(self, session_id: str) -> list[dict]:
        rows = self.db.query("SELECT * FROM messages WHERE session_id=? ORDER BY seq ASC", (session_id,))
        return [self._row(r) for r in rows]  # type: ignore[misc]

    def last(self, session_id: str, role: str | None = None) -> dict | None:
        if role:
            r = self.db.query_one("SELECT * FROM messages WHERE session_id=? AND role=? ORDER BY seq DESC LIMIT 1",
                                  (session_id, role))
        else:
            r = self.db.query_one("SELECT * FROM messages WHERE session_id=? ORDER BY seq DESC LIMIT 1", (session_id,))
        return self._row(r)

    def update(self, message_id: str, **fields: Any) -> None:
        sets, params = [], []
        for k, v in fields.items():
            if k in self.JSON_FIELDS or k == "metrics":
                v = _dumps(v) if v is not None else None
            elif k not in {"content", "reasoning", "role"}:
                continue
            sets.append(f"{k}=?")
            params.append(v)
        if not sets:
            return
        params.append(message_id)
        self.db.execute(f"UPDATE messages SET {', '.join(sets)} WHERE id=?", params)

    def delete_from(self, session_id: str, message_id: str) -> int:
        """Delete `message_id` and every later message in the session. Returns number deleted."""
        row = self.db.query_one("SELECT seq FROM messages WHERE id=? AND session_id=?", (message_id, session_id))
        if not row:
            return 0
        before = self.db.query_one("SELECT COUNT(*) AS c FROM messages WHERE session_id=?", (session_id,))["c"]
        self.db.execute("DELETE FROM messages WHERE session_id=? AND seq>=?", (session_id, row["seq"]))
        after = self.db.query_one("SELECT COUNT(*) AS c FROM messages WHERE session_id=?", (session_id,))["c"]
        return int(before - after)

    def delete_after(self, session_id: str, message_id: str) -> None:
        """Delete every message strictly after `message_id`."""
        row = self.db.query_one("SELECT seq FROM messages WHERE id=? AND session_id=?", (message_id, session_id))
        if row:
            self.db.execute("DELETE FROM messages WHERE session_id=? AND seq>?", (session_id, row["seq"]))

    def clear(self, session_id: str) -> None:
        self.db.execute("DELETE FROM messages WHERE session_id=?", (session_id,))


# ---------------------------------------------------------------------------- uploads
class UploadRepository:
    def __init__(self, db: Database):
        self.db = db

    def add(self, name: str, path: str, kind: str, size: int, upload_id: str | None = None) -> dict:
        uid = upload_id or new_id()
        self.db.execute("INSERT INTO uploads (id,name,path,kind,size,created_at) VALUES (?,?,?,?,?,?)",
                        (uid, name, path, kind, size, time.time()))
        return self.get(uid)  # type: ignore[return-value]

    def get(self, upload_id: str) -> dict | None:
        return self.db.query_one("SELECT * FROM uploads WHERE id=?", (upload_id,))


# ---------------------------------------------------------------------------- api keys
class ApiKeyRepository:
    def __init__(self, db: Database):
        self.db = db

    @staticmethod
    def hash_key(key: str) -> str:
        return hashlib.sha256(key.encode("utf-8")).hexdigest()

    @staticmethod
    def _public(r: dict | None) -> dict | None:
        if r is None:
            return None
        r = dict(r)
        r.pop("key_hash", None)
        r["revoked"] = bool(r.get("revoked"))
        return r

    def create(self, name: str, rate_limit_per_min: int = 60) -> dict:
        """Returns the public record plus the full `key` (shown once, never stored in plain text)."""
        key = "tt-" + secrets.token_urlsafe(32)
        kid = new_id()
        prefix = key[:10]
        self.db.execute(
            "INSERT INTO api_keys (id,name,prefix,key_hash,rate_limit_per_min,created_at) VALUES (?,?,?,?,?,?)",
            (kid, name or "key", prefix, self.hash_key(key), int(rate_limit_per_min or 0), time.time()),
        )
        rec = self.get(kid) or {}
        rec["key"] = key
        return rec

    def get(self, key_id: str) -> dict | None:
        return self._public(self.db.query_one("SELECT * FROM api_keys WHERE id=?", (key_id,)))

    def list(self) -> list[dict]:
        return [self._public(r) for r in self.db.query("SELECT * FROM api_keys ORDER BY created_at DESC")]  # type: ignore[misc]

    def verify(self, key: str) -> dict | None:
        """Returns the active key record for `key`, or None (unknown / revoked)."""
        r = self.db.query_one("SELECT * FROM api_keys WHERE key_hash=? AND revoked=0", (self.hash_key(key),))
        if r:
            self.db.execute("UPDATE api_keys SET last_used_at=? WHERE id=?", (time.time(), r["id"]))
        return self._public(r)

    def revoke(self, key_id: str) -> bool:
        if not self.get(key_id):
            return False
        self.db.execute("UPDATE api_keys SET revoked=1 WHERE id=?", (key_id,))
        return True


# ---------------------------------------------------------------------------- custom APIs
class CustomApiRepository:
    def __init__(self, db: Database):
        self.db = db

    @staticmethod
    def _row(r: dict | None) -> dict | None:
        if r is None:
            return None
        r = dict(r)
        r["params"] = _loads(r.get("params"), {})
        r["allowed_plugins"] = _loads(r.get("allowed_plugins"), [])
        r["output_schema"] = _loads(r.get("output_schema"), None)
        r["enabled"] = bool(r.get("enabled"))
        return r

    def create(self, data: dict) -> dict:
        cid, now = new_id(), time.time()
        self.db.execute(
            "INSERT INTO custom_apis (id,slug,name,description,system_prompt,prompt_template,params,allowed_plugins,"
            "output_schema,version,enabled,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (cid, data["slug"], data.get("name") or data["slug"], data.get("description") or "",
             data.get("system_prompt") or "", data.get("prompt_template") or "{{input}}",
             _dumps(data.get("params") or {}), _dumps(data.get("allowed_plugins") or []),
             _dumps(data["output_schema"]) if data.get("output_schema") is not None else None,
             1, 1 if data.get("enabled", True) else 0, now, now),
        )
        return self.get(cid)  # type: ignore[return-value]

    def get(self, api_id: str) -> dict | None:
        return self._row(self.db.query_one("SELECT * FROM custom_apis WHERE id=?", (api_id,)))

    def get_by_slug(self, slug: str) -> dict | None:
        return self._row(self.db.query_one("SELECT * FROM custom_apis WHERE slug=?", (slug,)))

    def list(self) -> list[dict]:
        return [self._row(r) for r in self.db.query("SELECT * FROM custom_apis ORDER BY created_at DESC")]  # type: ignore[misc]

    def update(self, api_id: str, data: dict) -> dict | None:
        cur = self.get(api_id)
        if not cur:
            return None
        merged = {**cur, **{k: v for k, v in data.items() if k in cur and k not in {"id", "created_at", "version"}}}
        self.db.execute(
            "UPDATE custom_apis SET slug=?,name=?,description=?,system_prompt=?,prompt_template=?,params=?,"
            "allowed_plugins=?,output_schema=?,version=?,enabled=?,updated_at=? WHERE id=?",
            (merged["slug"], merged["name"], merged["description"] or "", merged["system_prompt"] or "",
             merged["prompt_template"] or "{{input}}", _dumps(merged["params"] or {}),
             _dumps(merged["allowed_plugins"] or []),
             _dumps(merged["output_schema"]) if merged.get("output_schema") is not None else None,
             int(cur["version"]) + 1, 1 if merged["enabled"] else 0, time.time(), api_id),
        )
        return self.get(api_id)

    def delete(self, api_id: str) -> bool:
        if not self.get(api_id):
            return False
        self.db.execute("DELETE FROM custom_apis WHERE id=?", (api_id,))
        return True


# ---------------------------------------------------------------------------- request logs
class RequestLogRepository:
    MAX_ROWS = 5000

    def __init__(self, db: Database):
        self.db = db
        self._writes = 0

    def add(self, entry: dict) -> dict:
        e = {"id": entry.get("id") or new_id(), "ts": entry.get("ts") or time.time(), **entry}
        e.setdefault("id", new_id())
        self.db.execute(
            "INSERT INTO request_logs (id,ts,method,path,status,latency_ms,tps,prompt_tokens,completion_tokens,key_prefix) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (e["id"], e["ts"], e.get("method", ""), e.get("path", ""), int(e.get("status", 0)),
             float(e.get("latency_ms", 0.0)), e.get("tps"), e.get("prompt_tokens"), e.get("completion_tokens"),
             e.get("key_prefix")),
        )
        self._writes += 1
        if self._writes % 200 == 0:
            self.db.execute(
                "DELETE FROM request_logs WHERE id NOT IN (SELECT id FROM request_logs ORDER BY ts DESC LIMIT ?)",
                (self.MAX_ROWS,),
            )
        return e

    def list(self, limit: int = 100) -> list[dict]:
        return self.db.query("SELECT * FROM request_logs ORDER BY ts DESC LIMIT ?", (int(limit),))


# ---------------------------------------------------------------------------- settings kv
class SettingsRepository:
    def __init__(self, db: Database):
        self.db = db

    def get(self, key: str, default: Any = None) -> Any:
        r = self.db.query_one("SELECT value FROM settings_kv WHERE key=?", (key,))
        return _loads(r["value"], default) if r else default

    def set(self, key: str, value: Any) -> None:
        self.db.execute("INSERT INTO settings_kv (key,value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                        (key, _dumps(value)))

    def delete(self, key: str) -> None:
        self.db.execute("DELETE FROM settings_kv WHERE key=?", (key,))


# ---------------------------------------------------------------------------- aggregate
class Repositories:
    """Facade handed to the container. Other subsystems may attach their own repos as attributes."""

    def __init__(self, db: Database):
        self.db = db
        self.sessions = SessionRepository(db)
        self.messages = MessageRepository(db)
        self.uploads = UploadRepository(db)
        self.api_keys = ApiKeyRepository(db)
        self.custom_apis = CustomApiRepository(db)
        self.request_logs = RequestLogRepository(db)
        self.settings = SettingsRepository(db)
