"""SecretStore: named secrets for plugins (e.g. HTTP auth headers).

Values are obfuscated at rest (XOR keystream derived from a per-install random key file with 0600
permissions + base64). Names can be listed; values are never logged and are redacted from tool output.
"""

from __future__ import annotations

import base64
import hashlib
import os
import re
import secrets as _secrets
import time
from pathlib import Path
from typing import Any

SECRET_REF = re.compile(r"\{\{\s*secret:([A-Za-z0-9_.\-]+)\s*\}\}")
NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,128}$")

_DDL = """
CREATE TABLE IF NOT EXISTS plugin_secrets (
    name TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
"""


class SecretStore:
    def __init__(self, db: Any, key_dir: Path | str | None = None) -> None:
        self.db = db
        self.db.ensure_schema(_DDL)
        self._key = self._load_key(Path(key_dir) if key_dir else None)
        self._cache: dict[str, str] | None = None

    # ------------------------------------------------------------------ key / obfuscation
    @staticmethod
    def _load_key(key_dir: Path | None) -> bytes:
        if key_dir is None:
            return hashlib.sha256(b"tt-aistudio-static-secret-key").digest()
        try:
            key_dir.mkdir(parents=True, exist_ok=True)
            path = key_dir / ".secret_key"
            if not path.exists():
                fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "wb") as fh:
                    fh.write(_secrets.token_bytes(32))
            return path.read_bytes()[:32]
        except OSError:
            return hashlib.sha256(b"tt-aistudio-static-secret-key").digest()

    def _stream(self, nonce: bytes, n: int) -> bytes:
        out = b""
        counter = 0
        while len(out) < n:
            out += hashlib.sha256(self._key + nonce + counter.to_bytes(4, "big")).digest()
            counter += 1
        return out[:n]

    def _encode(self, value: str) -> str:
        raw = value.encode("utf-8")
        nonce = _secrets.token_bytes(12)
        ct = bytes(a ^ b for a, b in zip(raw, self._stream(nonce, len(raw))))
        return "v1:" + base64.b64encode(nonce + ct).decode("ascii")

    def _decode(self, stored: str) -> str:
        if not stored.startswith("v1:"):
            return stored
        blob = base64.b64decode(stored[3:])
        nonce, ct = blob[:12], blob[12:]
        return bytes(a ^ b for a, b in zip(ct, self._stream(nonce, len(ct)))).decode("utf-8")

    # ------------------------------------------------------------------ CRUD
    def set(self, name: str, value: str) -> None:
        if not NAME_RE.match(name or ""):
            raise ValueError("invalid secret name (allowed: letters, digits, _ . -)")
        now = time.time()
        enc = self._encode(str(value))
        existing = self.db.query_one("SELECT name FROM plugin_secrets WHERE name=?", (name,))
        if existing:
            self.db.execute("UPDATE plugin_secrets SET value=?, updated_at=? WHERE name=?", (enc, now, name))
        else:
            self.db.execute("INSERT INTO plugin_secrets(name, value, created_at, updated_at) VALUES (?,?,?,?)",
                            (name, enc, now, now))
        self._cache = None

    def get(self, name: str) -> str | None:
        return self.all().get(name)

    def delete(self, name: str) -> bool:
        existed = self.db.query_one("SELECT name FROM plugin_secrets WHERE name=?", (name,)) is not None
        self.db.execute("DELETE FROM plugin_secrets WHERE name=?", (name,))
        self._cache = None
        return existed

    def list_names(self) -> list[dict]:
        rows = self.db.query("SELECT name, created_at, updated_at FROM plugin_secrets ORDER BY name")
        return [dict(r) for r in rows]

    def all(self) -> dict[str, str]:
        if self._cache is None:
            rows = self.db.query("SELECT name, value FROM plugin_secrets")
            self._cache = {r["name"]: self._decode(r["value"]) for r in rows}
        return dict(self._cache)

    # ------------------------------------------------------------------ helpers
    def substitute(self, text: str, extra: dict[str, str] | None = None) -> str:
        """Replace ``{{secret:NAME}}`` references. Unknown names raise KeyError."""
        values = {**self.all(), **(extra or {})}

        def repl(m: re.Match) -> str:
            key = m.group(1)
            if key not in values:
                raise KeyError(f"unknown secret: {key}")
            return values[key]

        return SECRET_REF.sub(repl, text)

    def redact(self, obj: Any, extra: dict[str, str] | None = None) -> Any:
        values = [v for v in {**self.all(), **(extra or {})}.values() if v and len(v) >= 4]
        return redact_values(obj, values)


def redact_values(obj: Any, values: list[str]) -> Any:
    if not values:
        return obj
    if isinstance(obj, str):
        for v in sorted(values, key=len, reverse=True):
            if v in obj:
                obj = obj.replace(v, "***")
        return obj
    if isinstance(obj, dict):
        return {k: redact_values(v, values) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [redact_values(v, values) for v in obj]
    return obj
