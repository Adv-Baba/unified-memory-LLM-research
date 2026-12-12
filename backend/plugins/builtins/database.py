"""database plugin: read-only SQL against a SQLite file inside the workspace."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any
from urllib.parse import quote

from ...core.interfaces import ToolContext
from . import BuiltinPlugin, ToolError, resolve_in_workspace, tool_def, workspace_root

READ_PREFIX = re.compile(r"^\s*(select|pragma|with|explain|values)\b", re.IGNORECASE)
WRITE_WORDS = re.compile(r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|vacuum|reindex)\b",
                         re.IGNORECASE)

_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_PRAGMA,
    getattr(sqlite3, "SQLITE_RECURSIVE", 33),
}


def _authorizer(action: int, arg1: Any, arg2: Any, dbname: Any, source: Any) -> int:
    return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


class DatabasePlugin(BuiltinPlugin):
    plugin_id = "database"
    name = "Database"
    description = "Run read-only SELECT/PRAGMA queries against SQLite databases inside the workspace."
    permissions = ["filesystem.read"]
    TOOLS = [
        tool_def("sql_query", "Run a read-only SQL query (SELECT/PRAGMA/WITH) on a SQLite file in the workspace.",
                 {"database": {"type": "string", "description": "Path to the .db/.sqlite file"},
                  "query": {"type": "string"}, "params": {"type": "array"},
                  "max_rows": {"type": "integer", "default": 500}},
                 ["database", "query"], policy="auto"),
    ]

    async def tool_sql_query(self, args: dict, ctx: ToolContext) -> Any:
        ws = workspace_root(ctx)
        path = resolve_in_workspace(ws, args["database"])
        if not path.is_file():
            raise ToolError(f"database not found: {args['database']}")
        query = str(args["query"]).strip().rstrip(";")
        if not READ_PREFIX.match(query) or ";" in query:
            raise ToolError("only a single read-only SELECT/PRAGMA/WITH statement is allowed")
        if WRITE_WORDS.search(re.sub(r"'(?:[^']|'')*'", "''", query)) and not query.lower().startswith("explain"):
            raise ToolError("write statements are not allowed (read-only database access)")
        if re.match(r"^\s*pragma\s+[\w.]+\s*=", query, re.IGNORECASE):
            raise ToolError("PRAGMA assignments are not allowed (read-only database access)")
        max_rows = min(max(int(args.get("max_rows") or 500), 1), 10_000)
        return await self.to_thread(self._run, path, query, list(args.get("params") or []), max_rows)

    @staticmethod
    def _run(path: Path, query: str, params: list, max_rows: int) -> dict:
        conn = sqlite3.connect(f"file:{quote(str(path))}?mode=ro", uri=True, timeout=5)
        try:
            conn.set_authorizer(_authorizer)
            try:
                cur = conn.execute(query, params)
            except sqlite3.DatabaseError as exc:
                raise ToolError(f"query failed: {exc}") from exc
            columns = [d[0] for d in (cur.description or [])]
            rows = cur.fetchmany(max_rows + 1)
            truncated = len(rows) > max_rows
            return {"columns": columns, "rows": [list(r) for r in rows[:max_rows]],
                    "row_count": min(len(rows), max_rows), "truncated": truncated}
        finally:
            conn.close()
