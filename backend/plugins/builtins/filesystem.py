"""filesystem plugin: scoped workspace read / write / edit / list / glob / grep."""

from __future__ import annotations

import fnmatch
import re
from pathlib import Path
from typing import Any

from ...core.interfaces import ToolContext
from . import BuiltinPlugin, ToolError, is_inside, resolve_in_workspace, tool_def, truncate, workspace_root

MAX_READ_BYTES = 1_000_000
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", ".tt-home", "venv", ".mypy_cache", ".pytest_cache"}


class FilesystemPlugin(BuiltinPlugin):
    plugin_id = "filesystem"
    name = "Filesystem"
    description = "Read, write, edit and search files inside the workspace."
    permissions = ["filesystem.read", "filesystem.write"]
    TOOLS = [
        tool_def("read_file", "Read a UTF-8 text file from the workspace.",
                 {"path": {"type": "string"},
                  "offset": {"type": "integer", "description": "First line (1-based)"},
                  "limit": {"type": "integer", "description": "Max lines"}}, ["path"], policy="auto"),
        tool_def("write_file", "Create or overwrite a text file in the workspace.",
                 {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"],
                 destructive=True, policy="ask"),
        tool_def("edit_file", "Replace an exact text snippet in a file (search/replace).",
                 {"path": {"type": "string"}, "search": {"type": "string"}, "replace": {"type": "string"},
                  "replace_all": {"type": "boolean"}}, ["path", "search", "replace"],
                 destructive=True, policy="ask"),
        tool_def("list_dir", "List entries of a workspace directory.",
                 {"path": {"type": "string", "default": "."}}, [], policy="auto"),
        tool_def("glob", "Find workspace files matching a glob pattern (e.g. **/*.py).",
                 {"pattern": {"type": "string"}, "path": {"type": "string", "default": "."}}, ["pattern"],
                 policy="auto"),
        tool_def("grep", "Search file contents with a regular expression.",
                 {"pattern": {"type": "string"}, "path": {"type": "string", "default": "."},
                  "glob": {"type": "string", "description": "Filename filter, e.g. *.py"},
                  "ignore_case": {"type": "boolean"}, "max_results": {"type": "integer", "default": 200}},
                 ["pattern"], policy="auto"),
    ]

    # ------------------------------------------------------------------ tools
    async def tool_read_file(self, args: dict, ctx: ToolContext) -> Any:
        ws = workspace_root(ctx)
        p = resolve_in_workspace(ws, args["path"])
        if not p.is_file():
            raise ToolError(f"file not found: {args['path']}")
        if p.stat().st_size > MAX_READ_BYTES and not args.get("limit"):
            raise ToolError(f"file too large ({p.stat().st_size} bytes); pass offset/limit")
        text = p.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines(keepends=True)
        offset = max(int(args.get("offset") or 1), 1)
        limit = args.get("limit")
        selected = lines[offset - 1: offset - 1 + int(limit)] if limit else lines[offset - 1:]
        return {"path": str(p.relative_to(ws)), "content": truncate("".join(selected), MAX_READ_BYTES),
                "total_lines": len(lines)}

    async def tool_write_file(self, args: dict, ctx: ToolContext) -> Any:
        ws = workspace_root(ctx)
        p = resolve_in_workspace(ws, args["path"])
        if p == ws or p.is_dir():
            raise ToolError("path is a directory")
        content = str(args["content"])
        p.parent.mkdir(parents=True, exist_ok=True)
        existed = p.exists()
        p.write_text(content, encoding="utf-8")
        return {"path": str(p.relative_to(ws)), "bytes": len(content.encode("utf-8")), "created": not existed}

    async def tool_edit_file(self, args: dict, ctx: ToolContext) -> Any:
        ws = workspace_root(ctx)
        p = resolve_in_workspace(ws, args["path"])
        if not p.is_file():
            raise ToolError(f"file not found: {args['path']}")
        search, replace = str(args["search"]), str(args["replace"])
        if not search:
            raise ToolError("search must not be empty")
        text = p.read_text(encoding="utf-8")
        count = text.count(search)
        if count == 0:
            raise ToolError("search text not found")
        if count > 1 and not args.get("replace_all"):
            raise ToolError(f"search text occurs {count} times; make it unique or set replace_all")
        new = text.replace(search, replace) if args.get("replace_all") else text.replace(search, replace, 1)
        p.write_text(new, encoding="utf-8")
        return {"path": str(p.relative_to(ws)), "replacements": count if args.get("replace_all") else 1}

    async def tool_list_dir(self, args: dict, ctx: ToolContext) -> Any:
        ws = workspace_root(ctx)
        p = resolve_in_workspace(ws, args.get("path") or ".")
        if not p.is_dir():
            raise ToolError(f"not a directory: {args.get('path')}")
        entries = []
        for child in sorted(p.iterdir(), key=lambda c: c.name):
            try:
                is_dir = child.is_dir()
                entries.append({"name": child.name, "type": "dir" if is_dir else "file",
                                "size": None if is_dir else child.stat().st_size})
            except OSError:
                continue
        return {"path": str(p.relative_to(ws)) or ".", "entries": entries}

    async def tool_glob(self, args: dict, ctx: ToolContext) -> Any:
        ws = workspace_root(ctx)
        base = resolve_in_workspace(ws, args.get("path") or ".")
        pattern = str(args["pattern"])
        if Path(pattern).is_absolute() or ".." in Path(pattern).parts:
            raise ToolError("pattern must be relative and must not contain '..'")
        matches = []
        for m in base.glob(pattern):
            if any(part in SKIP_DIRS for part in m.relative_to(base).parts):
                continue
            if is_inside(ws, m):
                matches.append(str(m.relative_to(ws)))
            if len(matches) >= 1000:
                break
        return {"matches": sorted(matches)}

    async def tool_grep(self, args: dict, ctx: ToolContext) -> Any:
        ws = workspace_root(ctx)
        base = resolve_in_workspace(ws, args.get("path") or ".")
        flags = re.IGNORECASE if args.get("ignore_case") else 0
        try:
            rx = re.compile(str(args["pattern"]), flags)
        except re.error as exc:
            raise ToolError(f"invalid regex: {exc}") from exc
        name_glob = args.get("glob")
        max_results = min(int(args.get("max_results") or 200), 2000)
        return await self.to_thread(self._grep, ws, base, rx, name_glob, max_results)

    @staticmethod
    def _grep(ws: Path, base: Path, rx: re.Pattern, name_glob: str | None, max_results: int) -> dict:
        results: list[dict] = []
        files = [base] if base.is_file() else (f for f in base.rglob("*") if f.is_file())
        for f in files:
            if any(part in SKIP_DIRS for part in f.relative_to(ws).parts):
                continue
            if name_glob and not fnmatch.fnmatch(f.name, name_glob):
                continue
            if not is_inside(ws, f):
                continue
            try:
                if f.stat().st_size > MAX_READ_BYTES * 5:
                    continue
                with f.open("r", encoding="utf-8", errors="strict") as fh:
                    for lineno, line in enumerate(fh, 1):
                        if rx.search(line):
                            results.append({"path": str(f.relative_to(ws)), "line": lineno,
                                            "text": line.rstrip("\n")[:500]})
                            if len(results) >= max_results:
                                return {"matches": results, "truncated": True}
            except (UnicodeDecodeError, OSError):
                continue
        return {"matches": results, "truncated": False}
