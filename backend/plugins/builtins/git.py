"""git plugin: status, diff, branch, commit, log (subprocess `git`, confined to the workspace)."""

from __future__ import annotations

from typing import Any

from ...core.interfaces import ToolContext
from . import BuiltinPlugin, ToolError, resolve_in_workspace, tool_def, workspace_root
from .terminal import run_process

GIT_ENV = {"GIT_TERMINAL_PROMPT": "0", "GIT_PAGER": "cat", "PAGER": "cat", "LC_ALL": "C"}
IDENTITY = ["-c", "user.name=Tt aiStudio", "-c", "user.email=agent@tt-aistudio.local"]


class GitPlugin(BuiltinPlugin):
    plugin_id = "git"
    name = "Git"
    description = "Inspect and commit changes in the workspace git repository."
    permissions = ["filesystem.read", "process.exec"]
    TOOLS = [
        tool_def("git_status", "Show working tree status.", {"path": {"type": "string"}}, [], policy="auto"),
        tool_def("git_diff", "Show changes (unstaged by default).",
                 {"path": {"type": "string"}, "staged": {"type": "boolean"},
                  "ref": {"type": "string", "description": "Compare against this ref"}}, [], policy="auto"),
        tool_def("git_branch", "List branches, or create/switch to a branch when `name` is given.",
                 {"name": {"type": "string"}, "checkout": {"type": "boolean", "default": True},
                  "path": {"type": "string"}}, [], destructive=True, policy="ask"),
        tool_def("git_commit", "Stage changes and create a commit.",
                 {"message": {"type": "string"}, "paths": {"type": "array", "items": {"type": "string"}},
                  "add_all": {"type": "boolean", "default": True}, "path": {"type": "string"}},
                 ["message"], destructive=True, policy="ask"),
        tool_def("git_log", "Show recent commits.",
                 {"n": {"type": "integer", "default": 20}, "path": {"type": "string"}}, [], policy="auto"),
    ]

    async def _git(self, ctx: ToolContext, args: dict, *git_args: str, check: bool = True) -> dict[str, Any]:
        ws = workspace_root(ctx)
        cwd = resolve_in_workspace(ws, args.get("path") or ".")
        if not cwd.is_dir():
            raise ToolError(f"not a directory: {args.get('path')}")
        res = await run_process(["git", "-c", "core.pager=cat", *git_args], str(cwd), 60.0, env=GIT_ENV)
        if check and res["exit_code"] != 0:
            raise ToolError((res["stderr"] or res["stdout"]).strip() or f"git exited {res['exit_code']}")
        return res

    async def _safe_paths(self, ctx: ToolContext, paths: list[str]) -> list[str]:
        ws = workspace_root(ctx)
        return [str(resolve_in_workspace(ws, p)) for p in paths]

    async def tool_git_status(self, args: dict, ctx: ToolContext) -> Any:
        res = await self._git(ctx, args, "status", "--porcelain=v1", "--branch")
        lines = res["stdout"].splitlines()
        branch = lines[0][3:] if lines and lines[0].startswith("## ") else None
        files = [{"status": ln[:2], "path": ln[3:]} for ln in lines[1:] if ln.strip()] if branch is not None else \
            [{"status": ln[:2], "path": ln[3:]} for ln in lines if ln.strip()]
        return {"branch": branch, "files": files, "clean": not files}

    async def tool_git_diff(self, args: dict, ctx: ToolContext) -> Any:
        cmd = ["diff", "--no-color"]
        if args.get("staged"):
            cmd.append("--staged")
        if args.get("ref"):
            ref = str(args["ref"])
            if ref.startswith("-"):
                raise ToolError("invalid ref")
            cmd.append(ref)
        res = await self._git(ctx, args, *cmd)
        return {"diff": res["stdout"]}

    async def tool_git_branch(self, args: dict, ctx: ToolContext) -> Any:
        name = args.get("name")
        if not name:
            res = await self._git(ctx, args, "branch", "--list", "--no-color")
            branches = [ln[2:] for ln in res["stdout"].splitlines() if ln.strip()]
            current = next((ln[2:] for ln in res["stdout"].splitlines() if ln.startswith("* ")), None)
            return {"branches": branches, "current": current}
        name = str(name)
        if name.startswith("-") or " " in name:
            raise ToolError("invalid branch name")
        if args.get("checkout", True):
            exists = await self._git(ctx, args, "rev-parse", "--verify", "--quiet", f"refs/heads/{name}", check=False)
            await self._git(ctx, args, *(["checkout", name] if exists["exit_code"] == 0 else ["checkout", "-b", name]))
        else:
            await self._git(ctx, args, "branch", name)
        return {"branch": name, "checked_out": bool(args.get("checkout", True))}

    async def tool_git_commit(self, args: dict, ctx: ToolContext) -> Any:
        message = str(args["message"]).strip()
        if not message:
            raise ToolError("commit message must not be empty")
        paths = args.get("paths") or []
        if paths:
            await self._git(ctx, args, "add", "--", *(await self._safe_paths(ctx, list(paths))))
        elif args.get("add_all", True):
            await self._git(ctx, args, "add", "-A")
        ident = await self._git(ctx, args, "config", "user.email", check=False)
        extra = IDENTITY if ident["exit_code"] != 0 or not ident["stdout"].strip() else []
        res = await self._git(ctx, args, *extra, "commit", "-m", message, check=False)
        if res["exit_code"] != 0:
            raise ToolError((res["stdout"] + res["stderr"]).strip() or "commit failed")
        sha = (await self._git(ctx, args, "rev-parse", "HEAD"))["stdout"].strip()
        return {"commit": sha, "message": message, "output": res["stdout"].strip()}

    async def tool_git_log(self, args: dict, ctx: ToolContext) -> Any:
        n = min(max(int(args.get("n") or 20), 1), 500)
        res = await self._git(ctx, args, "log", f"-n{n}", "--no-color", "--pretty=format:%H%x1f%an%x1f%at%x1f%s")
        commits = []
        for ln in res["stdout"].splitlines():
            parts = ln.split("\x1f")
            if len(parts) == 4:
                commits.append({"sha": parts[0], "author": parts[1], "timestamp": int(parts[2]), "subject": parts[3]})
        return {"commits": commits}
