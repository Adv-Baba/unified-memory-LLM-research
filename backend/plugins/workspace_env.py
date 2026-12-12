"""Per-workspace execution environment for every command an LLM can run (terminal tool, agent runner).

Two layers (defence in depth, CLAUDE.md §6 rule 7):

1. **Isolated toolchain** — each workspace gets its own Python virtualenv (`<ws>/.venv`) placed first on
   PATH, plus a private HOME / caches / TMPDIR / npm prefix under `<ws>/.tt-home`. `python`, `pip`,
   `pip install --user`, `npm -g`, pip caches and dotfiles all land inside the workspace.
   The venv sees the base interpreter's packages read-only (`--system-site-packages`), so common tools
   such as pytest work without a download; installs always go into the workspace venv.

2. **OS write sandbox (macOS)** — the command runs under `sandbox-exec` with a Seatbelt profile that
   denies every file write outside the workspace and the system temp dirs. This also blocks commands
   that call a global interpreter by absolute path (`/opt/.../python -m pip install ...`).
   Reads and network stay allowed (pip/npm downloads work). Disable with TT_TERMINAL_SANDBOX=0.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
from pathlib import Path

ENV_DIR = ".tt-home"
VENV_DIR = ".venv"
GITIGNORE_ENTRIES = (".venv/", ".tt-home/", "__pycache__/", ".pytest_cache/")
_STRIP_VARS = ("PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP", "CONDA_PREFIX", "CONDA_DEFAULT_ENV",
               "CONDA_PYTHON_EXE", "CONDA_SHLVL", "PIP_TARGET", "PIP_PREFIX", "VIRTUAL_ENV", "__PYVENV_LAUNCHER__")
_locks: dict[str, asyncio.Lock] = {}


def sandbox_mode() -> str:
    """'seatbelt' when OS write confinement is active, else 'env-only'."""
    if os.environ.get("TT_TERMINAL_SANDBOX", "auto") in ("0", "off", "false"):
        return "env-only"
    return "seatbelt" if sys.platform == "darwin" and shutil.which("sandbox-exec") else "env-only"


def base_python() -> str:
    """Interpreter used to create workspace venvs (override with TT_WORKSPACE_PYTHON)."""
    return os.environ.get("TT_WORKSPACE_PYTHON") or getattr(sys, "_base_executable", None) or sys.executable


class WorkspaceEnv:
    def __init__(self, workspace: str | Path):
        self.root = Path(workspace).expanduser().resolve()
        self.venv = self.root / VENV_DIR
        self.home = self.root / ENV_DIR

    # ------------------------------------------------------------ setup
    @property
    def python(self) -> Path:
        return self.venv / "bin" / "python"

    def ready(self) -> bool:
        return self.python.exists()

    def ensure(self) -> None:
        """Create the venv + private dirs once (idempotent, synchronous)."""
        for d in (self.home, self.home / "tmp", self.home / "cache", self.home / "config",
                  self.home / "npm-global"):
            d.mkdir(parents=True, exist_ok=True)
        self._ensure_gitignore()
        if self.ready():
            return
        subprocess.run([base_python(), "-m", "venv", "--system-site-packages", str(self.venv)],
                       check=True, capture_output=True, timeout=180,
                       env={k: v for k, v in os.environ.items() if k not in _STRIP_VARS})

    async def aensure(self) -> None:
        lock = _locks.setdefault(str(self.root), asyncio.Lock())
        async with lock:
            if not self.ready() or not self.home.exists():
                await asyncio.to_thread(self.ensure)

    def _ensure_gitignore(self) -> None:
        gi = self.root / ".gitignore"
        existing = gi.read_text(encoding="utf-8").splitlines() if gi.exists() else []
        missing = [e for e in GITIGNORE_ENTRIES if e not in existing]
        if missing:
            with gi.open("a", encoding="utf-8") as f:
                if existing and existing[-1].strip():
                    f.write("\n")
                f.write("\n".join(missing) + "\n")

    # ------------------------------------------------------------ execution
    def env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        base = {k: v for k, v in os.environ.items() if k not in _STRIP_VARS}
        path = [str(self.venv / "bin"), str(self.root / "node_modules" / ".bin"),
                str(self.home / "npm-global" / "bin")]
        env = {
            **base,
            "PATH": os.pathsep.join(path + [base.get("PATH", "/usr/bin:/bin")]),
            "VIRTUAL_ENV": str(self.venv),
            "HOME": str(self.home),
            "TMPDIR": str(self.home / "tmp"),
            "XDG_CACHE_HOME": str(self.home / "cache"),
            "XDG_CONFIG_HOME": str(self.home / "config"),
            "PIP_CACHE_DIR": str(self.home / "cache" / "pip"),
            "PIP_REQUIRE_VIRTUALENV": "1",
            "PIP_USER": "0",
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "NPM_CONFIG_PREFIX": str(self.home / "npm-global"),
            "npm_config_cache": str(self.home / "cache" / "npm"),
            "GIT_AUTHOR_NAME": "Tt aiStudio Agent", "GIT_AUTHOR_EMAIL": "agent@tt-aistudio.local",
            "GIT_COMMITTER_NAME": "Tt aiStudio Agent", "GIT_COMMITTER_EMAIL": "agent@tt-aistudio.local",
            "TT_WORKSPACE": str(self.root),
            "CI": "1",
        }
        env.update(extra or {})
        return env

    def seatbelt_profile(self) -> str:
        writable = {str(self.root)}
        for t in ("/private/tmp", "/private/var/folders"):
            writable.add(os.path.realpath(t))
        allow = " ".join(f'(subpath "{_q(p)}")' for p in sorted(writable))
        return (
            "(version 1)\n(allow default)\n(deny file-write*)\n"
            f"(allow file-write* {allow} (literal \"/dev/null\") (literal \"/dev/zero\") "
            "(literal \"/dev/tty\") (literal \"/dev/dtracehelper\") (regex #\"^/dev/fd/\") "
            "(regex #\"^/dev/ttys\"))\n"
        )

    def wrap_shell(self, command: str) -> list[str]:
        """argv running `command` through /bin/sh, confined when the OS sandbox is available."""
        argv = ["/bin/sh", "-c", command]
        if sandbox_mode() == "seatbelt":
            return ["sandbox-exec", "-p", self.seatbelt_profile(), *argv]
        return argv

    def wrap_argv(self, argv: list[str]) -> list[str]:
        if sandbox_mode() == "seatbelt":
            return ["sandbox-exec", "-p", self.seatbelt_profile(), *argv]
        return list(argv)


def _q(path: str) -> str:
    return path.replace("\\", "\\\\").replace('"', '\\"')
