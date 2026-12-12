"""Commands run by LLM tools are confined: workspace venv, private HOME, OS write sandbox (macOS)."""

from __future__ import annotations

import asyncio
import shutil
import uuid
from pathlib import Path

import pytest

from backend.core.interfaces import ToolContext
from backend.plugins.builtins.terminal import TerminalPlugin
from backend.plugins.workspace_env import WorkspaceEnv, sandbox_mode

seatbelt = pytest.mark.skipif(sandbox_mode() != "seatbelt", reason="macOS sandbox-exec not available")


def _run(ws: Path, command: str) -> dict:
    plugin = TerminalPlugin()
    res = asyncio.run(plugin.tool_run_command({"command": command, "timeout": 120}, ToolContext(workspace=str(ws))))
    return res.output if hasattr(res, "output") else res


@pytest.fixture
def outside():
    """A directory outside the workspace AND outside the temp dirs the sandbox allows."""
    d = Path.home() / f".tt-sandbox-test-{uuid.uuid4().hex[:8]}"
    d.mkdir()
    yield d
    shutil.rmtree(d, ignore_errors=True)


def test_python_and_pip_resolve_to_workspace_venv(tmp_path):
    ws = tmp_path / "ws"; ws.mkdir()
    out = _run(ws, 'python -c "import sys; print(sys.prefix)"; command -v pip; echo "HOME=$HOME"')
    venv = str((ws / ".venv").resolve())
    assert out["exit_code"] == 0, out
    lines = out["stdout"].splitlines()
    assert lines[0] == venv
    assert lines[1].startswith(venv)
    assert lines[2] == f"HOME={(ws / '.tt-home').resolve()}"
    assert ".venv/" in (ws / ".gitignore").read_text() and ".tt-home/" in (ws / ".gitignore").read_text()


def test_pip_refuses_installs_outside_a_virtualenv(tmp_path):
    ws = tmp_path / "ws"; ws.mkdir()
    env = WorkspaceEnv(ws).env()
    assert env["PIP_REQUIRE_VIRTUALENV"] == "1" and env["PIP_USER"] == "0" and env["PYTHONNOUSERSITE"] == "1"
    assert "CONDA_PREFIX" not in env and "PYTHONPATH" not in env


def test_workspace_writes_still_work(tmp_path):
    ws = tmp_path / "ws"; ws.mkdir()
    out = _run(ws, 'echo hi > note.txt && mkdir -p a/b && python -c "open(\'a/b/x.py\',\'w\').write(\'1\')" && cat note.txt')
    assert out["exit_code"] == 0 and out["stdout"].strip() == "hi", out
    assert (ws / "a" / "b" / "x.py").read_text() == "1"


@seatbelt
def test_shell_write_outside_workspace_is_blocked(tmp_path, outside):
    ws = tmp_path / "ws"; ws.mkdir()
    out = _run(ws, f'touch "{outside}/escaped.txt"')
    assert out["exit_code"] != 0 and out["sandbox"] == "seatbelt"
    assert "Operation not permitted" in out["stderr"]
    assert not (outside / "escaped.txt").exists()


@seatbelt
def test_global_interpreter_by_absolute_path_cannot_write_outside(tmp_path, outside):
    """The E2E incident: a global python writing into its own install. Simulated with a write outside."""
    ws = tmp_path / "ws"; ws.mkdir()
    out = _run(ws, f'/usr/bin/python3 -c "open(\'{outside}/site_pkg_marker\', \'w\').write(\'x\')"')
    assert out["exit_code"] != 0
    assert not (outside / "site_pkg_marker").exists()


@seatbelt
def test_home_dotfiles_cannot_be_modified(tmp_path):
    ws = tmp_path / "ws"; ws.mkdir()
    target = Path.home() / f".tt-sandbox-dotfile-{uuid.uuid4().hex[:6]}"
    out = _run(ws, f'echo x >> "{target}"')
    assert out["exit_code"] != 0 and not target.exists()


def test_agent_fallback_runner_uses_workspace_venv(tmp_path):
    from backend.agents.workspace import FallbackToolset, Workspace  # noqa: PLC0415

    ws_dir = tmp_path / "proj"; ws_dir.mkdir()
    ws = Workspace(ws_dir)
    res = asyncio.run(FallbackToolset()._run(ws, 'python -c "import sys; print(sys.prefix)"', 60))
    assert res.ok, res
    assert res.output["output"].strip() == str((ws_dir / ".venv").resolve())
