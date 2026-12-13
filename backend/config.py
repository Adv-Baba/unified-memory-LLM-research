"""AppSettings: single source of runtime configuration (env-overridable, no globals elsewhere)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# abspath, not resolve(): when backend/ is a symlink into the repo, paths stay relative to the folder it was run from.
REPO_ROOT = Path(os.path.abspath(__file__)).parent.parent


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _default_engine_root() -> Path:
    """`nplus1-moe/` beside `backend/` (workspace layout), else the repo root (the speed-up repo itself)."""
    sibling = REPO_ROOT / "nplus1-moe"
    return sibling if (sibling / "nplus1_moe").is_dir() else REPO_ROOT


@dataclass
class AppSettings:
    repo_root: Path = REPO_ROOT
    models_root: Path = field(default_factory=lambda: Path(_env("TT_MODELS_ROOT", str(REPO_ROOT / "models" / "convert"))))
    engine_root: Path = field(default_factory=lambda: Path(_env("TT_ENGINE_ROOT", str(_default_engine_root()))))
    data_dir: Path = field(default_factory=lambda: Path(_env("TT_DATA_DIR", str(Path.home() / ".tt-aistudio"))))
    host: str = field(default_factory=lambda: _env("TT_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(_env("TT_PORT", "7860")))
    api_host: str = field(default_factory=lambda: _env("TT_API_HOST", "127.0.0.1"))
    api_port: int = field(default_factory=lambda: int(_env("TT_API_PORT", "8000")))
    workspace_root: Path = field(default_factory=lambda: Path(_env("TT_WORKSPACE", str(Path.home() / ".tt-aistudio" / "workspaces"))))
    mock_engine: bool = field(default_factory=lambda: _env("TT_MOCK_ENGINE", "0") == "1")
    frontend_dist: Path = field(default_factory=lambda: REPO_ROOT / "frontend" / "dist")
    default_context_length: int = 32768

    @property
    def db_path(self) -> Path:
        return self.data_dir / "studio.db"

    @property
    def plugins_dir(self) -> Path:
        return self.data_dir / "plugins"

    def ensure_dirs(self) -> None:
        for p in (self.data_dir, self.plugins_dir, self.workspace_root, self.models_root):
            p.mkdir(parents=True, exist_ok=True)
