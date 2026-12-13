"""Discovers converted N+1 models under `models/convert/<slug>-<bits>/` (canonical storage)."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from .vision_detect import has_vision_weights
from .providers import BITS_BPW, ENGINE_SUPPORTED_BITS, MOCK_MODEL_ID

_EXPERT_RE = re.compile(r"experts_(?:escaped_)?(2p1|3p1|4p1|16p1)bit.*\.bin$")
PLE_FILES = {"ple_table.bin": "BF16", "ple_iq4nl.gguf": "IQ4_NL"}
GB = 1024 ** 3


def _file_kind(name: str) -> str:
    if _EXPERT_RE.search(name):
        return "experts"
    if name in PLE_FILES:
        return "ple"
    if name.startswith("dense_weights"):
        return "dense"
    if name.endswith((".json", ".jinja", ".txt", ".model")) or name.startswith("tokenizer"):
        return "config"
    return "other"


class ModelRepository:
    def __init__(self, models_root: Path | str, include_mock: bool = False):
        self.models_root = Path(models_root)
        self.include_mock = include_mock

    # ----------------------------------------------------------------- inspection
    @staticmethod
    def inspect(path: Path) -> dict | None:
        """Describe one model directory, or None if it is not a converted N+1 model."""
        if not path.is_dir():
            return None
        files, bits = [], None
        for f in sorted(path.iterdir()):
            if not f.is_file():
                continue
            m = _EXPERT_RE.search(f.name)
            if m and bits is None and "escaped" not in f.name:
                bits = m.group(1)
            try:
                size = f.stat().st_size
            except OSError:
                size = 0
            files.append({"name": f.name, "size_gb": round(size / GB, 3), "kind": _file_kind(f.name), "_bytes": size})
        if bits is None:
            return None
        cfg: dict = {}
        try:
            cfg = json.loads((path / "config.json").read_text())
        except (OSError, ValueError):
            pass
        ple_format = next((fmt for name, fmt in PLE_FILES.items() if (path / name).exists()), None)
        total = sum(f.pop("_bytes") for f in files)
        tc = cfg.get("text_config") or cfg
        kf_cfg = cfg.get("nplus1_knowledge_first") or {}
        esc_cfg = cfg.get("nplus1_escape_layers") or {}
        info = {
            "id": path.name,
            "path": str(path),
            "bits": bits,
            "bpw": BITS_BPW.get(bits),
            "num_experts": tc.get("num_experts"),
            "knowledge_first": bool(kf_cfg.get("enabled", False)),
            "knowledge_first_token": bool(kf_cfg.get("first_token_only", False)),
            "adaptive_k": bool(kf_cfg.get("adaptive_k", False)),
            "interlinked": bool(kf_cfg.get("interlinked", False)),
            "max_loops": int(kf_cfg.get("max_loops", 1)),
            "escape_layers": list(esc_cfg.get("layers", [])),
            "has_ple": ple_format is not None,
            "ple_format": ple_format,
            "has_vision": has_vision_weights(path),
            "vision_declared_without_weights": bool(cfg.get("vision_config")) and not has_vision_weights(path),
            "size_gb": round(total / GB, 3),
            "files": files,
            "loaded": False,
            "model_type": cfg.get("model_type") or (cfg.get("text_config") or {}).get("model_type") or "unknown",
            "supported": bits in ENGINE_SUPPORTED_BITS,
            "unsupported_reason": None if bits in ENGINE_SUPPORTED_BITS else
            f"{bits} is not supported by NPlus1Engine text chat (use 2p1/4p1/16p1).",
        }
        return info

    @staticmethod
    def mock_model() -> dict:
        return {"id": MOCK_MODEL_ID, "path": "", "bits": "4p1", "bpw": BITS_BPW["4p1"], "has_ple": False,
                "ple_format": None, "has_vision": True, "size_gb": 0.0, "files": [], "loaded": False,
                "model_type": "mock", "supported": True, "unsupported_reason": None}

    # ----------------------------------------------------------------- queries
    def list(self) -> list[dict]:
        out: list[dict] = [self.mock_model()] if self.include_mock else []
        if self.models_root.is_dir():
            for d in sorted(self.models_root.iterdir()):
                info = self.inspect(d)
                if info:
                    out.append(info)
        return out

    def get(self, model_id: str) -> dict | None:
        if self.include_mock and model_id == MOCK_MODEL_ID:
            return self.mock_model()
        if not model_id or "/" in model_id or model_id in (".", ".."):
            return None
        return self.inspect(self.models_root / model_id)

    def delete(self, model_id: str) -> bool:
        info = self.get(model_id)
        if not info or not info["path"]:
            return False
        path = Path(info["path"]).resolve()
        root = self.models_root.resolve()
        if root not in path.parents:
            raise PermissionError("Refusing to delete outside models root")
        shutil.rmtree(path)
        return True
