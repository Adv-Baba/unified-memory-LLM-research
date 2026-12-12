"""SOLID GGUF -> N+1-bit SSD ModelConverter (Dependency Inversion: depends on PacketEncoder + DenseMapper)."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import hf_hub_download

from ..gguf_reader import GGUFReader
from ..q2p1 import HEADER_SIZE
from .base import ConvertConfig, DenseMapper, ModelConverter, PacketEncoder, list_hf_files, list_hf_gguf_files
from .mappers import DenseMapperRegistry
from .vision_mappers import export_mmproj_vision, is_mmproj_file, pick_mmproj_file


class GGUFModelConverter(ModelConverter):
    """Streams MoE experts from local or HuggingFace GGUF shard(s) into a 4 KB-aligned N+1-bit packfile."""

    def __init__(self, encoder: PacketEncoder, dense_mapper: DenseMapper | None = None):
        super().__init__(encoder)
        self._explicit_mapper = dense_mapper

    def _resolve_gguf_paths(self, cfg: ConvertConfig) -> tuple[list[Path], list[Path]]:
        downloaded: list[Path] = []
        if cfg.gguf:
            src = Path(cfg.gguf)
            if src.is_dir():
                paths = sorted(src.glob("*.gguf"))
            elif src.is_file():
                paths = [src]
            else:
                paths = sorted(Path().glob(cfg.gguf))
            paths = [p for p in paths if not is_mmproj_file(p)]
            if not paths:
                raise FileNotFoundError(f"No .gguf files found at {cfg.gguf}")
            return paths, downloaded

        if not cfg.repo:
            raise ValueError("Either `gguf` or `repo` must be provided.")
        remote_files = list_hf_gguf_files(cfg.repo, cfg.gguf_pattern)
        print(f"Downloading {len(remote_files)} GGUF file(s) from {cfg.repo}: {remote_files}")
        paths = []
        for rf in remote_files:
            sp = Path(hf_hub_download(cfg.repo, rf))
            paths.append(sp)
            downloaded.append(sp)
        return paths, downloaded

    def _resolve_mmproj_path(self, cfg: ConvertConfig, gguf_paths: list[Path]) -> tuple[Path | None, bool]:
        """Find the mmproj GGUF: explicit local path, else beside the local GGUF, else in the HF repo.

        Returns `(path, downloaded)`.
        """
        if cfg.no_mmproj:
            return None, False
        if cfg.mmproj and Path(cfg.mmproj).is_file():
            return Path(cfg.mmproj), False
        pattern = cfg.mmproj  # not a local file: treat as a substring selector
        local_dirs = {p.parent for p in gguf_paths} if cfg.gguf else set()
        local = [str(f) for d in sorted(local_dirs) for f in sorted(d.glob("*.gguf"))]
        if pick := pick_mmproj_file(local, pattern):
            return Path(pick), False
        if cfg.repo:
            try:
                remote = list_hf_files(cfg.repo, ".gguf")
            except Exception as e:  # offline / private repo
                print(f"  [mmproj] Could not list {cfg.repo}: {e}")
                return None, False
            if pick := pick_mmproj_file(remote, pattern):
                print(f"  [mmproj] Downloading vision projector {pick} from {cfg.repo}")
                return Path(hf_hub_download(cfg.repo, pick)), True
        if cfg.mmproj:
            raise FileNotFoundError(f"mmproj '{cfg.mmproj}' not found locally or in repo {cfg.repo}")
        return None, False

    def _vision_tensors(
        self, cfg: ConvertConfig, out_dir: Path, gguf_paths: list[Path], downloaded: list[Path]
    ) -> dict:
        cfg_path = out_dir / "config.json"
        vision_config = None
        if cfg_path.exists():
            try:
                vision_config = json.loads(cfg_path.read_text()).get("vision_config")
            except ValueError:
                vision_config = None
        if not vision_config and not cfg.mmproj:
            return {}
        mmproj_path, was_downloaded = self._resolve_mmproj_path(cfg, gguf_paths)
        if mmproj_path is None:
            if cfg.no_mmproj:
                print("  [mmproj] Vision tower skipped (--no-mmproj); the model will have no vision weights.")
                return {}
            print(
                "  [WARNING] config.json declares vision_config but no mmproj GGUF was found; the converted "
                "model will have NO vision weights. Pass --mmproj <file|pattern> to include the vision tower."
            )
            return {}
        if was_downloaded:
            downloaded.append(mmproj_path)
        return export_mmproj_vision(mmproj_path, vision_config)

    def convert(self, cfg: ConvertConfig, out_dir: Path) -> Path:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        gguf_paths, downloaded_paths = self._resolve_gguf_paths(cfg)
        t_all = time.perf_counter()

        with GGUFReader(gguf_paths) as reader:
            moe_info = reader.detect_moe_layout()
            layers: list[int] = moe_info["layers"]
            if cfg.max_layers > 0:
                layers = layers[: cfg.max_layers]
            num_layers = len(layers)
            num_experts = moe_info["num_experts"]
            d_model = moe_info["d_model"]
            d_ff = moe_info["d_ff"]
            kind = moe_info["kind"]
            total_slots = num_layers * num_experts

            layout, pack_path, header = self.encoder.build_layout_and_header(
                total_slots, d_model, d_ff, out_dir, k_active=cfg.k_active, lsb_rank=cfg.lsb_rank
            )

            expected_size = HEADER_SIZE + total_slots * layout.aligned_bytes
            if pack_path.exists() and pack_path.stat().st_size == expected_size:
                print(
                    f"[RESUME] Existing complete packfile found: {pack_path} "
                    f"({expected_size / 1e9:.2f} GB) — skipping expert encoding!"
                )
            else:
                print(
                    f"[ONE-TIME GGUF CONVERSION] arch={moe_info['arch']} ({kind}) -> {pack_path.name} ({cfg.bits}, {cfg.k_active}:32)\n"
                    f"  {num_layers} MoE layers x {num_experts} experts ({total_slots:,} total) | "
                    f"d_model={d_model}, d_ff={d_ff} | {layout.aligned_bytes / 1e3:.1f} KB/expert | "
                    f"SSD Packfile ~{expected_size / 1e9:.2f} GB"
                )
                fd = os.open(str(pack_path), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
                os.pwrite(fd, header, 0)

                def _encode_gguf_expert(item: tuple[int, int]) -> tuple[int, bytes]:
                    layer_idx, eid = item
                    if kind == "stacked":
                        wg = reader.read_expert_slice(f"blk.{layer_idx}.ffn_gate_exps.weight", eid)
                        wu = reader.read_expert_slice(f"blk.{layer_idx}.ffn_up_exps.weight", eid)
                        wd = reader.read_expert_slice(f"blk.{layer_idx}.ffn_down_exps.weight", eid)
                    else:
                        wg = reader.read_tensor(f"blk.{layer_idx}.ffn_gate.{eid}.weight")
                        wu = reader.read_tensor(f"blk.{layer_idx}.ffn_up.{eid}.weight")
                        wd = reader.read_tensor(f"blk.{layer_idx}.ffn_down.{eid}.weight")
                    pkt = self.encoder.encode_packet(
                        layout, wg, wu, wd, k_active=cfg.k_active, lsb_rank=cfg.lsb_rank
                    )
                    return eid, pkt

                with ThreadPoolExecutor(max_workers=cfg.workers) as pool:
                    for slot_l, layer_idx in enumerate(layers):
                        t_l = time.perf_counter()
                        tasks = [(layer_idx, eid) for eid in range(num_experts)]
                        for eid, pkt in pool.map(_encode_gguf_expert, tasks):
                            os.pwrite(fd, pkt, HEADER_SIZE + (slot_l * num_experts + eid) * layout.aligned_bytes)
                        print(
                            f"  [MoE Layer {slot_l + 1:2d}/{num_layers} (blk.{layer_idx})] "
                            f"encoded {num_experts} experts in {time.perf_counter() - t_l:.1f}s"
                        )
                os.fsync(fd)
                os.close(fd)

            meta_out = {
                "source_format": "gguf",
                "architecture": moe_info["arch"],
                "moe_layout": kind,
                "moe_layers": layers,
                "num_experts": num_experts,
                "d_model": d_model,
                "d_ff": d_ff,
                "bits": cfg.bits,
                "k_active": cfg.k_active,
                "packfile": pack_path.name,
            }
            (out_dir / "gguf_metadata.json").write_text(json.dumps(meta_out, indent=2))

            if not cfg.skip_dense:
                mapper = self._explicit_mapper or DenseMapperRegistry.resolve(moe_info["arch"])
                prepare = getattr(mapper, "prepare_config", None)
                if callable(prepare):
                    prepare(out_dir, cfg)
                vision = self._vision_tensors(cfg, out_dir, gguf_paths, downloaded_paths)
                mapper.export_dense(reader, out_dir, cfg, gguf_paths, extra_tensors=vision or None)

        if cfg.delete_shards and downloaded_paths:
            for sp in downloaded_paths:
                try:
                    sp.resolve().unlink(missing_ok=True)
                except OSError:
                    pass

        print(
            f"\nOne-time GGUF conversion complete in {time.perf_counter() - t_all:.1f}s!\n"
            f"  Output Dir:   {out_dir}\n"
            f"  SSD Packfile: {pack_path} ({pack_path.stat().st_size / 1e9:.2f} GB)\n"
            f"  Metadata:     {out_dir / 'gguf_metadata.json'}"
        )
        return pack_path
