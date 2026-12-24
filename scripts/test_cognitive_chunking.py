"""Unit tests for Brahma-21L Cognitive Chunking + 4! factorial routing + per-pillar 3-mini-loop."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nplus1_moe.pillar_compressor import (
    ENERGY_CENTER_NAMES,
    CognitiveChunkBank,
    EnergyBlock,
    SubtleSystemController,
    _Differentiable4P1MoE,
    is_energy_block_position,
)


def _make_dummy_moe(layer_idx: int, d_model: int = 64, d_shared: int = 128) -> SimpleNamespace:
    gate = nn.Linear(d_model, 4, bias=False)
    shared_expert = SimpleNamespace(
        gate_proj=nn.Linear(d_model, d_shared, bias=False),
        up_proj=nn.Linear(d_model, d_shared, bias=False),
        down_proj=nn.Linear(d_shared, d_model, bias=False),
    )

    def _shared_call(x: mx.array) -> mx.array:
        return shared_expert.down_proj(nn.silu(shared_expert.gate_proj(x)) * shared_expert.up_proj(x))

    class _SharedWrap(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = shared_expert.gate_proj
            self.up_proj = shared_expert.up_proj
            self.down_proj = shared_expert.down_proj

        def __call__(self, x: mx.array) -> mx.array:
            return _shared_call(x)

    return SimpleNamespace(
        layer_idx=layer_idx,
        num_experts=4,
        top_k=2,
        gate=gate,
        shared_expert=_SharedWrap(),
        shared_expert_gate=nn.Linear(d_model, 1, bias=False),
    )


def test_21_layer_cognitive_chunking_forward_and_backward() -> None:
    mx.random.seed(42)
    d_model, d_ff, num_layers = 64, 96, 21
    shared_bank = CognitiveChunkBank(d_model=d_model, num_chunks=32)

    layers = []
    energy_positions = []
    for l_idx in range(num_layers):
        orig = _make_dummy_moe(l_idx, d_model=d_model)
        wg = mx.random.normal((4, d_ff, d_model), dtype=mx.float32) * 0.05
        wu = mx.random.normal((4, d_ff, d_model), dtype=mx.float32) * 0.05
        wd = mx.random.normal((4, d_model, d_ff), dtype=mx.float32) * 0.05
        has_eb = is_energy_block_position(l_idx, stride=3)
        if has_eb:
            energy_positions.append(l_idx)
        dm = _Differentiable4P1MoE(
            orig,
            wg,
            wu,
            wd,
            lora_rank=4,
            shared_lora_rank=0,
            knowledge_first=True,
            quant_bits="16p1",
            adaptive_k=True,
            interlinked=True,
            factorial_routing=True,
            independent_pillars=True,
            max_loops=3,
            loop_threshold=0.75,
            cognitive_chunking=True,
            chunk_bank=shared_bank,
            pillar_mini_loops=3,
            energy_block=has_eb,
        )
        layers.append(dm)

    assert energy_positions == [0, 3, 6, 9, 12, 15, 18], f"Expected 7 Energy Blocks, got {energy_positions}"

    x = mx.random.normal((2, 6, d_model), dtype=mx.float32)
    h = x
    z_state: mx.array | None = None
    energies: list[float] = []
    for idx, dm in enumerate(layers):
        h = dm(h, chunk_state=z_state)
        z_state = dm.last_chunk_state
        assert z_state is not None and z_state.shape == x.shape
        assert dm.last_chunk_weights is not None and dm.last_chunk_weights.shape == (2, 6, 32)
        if idx in energy_positions:
            assert dm.last_energy is not None and dm.last_energy.shape == (2, 6)
            energies.append(float(mx.mean(dm.last_energy).item()))
        else:
            assert dm.last_energy is None
    mx.eval(h, z_state)
    assert len(energies) == 7
    assert h.shape == x.shape
    assert bool(mx.all(mx.isfinite(h)).item()), "Non-finite output in 21L cognitive chunking forward!"

    # Verify gradient flow into CognitiveChunkBank + EnergyBlock + per-pillar 3-mini-loop params on layer 0
    layer0 = layers[0]
    assert isinstance(layer0.energy_block, EnergyBlock)
    target = mx.random.normal(x.shape, dtype=mx.float32)

    def loss_fn(model: _Differentiable4P1MoE) -> mx.array:
        out = model(x, chunk_state=None)
        return mx.mean((out - target) ** 2)

    loss_val, grads = nn.value_and_grad(layer0, loss_fn)(layer0)
    mx.eval(loss_val, grads)
    assert bool(mx.isfinite(loss_val).item())
    assert float(mx.abs(grads["chunk_bank"]["chunk_memory"]).sum().item()) > 0.0, "Zero grad on chunk_memory!"
    assert float(mx.abs(grads["energy_block"]["proj"]["weight"]).sum().item()) > 0.0, "Zero grad on EnergyBlock.proj!"
    assert float(mx.abs(grads["energy_block"]["step_logit"]).sum().item()) > 0.0, "Zero grad on EnergyBlock.step_logit!"
    assert float(mx.abs(grads["pillar_mini_scales"]).sum().item()) > 0.0, "Zero grad on pillar_mini_scales!"
    assert float(mx.abs(grads["pillar_chunk_beta"]).sum().item()) > 0.0, "Zero grad on pillar_chunk_beta!"
    print(
        f"[PASS] 21L Cognitive Chunking + 7 Energy Blocks forward+backward OK | "
        f"loss={float(loss_val.item()):.4f} | E1..E7={[round(e, 3) for e in energies]}"
    )


def test_backward_compat_disabled() -> None:
    mx.random.seed(7)
    d_model, d_ff = 32, 48
    orig = _make_dummy_moe(0, d_model=d_model, d_shared=64)
    wg = mx.random.normal((4, d_ff, d_model), dtype=mx.float32) * 0.05
    wu = mx.random.normal((4, d_ff, d_model), dtype=mx.float32) * 0.05
    wd = mx.random.normal((4, d_model, d_ff), dtype=mx.float32) * 0.05
    dm = _Differentiable4P1MoE(
        orig,
        wg,
        wu,
        wd,
        lora_rank=4,
        shared_lora_rank=0,
        knowledge_first=True,
        quant_bits="16p1",
        adaptive_k=True,
        interlinked=True,
        factorial_routing=True,
        max_loops=3,
        cognitive_chunking=False,
    )
    assert dm.chunk_bank is None
    assert dm.pillar_mini_loops == 1
    x = mx.random.normal((1, 4, d_model), dtype=mx.float32)
    y = dm(x)
    mx.eval(y)
    assert y.shape == x.shape and bool(mx.all(mx.isfinite(y)).item())
    print("[PASS] Backward compatibility (cognitive_chunking=False) OK")


def test_subtle_system_closed_loop_controller() -> None:
    mx.random.seed(108)
    d_model = 64
    ctrl = SubtleSystemController(d_model=d_model, num_chunks=32)
    assert ctrl.external_connected is False
    assert len(ENERGY_CENTER_NAMES) == 7
    assert ENERGY_CENTER_NAMES[0] == "Sahastrar", f"Expected E1 Sahastrar first, got {ENERGY_CENTER_NAMES[0]}"
    assert ENERGY_CENTER_NAMES[-1] == "Mooladhara", f"Expected E7 Mooladhara last, got {ENERGY_CENTER_NAMES[-1]}"

    x = mx.random.normal((2, 5, d_model), dtype=mx.float32)

    # Pass 0 (normal load, RMS <= 1.5): uses E6 -> Ida -> E2; direct E7 -> Ida -> E2 bypass stays OFF
    x_norm = mx.random.normal((2, 5, d_model), dtype=mx.float32) * 0.5
    h_norm = x_norm
    st_norm: dict | None = None
    for b in range(7):
        h_norm, st_norm = ctrl.step(b, h_norm, state=st_norm)
    assert st_norm is not None and st_norm["overload_active"] is False and st_norm["ida_e7_direct"] is None
    assert st_norm["e2_overload_active"] is False and st_norm["e2_to_e1_overflow"] is None

    # Pass 1 (high info load, RMS > 1.5): E7 bypasses E6 -> Ida -> E2 AND E2 escalates -> E1 via e2_to_e1_net
    x_high = mx.random.normal((2, 5, d_model), dtype=mx.float32) * 3.0
    h = x_high
    st: dict | None = None
    for b in range(7):
        h, st = ctrl.step(b, h, state=st)
        assert st["sushumna"] is not None
    assert st is not None and st["overload_active"] is True and st["ida_e7_direct"] is not None
    assert st["e2_overload_active"] is True and st["e2_to_e1_overflow"] is not None
    assert len(st["energies"]) == 7

    # Pass 2: Full 2-cycle high-load closed-loop + E2<->E3 (L5) Internet Bridge SubNet inside value_and_grad
    ext_ctx = mx.random.normal(x_high.shape, dtype=mx.float32)

    def closed_loop_loss(model: SubtleSystemController) -> mx.array:
        cur = x_high
        loop_st: dict | None = None
        for _cycle in range(2):
            for b in range(7):
                if b == 2:
                    # L6 between E2 (L4) and E3 (L7): Internet Bridge Sub-Network
                    cur = model.bridge_internet(cur, external_context=ext_ctx)
                cur, loop_st = model.step(b, cur, state=loop_st)
        return mx.mean(cur * cur)

    loss_val, grads = nn.value_and_grad(ctrl, closed_loop_loss)(ctrl)
    mx.eval(loss_val, grads)
    assert bool(mx.isfinite(loss_val).item())
    assert ctrl.internet_bridge_layer == 6
    assert float(mx.abs(grads["ida_net"]["down"]["weight"]).sum().item()) > 0.0
    assert float(mx.abs(grads["pingala_net"]["down"]["weight"]).sum().item()) > 0.0
    assert float(mx.abs(grads["sushumna_net"]["down"]["weight"]).sum().item()) > 0.0
    assert float(mx.abs(grads["agnya_cross_logits"]).sum().item()) > 0.0
    assert float(mx.abs(grads["e7_overload_bypass_logit"]).sum().item()) > 0.0
    assert float(mx.abs(grads["e2_to_e1_net"]["down"]["weight"]).sum().item()) > 0.0
    assert float(mx.abs(grads["e2_overload_logit"]).sum().item()) > 0.0
    assert float(mx.abs(grads["internet_bridge_net"]["down"]["weight"]).sum().item()) > 0.0
    e_vals = [round(float(mx.mean(e).item()), 3) for e in st["energies"]]
    print(f"[PASS] Closed-Loop SubtleSystemController (E6->Ida->E2 + E7->Ida->E2 + E2->E1 + L6 Internet Bridge) OK | loss={float(loss_val.item()):.4f} | E1..E7={e_vals}")


def test_brahma_runtime_state_21_layers() -> None:
    from nplus1_moe.moe_runtime import _BrahmaRuntimeState

    mx.random.seed(2026)
    d_model = 64
    ctrl = SubtleSystemController(d_model=d_model, num_chunks=32)
    layer_banks = [CognitiveChunkBank(d_model=d_model, num_chunks=32) for _ in range(21)]
    st = _BrahmaRuntimeState(subtle_controller=ctrl, layer_chunk_banks=layer_banks, energy_stride=3)
    assert st.num_chunk_banks == 22, f"Expected 21 local + 1 master = 22 chunk banks, got {st.num_chunk_banks}"
    ext = mx.random.normal((1, 4, d_model), dtype=mx.float32)
    st.set_external_context(ext)

    x = mx.random.normal((1, 4, d_model), dtype=mx.float32)
    h = x
    for comp_pos in range(21):
        k_mod = st.apply_pre_knowledge(comp_pos, h, h * 0.2)
        h = st.apply_post_layer(comp_pos, h + 0.1 * k_mod)
    mx.eval(h)
    assert h.shape == x.shape and bool(mx.all(mx.isfinite(h)).item())
    assert st.ctrl_state is not None and len(st.ctrl_state["energies"]) == 7
    # Test RDBMS-style PK/FK validated sync (local bank 0 -> master bank)
    sync_rep = st.sync_layer_to_master(0, min_cosine=0.5, ema=0.1)
    assert "synced" in sync_rep and "rejected" in sync_rep
    assert st.master_pk_ids.shape == (32,) and len(st.local_fk_maps) == 21
    print(f"[PASS] _BrahmaRuntimeState 21L (22 ChunkBanks + PK/FK validated sync={sync_rep}) OK")


if __name__ == "__main__":
    test_backward_compat_disabled()
    test_21_layer_cognitive_chunking_forward_and_backward()
    test_subtle_system_closed_loop_controller()
    test_brahma_runtime_state_21_layers()
