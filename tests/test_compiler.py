"""Unit tests for SSA IR passes, multi-stage kernel fusion, liveness memory planner, and CPU backend."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import loom


def test_algebraic_passes_cse_and_dce() -> None:
    def messy(x: loom.Tensor, y: loom.Tensor) -> loom.Tensor:
        dead = (x + 99.0).exp()  # unused -> eliminated by DCE
        _ = dead
        a = (x + 0.0) * 1.0
        b = (x * x) / 2.0        # x*x -> square(x), / 2.0 -> * 0.5
        c = (x * x) * 0.5        # identical to b -> eliminated by CSE
        neg_a = -a
        d = (-neg_a).log().exp()  # double neg + exp(log) -> x
        return b + c + d + (y * 1.0)

    c = loom.compile(messy, [(16, 32), (16, 32)], backend="cpu")
    assert c.opt_report.dce_eliminated > 0
    assert c.opt_report.algebraic_rewrites >= 4
    assert c.opt_report.cse_eliminated >= 1
    assert c.schedule.fused_kernel_count == 1  # entire expression fuses into 1 kernel!

    rng = np.random.default_rng(0)
    x = rng.uniform(0.5, 2.0, size=(16, 32)).astype(np.float32)
    y = rng.normal(size=(16, 32)).astype(np.float32)
    out = c(x, y)
    expected = (x * x) * 0.5 + (x * x) * 0.5 + x + y
    np.testing.assert_allclose(out, expected, atol=1e-5, rtol=1e-5)


def test_transformer_ops_fuse_into_single_kernels() -> None:
    # RMSNorm: 6+ IR ops -> 1 single fused ROW_REDUCE kernel!
    c_rms = loom.compile(loom.rmsnorm, [(64, 256), (256,)], backend="cpu")
    assert c_rms.schedule.fused_kernel_count == 1
    assert c_rms.schedule.kernels[0].kind == loom.KernelKind.ROW_REDUCE
    assert c_rms.schedule.traffic_reduction > 2.5

    # LayerNorm (2 sequential row reductions!): 10+ IR ops -> 1 single fused ROW_REDUCE kernel!
    c_ln = loom.compile(loom.layernorm, [(64, 256), (256,), (256,)], backend="cpu")
    assert c_ln.schedule.fused_kernel_count == 1
    assert c_ln.schedule.kernels[0].kind == loom.KernelKind.ROW_REDUCE

    # Softmax (max + exp + sum + div): 1 single fused ROW_REDUCE kernel!
    c_sm = loom.compile(loom.softmax, [(64, 256)], backend="cpu")
    assert c_sm.schedule.fused_kernel_count == 1
    assert c_sm.schedule.kernels[0].kind == loom.KernelKind.ROW_REDUCE

    # SwiGLU & GELU: 1 single fused ELEMENTWISE kernel each!
    c_swi = loom.compile(loom.swiglu, [(64, 256), (64, 256)], backend="cpu")
    assert c_swi.schedule.fused_kernel_count == 1
    assert c_swi.schedule.kernels[0].kind == loom.KernelKind.ELEMENTWISE

    c_gelu = loom.compile(loom.gelu, [(64, 256)], backend="cpu")
    assert c_gelu.schedule.fused_kernel_count == 1


def test_liveness_memory_planner_reuses_slots_and_exports_html(tmp_path: Path) -> None:
    def deep_mlp(
        x: loom.Tensor,
        w1: loom.Tensor,
        w2: loom.Tensor,
        w3: loom.Tensor,
        w4: loom.Tensor,
        y: loom.Tensor,
    ) -> loom.Tensor:
        h1 = loom.gelu(x @ w1)
        h2 = loom.gelu(h1 @ w2)
        h3 = loom.gelu(h2 @ w3)
        logits = h3 @ w4
        return loom.cross_entropy(logits, y)

    shapes = [(32, 64), (64, 64), (64, 64), (64, 64), (64, 16), (32, 16)]
    # 1. Forward-only 4-layer MLP: ping-pong liveness reuse saves >60% intermediate VRAM!
    fwd_only = loom.compile(
        lambda x, w1, w2, w3, w4: loom.gelu(loom.gelu(loom.gelu(x @ w1) @ w2) @ w3) @ w4,
        shapes[:5],
        backend="cpu",
    )
    assert fwd_only.memory_plan.savings_pct > 60.0

    # 2. Forward+backward training graph also reuses dying activation slots cleanly!
    compiled = loom.compile(deep_mlp, shapes, grad_argnums=(1, 2, 3, 4), backend="cpu")
    mem = compiled.memory_plan
    assert len(mem.pool_slot_bytes) < len(mem.lifetimes)
    assert mem.savings_pct > 15.0

    # Verify generated CUDA source is non-empty and HTML inspector renders cleanly.
    src = compiled.cuda_source()
    assert "__global__ void" in src
    html_path = compiled.to_html(tmp_path / "inspector.html")
    assert "loom" in html_path.read_text(encoding="utf-8")
    png_path = loom.plot_memory_plan(compiled, tmp_path / "mem.png")
    assert png_path.stat().st_size > 1000
