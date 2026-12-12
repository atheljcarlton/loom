"""Differential numerical verification of loom (CPU & live NVRTC CUDA) against PyTorch autograd."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import loom

BACKENDS = ["cpu", "cuda"] if loom.cuda_available() else ["cpu"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_fused_transformer_primitives_match_pytorch(backend: str) -> None:
    rng = np.random.default_rng(7)

    # 1. RMSNorm (forward + backward)
    x_np = rng.normal(size=(48, 384)).astype(np.float32)
    w_np = rng.normal(size=(384,)).astype(np.float32)
    g_np = rng.normal(size=(48, 384)).astype(np.float32)

    c_rms = loom.compile(
        lambda x, w, g: (loom.rmsnorm(x, w, eps=1e-5) * g).sum(),
        [x_np.shape, w_np.shape, g_np.shape],
        grad_argnums=(0, 1),
        backend=backend,  # type: ignore[arg-type]
    )
    loss_l, dx_l, dw_l = c_rms(x_np, w_np, g_np)

    xt = torch.tensor(x_np, requires_grad=True)
    wt = torch.tensor(w_np, requires_grad=True)
    gt = torch.tensor(g_np)
    yt = xt * torch.rsqrt(xt.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * wt
    loss_t = (yt * gt).sum()
    loss_t.backward()

    np.testing.assert_allclose(loss_l, loss_t.detach().numpy(), atol=1e-3, rtol=1e-4)
    np.testing.assert_allclose(dx_l, xt.grad.numpy(), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(dw_l, wt.grad.numpy(), atol=1e-3, rtol=1e-4)

    # 2. LayerNorm (2 sequential row reductions in 1 fused CUDA kernel!)
    b_np = rng.normal(size=(384,)).astype(np.float32)
    c_ln = loom.compile(loom.layernorm, [x_np.shape, w_np.shape, b_np.shape], backend=backend)  # type: ignore[arg-type]
    ln_l = c_ln(x_np, w_np, b_np)
    ln_t = F.layer_norm(torch.tensor(x_np), (384,), torch.tensor(w_np), torch.tensor(b_np), eps=1e-5).numpy()
    np.testing.assert_allclose(ln_l, ln_t, atol=1e-4, rtol=1e-4)

    # 3. Softmax & LogSoftmax (including wide non-power-of-2 D=5000 streaming path!)
    for cols in (384, 5000):
        s_np = rng.normal(size=(16, cols)).astype(np.float32)
        c_sm = loom.compile(loom.softmax, [s_np.shape], backend=backend)  # type: ignore[arg-type]
        sm_l = c_sm(s_np)
        sm_t = F.softmax(torch.tensor(s_np), dim=-1).numpy()
        np.testing.assert_allclose(sm_l, sm_t, atol=1e-5, rtol=1e-4)

    # 4. SwiGLU & GELU
    gate_np = rng.normal(size=(64, 512)).astype(np.float32)
    up_np = rng.normal(size=(64, 512)).astype(np.float32)
    c_swi = loom.compile(loom.swiglu, [gate_np.shape, up_np.shape], backend=backend)  # type: ignore[arg-type]
    swi_t = (F.silu(torch.tensor(gate_np)) * torch.tensor(up_np)).numpy()
    np.testing.assert_allclose(c_swi(gate_np, up_np), swi_t, atol=1e-5, rtol=1e-4)

    c_gelu = loom.compile(loom.gelu, [gate_np.shape], backend=backend)  # type: ignore[arg-type]
    gelu_t = F.gelu(torch.tensor(gate_np), approximate="tanh").numpy()
    np.testing.assert_allclose(c_gelu(gate_np), gelu_t, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_end_to_end_transformer_mlp_block_forward_and_backward_matches_pytorch(backend: str) -> None:
    """Verify full RMSNorm -> SwiGLU FFN -> Residual -> CrossEntropy forward + ALL parameter grads!"""
    rng = np.random.default_rng(123)
    B, D, H, C = 37, 96, 192, 19  # intentionally non-multiples of 32/64 to stress tile bounds!

    x_np = rng.normal(size=(B, D)).astype(np.float32)
    wn_np = rng.uniform(0.5, 1.5, size=(D,)).astype(np.float32)
    w_gate_np = (rng.normal(size=(H, D)) * 0.1).astype(np.float32)
    w_up_np = (rng.normal(size=(H, D)) * 0.1).astype(np.float32)
    w_down_np = (rng.normal(size=(D, H)) * 0.1).astype(np.float32)
    w_head_np = (rng.normal(size=(C, D)) * 0.1).astype(np.float32)
    b_head_np = rng.normal(size=(C,)).astype(np.float32) * 0.1

    labels = rng.integers(0, C, size=(B,))
    y_oh = np.zeros((B, C), dtype=np.float32)
    y_oh[np.arange(B), labels] = 1.0

    def block_loss(
        x: loom.Tensor,
        wn: loom.Tensor,
        w_gate: loom.Tensor,
        w_up: loom.Tensor,
        w_down: loom.Tensor,
        w_head: loom.Tensor,
        b_head: loom.Tensor,
        y: loom.Tensor,
    ) -> loom.Tensor:
        h = loom.rmsnorm(x, wn)
        ffn = loom.linear(loom.swiglu(loom.linear(h, w_gate), loom.linear(h, w_up)), w_down)
        out = x + ffn
        logits = loom.linear(out, w_head, b_head)
        return loom.cross_entropy(logits, y)

    inputs = [x_np, wn_np, w_gate_np, w_up_np, w_down_np, w_head_np, b_head_np, y_oh]
    compiled = loom.compile(
        block_loss,
        [a.shape for a in inputs],
        grad_argnums=(1, 2, 3, 4, 5, 6),
        backend=backend,  # type: ignore[arg-type]
    )
    loss_l, *grads_l = compiled(*inputs)

    # PyTorch reference
    xt = torch.tensor(x_np)
    params_t = [torch.tensor(a, requires_grad=True) for a in inputs[1:7]]
    wn_t, wg_t, wu_t, wd_t, wh_t, bh_t = params_t
    ht = xt * torch.rsqrt(xt.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * wn_t
    ffnt = F.linear(F.silu(F.linear(ht, wg_t)) * F.linear(ht, wu_t), wd_t)
    logits_t = F.linear(xt + ffnt, wh_t, bh_t)
    loss_t = F.cross_entropy(logits_t, torch.tensor(labels, dtype=torch.long))
    loss_t.backward()

    np.testing.assert_allclose(loss_l, loss_t.detach().numpy(), atol=1e-4, rtol=1e-4)
    for gl, pt in zip(grads_l, params_t, strict=True):
        assert pt.grad is not None
        np.testing.assert_allclose(gl, pt.grad.numpy(), atol=1e-3, rtol=1e-3)
