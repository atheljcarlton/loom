"""Example 01: End-to-end training of a Residual RMSNorm + SwiGLU block on loom's CUDA backend.

Traces forward + symbolic backward into one SSA graph, fuses kernels, plans
static VRAM buffer reuse, JIT-compiles CUDA C via NVRTC, and trains purely
on loom's own GPU runtime (no PyTorch used during training).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

import loom


def _make_dataset(n: int = 256, d_in: int = 64, n_classes: int = 8, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=1.6, size=(n_classes, d_in)).astype(np.float32)
    labels = rng.integers(0, n_classes, size=(n,))
    x = centers[labels] + rng.normal(scale=0.65, size=(n, d_in)).astype(np.float32)
    # Non-linear warp so linear classifier alone cannot separate cleanly
    x = x + 0.35 * np.sin(x * 1.5).astype(np.float32)
    y_oh = np.zeros((n, n_classes), dtype=np.float32)
    y_oh[np.arange(n), labels] = 1.0
    return x, y_oh, labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--lr", type=float, default=0.12)
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--save-mem-png", default=None)
    args = parser.parse_args()

    B, D, H, C = 256, 64, 128, 8
    x_np, y_oh, labels = _make_dataset(B, D, C)

    rng = np.random.default_rng(42)
    params = [
        np.ones((D,), dtype=np.float32),                          # wn1
        (rng.normal(size=(H, D)) * (1.0 / np.sqrt(D))).astype(np.float32),  # w_gate1
        (rng.normal(size=(H, D)) * (1.0 / np.sqrt(D))).astype(np.float32),  # w_up1
        (rng.normal(size=(D, H)) * (1.0 / np.sqrt(H))).astype(np.float32),  # w_down1
        np.ones((D,), dtype=np.float32),                          # wn2
        (rng.normal(size=(H, D)) * (1.0 / np.sqrt(D))).astype(np.float32),  # w_gate2
        (rng.normal(size=(H, D)) * (1.0 / np.sqrt(D))).astype(np.float32),  # w_up2
        (rng.normal(size=(D, H)) * (1.0 / np.sqrt(H))).astype(np.float32),  # w_down2
        (rng.normal(size=(C, D)) * (1.0 / np.sqrt(D))).astype(np.float32),  # w_head
        np.zeros((C,), dtype=np.float32),                         # b_head
    ]

    def forward_loss(
        x: loom.Tensor,
        wn1: loom.Tensor,
        wg1: loom.Tensor,
        wu1: loom.Tensor,
        wd1: loom.Tensor,
        wn2: loom.Tensor,
        wg2: loom.Tensor,
        wu2: loom.Tensor,
        wd2: loom.Tensor,
        wh: loom.Tensor,
        bh: loom.Tensor,
        y: loom.Tensor,
    ) -> tuple[loom.Tensor, loom.Tensor]:
        h1 = loom.rmsnorm(x, wn1)
        x1 = x + loom.linear(loom.swiglu(loom.linear(h1, wg1), loom.linear(h1, wu1)), wd1)
        h2 = loom.rmsnorm(x1, wn2)
        x2 = x1 + loom.linear(loom.swiglu(loom.linear(h2, wg2), loom.linear(h2, wu2)), wd2)
        logits = loom.linear(x2, wh, bh)
        loss = loom.cross_entropy(logits, y)
        return loss, logits

    shapes = [x_np.shape, *[p.shape for p in params], y_oh.shape]
    names = ["x", "wn1", "wg1", "wu1", "wd1", "wn2", "wg2", "wu2", "wd2", "wh", "bh", "y"]
    t_comp = time.perf_counter()
    compiled = loom.compile(
        forward_loss,
        shapes,
        input_names=names,
        grad_argnums=tuple(range(1, 1 + len(params))),
        backend="auto",
    )
    comp_ms = (time.perf_counter() - t_comp) * 1e3

    print(f"Compiled 2-block RMSNorm+SwiGLU forward+backward in {comp_ms:.1f} ms")
    print(compiled.summary())
    print()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = compiled.to_html(out_dir / "compiler_inspector.html", title="2-Block SwiGLU Fwd+Bwd")
    print(f"Saved interactive inspector -> {html_path}")
    if args.save_mem_png:
        loom.plot_memory_plan(
            compiled,
            args.save_mem_png,
            title="2-Block Residual RMSNorm + SwiGLU (Forward + Backward)",
        )
        print(f"Saved memory plan chart     -> {args.save_mem_png}")

    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        loss, logits, *grads = compiled(x_np, *params, y_oh)
        for i in range(len(params)):
            params[i] = params[i] - args.lr * grads[i]
        if step in (1, 20, 60, 100, args.steps):
            acc = float(np.mean(np.argmax(logits, axis=-1) == labels))
            print(f"step {step:3d}/{args.steps} | loss={float(loss):.4f} | acc={acc * 100:5.1f}%")
    elapsed = time.perf_counter() - t0
    print(f"\nTrained {args.steps} steps on {compiled.backend.upper()} in {elapsed * 1e3:.1f} ms")


if __name__ == "__main__":
    main()
