"""Benchmark loom auto-fused NVRTC CUDA kernels vs. eager PyTorch on GPU.

Measures exact GPU execution time via CUDA Events (zero host/device transfer
in timed loops), effective DRAM bandwidth (GB/s vs. hardware peak), and
numerical equivalence (`max |loom - pytorch|`).
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import loom


def _time_torch_ms(fn: Any, *, warmup: int = 15, iters: int = 80) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return float(ev0.elapsed_time(ev1)) / float(iters)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=16384)
    parser.add_argument("--cols", type=int, default=1024)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--save-png", default=None)
    args = parser.parse_args()

    rt = loom.get_cuda_runtime()
    info = rt.info
    R, D = args.rows, args.cols
    rng = np.random.default_rng(0)

    x_np = rng.normal(size=(R, D)).astype(np.float32)
    y_np = rng.normal(size=(R, D)).astype(np.float32)
    w_np = rng.normal(size=(D,)).astype(np.float32)
    b_np = rng.normal(size=(D,)).astype(np.float32)

    xt = torch.tensor(x_np, device="cuda")
    yt = torch.tensor(y_np, device="cuda")
    wt = torch.tensor(w_np, device="cuda")
    bt = torch.tensor(b_np, device="cuda")

    cases = [
        (
            "RMSNorm",
            loom.rmsnorm,
            [x_np, w_np],
            lambda: xt * torch.rsqrt(xt.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * wt,
            (R * D + D + R * D) * 4,
        ),
        (
            "LayerNorm",
            loom.layernorm,
            [x_np, w_np, b_np],
            lambda: ((xt - xt.mean(-1, keepdim=True)) * torch.rsqrt((xt - xt.mean(-1, keepdim=True)).pow(2).mean(-1, keepdim=True) + 1e-5)) * wt + bt,
            (R * D + 2 * D + R * D) * 4,
        ),
        (
            "Softmax",
            loom.softmax,
            [x_np],
            lambda: (xt - xt.max(-1, keepdim=True).values).exp() / (xt - xt.max(-1, keepdim=True).values).exp().sum(-1, keepdim=True),
            (2 * R * D) * 4,
        ),
        (
            "LogSoftmax",
            loom.log_softmax,
            [x_np],
            lambda: (xt - xt.max(-1, keepdim=True).values) - (xt - xt.max(-1, keepdim=True).values).exp().sum(-1, keepdim=True).log(),
            (2 * R * D) * 4,
        ),
        (
            "SwiGLU",
            loom.swiglu,
            [x_np, y_np],
            lambda: F.silu(xt) * yt,
            (3 * R * D) * 4,
        ),
        (
            "GELU (tanh)",
            loom.gelu,
            [x_np],
            lambda: 0.5 * xt * (1.0 + torch.tanh(0.7978845608 * (xt + 0.044715 * xt * xt * xt))),
            (2 * R * D) * 4,
        ),
    ]

    print(f"GPU: {info.name} ({info.sm}, {info.sm_count} SMs, peak={info.peak_bandwidth_gbs:.1f} GB/s)")
    print(f"Shape: [{R}, {D}] float32 ({R * D * 4 / 1e6:.2f} MB/tensor)\n")
    print(
        f"{'Op':<12} {'Ops->K':>7} {'PyTorch':>9} {'Unfused':>9} {'Fused':>9} "
        f"{'Speedup':>8} {'BW GB/s':>8} {'%Peak':>6} {'MaxErr':>9}"
    )
    print("-" * 88)

    rows: list[dict[str, Any]] = []
    for name, fn, np_inputs, torch_fn, io_bytes in cases:
        shapes = [a.shape for a in np_inputs]
        c_fused = loom.compile(fn, shapes, backend="cuda", enable_fusion=True)
        c_unfused = loom.compile(fn, shapes, backend="cuda", enable_fusion=False)

        # Numerical verification against PyTorch
        out_l = c_fused(*np_inputs)
        out_t = torch_fn().detach().cpu().numpy()
        max_err = float(np.max(np.abs(out_l - out_t)))
        assert max_err < 1e-3, f"Numerical mismatch on {name}: max_err={max_err}"

        t_torch_ms = _time_torch_ms(torch_fn, iters=args.iters)
        t_unfused_ms = c_unfused.benchmark_gpu_ms(*np_inputs, iters=args.iters)
        t_fused_ms = c_fused.benchmark_gpu_ms(*np_inputs, iters=args.iters)

        torch_us = t_torch_ms * 1e3
        unfused_us = t_unfused_ms * 1e3
        fused_us = t_fused_ms * 1e3
        speedup = torch_us / max(fused_us, 1e-9)
        torch_gbs = (io_bytes / (t_torch_ms * 1e-3)) / 1e9
        fused_gbs = (io_bytes / (t_fused_ms * 1e-3)) / 1e9
        pct_peak = 100.0 * fused_gbs / info.peak_bandwidth_gbs

        ops_ratio = f"{c_fused.schedule.naive_kernel_count}->{c_fused.schedule.fused_kernel_count}"
        print(
            f"{name:<12} {ops_ratio:>7} {torch_us:>7.1f}us {unfused_us:>7.1f}us {fused_us:>7.1f}us "
            f"{speedup:>7.2f}x {fused_gbs:>7.1f} {pct_peak:>5.1f}% {max_err:>9.2e}"
        )
        rows.append(
            {
                "name": name,
                "ops_ratio": ops_ratio,
                "torch_us": torch_us,
                "loom_unfused_us": unfused_us,
                "loom_fused_us": fused_us,
                "speedup": speedup,
                "torch_gbs": torch_gbs,
                "loom_fused_gbs": fused_gbs,
                "pct_peak": pct_peak,
                "max_err": max_err,
            }
        )

    if args.save_png:
        loom.plot_fusion_benchmarks(
            rows, args.save_png, gpu_name=info.name, peak_gbs=info.peak_bandwidth_gbs
        )
        print(f"\nSaved fusion benchmark plot -> {args.save_png}")


if __name__ == "__main__":
    main()
