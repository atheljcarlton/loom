"""End-to-end loom compiler driver: Trace -> Optimize -> Fuse -> Memory Plan -> NVRTC CUDA / CPU."""

from __future__ import annotations

import ctypes
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .codegen_cuda import GeneratedKernel, generate_cuda_kernel
from .fusion import KernelKind, Schedule, fuse_graph
from .ir import Graph, nbytes_f32
from .memory import MemoryPlan, plan_memory
from .passes import OptimizationReport, optimize
from .runtime_cpu import run_graph_cpu
from .runtime_cuda import CudaRuntime, DeviceBuffer, cuda_available, get_cuda_runtime
from .tensor import trace_graph

Backend = Literal["auto", "cuda", "cpu"]


class CompiledGraph:
    """An optimized, fused, memory-planned executable graph on CUDA (NVRTC) or CPU."""

    def __init__(
        self,
        raw_graph: Graph,
        opt_graph: Graph,
        opt_report: OptimizationReport,
        schedule: Schedule,
        memory_plan: MemoryPlan,
        *,
        backend: Backend = "auto",
        fast_math: bool = True,
    ) -> None:
        self.raw_graph = raw_graph
        self.graph = opt_graph
        self.opt_report = opt_report
        self.schedule = schedule
        self.memory_plan = memory_plan
        self.fast_math = fast_math

        # Always generate readable CUDA C source (useful for inspection even on CPU-only machines!).
        self.generated_kernels: list[GeneratedKernel | None] = [
            generate_cuda_kernel(opt_graph, k) for k in schedule.kernels
        ]

        if backend == "auto":
            self.backend: Literal["cuda", "cpu"] = "cuda" if cuda_available() else "cpu"
        elif backend in ("cuda", "cpu"):
            self.backend = backend
        else:
            raise ValueError(f"Unknown backend {backend!r}. Expected 'auto', 'cuda', or 'cpu'.")

        self._rt: CudaRuntime | None = None
        self._cu_funcs: list[ctypes.c_void_p | None] = []
        self._pool_bufs: list[DeviceBuffer] = []
        self._input_bufs: list[DeviceBuffer] = []
        self._output_bufs: list[DeviceBuffer] = []

        if self.backend == "cuda":
            self._init_cuda()

    def _init_cuda(self) -> None:
        rt = get_cuda_runtime()
        self._rt = rt

        # 1. JIT-compile every fused CUDA kernel to native Blackwell/Ampere SASS via NVRTC.
        self._cu_funcs = [
            rt.get_kernel(gk.source, gk.fn_name, fast_math=self.fast_math) if gk is not None else None
            for gk in self.generated_kernels
        ]

        # 2. Pre-allocate static VRAM pool slots, input staging buffers, and output buffers.
        self._pool_bufs = [rt.alloc(sz) for sz in self.memory_plan.pool_slot_bytes]
        self._input_bufs = [rt.alloc(nbytes_f32(self.graph.nodes[nid].shape)) for nid in self.graph.input_ids]
        self._output_bufs = [rt.alloc(nbytes_f32(self.graph.nodes[nid].shape)) for nid in self.graph.output_ids]

    def _resolve_ptr(self, nid: int, input_ptrs: dict[int, int], output_ptrs: dict[int, int]) -> int:
        cur = nid
        while cur in self.memory_plan.aliases:
            cur = self.memory_plan.aliases[cur]
        if cur in input_ptrs:
            return input_ptrs[cur]
        if cur in output_ptrs:
            return output_ptrs[cur]
        slot = self.memory_plan.tensor_to_slot[cur]
        return self._pool_bufs[slot].ptr

    def run_device_ptrs(self, input_ptrs: Sequence[int], output_ptrs: Sequence[int]) -> None:
        """Execute all fused CUDA kernels directly on caller-supplied GPU `CUdeviceptr`s (zero host copy!)."""
        if self._rt is None:
            raise RuntimeError("CompiledGraph was not initialized with the CUDA backend.")
        if len(input_ptrs) != len(self.graph.input_ids):
            raise ValueError(f"Expected {len(self.graph.input_ids)} input pointers, got {len(input_ptrs)}.")
        if len(output_ptrs) != len(self.graph.output_ids):
            raise ValueError(f"Expected {len(self.graph.output_ids)} output pointers, got {len(output_ptrs)}.")

        in_map = dict(zip(self.graph.input_ids, input_ptrs, strict=True))
        out_map = dict(zip(self.graph.output_ids, output_ptrs, strict=True))

        for k, gk, fn in zip(self.schedule.kernels, self.generated_kernels, self._cu_funcs, strict=True):
            if k.kind == KernelKind.RESHAPE:
                # If a RESHAPE produces a final graph output directly, copy D2D into the output buffer.
                for oid in k.output_ids:
                    if oid in out_map:
                        src_ptr = self._resolve_ptr(k.input_ids[0], in_map, out_map)
                        dst_ptr = out_map[oid]
                        if src_ptr != dst_ptr:
                            self._rt.memcpy_dtod(dst_ptr, src_ptr, nbytes_f32(self.graph.nodes[oid].shape))
                continue

            assert gk is not None and fn is not None
            params = [
                ctypes.c_uint64(self._resolve_ptr(iid, in_map, out_map)) for iid in k.input_ids
            ] + [
                ctypes.c_uint64(self._resolve_ptr(oid, in_map, out_map)) for oid in k.output_ids
            ]
            self._rt.launch(fn, gk.grid, gk.block, params, shared_mem_bytes=gk.shared_mem_bytes)

    def __call__(self, *arrays: np.ndarray) -> np.ndarray | tuple[np.ndarray, ...]:
        """Run the compiled graph on NumPy float32 inputs and return NumPy float32 output(s)."""
        in_list = [np.ascontiguousarray(a, dtype=np.float32) for a in arrays]
        if self.backend == "cpu":
            outs = run_graph_cpu(self.graph, in_list)
        else:
            assert self._rt is not None
            for buf, arr in zip(self._input_bufs, in_list, strict=True):
                buf.copy_from_numpy(arr)
            self.run_device_ptrs(
                [b.ptr for b in self._input_bufs],
                [b.ptr for b in self._output_bufs],
            )
            self._rt.synchronize()
            outs = [
                buf.to_numpy(self.graph.nodes[oid].shape)
                for buf, oid in zip(self._output_bufs, self.graph.output_ids, strict=True)
            ]

        return outs[0] if len(outs) == 1 else tuple(outs)

    def benchmark_gpu_ms(self, *arrays: np.ndarray, warmup: int = 10, iters: int = 50) -> float:
        """Measure pure on-GPU kernel execution time (ms) via CUDA Events (zero H2D/D2H copy)."""
        if self._rt is None:
            raise RuntimeError("benchmark_gpu_ms requires the CUDA backend.")
        in_list = [np.ascontiguousarray(a, dtype=np.float32) for a in arrays]
        for buf, arr in zip(self._input_bufs, in_list, strict=True):
            buf.copy_from_numpy(arr)
        in_ptrs = [b.ptr for b in self._input_bufs]
        out_ptrs = [b.ptr for b in self._output_bufs]
        return self._rt.time_ms(
            lambda: self.run_device_ptrs(in_ptrs, out_ptrs),
            warmup=warmup,
            iters=iters,
        )

    def cuda_source(self) -> str:
        """Return the complete generated CUDA C source across all fused kernels."""
        chunks: list[str] = []
        for gk in self.generated_kernels:
            if gk is None:
                continue
            hdr = (
                f"// === Kernel {gk.kernel.id}: {gk.fn_name} "
                f"(grid={gk.grid}, block={gk.block}, ops={gk.kernel.op_count(self.graph)}) ==="
            )
            chunks.append(f"{hdr}\n{gk.source}")
        return "\n".join(chunks)

    def summary(self) -> str:
        parts = [
            f"CompiledGraph(backend={self.backend!r})",
            f"  Passes : {self.opt_report.summary()}",
            f"  {self.schedule.summary()}",
            f"  {self.memory_plan.summary()}",
        ]
        return "\n".join(parts)

    def to_html(self, path: str | Path, *, title: str = "loom Compiler Inspector") -> Path:
        """Export a self-contained interactive HTML compiler & CUDA codegen report."""
        from .viz import save_compiler_html

        return save_compiler_html(self, path, title=title)


def compile(
    fn: Callable[..., Any],
    input_shapes: Sequence[tuple[int, ...]],
    *,
    input_names: Sequence[str] | None = None,
    grad_argnums: Sequence[int] | None = None,
    backend: Backend = "auto",
    enable_fusion: bool = True,
    fast_math: bool = True,
) -> CompiledGraph:
    """Trace, differentiate, optimize, fuse, memory-plan, and compile `fn` to CUDA or CPU."""
    raw = trace_graph(fn, input_shapes, input_names=input_names, grad_argnums=grad_argnums)
    opt, report = optimize(raw)
    sched = fuse_graph(opt, enable_fusion=enable_fusion)
    mem = plan_memory(sched)
    return CompiledGraph(
        raw_graph=raw,
        opt_graph=opt,
        opt_report=report,
        schedule=sched,
        memory_plan=mem,
        backend=backend,
        fast_math=fast_math,
    )
