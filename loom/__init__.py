"""loom: differentiable tensor compiler with automatic kernel fusion and NVRTC CUDA codegen."""

from .codegen_cuda import GeneratedKernel
from .compiler import CompiledGraph, compile
from .fusion import KernelGroup, KernelKind, Schedule, fuse_graph
from .ir import Graph, Node, Op
from .memory import MemoryPlan, TensorLifetime, plan_memory
from .passes import OptimizationReport, optimize
from .runtime_cuda import (
    CudaError,
    CudaRuntime,
    DeviceBuffer,
    DeviceInfo,
    cuda_available,
    get_cuda_runtime,
)
from .tensor import (
    Tensor,
    cross_entropy,
    gelu,
    layernorm,
    linear,
    log_softmax,
    rmsnorm,
    softmax,
    swiglu,
    symbolic_grad,
    trace_graph,
)
from .viz import plot_fusion_benchmarks, plot_memory_plan, save_compiler_html

__version__ = "0.1.0"

__all__ = [
    "CompiledGraph",
    "CudaError",
    "CudaRuntime",
    "DeviceBuffer",
    "DeviceInfo",
    "GeneratedKernel",
    "Graph",
    "KernelGroup",
    "KernelKind",
    "MemoryPlan",
    "Node",
    "Op",
    "OptimizationReport",
    "Schedule",
    "Tensor",
    "TensorLifetime",
    "__version__",
    "compile",
    "cross_entropy",
    "cuda_available",
    "fuse_graph",
    "gelu",
    "get_cuda_runtime",
    "layernorm",
    "linear",
    "log_softmax",
    "optimize",
    "plan_memory",
    "plot_fusion_benchmarks",
    "plot_memory_plan",
    "rmsnorm",
    "save_compiler_html",
    "softmax",
    "swiglu",
    "symbolic_grad",
    "trace_graph",
]
