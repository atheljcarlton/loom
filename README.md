<div align="center">
  <img src="assets/loom_logo.png" width="230" alt="A small pixel spider perched on a wooden loom weaving four colorful tensor threads into one glowing mint beam">
  <h1>loom</h1>
  <p>A differentiable tensor compiler with automatic kernel fusion, liveness memory planning, and live NVRTC CUDA codegen.</p>
  <p><a href="#install">Install</a> &nbsp;·&nbsp; <a href="#what-it-generates">Generated CUDA</a> &nbsp;·&nbsp; <a href="#benchmarks">Benchmarks</a> &nbsp;·&nbsp; <a href="#memory-planning-and-training">Memory &amp; training</a> &nbsp;·&nbsp; <a href="loom/">Read the compiler</a></p>
</div>

**Why does eager `layernorm` take 4.1 ms when the math fits in 553 µs?** On a `[16384, 1024]` float32 tensor (67.1 MB), running mean, subtraction, squaring, variance, rsqrt, scale, and shift as separate kernels reads and writes GDDR7 over a dozen times. `loom` traces Python tensor expressions and reverse-mode gradients into a single typed SSA graph, simplifies and deduplicates the IR, fuses multi-stage elementwise and row-reduction subgraphs into single kernels, reuses VRAM across non-overlapping lifetimes, and compiles straight to native GPU machine code via `NVRTC` (`sm_120` SASS CUBIN / PTX) over stdlib `ctypes`.

Core `loom` depends only on `numpy` (no PyTorch or CUDA build extensions). A NumPy CPU interpreter runs the same compiled graphs for portability and CI.

![loom auto-fused NVRTC CUDA kernels vs eager PyTorch on NVIDIA RTX 5050](assets/fusion_benchmark.png)

## What it generates

Write RMSNorm in plain Python:

```python
import loom

compiled = loom.compile(loom.rmsnorm, [(16384, 1024), (1024,)], backend="cuda")
print(compiled.cuda_source())
```

`loom` lowers the 7 ops (`square -> sum -> mul -> add -> rsqrt -> mul -> mul`) into one register-cached warp-shuffle CUDA kernel that loads each input row from DRAM once:

```cuda
extern "C" __global__ void k0_row_reduce(
    const float* __restrict__ in0,
    const float* __restrict__ in1,
    float* __restrict__ out0
) {
    __shared__ float smem[32];
    int row = blockIdx.x, tid = threadIdx.x;
    float x0[4], x1[4];
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int c = tid + it * 256;
        x0[it] = (c < 1024) ? in0[row * 1024 + c] : 0.0f;
        x1[it] = (c < 1024) ? in1[c] : 0.0f;
    }
    float acc_3 = 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int c = tid + it * 256;
        if (c < 1024) acc_3 += x0[it] * x0[it];
    }
    float v8 = rsqrtf(block_reduce_sum(acc_3, smem) * 0.0009765625f + 1e-05f);
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int c = tid + it * 256;
        if (c < 1024) out0[row * 1024 + c] = x1[it] * (x0[it] * v8);
    }
}
```

The same general fusion rule handles **multi-reduction** chains (LayerNorm's mean followed by variance, Softmax's max followed by sum, LogSoftmax + CrossEntropy, and Residual Add + RMSNorm) without hardcoded pattern templates, switches to a streaming loop when row width $D > 4096$, vectorizes aligned elementwise kernels with `float4`, and lowers `matmul` (with folded transpose flags from backward passes) to a 64×64 register-blocked (`4×4`/thread) shared-memory tiled GEMM.

## Benchmarks

Measured with [benchmarks/bench_vs_pytorch.py](benchmarks/bench_vs_pytorch.py) via hardware CUDA Events on an **NVIDIA GeForce RTX 5050 Laptop GPU** (`sm_120`, 20 SMs, 384 GB/s spec peak) at `[16384, 1024]` float32 (67.1 MB per tensor, exceeding L2 cache so traffic hits GDDR7):

| Op | Ops → Kernels | Eager PyTorch | `loom` Unfused | `loom` Auto-Fused | Speedup | Bandwidth | Max $\|\Delta\|$ vs PyTorch |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RMSNorm | `7 -> 1` | 2,562 µs | 2,662 µs | **714 µs** | **3.59×** | 188 GB/s | `1.91e-06` |
| LayerNorm | `11 -> 1` | 4,103 µs | 3,527 µs | **553 µs** | **7.42×** | 243 GB/s | `1.91e-06` |
| Softmax | `5 -> 1` | 3,612 µs | 2,301 µs | **532 µs** | **6.79×** | 252 GB/s | `7.45e-09` |
| LogSoftmax | `6 -> 1` | 2,996 µs | 2,286 µs | **554 µs** | **5.40×** | 242 GB/s | `9.54e-07` |
| SwiGLU | `2 -> 1` | 1,347 µs | 1,327 µs | **783 µs** | **1.72×** | 257 GB/s | `1.91e-06` |
| GELU (tanh) | `9 -> 1` | 5,846 µs | 5,559 µs | **545 µs** | **10.72×** | 246 GB/s | `5.61e-06` |

## Memory planning and training

Because `symbolic_grad` appends reverse-mode gradient nodes directly into the same SSA graph, forward and backward are optimized, fused, and memory-planned together. In [examples/01_train_transformer_block_cuda.py](examples/01_train_transformer_block_cuda.py), a 2-block Residual RMSNorm + SwiGLU classifier compiles cleanly without PyTorch:

- **IR passes:** 148 → 113 ops (constant folding, algebraic strength reduction, CSE, DCE).
- **Fusion:** 109 naive ops → **40 fused CUDA kernels** (automatically fusing Block 1's residual add directly into Block 2's RMSNorm, and fusing RMSNorm backward + residual gradient add into one row kernel), cutting HBM traffic 1.71×.
- **Liveness pool:** **41 intermediate tensors → 20 pooled VRAM slots** (2.97 MB → 1.65 MB, **44.5% VRAM saved**).
- **End-to-end CUDA training:** 160 steps in **359.8 ms** (loss `3.8179 -> 0.0008`, accuracy `9.8% -> 100.0%`).

![Static liveness analysis and VRAM pool reuse across forward and backward kernels](assets/memory_plan_demo.png)

`compiled.to_html("outputs/inspector.html")` exports a self-contained HTML report with tabs for the fused schedule, generated CUDA C source, VRAM liveness timeline, and before/after SSA IR.

## Install

Requires Python 3.10+ and NumPy. GPU execution uses any installed NVIDIA driver (`nvcuda` / `libcuda`) and `NVRTC` (`nvrtc64_*.dll` / `libnvrtc.so`); machines without a GPU automatically use the CPU backend.

```bash
git clone https://github.com/atheljcarlton/loom.git
cd loom

# Core compiler (NumPy only)
uv pip install -e .

# With PyTorch oracle, matplotlib, pytest, and ruff
uv pip install -e ".[dev]"
```

## Layout & tests

```
loom/
├── ir.py            # Typed SSA Op/Node/Graph, broadcast & matmul shape inference
├── passes.py        # Constant folding, algebraic simplification, transpose absorption, CSE, DCE
├── tensor.py        # Lazy Tensor, symbolic reverse-mode autograd, Transformer ops
├── fusion.py        # Convex acyclic multi-stage row-reduce and elementwise kernel fusion
├── memory.py        # Zero-copy reshape aliasing, liveness intervals, best-fit VRAM pool
├── codegen_cuda.py  # Warp-shuffle row kernels, float4 elementwise, 64x64 tiled GEMM
├── runtime_cuda.py  # Direct ctypes CUDA Driver API + NVRTC CUBIN/PTX compiler & CUDA Events
├── runtime_cpu.py   # Pure-NumPy CPU reference interpreter
├── compiler.py      # End-to-end compile() driver and CompiledGraph runtime
└── viz.py           # Self-contained HTML Compiler Inspector & matplotlib charts
```

Run tests and linter:

```bash
ruff check loom tests examples benchmarks
pytest -v
```

Tests verify algebraic/CSE/DCE rewrites, single-kernel fusion of RMSNorm/LayerNorm/Softmax/SwiGLU/GELU, forward-only (>60%) and forward+backward (>15%) VRAM pool reuse, wide streaming Softmax ($D = 5000$), and forward + all-parameter gradient agreement against PyTorch autograd on both CPU and live NVRTC CUDA across non-tile-aligned shapes (`B=37, D=96, H=192, C=19`).

## References

- Frostig, Johnson & Leary (2018), *Compiling machine learning programs via high-level tracing* (JAX / XLA).
- Tillet, Kung & Cox (2019), *Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations*.
- Hsu et al. (2024), *Liger Kernel: Efficient Triton Kernels for LLM Training*.
- George Hotz et al., *tinygrad*.
