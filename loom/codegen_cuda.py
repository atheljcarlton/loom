"""Clean CUDA C code generator for fused loom kernel schedules.

Generates readable, hardware-aware CUDA C kernels compiled directly to native
SASS/PTX via NVRTC:
- `ELEMENTWISE`: vectorized `float4` (when aligned & non-broadcast) or grid-stride.
- `ROW_REDUCE`: warp-shuffle (`__shfl_down_sync`) multi-stage row super-kernels
  with thread-local register caching (`D <= 4096`) and streaming fallback (`D > 4096`).
- `MATMUL`: 64x64 register-blocked (`4x4`/thread) shared-memory tiled GEMM with
  fused `trans_a` / `trans_b` loading (zero separate transpose kernels).
- `AXIS_REDUCE`: adaptive output-parallel or warp-reduced block-parallel reduction.
- `TRANSPOSE`: general N-D permutation kernel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .fusion import KernelGroup, KernelKind
from .ir import Graph, Op, numel

_WARP_HELPERS = """\
__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffff, v, offset));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int n_warps = blockDim.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = (threadIdx.x < n_warps) ? smem[lane] : 0.0f;
    if (wid == 0) {
        out = warp_reduce_sum(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_reduce_max(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int n_warps = blockDim.x >> 5;
    v = warp_reduce_max(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = (threadIdx.x < n_warps) ? smem[lane] : -3.402823466e+38f;
    if (wid == 0) {
        out = warp_reduce_max(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    return smem[0];
}
"""


@dataclass(frozen=True)
class GeneratedKernel:
    """Generated CUDA C source and launch configuration for one [`KernelGroup`]."""

    kernel: KernelGroup
    fn_name: str
    source: str
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    shared_mem_bytes: int = 0


def _fmt_f32(val: float) -> str:
    if math.isnan(val):
        return "0.0f"
    if math.isinf(val):
        return "3.402823466e+38f" if val > 0 else "-3.402823466e+38f"
    s = f"{val:.9g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s + "f"


def _unary_expr(op: Op, a: str) -> str:
    if op == Op.NEG:
        return f"(-({a}))"
    if op == Op.EXP:
        return f"expf({a})"
    if op == Op.LOG:
        return f"logf({a})"
    if op == Op.SQRT:
        return f"sqrtf({a})"
    if op == Op.RSQRT:
        return f"rsqrtf({a})"
    if op == Op.TANH:
        return f"tanhf({a})"
    if op == Op.SIGMOID:
        return f"(1.0f / (1.0f + expf(-({a}))))"
    if op == Op.SILU:
        return f"(({a}) / (1.0f + expf(-({a}))))"
    if op == Op.RELU:
        return f"fmaxf(({a}), 0.0f)"
    if op == Op.RECIP:
        return f"(1.0f / ({a}))"
    if op == Op.ABS:
        return f"fabsf({a})"
    if op == Op.SQUARE:
        return f"(({a}) * ({a}))"
    raise NotImplementedError(f"Unsupported unary op in CUDA codegen: {op}")


def _binary_expr(op: Op, a: str, b: str) -> str:
    if op == Op.ADD:
        return f"(({a}) + ({b}))"
    if op == Op.SUB:
        return f"(({a}) - ({b}))"
    if op == Op.MUL:
        return f"(({a}) * ({b}))"
    if op == Op.DIV:
        return f"(({a}) / ({b}))"
    if op == Op.MAX2:
        return f"fmaxf(({a}), ({b}))"
    if op == Op.GT:
        return f"((({a}) > ({b})) ? 1.0f : 0.0f)"
    if op == Op.EQ:
        return f"((({a}) == ({b})) ? 1.0f : 0.0f)"
    raise NotImplementedError(f"Unsupported binary op in CUDA codegen: {op}")


def _strides(shape: tuple[int, ...]) -> list[int]:
    if not shape:
        return []
    st = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        st[i] = st[i + 1] * shape[i + 1]
    return st


def _broadcast_load_expr(ptr: str, in_shape: tuple[int, ...], out_shape: tuple[int, ...], idx_var: str) -> str:
    """Emit a fast C indexing expression reading `ptr` broadcast from `in_shape` to `out_shape`."""
    if in_shape == out_shape:
        return f"{ptr}[{idx_var}]"
    if numel(in_shape) == 1:
        return f"{ptr}[0]"

    nd = len(out_shape)
    padded_in = (1,) * (nd - len(in_shape)) + in_shape
    # Common fast path 1: trailing dimension only `[..., 1, D]` -> `[..., D]`
    if all(d == 1 for d in padded_in[:-1]) and padded_in[-1] == out_shape[-1]:
        d = out_shape[-1]
        if (d & (d - 1)) == 0:
            return f"{ptr}[{idx_var} & {d - 1}]"
        return f"{ptr}[{idx_var} % {d}]"
    # Common fast path 2: row scalar `[R, 1]` -> `[R, D]`
    if padded_in[-1] == 1 and padded_in[:-1] == out_shape[:-1]:
        d = out_shape[-1]
        return f"{ptr}[{idx_var} / {d}]"

    out_st = _strides(out_shape)
    in_st = _strides(padded_in)
    terms: list[str] = []
    for axis in range(nd):
        if padded_in[axis] == 1:
            continue
        coord = f"(({idx_var} / {out_st[axis]}) % {out_shape[axis]})" if out_st[axis] > 1 else f"({idx_var} % {out_shape[axis]})"
        terms.append(f"({coord} * {in_st[axis]})" if in_st[axis] > 1 else coord)
    offset = " + ".join(terms) if terms else "0"
    return f"{ptr}[{offset}]"


def _emit_elementwise(graph: Graph, k: KernelGroup) -> GeneratedKernel:
    n_elem = numel(k.shape)
    in_params = [f"const float* __restrict__ in{i}" for i in range(len(k.input_ids))]
    out_params = [f"float* __restrict__ out{i}" for i in range(len(k.output_ids))]
    sig_params = ", ".join(in_params + out_params)

    in_idx_map = {nid: i for i, nid in enumerate(k.input_ids)}
    internal_set = set(k.node_ids)

    all_contiguous_same = all(
        graph.nodes[nid].shape == k.shape for nid in k.input_ids
    ) and all(graph.nodes[nid].shape == k.shape for nid in k.output_ids)
    use_vec4 = all_contiguous_same and n_elem >= 256 and (n_elem % 4 == 0)

    def build_body(idx_var: str, indent: str, suffix: str = "") -> list[str]:
        lines: list[str] = []
        ref: dict[int, str] = {}
        for nid in k.input_ids:
            i = in_idx_map[nid]
            var = f"x{nid}{suffix}"
            if use_vec4:
                ref[nid] = f"in{i}_v.{suffix}"
            else:
                load_e = _broadcast_load_expr(f"in{i}", graph.nodes[nid].shape, k.shape, idx_var)
                lines.append(f"{indent}float {var} = {load_e};")
                ref[nid] = var

        def resolve(nid: int) -> str:
            if nid in ref:
                return ref[nid]
            node = graph.nodes[nid]
            if node.op == Op.CONST:
                return _fmt_f32(float(node.attr("value")))
            raise KeyError(f"Unresolved node %{nid} in elementwise kernel {k.name}")

        for nid in k.node_ids:
            node = graph.nodes[nid]
            if node.op == Op.CONST:
                ref[nid] = _fmt_f32(float(node.attr("value")))
                continue
            vname = f"v{nid}{suffix}"
            if node.op == Op.BROADCAST:
                expr = resolve(node.inputs[0])
            elif len(node.inputs) == 1:
                expr = _unary_expr(node.op, resolve(node.inputs[0]))
            elif len(node.inputs) == 2:
                expr = _binary_expr(node.op, resolve(node.inputs[0]), resolve(node.inputs[1]))
            else:
                raise NotImplementedError(f"Unexpected arity for {node.op}")
            lines.append(f"{indent}float {vname} = {expr};")
            ref[nid] = vname

        if not use_vec4:
            for oi, oid in enumerate(k.output_ids):
                lines.append(f"{indent}out{oi}[{idx_var}] = {ref[oid]};")
        return lines

    if use_vec4:
        n_vec = n_elem // 4
        block = (256, 1, 1)
        grid = ((n_vec + 255) // 256, 1, 1)
        loads = [
            f"    float4 in{i}_v = reinterpret_cast<const float4*>(in{i})[vid];"
            for i in range(len(k.input_ids))
        ]
        lane_lines: list[str] = []
        for lane in ("x", "y", "z", "w"):
            lane_lines.extend(build_body("vid", "    ", suffix=lane))
        stores = [
            f"    reinterpret_cast<float4*>(out{oi})[vid] = make_float4("
            f"v{oid}x, v{oid}y, v{oid}z, v{oid}w);"
            for oi, oid in enumerate(k.output_ids)
        ]
        body = "\n".join(loads + lane_lines + stores)
        src = (
            f'extern "C" __global__ void {k.name}({sig_params}) {{\n'
            f"    int vid = blockIdx.x * blockDim.x + threadIdx.x;\n"
            f"    if (vid >= {n_vec}) return;\n"
            f"{body}\n"
            f"}}\n"
        )
    else:
        block = (256, 1, 1)
        grid = (min(65535, max(1, (n_elem + 255) // 256)), 1, 1)
        body = "\n".join(build_body("idx", "        "))
        src = (
            f'extern "C" __global__ void {k.name}({sig_params}) {{\n'
            f"    int stride = gridDim.x * blockDim.x;\n"
            f"    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < {n_elem}; idx += stride) {{\n"
            f"{body}\n"
            f"    }}\n"
            f"}}\n"
        )
    _ = internal_set
    return GeneratedKernel(kernel=k, fn_name=k.name, source=src, grid=grid, block=block)


def _row_storage_kind(shape: tuple[int, ...], rows: int, cols: int) -> str:
    """Classify how a tensor maps inside a `[rows, cols]` row kernel."""
    if shape == () or numel(shape) == 1:
        return "scalar"
    if len(shape) == 1:
        return "col_vec" if shape[0] == cols else "row_scalar"
    outer = math.prod(shape[:-1])
    last = shape[-1]
    if outer == rows and last == cols:
        return "row_vec"
    if outer == rows and last == 1:
        return "row_scalar"
    if outer == 1 and last == cols:
        return "col_vec"
    return "scalar"


def _choose_row_block(cols: int) -> int:
    if cols <= 64:
        return 64
    if cols <= 128:
        return 128
    return 256


def _emit_row_reduce_cached(graph: Graph, k: KernelGroup, block_size: int) -> GeneratedKernel:
    """Register-cached multi-stage row kernel: loads each input row from HBM ONCE."""
    rows, cols = k.rows, k.cols
    items = (cols + block_size - 1) // block_size

    in_params = [f"const float* __restrict__ in{i}" for i in range(len(k.input_ids))]
    out_params = [f"float* __restrict__ out{i}" for i in range(len(k.output_ids))]
    sig_params = ", ".join(in_params + out_params)

    lines: list[str] = [
        "    __shared__ float smem[32];",
        "    int row = blockIdx.x;",
        "    int tid = threadIdx.x;",
    ]

    # Map node_id -> (var_name, is_vec_array)
    ref: dict[int, tuple[str, bool]] = {}

    # 1. Load external inputs into thread-local registers once.
    for i, nid in enumerate(k.input_ids):
        kind = _row_storage_kind(graph.nodes[nid].shape, rows, cols)
        vname = f"x{nid}"
        if kind == "row_vec":
            lines.append(f"    float {vname}[{items}];")
            lines.append("    #pragma unroll")
            lines.append(f"    for (int it = 0; it < {items}; ++it) {{")
            lines.append(f"        int c = tid + it * {block_size};")
            lines.append(f"        {vname}[it] = (c < {cols}) ? in{i}[row * {cols} + c] : 0.0f;")
            lines.append("    }")
            ref[nid] = (vname, True)
        elif kind == "col_vec":
            lines.append(f"    float {vname}[{items}];")
            lines.append("    #pragma unroll")
            lines.append(f"    for (int it = 0; it < {items}; ++it) {{")
            lines.append(f"        int c = tid + it * {block_size};")
            lines.append(f"        {vname}[it] = (c < {cols}) ? in{i}[c] : 0.0f;")
            lines.append("    }")
            ref[nid] = (vname, True)
        elif kind == "row_scalar":
            lines.append(f"    float {vname} = in{i}[row];")
            ref[nid] = (vname, False)
        else:
            lines.append(f"    float {vname} = in{i}[0];")
            ref[nid] = (vname, False)

    def operand_expr(nid: int, it_var: str | None) -> str:
        if nid in ref:
            vn, is_vec = ref[nid]
            return f"{vn}[{it_var}]" if (is_vec and it_var is not None) else vn
        node = graph.nodes[nid]
        if node.op == Op.CONST:
            return _fmt_f32(float(node.attr("value")))
        raise KeyError(f"Unresolved node %{nid} in row kernel {k.name}")

    # 2. Emit every internal SSA node in topological order.
    for nid in k.node_ids:
        node = graph.nodes[nid]
        if node.op == Op.CONST:
            ref[nid] = (_fmt_f32(float(node.attr("value"))), False)
            continue

        vname = f"v{nid}"
        if node.op in (Op.SUM, Op.MAX):
            src_id = node.inputs[0]
            init_val = "0.0f" if node.op == Op.SUM else "-3.402823466e+38f"
            acc_var = f"acc_{nid}"
            lines.append(f"    float {acc_var} = {init_val};")
            lines.append("    #pragma unroll")
            lines.append(f"    for (int it = 0; it < {items}; ++it) {{")
            lines.append(f"        int c = tid + it * {block_size};")
            src_e = operand_expr(src_id, "it")
            if node.op == Op.SUM:
                lines.append(f"        if (c < {cols}) {acc_var} += {src_e};")
            else:
                lines.append(f"        if (c < {cols}) {acc_var} = fmaxf({acc_var}, {src_e});")
            lines.append("    }")
            red_fn = "block_reduce_sum" if node.op == Op.SUM else "block_reduce_max"
            lines.append(f"    float {vname} = {red_fn}({acc_var}, smem);")
            ref[nid] = (vname, False)
            continue

        out_kind = _row_storage_kind(node.shape, rows, cols)
        if out_kind in ("row_vec", "col_vec"):
            lines.append(f"    float {vname}[{items}];")
            lines.append("    #pragma unroll")
            lines.append(f"    for (int it = 0; it < {items}; ++it) {{")
            if node.op == Op.BROADCAST:
                expr = operand_expr(node.inputs[0], "it")
            elif len(node.inputs) == 1:
                expr = _unary_expr(node.op, operand_expr(node.inputs[0], "it"))
            else:
                expr = _binary_expr(
                    node.op, operand_expr(node.inputs[0], "it"), operand_expr(node.inputs[1], "it")
                )
            lines.append(f"        {vname}[it] = {expr};")
            lines.append("    }")
            ref[nid] = (vname, True)
        else:
            if node.op == Op.BROADCAST:
                expr = operand_expr(node.inputs[0], None)
            elif len(node.inputs) == 1:
                expr = _unary_expr(node.op, operand_expr(node.inputs[0], None))
            else:
                expr = _binary_expr(
                    node.op, operand_expr(node.inputs[0], None), operand_expr(node.inputs[1], None)
                )
            lines.append(f"    float {vname} = {expr};")
            ref[nid] = (vname, False)

    # 3. Store kernel outputs.
    for oi, oid in enumerate(k.output_ids):
        vn, is_vec = ref[oid]
        if is_vec:
            lines.append("    #pragma unroll")
            lines.append(f"    for (int it = 0; it < {items}; ++it) {{")
            lines.append(f"        int c = tid + it * {block_size};")
            lines.append(f"        if (c < {cols}) out{oi}[row * {cols} + c] = {vn}[it];")
            lines.append("    }")
        else:
            lines.append(f"    if (tid == 0) out{oi}[row] = {vn};")

    src = (
        f"{_WARP_HELPERS}\n"
        f'extern "C" __global__ void {k.name}({sig_params}) {{\n'
        + "\n".join(lines)
        + "\n}\n"
    )
    return GeneratedKernel(
        kernel=k,
        fn_name=k.name,
        source=src,
        grid=(rows, 1, 1),
        block=(block_size, 1, 1),
    )


def _emit_row_reduce_streaming(graph: Graph, k: KernelGroup, block_size: int) -> GeneratedKernel:
    """Streaming multi-pass row kernel for large widths `D > 4096` (zero register spill)."""
    rows, cols = k.rows, k.cols
    in_params = [f"const float* __restrict__ in{i}" for i in range(len(k.input_ids))]
    out_params = [f"float* __restrict__ out{i}" for i in range(len(k.output_ids))]
    sig_params = ", ".join(in_params + out_params)

    in_idx_map = {nid: i for i, nid in enumerate(k.input_ids)}
    internal_set = set(k.node_ids)

    lines: list[str] = [
        "    __shared__ float smem[32];",
        "    int row = blockIdx.x;",
        "    int tid = threadIdx.x;",
    ]

    # Track row-scalar values computed across stages (persisted in registers).
    scalar_ref: dict[int, str] = {}
    for i, nid in enumerate(k.input_ids):
        kind = _row_storage_kind(graph.nodes[nid].shape, rows, cols)
        if kind == "row_scalar":
            lines.append(f"    float s{nid} = in{i}[row];")
            scalar_ref[nid] = f"s{nid}"
        elif kind == "scalar":
            lines.append(f"    float s{nid} = in{i}[0];")
            scalar_ref[nid] = f"s{nid}"

    def emit_col_eval(target_ids: list[int], indent: str) -> tuple[list[str], dict[int, str]]:
        """Emit expressions needed to evaluate `target_ids` at column `c`."""
        needed: set[int] = set()
        stack = list(target_ids)
        while stack:
            cur = stack.pop()
            if cur in needed or cur in scalar_ref:
                continue
            needed.add(cur)
            if cur in internal_set:
                node = graph.nodes[cur]
                if node.op not in (Op.SUM, Op.MAX, Op.CONST):
                    for inp in node.inputs:
                        stack.append(inp)

        local_ref: dict[int, str] = dict(scalar_ref)
        out_lines: list[str] = []

        for nid in sorted(needed):
            node = graph.nodes[nid]
            if nid in in_idx_map:
                i = in_idx_map[nid]
                kind = _row_storage_kind(node.shape, rows, cols)
                if kind == "row_vec":
                    out_lines.append(f"{indent}float c{nid} = in{i}[row * {cols} + c];")
                    local_ref[nid] = f"c{nid}"
                elif kind == "col_vec":
                    out_lines.append(f"{indent}float c{nid} = in{i}[c];")
                    local_ref[nid] = f"c{nid}"
            elif node.op == Op.CONST:
                local_ref[nid] = _fmt_f32(float(node.attr("value")))
            else:
                vname = f"c{nid}"
                if node.op == Op.BROADCAST:
                    e = local_ref[node.inputs[0]]
                elif len(node.inputs) == 1:
                    e = _unary_expr(node.op, local_ref[node.inputs[0]])
                else:
                    e = _binary_expr(node.op, local_ref[node.inputs[0]], local_ref[node.inputs[1]])
                out_lines.append(f"{indent}float {vname} = {e};")
                local_ref[nid] = vname

        return out_lines, local_ref

    # Execute every reduction & row-scalar node sequentially in topological order.
    for nid in k.node_ids:
        node = graph.nodes[nid]
        if node.op == Op.CONST:
            scalar_ref[nid] = _fmt_f32(float(node.attr("value")))
            continue
        if node.op in (Op.SUM, Op.MAX):
            init_val = "0.0f" if node.op == Op.SUM else "-3.402823466e+38f"
            acc = f"acc_{nid}"
            eval_lines, lref = emit_col_eval([node.inputs[0]], "        ")
            lines.append(f"    float {acc} = {init_val};")
            lines.append(f"    for (int c = tid; c < {cols}; c += {block_size}) {{")
            lines.extend(eval_lines)
            if node.op == Op.SUM:
                lines.append(f"        {acc} += {lref[node.inputs[0]]};")
            else:
                lines.append(f"        {acc} = fmaxf({acc}, {lref[node.inputs[0]]});")
            lines.append("    }")
            red_fn = "block_reduce_sum" if node.op == Op.SUM else "block_reduce_max"
            lines.append(f"    float s{nid} = {red_fn}({acc}, smem);")
            scalar_ref[nid] = f"s{nid}"
        elif _row_storage_kind(node.shape, rows, cols) in ("row_scalar", "scalar"):
            if node.op == Op.BROADCAST:
                e = scalar_ref[node.inputs[0]]
            elif len(node.inputs) == 1:
                e = _unary_expr(node.op, scalar_ref[node.inputs[0]])
            else:
                e = _binary_expr(node.op, scalar_ref[node.inputs[0]], scalar_ref[node.inputs[1]])
            lines.append(f"    float s{nid} = {e};")
            scalar_ref[nid] = f"s{nid}"

    # Write row-vector outputs in one final streaming pass; scalar outputs by thread 0.
    vec_outputs = [
        (oi, oid)
        for oi, oid in enumerate(k.output_ids)
        if _row_storage_kind(graph.nodes[oid].shape, rows, cols) in ("row_vec", "col_vec")
    ]
    for oi, oid in enumerate(k.output_ids):
        if oid in scalar_ref:
            lines.append(f"    if (tid == 0) out{oi}[row] = {scalar_ref[oid]};")

    if vec_outputs:
        eval_lines, lref = emit_col_eval([oid for _, oid in vec_outputs], "        ")
        lines.append(f"    for (int c = tid; c < {cols}; c += {block_size}) {{")
        lines.extend(eval_lines)
        for oi, oid in vec_outputs:
            lines.append(f"        out{oi}[row * {cols} + c] = {lref[oid]};")
        lines.append("    }")

    src = (
        f"{_WARP_HELPERS}\n"
        f'extern "C" __global__ void {k.name}({sig_params}) {{\n'
        + "\n".join(lines)
        + "\n}\n"
    )
    return GeneratedKernel(
        kernel=k,
        fn_name=k.name,
        source=src,
        grid=(rows, 1, 1),
        block=(block_size, 1, 1),
    )


def _emit_row_reduce(graph: Graph, k: KernelGroup) -> GeneratedKernel:
    block_size = _choose_row_block(k.cols)
    items = (k.cols + block_size - 1) // block_size
    if items <= 16:
        return _emit_row_reduce_cached(graph, k, block_size)
    return _emit_row_reduce_streaming(graph, k, block_size)


def _emit_matmul(graph: Graph, k: KernelGroup) -> GeneratedKernel:
    """Emit a 64x64 register-blocked (4x4/thread) shared-memory tiled CUDA GEMM."""
    node = graph.nodes[k.node_ids[0]]
    a_shape = graph.nodes[node.inputs[0]].shape
    b_shape = graph.nodes[node.inputs[1]].shape
    c_shape = node.shape
    ta = bool(node.attr("trans_a", False))
    tb = bool(node.attr("trans_b", False))

    m, n = c_shape[-2], c_shape[-1]
    k_dim = a_shape[-2] if ta else a_shape[-1]
    batch_c = math.prod(c_shape[:-2]) if len(c_shape) > 2 else 1
    batch_a = math.prod(a_shape[:-2]) if len(a_shape) > 2 else 1
    batch_b = math.prod(b_shape[:-2]) if len(b_shape) > 2 else 1

    stride_a = a_shape[-2] * a_shape[-1]
    stride_b = b_shape[-2] * b_shape[-1]
    stride_c = m * n

    # Exact element fetch respecting transpose flags.
    a_load = (
        f"A_b[kk * {m} + row]" if ta else f"A_b[row * {k_dim} + kk]"
    )
    b_load = (
        f"B_b[col * {k_dim} + kk]" if tb else f"B_b[kk * {n} + col]"
    )

    # BM=64, BN=64, BK=16 with 16x16=256 threads (each thread computes a 4x4 micro-tile).
    src = f"""\
extern "C" __global__ void {k.name}(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C
) {{
    constexpr int M = {m}, N = {n}, K = {k_dim};
    constexpr int BM = 64, BN = 64, BK = 16;
    __shared__ float As[BK][BM + 1];
    __shared__ float Bs[BK][BN + 1];

    int batch = blockIdx.z;
    const float* A_b = A + (batch % {batch_a}) * {stride_a};
    const float* B_b = B + (batch % {batch_b}) * {stride_b};
    float* C_b = C + batch * {stride_c};

    int tx = threadIdx.x;  // 0..15
    int ty = threadIdx.y;  // 0..15
    int tid = ty * 16 + tx;
    int block_row = blockIdx.y * BM;
    int block_col = blockIdx.x * BN;

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {{
        // Cooperative load of 64x16 A tile (4 elements per thread)
        #pragma unroll
        for (int step = 0; step < 4; ++step) {{
            int flat = tid + step * 256;
            int r_loc = flat >> 4;   // 0..63
            int k_loc = flat & 15;   // 0..15
            int row = block_row + r_loc;
            int kk = k0 + k_loc;
            As[k_loc][r_loc] = (row < M && kk < K) ? ({a_load}) : 0.0f;
        }}
        // Cooperative load of 16x64 B tile (4 elements per thread)
        #pragma unroll
        for (int step = 0; step < 4; ++step) {{
            int flat = tid + step * 256;
            int k_loc = flat >> 6;   // 0..15
            int c_loc = flat & 63;   // 0..63
            int kk = k0 + k_loc;
            int col = block_col + c_loc;
            Bs[k_loc][c_loc] = (kk < K && col < N) ? ({b_load}) : 0.0f;
        }}
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {{
            float a_reg[4], b_reg[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) a_reg[i] = As[kk][ty * 4 + i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) b_reg[j] = Bs[kk][tx * 4 + j];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = fmaf(a_reg[i], b_reg[j], acc[i][j]);
        }}
        __syncthreads();
    }}

    #pragma unroll
    for (int i = 0; i < 4; ++i) {{
        int r = block_row + ty * 4 + i;
        if (r < M) {{
            #pragma unroll
            for (int j = 0; j < 4; ++j) {{
                int c = block_col + tx * 4 + j;
                if (c < N) C_b[r * N + c] = acc[i][j];
            }}
        }}
    }}
}}
"""
    grid = ((n + 63) // 64, (m + 63) // 64, batch_c)
    block = (16, 16, 1)
    return GeneratedKernel(kernel=k, fn_name=k.name, source=src, grid=grid, block=block)


def _emit_axis_reduce(graph: Graph, k: KernelGroup) -> GeneratedKernel:
    """General reduction along any axis `[outer, reduce_dim, inner] -> [outer, 1, inner]`."""
    node = graph.nodes[k.node_ids[0]]
    in_shape = graph.nodes[node.inputs[0]].shape
    axis = int(node.attr("axis"))
    outer = math.prod(in_shape[:axis]) if axis > 0 else 1
    red_dim = in_shape[axis]
    inner = math.prod(in_shape[axis + 1 :]) if axis + 1 < len(in_shape) else 1
    n_out = outer * inner

    init_val = "0.0f" if node.op == Op.SUM else "-3.402823466e+38f"
    comb = "acc += val;" if node.op == Op.SUM else "acc = fmaxf(acc, val);"
    red_fn = "block_reduce_sum" if node.op == Op.SUM else "block_reduce_max"

    # Use block-parallel reduction along `red_dim` when output count is small (e.g. scalar loss or [1, D] grad).
    if red_dim >= 64 and n_out <= 4096:
        block_size = 256
        src = f"""\
{_WARP_HELPERS}
extern "C" __global__ void {k.name}(const float* __restrict__ in0, float* __restrict__ out0) {{
    __shared__ float smem[32];
    int out_idx = blockIdx.x;
    int o = out_idx / {inner};
    int inn = out_idx % {inner};
    int base = o * {red_dim * inner} + inn;
    float acc = {init_val};
    for (int r = threadIdx.x; r < {red_dim}; r += {block_size}) {{
        float val = in0[base + r * {inner}];
        {comb}
    }}
    float res = {red_fn}(acc, smem);
    if (threadIdx.x == 0) out0[out_idx] = res;
}}
"""
        return GeneratedKernel(kernel=k, fn_name=k.name, source=src, grid=(n_out, 1, 1), block=(block_size, 1, 1))

    block = (256, 1, 1)
    grid = ((n_out + 255) // 256, 1, 1)
    src = f"""\
extern "C" __global__ void {k.name}(const float* __restrict__ in0, float* __restrict__ out0) {{
    int out_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (out_idx >= {n_out}) return;
    int o = out_idx / {inner};
    int inn = out_idx % {inner};
    int base = o * {red_dim * inner} + inn;
    float acc = {init_val};
    for (int r = 0; r < {red_dim}; ++r) {{
        float val = in0[base + r * {inner}];
        {comb}
    }}
    out0[out_idx] = acc;
}}
"""
    return GeneratedKernel(kernel=k, fn_name=k.name, source=src, grid=grid, block=block)


def _emit_transpose(graph: Graph, k: KernelGroup) -> GeneratedKernel:
    node = graph.nodes[k.node_ids[0]]
    in_shape = graph.nodes[node.inputs[0]].shape
    out_shape = node.shape
    axes = tuple(node.attr("axes"))
    n_elem = numel(out_shape)
    in_st = _strides(in_shape)
    out_st = _strides(out_shape)

    terms: list[str] = []
    for out_ax, in_ax in enumerate(axes):
        coord = (
            f"((idx / {out_st[out_ax]}) % {out_shape[out_ax]})"
            if out_st[out_ax] > 1
            else f"(idx % {out_shape[out_ax]})"
        )
        terms.append(f"({coord} * {in_st[in_ax]})" if in_st[in_ax] > 1 else coord)
    src_idx = " + ".join(terms) if terms else "0"

    block = (256, 1, 1)
    grid = ((n_elem + 255) // 256, 1, 1)
    src = f"""\
extern "C" __global__ void {k.name}(const float* __restrict__ in0, float* __restrict__ out0) {{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= {n_elem}) return;
    out0[idx] = in0[{src_idx}];
}}
"""
    return GeneratedKernel(kernel=k, fn_name=k.name, source=src, grid=grid, block=block)


def generate_cuda_kernel(graph: Graph, k: KernelGroup) -> GeneratedKernel | None:
    """Emit CUDA C source + launch config for `k` (returns `None` for zero-copy `RESHAPE`)."""
    if k.kind == KernelKind.RESHAPE:
        return None
    if k.kind == KernelKind.ELEMENTWISE:
        return _emit_elementwise(graph, k)
    if k.kind == KernelKind.ROW_REDUCE:
        return _emit_row_reduce(graph, k)
    if k.kind == KernelKind.MATMUL:
        return _emit_matmul(graph, k)
    if k.kind == KernelKind.AXIS_REDUCE:
        return _emit_axis_reduce(graph, k)
    if k.kind == KernelKind.TRANSPOSE:
        return _emit_transpose(graph, k)
    raise NotImplementedError(f"Unsupported kernel kind: {k.kind}")
