"""Automatic producer-consumer kernel fusion with guaranteed acyclicity.

Partitions an optimized SSA [`Graph`] into fused [`KernelGroup`]s:
- `ROW_REDUCE`: multi-stage row kernels fusing arbitrary chains of
  elementwise ops and sequential last-axis reductions (`SUM` / `MAX`) into
  one single CUDA kernel (automatically fusing RMSNorm, LayerNorm, Softmax,
  LogSoftmax, CrossEntropy, and their backward passes).
- `ELEMENTWISE`: arbitrary DAGs of unary, binary, and broadcast ops sharing
  a common output grid (SwiGLU, GELU, bias+act, fused updates).
- `MATMUL`: shared-memory tiled GEMM with fused transpose flags.
- `AXIS_REDUCE`: general non-last-axis reductions (e.g. batch bias/weight grads).
- `TRANSPOSE` / `RESHAPE`: layout ops (`RESHAPE` executes as a zero-copy alias).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import Enum

from .ir import ELEMENTWISE_OPS, REDUCE_OPS, Graph, Node, Op, nbytes_f32


class KernelKind(str, Enum):
    ELEMENTWISE = "elementwise"
    ROW_REDUCE = "row_reduce"
    AXIS_REDUCE = "axis_reduce"
    MATMUL = "matmul"
    TRANSPOSE = "transpose"
    RESHAPE = "reshape"


@dataclass
class KernelGroup:
    """One fused executable kernel within a [`Schedule`]."""

    id: int
    kind: KernelKind
    name: str
    node_ids: tuple[int, ...]
    input_ids: tuple[int, ...]
    output_ids: tuple[int, ...]
    shape: tuple[int, ...]
    rows: int = 0
    cols: int = 0

    def op_count(self, graph: Graph) -> int:
        return sum(
            1
            for nid in self.node_ids
            if graph.nodes[nid].op not in (Op.INPUT, Op.CONST)
        )


@dataclass
class Schedule:
    """Topologically ordered sequence of fused kernels for an SSA [`Graph`]."""

    graph: Graph
    kernels: list[KernelGroup]
    naive_kernel_count: int
    naive_hbm_bytes: int
    fused_hbm_bytes: int

    @property
    def fused_kernel_count(self) -> int:
        return sum(1 for k in self.kernels if k.kind != KernelKind.RESHAPE)

    @property
    def traffic_reduction(self) -> float:
        if self.fused_hbm_bytes == 0:
            return 1.0
        return self.naive_hbm_bytes / self.fused_hbm_bytes

    def summary(self) -> str:
        lines = [
            f"Schedule: {self.naive_kernel_count} naive ops -> {self.fused_kernel_count} fused kernels "
            f"| HBM traffic: {self.naive_hbm_bytes / 1e6:.2f} MB -> {self.fused_hbm_bytes / 1e6:.2f} MB "
            f"({self.traffic_reduction:.2f}x reduction)",
        ]
        for k in self.kernels:
            ops = [self.graph.nodes[nid].op.value for nid in k.node_ids if self.graph.nodes[nid].op != Op.CONST]
            op_preview = " -> ".join(ops[:6]) + (" -> ..." if len(ops) > 6 else "")
            lines.append(
                f"  K{k.id:<2d} [{k.kind.value:<11}] {k.name:<22} "
                f"in={len(k.input_ids)} out={len(k.output_ids)} shape={list(k.shape)} ({op_preview})"
            )
        return "\n".join(lines)


def _is_row_reduce(graph: Graph, node: Node) -> tuple[int, int] | None:
    """Return `(rows, cols)` if `node` is a last-axis reduction over width > 1."""
    if node.op not in REDUCE_OPS:
        return None
    inp_shape = graph.nodes[node.inputs[0]].shape
    if len(inp_shape) == 0:
        return None
    axis = int(node.attr("axis"))
    if axis == len(inp_shape) - 1 and inp_shape[-1] > 1:
        rows = math.prod(inp_shape[:-1]) if len(inp_shape) > 1 else 1
        cols = inp_shape[-1]
        return rows, cols
    return None


def _shape_compat_with_row_domain(shape: tuple[int, ...], rows: int, cols: int) -> bool:
    """Check if `shape` can be indexed cleanly inside a `[rows, cols]` row kernel."""
    if shape == ():
        return True
    if len(shape) == 1:
        return shape[0] in (1, cols) or (rows == 1 and shape[0] == cols)
    outer = math.prod(shape[:-1])
    last = shape[-1]
    # Full row `[R, D]`, scalar-per-row `[R, 1]`, or broadcastable per-column `[1, D]`
    if outer == rows and last in (cols, 1):
        return True
    if outer == 1 and last in (cols, 1):
        return True
    return False


def _node_fits_row_group(graph: Graph, node: Node, rows: int, cols: int) -> bool:
    """True iff `node` can execute inside a multi-stage `(rows, cols)` row kernel."""
    rr = _is_row_reduce(graph, node)
    if rr is not None:
        return rr == (rows, cols)
    if node.op not in ELEMENTWISE_OPS:
        return False
    # Output must have outer == rows and last in (cols, 1) (not scalar-only).
    if len(node.shape) == 0:
        return False
    if len(node.shape) == 1:
        if not (rows == 1 and node.shape[0] in (cols, 1)):
            return False
    else:
        outer = math.prod(node.shape[:-1])
        if outer != rows or node.shape[-1] not in (cols, 1):
            return False
    # Every operand must also be cleanly indexable in the `(rows, cols)` row kernel.
    return all(_shape_compat_with_row_domain(graph.nodes[i].shape, rows, cols) for i in node.inputs)


def _node_fits_elementwise_group(graph: Graph, node: Node, target_shape: tuple[int, ...]) -> bool:
    if node.op not in ELEMENTWISE_OPS or node.op == Op.CONST:
        return False
    return node.shape == target_shape


class _GroupDAG:
    """Tracks groups and enforces strict quotient-graph acyclicity during merging."""

    def __init__(self, graph: Graph) -> None:
        self.graph = graph
        self.compute_ids: list[int] = [
            n.id for n in graph.nodes if n.op not in (Op.INPUT, Op.CONST)
        ]
        # Each compute node starts in its own singleton group keyed by its node ID.
        self.node_to_gid: dict[int, int] = {nid: nid for nid in self.compute_ids}
        self.members: dict[int, set[int]] = {nid: {nid} for nid in self.compute_ids}
        self.kind: dict[int, KernelKind] = {}
        self.domain: dict[int, tuple[int, int]] = {}  # for ROW_REDUCE: (rows, cols)
        self.ew_shape: dict[int, tuple[int, ...]] = {}  # for ELEMENTWISE: output shape

        for nid in self.compute_ids:
            node = graph.nodes[nid]
            rr = _is_row_reduce(graph, node)
            if rr is not None:
                self.kind[nid] = KernelKind.ROW_REDUCE
                self.domain[nid] = rr
            elif node.op in REDUCE_OPS:
                self.kind[nid] = KernelKind.AXIS_REDUCE
            elif node.op == Op.MATMUL:
                self.kind[nid] = KernelKind.MATMUL
            elif node.op == Op.TRANSPOSE:
                self.kind[nid] = KernelKind.TRANSPOSE
            elif node.op == Op.RESHAPE:
                self.kind[nid] = KernelKind.RESHAPE
            else:
                self.kind[nid] = KernelKind.ELEMENTWISE
                self.ew_shape[nid] = node.shape

    def _group_edges(self) -> dict[int, set[int]]:
        adj: dict[int, set[int]] = {gid: set() for gid in self.members}
        for nid in self.compute_ids:
            dst_g = self.node_to_gid[nid]
            for inp in self.graph.nodes[nid].inputs:
                src_g = self.node_to_gid.get(inp)
                if src_g is not None and src_g != dst_g:
                    adj[src_g].add(dst_g)
        return adj

    def can_merge(self, g_src: int, g_dst: int) -> bool:
        """Check whether contracting `g_src` and `g_dst` preserves DAG acyclicity.

        A merge creates a cycle iff there is a directed path of length >= 2
        from `g_src` to `g_dst` (or any path from `g_dst` to `g_src`).
        """
        if g_src == g_dst:
            return False
        adj = self._group_edges()
        # Check if g_src is reachable from g_dst (cycle), OR if g_dst is reachable
        # from g_src via an intermediate group other than g_dst itself.
        for start, target, skip_direct in ((g_dst, g_src, False), (g_src, g_dst, True)):
            visited: set[int] = set()
            q: deque[int] = deque()
            for nxt in adj[start]:
                if skip_direct and nxt == target:
                    continue
                if nxt == target:
                    return False
                visited.add(nxt)
                q.append(nxt)
            while q:
                cur = q.popleft()
                for nxt in adj[cur]:
                    if nxt == target:
                        return False
                    if nxt not in visited:
                        visited.add(nxt)
                        q.append(nxt)
        return True

    def merge(self, keep_gid: int, absorb_gid: int) -> None:
        if keep_gid == absorb_gid:
            return
        for nid in self.members.pop(absorb_gid):
            self.node_to_gid[nid] = keep_gid
            self.members[keep_gid].add(nid)
        self.kind.pop(absorb_gid, None)
        self.domain.pop(absorb_gid, None)
        self.ew_shape.pop(absorb_gid, None)


def fuse_graph(graph: Graph, *, enable_fusion: bool = True) -> Schedule:
    """Partition an optimized SSA [`Graph`] into a fused [`Schedule`]."""
    gdag = _GroupDAG(graph)

    if enable_fusion:
        # Phase 1: Multi-stage row-reduction fusion.
        # Iteratively absorb compatible producers and consumers into each (R, D) ROW_REDUCE group.
        changed = True
        while changed:
            changed = False
            row_gids = [
                gid for gid, k in list(gdag.kind.items()) if k == KernelKind.ROW_REDUCE
            ]
            for rgid in row_gids:
                if rgid not in gdag.members:
                    continue
                rows, cols = gdag.domain[rgid]
                member_nodes = list(gdag.members[rgid])

                # 1a. Try absorbing compatible producer groups.
                producer_gids: set[int] = set()
                for nid in member_nodes:
                    for inp in graph.nodes[nid].inputs:
                        pg = gdag.node_to_gid.get(inp)
                        if pg is not None and pg != rgid:
                            producer_gids.add(pg)
                for pg in producer_gids:
                    if pg not in gdag.members:
                        continue
                    pk = gdag.kind[pg]
                    if pk not in (KernelKind.ELEMENTWISE, KernelKind.ROW_REDUCE):
                        continue
                    if pk == KernelKind.ROW_REDUCE and gdag.domain[pg] != (rows, cols):
                        continue
                    if all(_node_fits_row_group(graph, graph.nodes[m], rows, cols) for m in gdag.members[pg]):
                        if gdag.can_merge(pg, rgid):
                            gdag.merge(rgid, pg)
                            changed = True

                # 1b. Try absorbing compatible consumer groups.
                if rgid not in gdag.members:
                    continue
                consumers_map = graph.consumers()
                consumer_gids: set[int] = set()
                for nid in gdag.members[rgid]:
                    for cid in consumers_map[nid]:
                        cg = gdag.node_to_gid.get(cid)
                        if cg is not None and cg != rgid:
                            consumer_gids.add(cg)
                for cg in consumer_gids:
                    if cg not in gdag.members:
                        continue
                    ck = gdag.kind[cg]
                    if ck not in (KernelKind.ELEMENTWISE, KernelKind.ROW_REDUCE):
                        continue
                    if ck == KernelKind.ROW_REDUCE and gdag.domain[cg] != (rows, cols):
                        continue
                    if all(_node_fits_row_group(graph, graph.nodes[m], rows, cols) for m in gdag.members[cg]):
                        if gdag.can_merge(rgid, cg):
                            gdag.merge(rgid, cg)
                            changed = True

        # Phase 2: Pure elementwise fusion (same output grid shape).
        changed = True
        while changed:
            changed = False
            ew_gids = [
                gid for gid, k in list(gdag.kind.items()) if k == KernelKind.ELEMENTWISE
            ]
            for egid in ew_gids:
                if egid not in gdag.members:
                    continue
                shape = gdag.ew_shape[egid]
                # Absorb elementwise producers with matching shape.
                producer_gids = set()
                for nid in gdag.members[egid]:
                    for inp in graph.nodes[nid].inputs:
                        pg = gdag.node_to_gid.get(inp)
                        if pg is not None and pg != egid:
                            producer_gids.add(pg)
                for pg in producer_gids:
                    if pg not in gdag.members or gdag.kind.get(pg) != KernelKind.ELEMENTWISE:
                        continue
                    if gdag.ew_shape[pg] == shape and all(
                        _node_fits_elementwise_group(graph, graph.nodes[m], shape)
                        for m in gdag.members[pg]
                    ):
                        if gdag.can_merge(pg, egid):
                            gdag.merge(egid, pg)
                            changed = True

    # Phase 3: Topological sort of final kernel groups.
    adj = gdag._group_edges()
    indeg: dict[int, int] = {gid: 0 for gid in gdag.members}
    for _src, dsts in adj.items():
        for dst in dsts:
            indeg[dst] += 1

    ready = sorted(gid for gid, d in indeg.items() if d == 0)
    ordered_gids: list[int] = []
    while ready:
        g = ready.pop(0)
        ordered_gids.append(g)
        for nxt in sorted(adj[g]):
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
                ready.sort()

    assert len(ordered_gids) == len(gdag.members), "Fusion produced a cycle in the group graph."

    consumers_map = graph.consumers()
    graph_out_set = set(graph.output_ids)
    kernels: list[KernelGroup] = []

    for kid, gid in enumerate(ordered_gids):
        internal_sorted = tuple(sorted(gdag.members[gid]))
        internal_set = set(internal_sorted)
        kind = gdag.kind[gid]

        # External inputs (preserving deterministic order, excluding scalar CONSTs which inline).
        ext_inputs: list[int] = []
        seen_in: set[int] = set()
        for nid in internal_sorted:
            for inp in graph.nodes[nid].inputs:
                if inp not in internal_set and graph.nodes[inp].op != Op.CONST and inp not in seen_in:
                    seen_in.add(inp)
                    ext_inputs.append(inp)

        # Kernel outputs: internal nodes needed by graph outputs or any outside kernel.
        ext_outputs: list[int] = []
        for nid in internal_sorted:
            if nid in graph_out_set or any(c not in internal_set for c in consumers_map[nid]):
                ext_outputs.append(nid)
        if not ext_outputs:
            ext_outputs.append(internal_sorted[-1])

        primary_shape = graph.nodes[ext_outputs[-1]].shape
        rows, cols = gdag.domain.get(gid, (0, 0))
        k_name = f"k{kid}_{kind.value}"

        kernels.append(
            KernelGroup(
                id=kid,
                kind=kind,
                name=k_name,
                node_ids=internal_sorted,
                input_ids=tuple(ext_inputs),
                output_ids=tuple(ext_outputs),
                shape=primary_shape,
                rows=rows,
                cols=cols,
            )
        )

    # Estimate HBM traffic: naive (every non-view op reads all inputs + writes output) vs fused.
    naive_ops = [n for n in graph.nodes if n.op not in (Op.INPUT, Op.CONST, Op.RESHAPE)]
    naive_hbm = 0
    for n in naive_ops:
        naive_hbm += sum(graph.nodes[i].nbytes for i in n.inputs if graph.nodes[i].op != Op.CONST)
        naive_hbm += n.nbytes

    fused_hbm = 0
    for k in kernels:
        if k.kind == KernelKind.RESHAPE:
            continue
        fused_hbm += sum(nbytes_f32(graph.nodes[i].shape) for i in k.input_ids)
        fused_hbm += sum(nbytes_f32(graph.nodes[o].shape) for o in k.output_ids)

    return Schedule(
        graph=graph,
        kernels=kernels,
        naive_kernel_count=len(naive_ops),
        naive_hbm_bytes=naive_hbm,
        fused_hbm_bytes=fused_hbm,
    )
