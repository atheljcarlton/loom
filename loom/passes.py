"""SSA compiler optimization passes: algebraic simplification, constant folding, CSE, DCE."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .ir import COMMUTATIVE_OPS, Graph, Op


@dataclass
class OptimizationReport:
    """Counts of rewrites performed during graph optimization."""

    nodes_before: int
    nodes_after: int
    ops_before: int
    ops_after: int
    constants_folded: int = 0
    algebraic_rewrites: int = 0
    cse_eliminated: int = 0
    dce_eliminated: int = 0

    def summary(self) -> str:
        return (
            f"ops: {self.ops_before} -> {self.ops_after} | "
            f"const_fold={self.constants_folded}, alg={self.algebraic_rewrites}, "
            f"cse={self.cse_eliminated}, dce={self.dce_eliminated}"
        )


def _const_val(graph: Graph, nid: int) -> float | None:
    node = graph.nodes[nid]
    if node.op == Op.CONST:
        return float(node.attr("value"))
    return None


def _eval_unary_const(op: Op, x: float) -> float | None:
    try:
        if op == Op.NEG:
            return -x
        if op == Op.EXP:
            return math.exp(x)
        if op == Op.LOG and x > 0:
            return math.log(x)
        if op == Op.SQRT and x >= 0:
            return math.sqrt(x)
        if op == Op.RSQRT and x > 0:
            return 1.0 / math.sqrt(x)
        if op == Op.TANH:
            return math.tanh(x)
        if op == Op.SIGMOID:
            return 1.0 / (1.0 + math.exp(-x))
        if op == Op.SILU:
            return x / (1.0 + math.exp(-x))
        if op == Op.RELU:
            return x if x > 0.0 else 0.0
        if op == Op.RECIP and x != 0.0:
            return 1.0 / x
        if op == Op.ABS:
            return abs(x)
        if op == Op.SQUARE:
            return x * x
    except (OverflowError, ValueError):
        return None
    return None


def _eval_binary_const(op: Op, a: float, b: float) -> float | None:
    try:
        if op == Op.ADD:
            return a + b
        if op == Op.SUB:
            return a - b
        if op == Op.MUL:
            return a * b
        if op == Op.DIV and b != 0.0:
            return a / b
        if op == Op.MAX2:
            return a if a >= b else b
        if op == Op.GT:
            return 1.0 if a > b else 0.0
        if op == Op.EQ:
            return 1.0 if a == b else 0.0
    except (OverflowError, ValueError):
        return None
    return None


def simplify_and_cse(graph: Graph, report: OptimizationReport) -> Graph:
    """Combined constant folding, algebraic simplification, and value-numbered CSE."""
    new_g = Graph()
    remap: dict[int, int] = {}
    value_table: dict[tuple[Any, ...], int] = {}

    def emit(
        op: Op,
        inputs: tuple[int, ...],
        shape: tuple[int, ...],
        attrs: dict[str, Any] | None = None,
        name: str = "",
    ) -> int:
        if op in COMMUTATIVE_OPS and len(inputs) == 2 and inputs[0] > inputs[1]:
            inputs = (inputs[1], inputs[0])

        attr_tuple = tuple(sorted(attrs.items())) if attrs else ()
        if op != Op.INPUT:
            key = (op, inputs, shape, attr_tuple)
            existing = value_table.get(key)
            if existing is not None:
                report.cse_eliminated += 1
                return existing
            node = new_g.add_node(op, inputs, shape, attrs, name=name)
            value_table[key] = node.id
            return node.id

        node = new_g.add_node(op, inputs, shape, attrs, name=name)
        return node.id

    for old in graph.nodes:
        inps = tuple(remap[i] for i in old.inputs)
        op = old.op
        shape = old.shape
        attrs = dict(old.attrs)

        if op == Op.INPUT:
            remap[old.id] = emit(Op.INPUT, (), shape, attrs, name=old.name)
            continue

        if op == Op.CONST:
            remap[old.id] = emit(Op.CONST, (), shape, attrs)
            continue

        # 1. Constant folding on scalar constants.
        if len(inps) == 1 and shape == ():
            cv = _const_val(new_g, inps[0])
            if cv is not None:
                folded = _eval_unary_const(op, cv)
                if folded is not None and math.isfinite(folded):
                    report.constants_folded += 1
                    remap[old.id] = emit(Op.CONST, (), (), {"value": folded})
                    continue

        if len(inps) == 2 and shape == ():
            ca, cb = _const_val(new_g, inps[0]), _const_val(new_g, inps[1])
            if ca is not None and cb is not None:
                folded = _eval_binary_const(op, ca, cb)
                if folded is not None and math.isfinite(folded):
                    report.constants_folded += 1
                    remap[old.id] = emit(Op.CONST, (), (), {"value": folded})
                    continue

        # 2. Algebraic simplifications.
        rewritten: int | None = None

        if op == Op.ADD:
            a, b = inps
            ca, cb = _const_val(new_g, a), _const_val(new_g, b)
            if cb == 0.0 and new_g.nodes[a].shape == shape:
                rewritten = a
            elif ca == 0.0 and new_g.nodes[b].shape == shape:
                rewritten = b
        elif op == Op.SUB:
            a, b = inps
            cb = _const_val(new_g, b)
            if cb == 0.0 and new_g.nodes[a].shape == shape:
                rewritten = a
            elif a == b and shape == ():
                rewritten = emit(Op.CONST, (), (), {"value": 0.0})
        elif op == Op.MUL:
            a, b = inps
            ca, cb = _const_val(new_g, a), _const_val(new_g, b)
            if cb == 1.0 and new_g.nodes[a].shape == shape:
                rewritten = a
            elif ca == 1.0 and new_g.nodes[b].shape == shape:
                rewritten = b
            elif (ca == 0.0 or cb == 0.0) and shape == ():
                rewritten = emit(Op.CONST, (), (), {"value": 0.0})
            elif a == b:
                report.algebraic_rewrites += 1
                remap[old.id] = emit(Op.SQUARE, (a,), shape)
                continue
        elif op == Op.DIV:
            a, b = inps
            ca, cb = _const_val(new_g, a), _const_val(new_g, b)
            if cb == 1.0 and new_g.nodes[a].shape == shape:
                rewritten = a
            elif cb is not None and cb != 0.0:
                # Strength reduction: x / c -> x * (1/c)
                report.algebraic_rewrites += 1
                inv_c = emit(Op.CONST, (), (), {"value": 1.0 / cb})
                remap[old.id] = emit(Op.MUL, (a, inv_c), shape)
                continue
            elif ca == 1.0 and new_g.nodes[b].op == Op.SQRT:
                # 1 / sqrt(u) -> rsqrt(u)
                report.algebraic_rewrites += 1
                remap[old.id] = emit(Op.RSQRT, (new_g.nodes[b].inputs[0],), shape)
                continue
        elif op == Op.NEG:
            parent = new_g.nodes[inps[0]]
            if parent.op == Op.NEG:
                rewritten = parent.inputs[0]
        elif op == Op.RECIP:
            parent = new_g.nodes[inps[0]]
            if parent.op == Op.SQRT:
                report.algebraic_rewrites += 1
                remap[old.id] = emit(Op.RSQRT, (parent.inputs[0],), shape)
                continue
            if parent.op == Op.RECIP:
                rewritten = parent.inputs[0]
        elif op == Op.EXP:
            parent = new_g.nodes[inps[0]]
            if parent.op == Op.LOG:
                rewritten = parent.inputs[0]
        elif op == Op.LOG:
            parent = new_g.nodes[inps[0]]
            if parent.op == Op.EXP:
                rewritten = parent.inputs[0]
        elif op == Op.RESHAPE:
            if new_g.nodes[inps[0]].shape == shape:
                rewritten = inps[0]
            elif new_g.nodes[inps[0]].op == Op.CONST:
                report.algebraic_rewrites += 1
                remap[old.id] = emit(Op.BROADCAST, (inps[0],), shape, {"shape": shape})
                continue
        elif op == Op.BROADCAST:
            if new_g.nodes[inps[0]].shape == shape:
                rewritten = inps[0]
        elif op == Op.TRANSPOSE:
            parent = new_g.nodes[inps[0]]
            if parent.op == Op.TRANSPOSE and parent.attr("axes") == attrs.get("axes"):
                rewritten = parent.inputs[0]
        elif op == Op.MATMUL:
            # Absorb 2D TRANSPOSE into MATMUL trans_a / trans_b flags to eliminate transpose kernels.
            a, b = inps
            ta = bool(attrs.get("trans_a", False))
            tb = bool(attrs.get("trans_b", False))
            pa, pb = new_g.nodes[a], new_g.nodes[b]
            changed = False
            if pa.op == Op.TRANSPOSE and len(pa.shape) == 2:
                a = pa.inputs[0]
                ta = not ta
                changed = True
            if pb.op == Op.TRANSPOSE and len(pb.shape) == 2:
                b = pb.inputs[0]
                tb = not tb
                changed = True
            if changed:
                report.algebraic_rewrites += 1
                remap[old.id] = emit(Op.MATMUL, (a, b), shape, {"trans_a": ta, "trans_b": tb})
                continue

        if rewritten is not None:
            report.algebraic_rewrites += 1
            remap[old.id] = rewritten
            continue

        remap[old.id] = emit(op, inps, shape, attrs, name=old.name)

    new_g.output_ids = [remap[o] for o in graph.output_ids]
    return new_g


def dead_code_elimination(graph: Graph, report: OptimizationReport) -> Graph:
    """Remove all SSA nodes unreachable from `graph.output_ids` (keeping all `INPUT`s)."""
    live: set[int] = set(graph.input_ids)
    stack = list(graph.output_ids)
    while stack:
        nid = stack.pop()
        if nid in live:
            continue
        live.add(nid)
        for inp in graph.nodes[nid].inputs:
            if inp not in live:
                stack.append(inp)

    removed = len(graph.nodes) - len(live)
    report.dce_eliminated += removed
    if removed == 0:
        return graph

    new_g = Graph()
    remap: dict[int, int] = {}
    for old in graph.nodes:
        if old.id not in live:
            continue
        inps = tuple(remap[i] for i in old.inputs)
        n = new_g.add_node(old.op, inps, old.shape, dict(old.attrs), name=old.name)
        remap[old.id] = n.id
    new_g.output_ids = [remap[o] for o in graph.output_ids]
    return new_g


def optimize(graph: Graph, *, max_rounds: int = 4) -> tuple[Graph, OptimizationReport]:
    """Run constant folding, algebraic simplification, CSE, and DCE to fixed point."""
    report = OptimizationReport(
        nodes_before=len(graph.nodes),
        nodes_after=len(graph.nodes),
        ops_before=graph.op_count(),
        ops_after=graph.op_count(),
    )
    cur = graph
    for _ in range(max_rounds):
        prev_len = len(cur.nodes)
        cur = simplify_and_cse(cur, report)
        cur = dead_code_elimination(cur, report)
        if len(cur.nodes) == prev_len:
            break
    report.nodes_after = len(cur.nodes)
    report.ops_after = cur.op_count()
    return cur, report
