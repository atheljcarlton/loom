"""Typed Static Single Assignment (SSA) Intermediate Representation for loom."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Op(str, Enum):
    # Sources
    INPUT = "input"
    CONST = "const"

    # Unary elementwise
    NEG = "neg"
    EXP = "exp"
    LOG = "log"
    SQRT = "sqrt"
    RSQRT = "rsqrt"
    TANH = "tanh"
    SIGMOID = "sigmoid"
    SILU = "silu"
    RELU = "relu"
    RECIP = "recip"
    ABS = "abs"
    SQUARE = "square"

    # Binary elementwise (NumPy broadcast semantics)
    ADD = "add"
    SUB = "sub"
    MUL = "mul"
    DIV = "div"
    MAX2 = "max2"
    GT = "gt"
    EQ = "eq"

    # Reductions (always keepdim=True in IR)
    SUM = "sum"
    MAX = "max"

    # Contraction & layout
    MATMUL = "matmul"
    TRANSPOSE = "transpose"
    RESHAPE = "reshape"
    BROADCAST = "broadcast"


UNARY_OPS: frozenset[Op] = frozenset(
    {
        Op.NEG,
        Op.EXP,
        Op.LOG,
        Op.SQRT,
        Op.RSQRT,
        Op.TANH,
        Op.SIGMOID,
        Op.SILU,
        Op.RELU,
        Op.RECIP,
        Op.ABS,
        Op.SQUARE,
    }
)

BINARY_OPS: frozenset[Op] = frozenset(
    {Op.ADD, Op.SUB, Op.MUL, Op.DIV, Op.MAX2, Op.GT, Op.EQ}
)

COMMUTATIVE_OPS: frozenset[Op] = frozenset({Op.ADD, Op.MUL, Op.MAX2, Op.EQ})
REDUCE_OPS: frozenset[Op] = frozenset({Op.SUM, Op.MAX})
ELEMENTWISE_OPS: frozenset[Op] = UNARY_OPS | BINARY_OPS | frozenset({Op.CONST, Op.BROADCAST})


def numel(shape: tuple[int, ...]) -> int:
    return math.prod(shape) if shape else 1


def nbytes_f32(shape: tuple[int, ...]) -> int:
    return numel(shape) * 4


def broadcast_shapes(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    """Compute NumPy-style broadcast output shape."""
    nd = max(len(a), len(b))
    pa = (1,) * (nd - len(a)) + a
    pb = (1,) * (nd - len(b)) + b
    out: list[int] = []
    for da, db in zip(pa, pb, strict=True):
        if da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            raise ValueError(f"Incompatible shapes for broadcast: {a} and {b}.")
    return tuple(out)


def infer_matmul_shape(
    a: tuple[int, ...],
    b: tuple[int, ...],
    *,
    trans_a: bool = False,
    trans_b: bool = False,
) -> tuple[int, ...]:
    if len(a) < 2 or len(b) < 2:
        raise ValueError(f"MATMUL requires >=2D inputs, got {a} and {b}.")
    a_m, a_k = (a[-1], a[-2]) if trans_a else (a[-2], a[-1])
    b_k, b_n = (b[-1], b[-2]) if trans_b else (b[-2], b[-1])
    if a_k != b_k:
        raise ValueError(
            f"MATMUL inner dimensions mismatch: {a} (trans_a={trans_a}) @ {b} (trans_b={trans_b})."
        )
    batch = broadcast_shapes(a[:-2], b[:-2])
    return (*batch, a_m, b_n)


@dataclass(frozen=True)
class Node:
    """Immutable SSA value node inside a [`Graph`]."""

    id: int
    op: Op
    inputs: tuple[int, ...]
    shape: tuple[int, ...]
    attrs: tuple[tuple[str, Any], ...] = ()
    name: str = ""

    def attr(self, key: str, default: Any = None) -> Any:
        for k, v in self.attrs:
            if k == key:
                return v
        return default

    @property
    def numel(self) -> int:
        return numel(self.shape)

    @property
    def nbytes(self) -> int:
        return nbytes_f32(self.shape)


@dataclass
class Graph:
    """Topologically ordered SSA computation DAG."""

    nodes: list[Node] = field(default_factory=list)
    input_ids: list[int] = field(default_factory=list)
    output_ids: list[int] = field(default_factory=list)

    def node(self, nid: int) -> Node:
        return self.nodes[nid]

    def add_node(
        self,
        op: Op,
        inputs: tuple[int, ...],
        shape: tuple[int, ...],
        attrs: dict[str, Any] | None = None,
        name: str = "",
    ) -> Node:
        nid = len(self.nodes)
        attr_tuple = tuple(sorted(attrs.items())) if attrs else ()
        n = Node(id=nid, op=op, inputs=inputs, shape=tuple(shape), attrs=attr_tuple, name=name)
        self.nodes.append(n)
        if op == Op.INPUT:
            self.input_ids.append(nid)
        return n

    def add_input(self, shape: tuple[int, ...], name: str = "") -> Node:
        return self.add_node(Op.INPUT, (), shape, name=name or f"arg{len(self.input_ids)}")

    def add_const(self, value: float) -> Node:
        return self.add_node(Op.CONST, (), (), {"value": float(value)})

    def consumers(self) -> dict[int, list[int]]:
        """Map each node ID to the list of consumer node IDs."""
        out: dict[int, list[int]] = {n.id: [] for n in self.nodes}
        for n in self.nodes:
            for inp in n.inputs:
                out[inp].append(n.id)
        return out

    def op_count(self) -> int:
        """Count compute ops (excluding INPUT and scalar CONST sources)."""
        return sum(1 for n in self.nodes if n.op not in (Op.INPUT, Op.CONST))

    def pretty(self) -> str:
        """Render the SSA graph in concise XLA/MLIR-style text form."""
        in_str = ", ".join(
            f"%{nid}: f32{list(self.nodes[nid].shape)}" for nid in self.input_ids
        )
        lines = [f"graph({in_str}) -> ({', '.join(f'%{o}' for o in self.output_ids)}):"]
        for n in self.nodes:
            if n.op == Op.INPUT:
                continue
            args = ", ".join(f"%{i}" for i in n.inputs)
            attr_s = ""
            if n.attrs:
                parts = [f"{k}={v!r}" for k, v in n.attrs]
                attr_s = " {" + ", ".join(parts) + "}"
            shape_s = f"f32{list(n.shape)}" if n.shape else "f32"
            lines.append(f"  %{n.id:<3d} = {n.op.value}({args}){attr_s} : {shape_s}")
        return "\n".join(lines)
