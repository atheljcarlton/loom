"""Lazy Tensor frontend, symbolic reverse-mode autograd, and Transformer ops."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

from .ir import Graph, Node, Op, broadcast_shapes, infer_matmul_shape, numel


class Tensor:
    """Lazy symbolic tensor bound to an SSA [`Node`] inside a [`Graph`]."""

    def __init__(self, graph: Graph, node: Node) -> None:
        self.graph = graph
        self.node = node

    @property
    def id(self) -> int:
        return self.node.id

    @property
    def shape(self) -> tuple[int, ...]:
        return self.node.shape

    @property
    def ndim(self) -> int:
        return len(self.node.shape)

    @property
    def T(self) -> Tensor:
        return self.transpose()

    def _const(self, val: float) -> Tensor:
        return Tensor(self.graph, self.graph.add_const(float(val)))

    def _coerce(self, other: Tensor | float | int) -> Tensor:
        if isinstance(other, Tensor):
            if other.graph is not self.graph:
                raise ValueError("Cannot combine Tensors belonging to different graphs.")
            return other
        return self._const(float(other))

    def _unary(self, op: Op) -> Tensor:
        return Tensor(self.graph, self.graph.add_node(op, (self.id,), self.shape))

    def _binary(self, op: Op, other: Tensor | float | int) -> Tensor:
        rhs = self._coerce(other)
        out_shape = broadcast_shapes(self.shape, rhs.shape)
        return Tensor(self.graph, self.graph.add_node(op, (self.id, rhs.id), out_shape))

    # Unary ops
    def __neg__(self) -> Tensor:
        return self._unary(Op.NEG)

    def exp(self) -> Tensor:
        return self._unary(Op.EXP)

    def log(self) -> Tensor:
        return self._unary(Op.LOG)

    def sqrt(self) -> Tensor:
        return self._unary(Op.SQRT)

    def rsqrt(self) -> Tensor:
        return self._unary(Op.RSQRT)

    def tanh(self) -> Tensor:
        return self._unary(Op.TANH)

    def sigmoid(self) -> Tensor:
        return self._unary(Op.SIGMOID)

    def silu(self) -> Tensor:
        return self._unary(Op.SILU)

    def relu(self) -> Tensor:
        return self._unary(Op.RELU)

    def recip(self) -> Tensor:
        return self._unary(Op.RECIP)

    def abs(self) -> Tensor:
        return self._unary(Op.ABS)

    def square(self) -> Tensor:
        return self._unary(Op.SQUARE)

    # Binary ops
    def __add__(self, other: Tensor | float | int) -> Tensor:
        return self._binary(Op.ADD, other)

    def __radd__(self, other: float | int) -> Tensor:
        return self._coerce(other)._binary(Op.ADD, self)

    def __sub__(self, other: Tensor | float | int) -> Tensor:
        return self._binary(Op.SUB, other)

    def __rsub__(self, other: float | int) -> Tensor:
        return self._coerce(other)._binary(Op.SUB, self)

    def __mul__(self, other: Tensor | float | int) -> Tensor:
        return self._binary(Op.MUL, other)

    def __rmul__(self, other: float | int) -> Tensor:
        return self._coerce(other)._binary(Op.MUL, self)

    def __truediv__(self, other: Tensor | float | int) -> Tensor:
        return self._binary(Op.DIV, other)

    def __rtruediv__(self, other: float | int) -> Tensor:
        return self._coerce(other)._binary(Op.DIV, self)

    def maximum(self, other: Tensor | float | int) -> Tensor:
        return self._binary(Op.MAX2, other)

    def gt(self, other: Tensor | float | int) -> Tensor:
        return self._binary(Op.GT, other)

    def eq(self, other: Tensor | float | int) -> Tensor:
        return self._binary(Op.EQ, other)

    # Matrix multiplication & layout
    def matmul(self, other: Tensor, *, trans_a: bool = False, trans_b: bool = False) -> Tensor:
        out_shape = infer_matmul_shape(self.shape, other.shape, trans_a=trans_a, trans_b=trans_b)
        return Tensor(
            self.graph,
            self.graph.add_node(
                Op.MATMUL,
                (self.id, other.id),
                out_shape,
                {"trans_a": trans_a, "trans_b": trans_b},
            ),
        )

    def __matmul__(self, other: Tensor) -> Tensor:
        return self.matmul(other)

    def transpose(self, axes: tuple[int, ...] | None = None) -> Tensor:
        if axes is None:
            if self.ndim < 2:
                return self
            ax = list(range(self.ndim))
            ax[-2], ax[-1] = ax[-1], ax[-2]
            axes = tuple(ax)
        out_shape = tuple(self.shape[a] for a in axes)
        return Tensor(self.graph, self.graph.add_node(Op.TRANSPOSE, (self.id,), out_shape, {"axes": axes}))

    def reshape(self, shape: tuple[int, ...]) -> Tensor:
        shape_list = list(shape)
        if -1 in shape_list:
            idx = shape_list.index(-1)
            known = math.prod(d for d in shape_list if d != -1)
            shape_list[idx] = numel(self.shape) // known
        out_shape = tuple(shape_list)
        if numel(out_shape) != numel(self.shape):
            raise ValueError(f"Cannot reshape {self.shape} to {out_shape}.")
        if out_shape == self.shape:
            return self
        return Tensor(self.graph, self.graph.add_node(Op.RESHAPE, (self.id,), out_shape, {"shape": out_shape}))

    def broadcast_to(self, target_shape: tuple[int, ...]) -> Tensor:
        out_shape = broadcast_shapes(self.shape, target_shape)
        if out_shape != target_shape:
            raise ValueError(f"Cannot broadcast {self.shape} to {target_shape}.")
        if self.shape == target_shape:
            return self
        return Tensor(
            self.graph,
            self.graph.add_node(Op.BROADCAST, (self.id,), target_shape, {"shape": target_shape}),
        )

    # Reductions (IR stores keepdim=True; reshape drops dim if keepdim=False)
    def _reduce(self, op: Op, axis: int | None, keepdim: bool) -> Tensor:
        if axis is None:
            cur = self
            for ax in range(self.ndim - 1, -1, -1):
                cur = cur._reduce(op, ax, keepdim=True)
            return cur if keepdim else cur.reshape(())
        ax = axis + self.ndim if axis < 0 else axis
        if not (0 <= ax < self.ndim):
            raise IndexError(f"axis {axis} out of range for shape {self.shape}")
        keep_shape = list(self.shape)
        keep_shape[ax] = 1
        red = Tensor(self.graph, self.graph.add_node(op, (self.id,), tuple(keep_shape), {"axis": ax}))
        if keepdim:
            return red
        dropped = tuple(d for i, d in enumerate(self.shape) if i != ax)
        return red.reshape(dropped)

    def sum(self, axis: int | None = None, *, keepdim: bool = False) -> Tensor:
        return self._reduce(Op.SUM, axis, keepdim)

    def max(self, axis: int | None = None, *, keepdim: bool = False) -> Tensor:
        return self._reduce(Op.MAX, axis, keepdim)

    def mean(self, axis: int | None = None, *, keepdim: bool = False) -> Tensor:
        if axis is None:
            denom = float(numel(self.shape))
        else:
            ax = axis + self.ndim if axis < 0 else axis
            denom = float(self.shape[ax])
        return self.sum(axis=axis, keepdim=keepdim) * (1.0 / denom)

    def __repr__(self) -> str:
        return f"Tensor(%{self.id}, shape={self.shape})"


# ---------------------------------------------------------------------------
# High-level Transformer operations (lower directly into fusible SSA IR)
# ---------------------------------------------------------------------------

def rmsnorm(x: Tensor, weight: Tensor, *, eps: float = 1e-5) -> Tensor:
    """RMSNorm lowered to SSA IR (fuses automatically into 1 CUDA kernel)."""
    inv_rms = (x.square().mean(axis=-1, keepdim=True) + eps).rsqrt()
    return x * inv_rms * weight


def layernorm(x: Tensor, weight: Tensor, bias: Tensor, *, eps: float = 1e-5) -> Tensor:
    """LayerNorm lowered to SSA IR (2 sequential row reductions -> 1 fused CUDA kernel)."""
    mu = x.mean(axis=-1, keepdim=True)
    xc = x - mu
    inv_std = (xc.square().mean(axis=-1, keepdim=True) + eps).rsqrt()
    return xc * inv_std * weight + bias


def softmax(x: Tensor, *, axis: int = -1) -> Tensor:
    """Numerically stable Softmax (max + exp + sum + div -> 1 fused CUDA kernel)."""
    mx = x.max(axis=axis, keepdim=True)
    ex = (x - mx).exp()
    return ex / ex.sum(axis=axis, keepdim=True)


def log_softmax(x: Tensor, *, axis: int = -1) -> Tensor:
    """Numerically stable LogSoftmax (1 fused CUDA kernel)."""
    mx = x.max(axis=axis, keepdim=True)
    shifted = x - mx
    lse = shifted.exp().sum(axis=axis, keepdim=True).log()
    return shifted - lse


def cross_entropy(logits: Tensor, targets_onehot: Tensor) -> Tensor:
    """Mean cross-entropy loss over rows `[N, C]` with one-hot targets `[N, C]`."""
    logp = log_softmax(logits, axis=-1)
    row_loss = -(targets_onehot * logp).sum(axis=-1, keepdim=True)
    return row_loss.mean()


def swiglu(gate: Tensor, up: Tensor) -> Tensor:
    """SwiGLU activation `silu(gate) * up` (1 fused CUDA kernel)."""
    return gate.silu() * up


def gelu(x: Tensor) -> Tensor:
    """Tanh-approximated GELU (1 fused CUDA kernel)."""
    c = math.sqrt(2.0 / math.pi)
    inner = c * (x + 0.044715 * x.square() * x)
    return 0.5 * x * (1.0 + inner.tanh())


def linear(x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    """Affine projection `x @ weight.T + bias` (`weight` has shape `[out_features, in_features]`)."""
    out = x.matmul(weight, trans_b=True)
    return out + bias if bias is not None else out


# ---------------------------------------------------------------------------
# Symbolic Reverse-Mode Autodiff (appends gradient SSA nodes into the same Graph)
# ---------------------------------------------------------------------------

def _unbroadcast(grad: Tensor, target_shape: tuple[int, ...]) -> Tensor:
    """Reduce broadcasted gradient dimensions back to `target_shape`."""
    cur = grad
    while cur.ndim > len(target_shape):
        cur = cur.sum(axis=0, keepdim=False)
    for ax, (g_dim, t_dim) in enumerate(zip(cur.shape, target_shape, strict=True)):
        if t_dim == 1 and g_dim > 1:
            cur = cur.sum(axis=ax, keepdim=True)
    if cur.shape != target_shape:
        cur = cur.reshape(target_shape)
    return cur


def symbolic_grad(loss: Tensor, wrt: Sequence[Tensor]) -> list[Tensor]:
    """Differentiate scalar `loss` w.r.t. `wrt` tensors symbolically inside `loss.graph`.

    Because gradients are appended as regular SSA nodes into the same graph,
    all downstream compiler passes (CSE, DCE, multi-stage kernel fusion,
    and VRAM liveness buffer reuse) optimize forward and backward together.
    """
    g = loss.graph
    if numel(loss.shape) != 1:
        raise ValueError(f"symbolic_grad expects a scalar loss (numel=1), got shape {loss.shape}.")

    # Seed adjoint of loss = 1.0 broadcast to loss.shape.
    seed = Tensor(g, g.add_const(1.0)).broadcast_to(loss.shape)
    adjoints: dict[int, Tensor] = {loss.id: seed}

    def accum(nid: int, contrib: Tensor) -> None:
        target_shape = g.nodes[nid].shape
        reduced = _unbroadcast(contrib, target_shape)
        if nid in adjoints:
            adjoints[nid] = adjoints[nid] + reduced
        else:
            adjoints[nid] = reduced

    # Snapshot forward node count before appending backward nodes.
    fwd_nodes = list(g.nodes)
    for node in reversed(fwd_nodes):
        if node.id not in adjoints:
            continue
        dy = adjoints[node.id]
        op = node.op

        if op in (Op.INPUT, Op.CONST):
            continue

        t_in = [Tensor(g, g.nodes[i]) for i in node.inputs]
        y = Tensor(g, node)

        if op == Op.NEG:
            accum(node.inputs[0], -dy)
        elif op == Op.ADD:
            accum(node.inputs[0], dy)
            accum(node.inputs[1], dy)
        elif op == Op.SUB:
            accum(node.inputs[0], dy)
            accum(node.inputs[1], -dy)
        elif op == Op.MUL:
            a, b = t_in
            accum(node.inputs[0], dy * b)
            accum(node.inputs[1], dy * a)
        elif op == Op.DIV:
            a, b = t_in
            accum(node.inputs[0], dy / b)
            accum(node.inputs[1], -(dy * a) / b.square())
        elif op == Op.SQUARE:
            a = t_in[0]
            accum(node.inputs[0], dy * (2.0 * a))
        elif op == Op.EXP:
            accum(node.inputs[0], dy * y)
        elif op == Op.LOG:
            accum(node.inputs[0], dy / t_in[0])
        elif op == Op.SQRT:
            accum(node.inputs[0], dy * (0.5 / y))
        elif op == Op.RSQRT:
            accum(node.inputs[0], dy * (-0.5) * y.square() * y)
        elif op == Op.RECIP:
            accum(node.inputs[0], -dy * y.square())
        elif op == Op.TANH:
            accum(node.inputs[0], dy * (1.0 - y.square()))
        elif op == Op.SIGMOID:
            accum(node.inputs[0], dy * y * (1.0 - y))
        elif op == Op.SILU:
            a = t_in[0]
            sig = a.sigmoid()
            accum(node.inputs[0], dy * (sig + a * sig * (1.0 - sig)))
        elif op == Op.RELU:
            a = t_in[0]
            accum(node.inputs[0], dy * a.gt(0.0))
        elif op == Op.ABS:
            a = t_in[0]
            sign = a.gt(0.0) * 2.0 - 1.0
            accum(node.inputs[0], dy * sign)
        elif op == Op.MAX2:
            a, b = t_in
            mask_a = a.gt(b)
            accum(node.inputs[0], dy * mask_a)
            accum(node.inputs[1], dy * (1.0 - mask_a))
        elif op == Op.SUM:
            a = t_in[0]
            accum(node.inputs[0], dy.broadcast_to(a.shape))
        elif op == Op.MAX:
            a = t_in[0]
            ax = int(node.attr("axis"))
            eq_mask = a.eq(y)
            count = eq_mask.sum(axis=ax, keepdim=True)
            accum(node.inputs[0], dy * (eq_mask / count))
        elif op == Op.MATMUL:
            a, b = t_in
            ta = bool(node.attr("trans_a", False))
            tb = bool(node.attr("trans_b", False))
            # C = opA(A) @ opB(B)
            if not ta:
                da = dy.matmul(b, trans_b=not tb)
            else:
                da = b.matmul(dy, trans_a=tb, trans_b=True)
            if not tb:
                db = a.matmul(dy, trans_a=not ta)
            else:
                db = dy.matmul(a, trans_a=True, trans_b=ta)
            accum(node.inputs[0], da)
            accum(node.inputs[1], db)
        elif op == Op.TRANSPOSE:
            axes = tuple(node.attr("axes"))
            inv_axes = [0] * len(axes)
            for i, ax in enumerate(axes):
                inv_axes[ax] = i
            accum(node.inputs[0], dy.transpose(tuple(inv_axes)))
        elif op == Op.RESHAPE:
            accum(node.inputs[0], dy.reshape(t_in[0].shape))
        elif op == Op.BROADCAST:
            accum(node.inputs[0], dy)
        elif op in (Op.GT, Op.EQ):
            pass  # piecewise constant -> zero gradient
        else:
            raise NotImplementedError(f"No backward rule implemented for op {op}.")

    grads: list[Tensor] = []
    for target in wrt:
        if target.id in adjoints:
            grads.append(adjoints[target.id])
        else:
            # Disconnected input -> zero tensor of matching shape
            grads.append(Tensor(g, g.add_const(0.0)).broadcast_to(target.shape))
    return grads


def trace_graph(
    fn: Callable[..., Any],
    input_shapes: Sequence[tuple[int, ...]],
    *,
    input_names: Sequence[str] | None = None,
    grad_argnums: Sequence[int] | None = None,
) -> Graph:
    """Trace a Python function into an SSA [`Graph`] (optionally appending gradients)."""
    g = Graph()
    names = input_names or [f"x{i}" for i in range(len(input_shapes))]
    inputs = [Tensor(g, g.add_input(tuple(sh), name=nm)) for sh, nm in zip(input_shapes, names, strict=True)]
    res = fn(*inputs)

    if isinstance(res, Tensor):
        outputs = [res]
    elif isinstance(res, (tuple, list)):
        outputs = list(res)
    else:
        raise TypeError(f"Compiled function must return Tensor or tuple[Tensor, ...], got {type(res).__name__}.")

    if grad_argnums is not None:
        loss = outputs[0]
        wrt = [inputs[i] for i in grad_argnums]
        grads = symbolic_grad(loss, wrt)
        outputs = [*outputs, *grads]

    g.output_ids = [t.id for t in outputs]
    return g
