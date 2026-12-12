"""Pure-NumPy CPU reference interpreter executing the exact same SSA Graph / Schedule."""

from __future__ import annotations

import numpy as np

from .ir import Graph, Op


def _eval_node_cpu(node_op: Op, inputs: list[np.ndarray], shape: tuple[int, ...], attrs: dict[str, object]) -> np.ndarray:
    if node_op == Op.CONST:
        return np.array(float(attrs["value"]), dtype=np.float32)
    if node_op == Op.NEG:
        return (-inputs[0]).astype(np.float32, copy=False)
    if node_op == Op.EXP:
        return np.exp(inputs[0], dtype=np.float32)
    if node_op == Op.LOG:
        return np.log(inputs[0], dtype=np.float32)
    if node_op == Op.SQRT:
        return np.sqrt(inputs[0], dtype=np.float32)
    if node_op == Op.RSQRT:
        return (1.0 / np.sqrt(inputs[0], dtype=np.float32)).astype(np.float32)
    if node_op == Op.TANH:
        return np.tanh(inputs[0], dtype=np.float32)
    if node_op == Op.SIGMOID:
        return (1.0 / (1.0 + np.exp(-inputs[0], dtype=np.float32))).astype(np.float32)
    if node_op == Op.SILU:
        x = inputs[0]
        return (x / (1.0 + np.exp(-x, dtype=np.float32))).astype(np.float32)
    if node_op == Op.RELU:
        return np.maximum(inputs[0], np.float32(0.0))
    if node_op == Op.RECIP:
        return (np.float32(1.0) / inputs[0]).astype(np.float32)
    if node_op == Op.ABS:
        return np.abs(inputs[0]).astype(np.float32)
    if node_op == Op.SQUARE:
        return (inputs[0] * inputs[0]).astype(np.float32)
    if node_op == Op.ADD:
        return (inputs[0] + inputs[1]).astype(np.float32)
    if node_op == Op.SUB:
        return (inputs[0] - inputs[1]).astype(np.float32)
    if node_op == Op.MUL:
        return (inputs[0] * inputs[1]).astype(np.float32)
    if node_op == Op.DIV:
        return (inputs[0] / inputs[1]).astype(np.float32)
    if node_op == Op.MAX2:
        return np.maximum(inputs[0], inputs[1]).astype(np.float32)
    if node_op == Op.GT:
        return (inputs[0] > inputs[1]).astype(np.float32)
    if node_op == Op.EQ:
        return (inputs[0] == inputs[1]).astype(np.float32)
    if node_op == Op.SUM:
        ax = int(attrs["axis"])  # type: ignore[arg-type]
        return np.sum(inputs[0], axis=ax, keepdims=True, dtype=np.float32)
    if node_op == Op.MAX:
        ax = int(attrs["axis"])  # type: ignore[arg-type]
        return np.max(inputs[0], axis=ax, keepdims=True).astype(np.float32)
    if node_op == Op.MATMUL:
        a, b = inputs[0], inputs[1]
        if bool(attrs.get("trans_a", False)):
            a = np.swapaxes(a, -2, -1)
        if bool(attrs.get("trans_b", False)):
            b = np.swapaxes(b, -2, -1)
        return np.matmul(a, b).astype(np.float32)
    if node_op == Op.TRANSPOSE:
        axes = tuple(attrs["axes"])  # type: ignore[arg-type]
        return np.ascontiguousarray(np.transpose(inputs[0], axes), dtype=np.float32)
    if node_op == Op.RESHAPE:
        return np.reshape(inputs[0], shape).astype(np.float32, copy=False)
    if node_op == Op.BROADCAST:
        return np.broadcast_to(inputs[0], shape).astype(np.float32, copy=True)
    raise NotImplementedError(f"CPU backend does not implement op {node_op}")


def run_graph_cpu(graph: Graph, input_arrays: list[np.ndarray]) -> list[np.ndarray]:
    """Execute an SSA [`Graph`] on CPU via NumPy and return its outputs."""
    if len(input_arrays) != len(graph.input_ids):
        raise ValueError(f"Expected {len(graph.input_ids)} inputs, got {len(input_arrays)}.")

    env: dict[int, np.ndarray] = {}
    for nid, arr in zip(graph.input_ids, input_arrays, strict=True):
        expected = graph.nodes[nid].shape
        a = np.asarray(arr, dtype=np.float32)
        if tuple(a.shape) != expected:
            raise ValueError(f"Input %{nid} expected shape {expected}, got {tuple(a.shape)}.")
        env[nid] = a

    for node in graph.nodes:
        if node.op == Op.INPUT:
            continue
        in_vals = [env[i] for i in node.inputs]
        env[node.id] = _eval_node_cpu(node.op, in_vals, node.shape, dict(node.attrs))

    return [np.array(env[oid], dtype=np.float32, copy=True) for oid in graph.output_ids]
