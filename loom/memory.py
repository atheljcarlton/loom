"""Static liveness analysis and interval-coloring VRAM buffer pool planner."""

from __future__ import annotations

from dataclasses import dataclass

from .fusion import KernelKind, Schedule
from .ir import nbytes_f32


@dataclass(frozen=True)
class TensorLifetime:
    """Live interval `[birth, death]` (in kernel step indices) of a buffer."""

    node_id: int
    shape: tuple[int, ...]
    nbytes: int
    birth: int
    death: int
    slot_id: int


@dataclass
class MemoryPlan:
    """Static VRAM pool assignment for all intermediate kernel outputs."""

    pool_slot_bytes: list[int]
    tensor_to_slot: dict[int, int]
    aliases: dict[int, int]  # RESHAPE node_id -> source root node_id (zero-copy view)
    lifetimes: list[TensorLifetime]
    naive_intermediate_bytes: int
    planned_pool_bytes: int

    @property
    def savings_pct(self) -> float:
        if self.naive_intermediate_bytes == 0:
            return 0.0
        return 100.0 * (1.0 - self.planned_pool_bytes / self.naive_intermediate_bytes)

    def summary(self) -> str:
        return (
            f"MemoryPlan: {len(self.lifetimes)} intermediate buffers -> {len(self.pool_slot_bytes)} "
            f"pooled slots | VRAM: {self.naive_intermediate_bytes / 1e6:.2f} MB -> "
            f"{self.planned_pool_bytes / 1e6:.2f} MB ({self.savings_pct:.1f}% saved)"
        )


def plan_memory(schedule: Schedule) -> MemoryPlan:
    """Compute exact live intervals and assign reusable VRAM pool slots.

    - Graph inputs live in caller-owned buffers.
    - Graph outputs live in dedicated output buffers (returned to caller).
    - `RESHAPE` kernels zero-copy alias their input buffer (extending its lifetime).
    - All other intermediate tensors share a best-fit static pool via interval coloring.
    """
    graph = schedule.graph
    input_set = set(graph.input_ids)
    output_set = set(graph.output_ids)

    # 1. Resolve zero-copy RESHAPE alias chains.
    aliases: dict[int, int] = {}

    def resolve_root(nid: int) -> int:
        cur = nid
        while cur in aliases:
            cur = aliases[cur]
        return cur

    for k in schedule.kernels:
        if k.kind == KernelKind.RESHAPE:
            src_root = resolve_root(k.input_ids[0])
            for out_id in k.output_ids:
                if out_id not in output_set:
                    aliases[out_id] = src_root

    # 2. Compute [birth, death] kernel indices for every non-aliased intermediate buffer.
    birth: dict[int, int] = {}
    death: dict[int, int] = {}

    for step, k in enumerate(schedule.kernels):
        if k.kind == KernelKind.RESHAPE:
            # Even if reshaped output is a graph output, its input must stay live until this step.
            root = resolve_root(k.input_ids[0])
            if root in birth:
                death[root] = max(death[root], step)
            continue

        for inp in k.input_ids:
            root = resolve_root(inp)
            if root in birth:
                death[root] = max(death[root], step)

        for out_id in k.output_ids:
            if out_id in input_set or out_id in output_set or out_id in aliases:
                continue
            birth[out_id] = step
            death[out_id] = step

    # Extend death of any root aliased by a final graph output to the very end.
    last_step = max(0, len(schedule.kernels) - 1)
    for out_id in graph.output_ids:
        root = resolve_root(out_id)
        if root in birth:
            death[root] = last_step

    # 3. Best-fit interval coloring across sorted births (tie-break largest buffer first).
    inter_ids = sorted(birth.keys(), key=lambda nid: (birth[nid], -nbytes_f32(graph.nodes[nid].shape)))

    # Each pool slot tracks (allocated_bytes, free_after_step).
    slots: list[list[int]] = []
    tensor_to_slot: dict[int, int] = {}
    lifetimes: list[TensorLifetime] = []

    for nid in inter_ids:
        b = birth[nid]
        d = death[nid]
        size = nbytes_f32(graph.nodes[nid].shape)

        # Find smallest free slot >= size, else largest free slot to grow, else allocate new slot.
        best_fit: int | None = None
        best_grow: int | None = None
        for sid, (slot_sz, last_death) in enumerate(slots):
            if last_death < b:
                if slot_sz >= size:
                    if best_fit is None or slot_sz < slots[best_fit][0]:
                        best_fit = sid
                else:
                    if best_grow is None or slot_sz > slots[best_grow][0]:
                        best_grow = sid

        if best_fit is not None:
            chosen = best_fit
            slots[chosen][1] = d
        elif best_grow is not None:
            chosen = best_grow
            slots[chosen][0] = size
            slots[chosen][1] = d
        else:
            chosen = len(slots)
            slots.append([size, d])

        tensor_to_slot[nid] = chosen
        lifetimes.append(
            TensorLifetime(
                node_id=nid,
                shape=graph.nodes[nid].shape,
                nbytes=size,
                birth=b,
                death=d,
                slot_id=chosen,
            )
        )

    pool_slot_bytes = [s[0] for s in slots]
    naive_bytes = sum(lt.nbytes for lt in lifetimes)
    planned_bytes = sum(pool_slot_bytes)

    return MemoryPlan(
        pool_slot_bytes=pool_slot_bytes,
        tensor_to_slot=tensor_to_slot,
        aliases=aliases,
        lifetimes=lifetimes,
        naive_intermediate_bytes=naive_bytes,
        planned_pool_bytes=planned_bytes,
    )
