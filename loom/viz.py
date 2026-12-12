"""Self-contained interactive HTML Compiler Inspector and static benchmark plots."""

from __future__ import annotations

import html
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .compiler import CompiledGraph

_CSS = """
:root {
  --bg: #faf9f6; --surface: #ffffff; --ink: #1e1e24;
  --muted: #666876; --border: #e7e5df;
  --coral: #e76f51; --teal: #2a9d8f; --indigo: #4361ee; --amber: #f4a261;
}
* { box-sizing: border-box; }
body { margin: 0; padding: 28px 32px 48px; background: var(--bg); color: var(--ink);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif; line-height: 1.45; }
.wrap { max-width: 1180px; margin: 0 auto; }
.header { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap;
  gap: 10px; border-bottom: 1px solid var(--border); padding-bottom: 14px; margin-bottom: 18px; }
.brand { font-size: 20px; font-weight: 700; letter-spacing: -0.02em; }
.brand span { color: var(--indigo); }
.sub { color: var(--muted); font-size: 13px; }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 18px; }
.kpi { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
.kpi-l { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
.kpi-v { font-size: 21px; font-weight: 700; margin-top: 2px; }
.tabs { display: flex; gap: 8px; margin-bottom: 14px; flex-wrap: wrap; }
.tab { border: 1px solid var(--border); background: var(--surface); color: var(--ink);
  padding: 7px 14px; border-radius: 8px; font-size: 13px; cursor: pointer; }
.tab.active { background: var(--ink); color: #fff; border-color: var(--ink); }
.panel { display: none; }
.panel.active { display: block; }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
  padding: 16px 18px; margin-bottom: 14px; }
.badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px;
  font-family: ui-monospace, Menlo, Consolas, monospace; font-weight: 600; }
.b-row_reduce { background: rgba(67,97,238,0.14); color: #2b44b8; }
.b-elementwise { background: rgba(42,157,143,0.14); color: #1a6d63; }
.b-matmul { background: rgba(231,111,81,0.14); color: #b5452a; }
.b-axis_reduce, .b-transpose, .b-reshape { background: rgba(244,162,97,0.18); color: #9a5a18; }
pre { margin: 10px 0 0; padding: 14px; border-radius: 10px; background: #181a20; color: #eceef4;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; overflow-x: auto; }
.split { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
@media (max-width: 900px) { .split { grid-template-columns: 1fr; } }
"""


def save_compiler_html(
    compiled: CompiledGraph,
    path: str | Path,
    *,
    title: str = "loom Compiler Inspector",
) -> Path:
    """Save a self-contained HTML inspector showing IR, fusion groups, memory pool, and CUDA C."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    sched = compiled.schedule
    mem = compiled.memory_plan
    rep = compiled.opt_report

    kernel_cards: list[str] = []
    for k, gk in zip(sched.kernels, compiled.generated_kernels, strict=True):
        ops = [
            compiled.graph.nodes[nid].op.value
            for nid in k.node_ids
            if compiled.graph.nodes[nid].op.value != "const"
        ]
        launch = f"grid={gk.grid} · block={gk.block}" if gk is not None else "zero-copy alias"
        kernel_cards.append(
            f'<div class="card">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px">'
            f'  <div><strong>{html.escape(k.name)}</strong> '
            f'  <span class="badge b-{k.kind.value}">{k.kind.value}</span></div>'
            f'  <div class="sub">{html.escape(launch)} · shape={list(k.shape)}</div>'
            f'</div>'
            f'<div class="sub" style="margin-top:8px">Fused ops ({len(ops)}): '
            f'<code>{html.escape(" -> ".join(ops))}</code></div>'
            f'</div>'
        )

    # Simple inline SVG timeline for static VRAM buffer reuse
    n_steps = max(1, len(sched.kernels))
    n_slots = max(1, len(mem.pool_slot_bytes))
    svg_h = 44 + n_slots * 32
    palette = ["#4361ee", "#2a9d8f", "#e76f51", "#f4a261", "#8b5cf6", "#0ea5e9"]
    svg_rects: list[str] = []
    for sid, sz in enumerate(mem.pool_slot_bytes):
        y = 26 + sid * 32
        svg_rects.append(
            f'<text x="8" y="{y + 16}" font-size="11" fill="#666876" font-family="monospace">'
            f'slot {sid} ({sz / 1024:.0f} KB)</text>'
        )
        svg_rects.append(
            f'<rect x="135" y="{y}" width="840" height="22" rx="4" fill="#f2f1ec"/>'
        )
    for lt in mem.lifetimes:
        x0 = 135 + (lt.birth / n_steps) * 840
        w = max(12.0, ((lt.death - lt.birth + 1) / n_steps) * 840 - 3)
        y = 26 + lt.slot_id * 32
        col = palette[lt.node_id % len(palette)]
        svg_rects.append(
            f'<rect x="{x0:.1f}" y="{y + 2}" width="{w:.1f}" height="18" rx="4" fill="{col}" opacity="0.88">'
            f'<title>%{lt.node_id} shape={list(lt.shape)} ({lt.nbytes / 1024:.1f} KB) steps [{lt.birth}..{lt.death}]</title></rect>'
        )
        if w > 36:
            svg_rects.append(
                f'<text x="{x0 + 5:.1f}" y="{y + 14}" font-size="10" fill="#fff" font-family="monospace">%{lt.node_id}</text>'
            )

    mem_svg = (
        f'<svg viewBox="0 0 990 {svg_h}" style="width:100%;height:auto">'
        + "".join(svg_rects)
        + "</svg>"
        if mem.lifetimes
        else '<div class="sub">All intermediates fused into registers (0 intermediate VRAM buffers allocated).</div>'
    )

    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>{_CSS}</style></head>
<body><div class="wrap">
  <div class="header">
    <div class="brand">loom<span>.</span> {html.escape(title)}</div>
    <div class="sub">backend: {html.escape(compiled.backend)} · {rep.summary()}</div>
  </div>
  <div class="kpis">
    <div class="kpi"><div class="kpi-l">Kernel Fusion</div><div class="kpi-v">{sched.naive_kernel_count} → {sched.fused_kernel_count}</div></div>
    <div class="kpi"><div class="kpi-l">HBM Traffic Saved</div><div class="kpi-v">{sched.traffic_reduction:.2f}×</div></div>
    <div class="kpi"><div class="kpi-l">VRAM Pool Slots</div><div class="kpi-v">{len(mem.lifetimes)} → {len(mem.pool_slot_bytes)}</div></div>
    <div class="kpi"><div class="kpi-l">Intermediate VRAM Saved</div><div class="kpi-v">{mem.savings_pct:.1f}%</div></div>
  </div>
  <div class="tabs">
    <button class="tab active" data-p="p-sched">Fused Schedule</button>
    <button class="tab" data-p="p-cuda">Generated CUDA C</button>
    <button class="tab" data-p="p-mem">VRAM Liveness Pool</button>
    <button class="tab" data-p="p-ir">SSA IR (Before / After)</button>
  </div>
  <div id="p-sched" class="panel active">{"".join(kernel_cards)}</div>
  <div id="p-cuda" class="panel"><div class="card"><pre>{html.escape(compiled.cuda_source())}</pre></div></div>
  <div id="p-mem" class="panel"><div class="card">{mem_svg}</div></div>
  <div id="p-ir" class="panel">
    <div class="split">
      <div class="card"><strong>Raw Traced IR ({len(compiled.raw_graph.nodes)} nodes)</strong><pre>{html.escape(compiled.raw_graph.pretty())}</pre></div>
      <div class="card"><strong>Optimized SSA IR ({len(compiled.graph.nodes)} nodes)</strong><pre>{html.escape(compiled.graph.pretty())}</pre></div>
    </div>
  </div>
</div>
<script>
document.querySelectorAll('.tab').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById(btn.dataset.p).classList.add('active');
  }});
}});
</script>
</body></html>"""
    out.write_text(doc, encoding="utf-8")
    return out


def plot_fusion_benchmarks(
    rows: list[dict[str, Any]],
    path: str | Path,
    *,
    gpu_name: str,
    peak_gbs: float,
    dpi: int = 200,
) -> Path:
    """Render a 2-panel latency & GDDR7 memory-bandwidth chart comparing loom vs eager PyTorch."""
    import matplotlib.pyplot as plt
    import numpy as np

    labels = [str(r["name"]) for r in rows]
    torch_us = [float(r["torch_us"]) for r in rows]
    unfused_us = [float(r["loom_unfused_us"]) for r in rows]
    fused_us = [float(r["loom_fused_us"]) for r in rows]
    torch_bw = [float(r["torch_gbs"]) for r in rows]
    fused_bw = [float(r["loom_fused_gbs"]) for r in rows]

    x = np.arange(len(labels))
    w = 0.26

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6), facecolor="#FAF9F6")
    for ax in (ax1, ax2):
        ax.set_facecolor("#FFFFFF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)

    # Panel 1: Execution latency (us)
    ax1.bar(x - w, torch_us, width=w, color="#E76F51", label="PyTorch eager (CUDA)")
    ax1.bar(x, unfused_us, width=w, color="#F4A261", label="loom (fusion off)")
    b_f = ax1.bar(x + w, fused_us, width=w, color="#2A9D8F", label="loom auto-fused (NVRTC)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
    ax1.set_ylabel("GPU kernel time (µs, lower is better)", fontsize=9)
    ax1.set_title("Kernel Latency · Fused NVRTC vs. Eager PyTorch", fontsize=10.5, fontweight="bold", pad=8)
    ax1.legend(frameon=False, fontsize=8.2, loc="upper left")

    ymax1 = max(max(torch_us), max(unfused_us))
    for i, bar in enumerate(b_f):
        sp = torch_us[i] / max(fused_us[i], 1e-9)
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + ymax1 * 0.025,
            f"{sp:.1f}×",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#1a6d63",
            family="monospace",
        )
    ax1.set_ylim(0, ymax1 * 1.32)

    # Panel 2: Effective memory bandwidth (GB/s) vs theoretical hardware roofline
    w2 = 0.34
    ax2.bar(x - w2 / 2, torch_bw, width=w2, color="#E76F51", alpha=0.88, label="PyTorch eager")
    b_bw = ax2.bar(x + w2 / 2, fused_bw, width=w2, color="#4361EE", label="loom auto-fused")
    ax2.axhline(peak_gbs, color="#1E1E24", linestyle="--", lw=1.4, label=f"HW peak ({peak_gbs:.0f} GB/s)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
    ax2.set_ylabel("Effective DRAM Bandwidth (GB/s)", fontsize=9)
    ax2.set_title("Memory Bandwidth Utilization vs. Hardware Roofline", fontsize=10.5, fontweight="bold", pad=8)
    ax2.legend(frameon=False, fontsize=8.2, loc="upper right", ncol=2)

    ymax2 = max(peak_gbs, max(fused_bw))
    ax2.set_ylim(0, ymax2 * 1.28)
    for bar in b_bw:
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + ymax2 * 0.02,
            f"{bar.get_height():.0f}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color="#2b44b8",
            family="monospace",
        )

    fig.suptitle(
        f"loom Auto-Fusing CUDA Compiler on {gpu_name}",
        fontsize=11.5,
        fontweight="bold",
        color="#1E1E24",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def plot_memory_plan(
    compiled: CompiledGraph,
    path: str | Path,
    *,
    title: str = "Static Liveness Analysis & VRAM Pool Reuse",
    dpi: int = 200,
) -> Path:
    """Render a clean Gantt chart of intermediate tensor live intervals across pooled VRAM slots."""
    import matplotlib.pyplot as plt

    mem = compiled.memory_plan
    n_slots = max(1, len(mem.pool_slot_bytes))
    n_steps = max(1, len(compiled.schedule.kernels))
    palette = ["#4361EE", "#2A9D8F", "#E76F51", "#F4A261", "#8B5CF6", "#0EA5E9"]

    fig, ax = plt.subplots(figsize=(9.6, max(3.4, 0.34 * n_slots + 1.5)), facecolor="#FAF9F6")
    ax.set_facecolor("#FFFFFF")

    for lt in mem.lifetimes:
        col = palette[lt.node_id % len(palette)]
        width = lt.death - lt.birth + 0.84
        ax.barh(
            lt.slot_id,
            width,
            left=lt.birth,
            height=0.66,
            color=col,
            alpha=0.88,
            edgecolor="#FFFFFF",
            linewidth=0.9,
        )
        if width >= 4.2:
            ax.text(
                lt.birth + width / 2,
                lt.slot_id,
                f"%{lt.node_id} ({lt.nbytes / 1024:.0f}K)",
                ha="center",
                va="center",
                fontsize=7.2,
                color="#FFFFFF",
                family="monospace",
                fontweight="bold",
            )

    ax.set_yticks(range(n_slots))
    ax.set_yticklabels(
        [f"Slot {i:2d} ({sz / 1024:>3.0f} KB)" for i, sz in enumerate(mem.pool_slot_bytes)],
        fontsize=7.8,
        family="monospace",
    )
    ax.set_xlim(-0.2, n_steps + 0.2)
    ax.set_xlabel("Fused Kernel Execution Step", fontsize=9)
    ax.invert_yaxis()
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(
        f"{title}\n{len(mem.lifetimes)} intermediate tensors → {n_slots} pooled slots  |  "
        f"{mem.naive_intermediate_bytes / 1e6:.2f} MB → {mem.planned_pool_bytes / 1e6:.2f} MB "
        f"({mem.savings_pct:.1f}% VRAM saved)",
        fontsize=10.2,
        fontweight="bold",
        color="#1E1E24",
        pad=10,
    )

    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out
