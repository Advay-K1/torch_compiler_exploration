"""Figures for the blog. Every figure is written as SVG (HTML) and PDF (LaTeX) into blog/figures/.

    python blog/figures.py

Data figures read the measurements in results/h200 (profiler traces, benchmark logs, nvidia-smi log,
memory.json); diagrams are drawn from the kernel's actual parameters.
"""
import json
import os
import re
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "h200"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

# Reference categorical palette (light mode), used in fixed slot order.
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, GRAY, PALE = "#191919", "#666666", "#e6e6e6", "#b3b3b3", "#f4f4f4"
# Series colors follow the entity in every chart.
VAR = {"eager": C[0], "compile": C[1], "autotune": C[2], "cublas_gemms": C[3], "custom_inplace": C[4],
       "custom": C[5]}
LABEL = {"eager": "eager", "compile": "torch.compile", "autotune": "max-autotune", "cublas_gemms": "cuBLAS, 3 GEMMs only",
         "custom_inplace": "custom (in place)", "custom": "custom (out of place)"}
CAT = {"gemm": C[0], "norm": C[1], "silu": C[2], "res": C[3]}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRAY, "axes.linewidth": 0.8,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "grid.color": GRID,
    "grid.linewidth": 0.8, "legend.frameon": False, "svg.fonttype": "path", "pdf.fonttype": 42,
    "figure.dpi": 110,
})
MONO = "DejaVu Sans Mono"
HIDDEN, INTER = 4096, 12288


def save(fig, name):
    for ext in ("svg", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.06, facecolor="white")
    if os.environ.get("PREVIEW"):                     # PNG copies for a quick look
        fig.savefig(Path(os.environ["PREVIEW"]) / f"{name}.png", bbox_inches="tight", facecolor="white", dpi=90)
    plt.close(fig)
    print("wrote", name)


def box(ax, x, y, w, h, text="", fc=PALE, ec=GRAY, fs=9, color=INK, mono=False, r=0.04, lw=0.8, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color,
                family=MONO if mono else None, **kw)


def arrow(ax, p, q, color=INK2, lw=1.0, style="-|>", ms=9, **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0, **kw))


# ------------------------------------------------------------------ data
def bench_table():
    """{variant: {S: ms}} from the final benchmark log."""
    t = {}
    S = None
    for line in (RES / "bench_v2_reduce_add.log").read_text().splitlines():
        m = re.match(r"\s+S=(\d+):", line)
        if m:
            S = int(m.group(1))
            continue
        m = re.match(r"\s{4}(\w+)\s+([\d.]+) ms\s+([\d.]+) TFLOP/s", line)
        if m and S:
            t.setdefault(m.group(1), {})[S] = float(m.group(2))
        if line.startswith("torch") and t:
            break
    return t


def last_call(variant, n):
    ev = [e for e in json.loads((RES / f"trace_{variant}_S4096.json").read_text())["traceEvents"]
          if e.get("cat") == "kernel"]
    ev.sort(key=lambda e: e["ts"])
    ev = ev[-n:]
    t0 = ev[0]["ts"]
    return [(e["ts"] - t0, e["dur"], e["name"]) for e in ev]


# ------------------------------------------------------------------ 1. the block
def fig_block():
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.set_xlim(0, 22)
    ax.set_ylim(-2.3, 2.5)
    ax.axis("off")
    h = 0.9

    def node(x, y, w, title, shape, fc=PALE):
        box(ax, x, y - h / 2, w, h, fc=fc)
        ax.text(x + w / 2, y + 0.13, title, ha="center", va="center", fontsize=9.5, weight="bold")
        ax.text(x + w / 2, y - 0.2, shape, ha="center", va="center", fontsize=8.5, color=INK2, family=MONO)

    def op(x, y, w, title, sub, c):
        box(ax, x, y - h / 2, w, h, fc="white", ec=c, lw=1.6)
        ax.text(x + w / 2, y + 0.13, title, ha="center", va="center", fontsize=9.5)
        ax.text(x + w / 2, y - 0.2, sub, ha="center", va="center", fontsize=8, color=INK2, family=MONO)

    node(0, 0, 2.0, "x", "[S, 4096]")
    op(2.6, 0, 2.2, "RMSNorm", "w⊙x/rms(x)", CAT["norm"])
    node(5.4, 0, 2.0, "n", "[S, 4096]")
    op(8.0, 1.2, 2.6, "gate_proj", "n · W_gᵀ", CAT["gemm"])
    op(8.0, -1.2, 2.6, "up_proj", "n · W_uᵀ", CAT["gemm"])
    ax.text(9.3, 1.8, "W_g [12288×4096]", ha="center", fontsize=8, color=INK2, family=MONO)
    ax.text(9.3, -1.95, "W_u [12288×4096]", ha="center", fontsize=8, color=INK2, family=MONO)
    node(11.2, 1.2, 2.0, "g", "[S, 12288]")
    node(11.2, -1.2, 2.0, "u", "[S, 12288]")
    op(13.8, 0, 2.2, "SiLU(g) ⊙ u", "elementwise", CAT["silu"])
    node(16.6, 0, 1.9, "h", "[S, 12288]")
    op(16.6, -1.75, 1.9, "down_proj", "h · W_dᵀ", CAT["gemm"])
    ax.text(17.55, -2.35, "W_d [4096×12288]", ha="center", fontsize=8, color=INK2, family=MONO)
    box(ax, 19.2, -0.35, 0.7, 0.7, "+", fc="white", ec=CAT["res"], lw=1.6, fs=13)
    node(20.4, 0, 1.6, "y", "[S, 4096]")

    y0 = 0
    arrow(ax, (2.0, y0), (2.6, y0))
    arrow(ax, (4.8, y0), (5.4, y0))
    arrow(ax, (7.4, 0.1), (8.0, 1.0), connectionstyle="arc3,rad=-0.15")
    arrow(ax, (7.4, -0.1), (8.0, -1.0), connectionstyle="arc3,rad=0.15")
    arrow(ax, (10.6, 1.2), (11.2, 1.2))
    arrow(ax, (10.6, -1.2), (11.2, -1.2))
    arrow(ax, (13.2, 1.0), (13.8, 0.15), connectionstyle="arc3,rad=-0.15")
    arrow(ax, (13.2, -1.0), (13.8, -0.15), connectionstyle="arc3,rad=0.15")
    arrow(ax, (16.0, 0), (16.6, 0))
    arrow(ax, (17.55, -0.45), (17.55, -1.3))
    arrow(ax, (18.5, -1.75), (19.55, -0.35), connectionstyle="arc3,rad=0.25")
    arrow(ax, (19.9, 0), (20.4, 0))
    # residual
    ax.plot([1.0, 1.0, 19.55], [0.45, 2.2, 2.2], color=CAT["res"], lw=1.4)
    arrow(ax, (19.55, 2.2), (19.55, 0.35), color=CAT["res"], lw=1.4)
    ax.text(10.3, 2.32, "residual: y = x + MLP(RMSNorm(x))", ha="center", fontsize=9, color=INK2)
    save(fig, "block")


# ------------------------------------------------------------------ 2. roofline vs S
def fig_roofline(bt):
    import numpy as np
    S = np.logspace(np.log2(16), np.log2(32768), 200, base=2)
    flops = 6 * S * HIDDEN * INTER
    byts = 3 * HIDDEN * INTER * 2 + S * HIDDEN * 2 * 3 + S * INTER * 2 * 2   # weights, x/y/res, h write+read
    peak, bw = 850e12, 4.30e12
    att = np.minimum(peak, flops / byts * bw) / 1e12
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    ax.plot(S, att, color=INK2, lw=1.5)
    ax.axhline(989, color=GRAY, lw=0.8)
    ax.text(18, 989 + 12, "989 TFLOP/s: datasheet dense bf16", fontsize=8, color=INK2)
    ax.text(18, 850 - 45, "850 TFLOP/s: measured at the power-capped clock", fontsize=8, color=INK2)
    ax.text(40, 75, "bound by HBM\n(weights read once)", fontsize=8, color=INK2, ha="left")
    for v in ["custom_inplace", "compile", "eager"]:
        xs = sorted(bt[v])
        ys = [6 * s * HIDDEN * INTER / (bt[v][s] * 1e-3) / 1e12 for s in xs]
        ax.plot(xs, ys, "o-", color=VAR[v], lw=2, ms=6, mec="white", mew=1.2, label=LABEL[v])
    ax.set_xscale("log", base=2)
    ax.set_xticks([16, 64, 256, 1024, 4096, 16384])
    ax.set_xticklabels(["16", "64", "256", "1K", "4K", "16K"])
    ax.set_ylim(0, 1050)
    ax.set_xlabel("prompt length S (tokens)")
    ax.set_ylabel("TFLOP/s")
    ax.axvline(200, color=GRID, lw=0.8, zorder=0)
    ax.text(210, 420, "ridge ≈ 200 tokens", fontsize=8, color=INK2, rotation=90, va="center")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=8.5)
    save(fig, "roofline")


# ------------------------------------------------------------------ 2b. per-kernel roofline
def kernel_points():
    """(label, category, implementation, GFLOP, compulsory MB, µs) for the kernels of one call at S = 4096.
    µs from the profiler tables (a short burst, before the power cap lowers the clock). Elementwise FLOPs are
    approximate (operations per element); bytes are each kernel's compulsory HBM reads + writes."""
    S, MB = 4096, 1e6
    x, h, W = S * HIDDEN * 2 / MB, S * INTER * 2 / MB, HIDDEN * INTER * 2 / MB
    G = 2 * S * HIDDEN * INTER / 1e9
    return [
        ("cuBLAS GEMM", "gemm", "compile", G, x + W + h, 516.4),
        ("Triton mm + residual", "gemm", "autotune", G, h + W + 2 * x, 533.1),
        ("custom gate/up", "gemm", "custom", 2 * G, x + 2 * W + h, 1062.7),
        ("custom down", "gemm", "custom", G, h + W + 2 * x, 513.8),
        ("SiLU × up", "silu", "compile", 5 * S * INTER / 1e9, 3 * h, 67.1),
        ("RMSNorm", "norm", "compile", 4 * S * HIDDEN / 1e9, 2 * x, 22.0),
        ("residual add", "res", "compile", S * HIDDEN / 1e9, 3 * x, 21.5),
        ("rms_scale", "norm", "custom", 2 * S * HIDDEN / 1e9, x, 9.2),
        ("eager neg", "silu", "eager", S * INTER / 1e9, 4 * h, 96.8),
        ("eager divide", "silu", "eager", S * INTER / 1e9, 6 * h, 139.8),
    ]


def fig_roofline_kernels():
    import numpy as np
    from matplotlib.lines import Line2D
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.35})
    ai = np.logspace(-1.5, 4, 300)
    ax.plot(ai, np.minimum(989, ai * 4.8), color=GRAY, lw=1.2)
    ax.plot(ai, np.minimum(850, ai * 4.3), color=INK2, lw=1.5)
    ax.text(6, 40, "HBM roof", rotation=36, fontsize=8, color=INK2)
    ax.text(0.06, 1300, "tensor-core roof: 989 datasheet / 850 measured", fontsize=8, color=INK2)
    marks = {"eager": "s", "compile": "o", "autotune": "^", "custom": "D"}
    pts = kernel_points()
    for lab, cat, impl, gf, mb, us in pts:
        ax.plot(gf * 1e9 / (mb * 1e6), gf / (us * 1e-6) / 1e3, marks[impl], color=CAT[cat], ms=8, mec="white",
                mew=1.2, zorder=3)
    ax.annotate("elementwise and norm kernels:\non the bandwidth roof", (1.0, 3.5), xytext=(1.6, 0.25), fontsize=8,
                color=INK, arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8))
    ax.annotate("matmuls: under the\ncompute roof (right)", (1800, 790), xytext=(40, 4), fontsize=8, color=INK,
                arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.03, 8000)
    ax.set_ylim(0.15, 3000)
    ax.set_xlabel("arithmetic intensity (FLOP per byte of HBM traffic)")
    ax.set_ylabel("achieved TFLOP/s")
    ax.grid(True, which="major")
    ax.set_axisbelow(True)
    hs = [Line2D([], [], marker=m, ls="", color=INK2, ms=7) for m in marks.values()]
    ax.legend(hs, ["eager", "torch.compile", "max-autotune", "custom"], loc="center left", bbox_to_anchor=(0, 0.62),
              fontsize=8)
    gem = [p for p in pts if p[1] == "gemm"]
    for k, (lab, cat, impl, gf, mb, us) in enumerate(gem):
        t = gf / (us * 1e-6) / 1e3
        bx.barh(k, t, height=0.6, color=C[0] if impl == "custom" else GRAY)
        bx.text(t - 10, k, f"{t:.0f}", va="center", ha="right", color="white", fontsize=8.5, weight="bold")
    bx.set_yticks(range(len(gem)))
    bx.set_yticklabels([g[0] for g in gem])
    bx.invert_yaxis()
    for v, lab in [(850, "850"), (989, "989")]:
        bx.axvline(v, color=INK2 if v == 850 else GRAY, lw=1.2)
        bx.text(v, -0.75, lab, ha="center", fontsize=8, color=INK2)
    bx.set_xlim(0, 1050)
    bx.set_xlabel("TFLOP/s (profiled burst, S = 4096)")
    bx.tick_params(axis="y", length=0)
    bx.spines["left"].set_visible(False)
    save(fig, "roofline_kernels")


# ------------------------------------------------------------------ 3. compile stack
def fig_stack():
    layers = [
        ("Python", "MLPBlock.forward", "mlp.py", "#ffffff"),
        ("TorchDynamo", "bytecode → FX graph (torch ops)", "TORCH_LOGS=graph_code", PALE),
        ("AOTAutograd", "functionalize, decompose → ATen/prims graph", "fx_graph_readable.py", PALE),
        ("Inductor: lowering", "ATen → loop-level IR (Pointwise, Reduction, ExternKernel)", "ir_pre_fusion.txt", PALE),
        ("Inductor: scheduler", "fusion, buffer reuse, (autotuning)", "ir_post_fusion.txt · TORCH_LOGS=fusion", PALE),
        ("Inductor: codegen", "Triton kernels + Python wrapper calling cuBLAS", "output_code.py", PALE),
        ("Triton compiler", "TTIR → TTGIR → LLVM IR → PTX", "*.ttir  *.ttgir  *.llir  *.ptx", PALE),
        ("ptxas", "PTX → SASS machine code", "*.cubin   (cuobjdump -sass)", PALE),
        ("GPU", "6 kernel launches per call", "torch.profiler / nsys", "#ffffff"),
    ]
    fig, ax = plt.subplots(figsize=(11, 6.2))
    n = len(layers)
    ax.set_xlim(0, 12.2)
    ax.set_ylim(-0.2, n * 0.7 + 0.1)
    ax.axis("off")
    for i, (name, what, art, fc) in enumerate(layers):
        y = (n - 1 - i) * 0.7
        ec = CAT["gemm"] if name.startswith("Inductor") else (C[6] if name in ("Triton compiler", "ptxas") else GRAY)
        box(ax, 0, y, 7.6, 0.5, fc=fc, ec=ec, lw=1.3 if ec != GRAY else 0.8)
        ax.text(0.15, y + 0.25, name, va="center", fontsize=9.5, weight="bold")
        ax.text(2.45, y + 0.25, what, va="center", fontsize=8.3, color=INK2)
        ax.text(7.85, y + 0.25, art, va="center", fontsize=8.3, family=MONO, color=INK)
        if i < n - 1:
            arrow(ax, (0.6, y), (0.6, y - 0.2), ms=8)
    ax.text(7.85, n * 0.7 - 0.05, "what you can look at", fontsize=8.5, color=INK2, style="italic")
    save(fig, "compile_stack")


# ------------------------------------------------------------------ 4. fusion map
def fig_fusion():
    ops = [("convert → f32", "norm"), ("x * x", "norm"), ("sum(-1)", "norm"), ("/ 4096", "norm"), ("+ eps", "norm"),
           ("sqrt", "norm"), ("x / sqrt", "norm"), ("convert → bf16", "norm"), ("w * x", "norm"),
           ("mm  gate", "g1"), ("convert → f32", "silu"), ("neg", "silu"), ("exp", "silu"), ("+ 1", "silu"),
           ("x / (1+e)", "silu"), ("convert → bf16", "silu"), ("mm  up", "g2"), ("silu * up", "silu"),
           ("mm  down", "g3"), ("x + mlp", "res")]
    default = {"norm": ("triton_red_…_0", CAT["norm"]), "g1": ("cuBLAS mm", CAT["gemm"]),
               "g2": ("cuBLAS mm", CAT["gemm"]), "silu": ("triton_poi_…_1", CAT["silu"]),
               "g3": ("cuBLAS mm", CAT["gemm"]), "res": ("triton_poi_…_2", CAT["res"])}
    fig, axs = plt.subplots(1, 3, figsize=(10, 5.6), gridspec_kw={"width_ratios": [1.1, 1, 1]})
    n = len(ops)
    for ax in axs:
        ax.set_xlim(0, 3)
        ax.set_ylim(-0.6, n + 0.2)
        ax.axis("off")
    a0 = axs[0]
    a0.set_title("ATen graph (20 nodes)", fontsize=9.5, loc="left")
    for i, (o, k) in enumerate(ops):
        y = n - 1 - i
        box(a0, 0.2, y + 0.08, 2.6, 0.8, o, fc="white", ec=GRAY, fs=8.5, mono=True)

    def column(ax, title, mapping, fused_down):
        ax.set_title(title, fontsize=9.5, loc="left")
        for i, (o, k) in enumerate(ops):
            y = n - 1 - i
            key = "g3" if (fused_down and k == "res") else k
            c = CAT["gemm"] if key == "g3" and fused_down else mapping[key][1]
            box(ax, 0.2, y + 0.08, 0.55, 0.8, fc=c, ec="white", lw=1.5)
        # kernel labels at group starts
        seen = []
        for i, (o, k) in enumerate(ops):
            key = "g3" if (fused_down and k == "res") else k
            if key in seen:
                continue
            seen.append(key)
            y = n - 1 - i
            name = mapping[key][0]
            if fused_down and key == "g3":
                name = "triton_tem_…_2  (mm + residual)"
            ax.text(0.9, y + 0.48, name, va="center", fontsize=8.3, family=MONO)
        ax.text(0.2, -0.45, f"{len(seen)} kernels", fontsize=9, color=INK2)
    column(axs[1], "torch.compile (default)", default, False)
    column(axs[2], "max-autotune", default, True)
    save(fig, "fusion")


# ------------------------------------------------------------------ 5. timelines
def categorize(seq):
    gemm = [i for i, (_, _, nm) in enumerate(seq) if "nvjet" in nm or "mlp_kernel" in nm or "triton_tem" in nm]
    out = []
    for i, (t, d, nm) in enumerate(seq):
        if i in gemm:
            c = "gemm"
        elif i < gemm[0]:
            c = "norm"
        elif i > gemm[-1]:
            c = "res"
        else:
            c = "silu"
        out.append((t, d, nm, c))
    return out


def fig_timeline():
    rows = [("eager", 20, ["gate", "up", "down"]), ("compile", 6, ["gate", "up", "down"]),
            ("autotune", 5, ["gate", "up", "down + residual"]),
            ("custom_inplace", 3, ["gate + up + norm scale + SiLU·mul", "down + residual"])]
    fig, ax = plt.subplots(figsize=(10.5, 3.3))
    for r, (v, n, names) in enumerate(rows):
        seq = categorize(last_call(v, n))
        y = len(rows) - 1 - r
        gi = 0
        end = seq[-1][0] + seq[-1][1]
        for t, d, nm, c in seq:
            ax.broken_barh([(t, d)], (y - 0.32, 0.64), facecolors=CAT[c], edgecolors="white", linewidth=1.2)
            if c == "gemm":
                ax.text(t + d / 2, y, names[gi], ha="center", va="center", fontsize=8, color="white", weight="bold")
                gi += 1
        ax.text(end + 25, y, f"{end / 1000:.2f} ms · {n} launches", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([LABEL[v] for v, _, _ in rows][::-1])
    ax.set_xlim(0, 3150)
    ax.set_xlabel("µs from the first kernel of one call (S = 4096, one profiled call)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    hs = [Rectangle((0, 0), 1, 1, fc=CAT[k]) for k in ["gemm", "norm", "silu", "res"]]
    ax.legend(hs, ["matmul (cuBLAS / Triton template / custom)", "RMSNorm", "SiLU · up", "residual add"],
              ncol=4, loc="upper center", bbox_to_anchor=(0.45, 1.18), fontsize=8.5, handlelength=1.2)
    save(fig, "timeline")


# ------------------------------------------------------------------ 6. HBM traffic
def traffic():
    MB = 1e6
    x = 4096 * HIDDEN * 2 / MB          # bf16 [S,4096] at S=4096
    h = 4096 * INTER * 2 / MB           # bf16 [S,12288]
    W = HIDDEN * INTER * 2 / MB         # one weight matrix
    f = lambda t: 2 * t                 # fp32 version of a bf16 tensor  # noqa: E731
    eager = {
        "norm": (x + f(x)) + (f(x) + f(x)) + f(x) + (f(x) + f(x)) + (f(x) + x) + (x + x),
        "silu": (h + f(h)) + 2 * f(h) + 2 * f(h) + 2 * f(h) + (2 * f(h) + f(h)) + (f(h) + h) + 3 * h,
        "res": 3 * x,
        "gemm": 2 * (x + W + h) + (h + W + x),   # gate, up: read n + W, write [S,12288]; down: read h + W, write y
    }
    compile_ = {"norm": x + x + x, "gemm": 2 * (x + W + h) + (h + W + x), "silu": 3 * h, "res": 3 * x}
    custom = {"norm": x, "gemm": (x + 2 * W + h) + (h + W), "silu": 0, "res": 2 * x}
    return {"eager": eager, "compile": compile_, "custom_inplace": custom}


def fig_traffic():
    t = traffic()
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    order = ["custom_inplace", "compile", "eager"]
    parts = [("gemm", "matmuls"), ("norm", "RMSNorm"), ("silu", "SiLU · up"), ("res", "residual")]
    for i, v in enumerate(order):
        left = 0
        for k, lab in parts:
            w = t[v][k]
            if w > 0:
                ax.barh(i, w, left=left, height=0.6, color=CAT[k], edgecolor="white", linewidth=2,
                        label=lab if i == 2 else None)
            left += w
        ax.text(left + 40, i, f"{left / 1000:.2f} GB", va="center", fontsize=9)
    ax.set_yticks(range(3))
    ax.set_yticklabels([LABEL[v] for v in order])
    ax.set_xlabel("compulsory HBM traffic per call, MB (S = 4096; each kernel reads its inputs and writes its outputs once)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 5200)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.45, 1.25), fontsize=8.5, handlelength=1.2)
    save(fig, "traffic")
    return t


# ------------------------------------------------------------------ 7. tiling
def fig_tiling():
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    ax.set_xlim(-0.6, 11.4)
    ax.set_ylim(-1.2, 8.0)
    ax.set_aspect("equal")
    ax.axis("off")
    K, S, N = 3.0, 4.2, 7.0                        # drawing sizes (not to scale)
    bx, by = 3.6, 4.6                              # B = Wᵀ (K×N), top right
    ax_, ay = 0.0, 0.0                             # A = x (S×K), bottom left
    cx, cy = 3.6, 0.0                              # C (S×N)
    ax.add_patch(Rectangle((bx, by), N, K, fc=PALE, ec=GRAY))
    ax.add_patch(Rectangle((ax_, ay), K, S, fc=PALE, ec=GRAY))
    ax.add_patch(Rectangle((cx, cy), N, S, fc=PALE, ec=GRAY))
    tw, th = 1.1, 0.7                              # tile: 256 cols × 128 rows
    tcx, tcy = cx + 3 * tw, cy + S - 3 * th
    ax.add_patch(Rectangle((tcx, tcy), tw, th, fc=CAT["gemm"], ec="white"))
    ax.add_patch(Rectangle((ax_, tcy), K, th, fc="#cce3fd", ec=CAT["gemm"], lw=0.8))
    ax.add_patch(Rectangle((tcx, by), tw, K, fc="#cce3fd", ec=CAT["gemm"], lw=0.8))
    nk = 8
    for k in range(nk):
        ax.plot([ax_ + k * K / nk] * 2, [tcy, tcy + th], color="white", lw=0.8)
        ax.plot([tcx, tcx + tw], [by + K - k * K / nk] * 2, color="white", lw=0.8)
    k = 2
    ax.add_patch(Rectangle((ax_ + k * K / nk, tcy), K / nk, th, fc=CAT["norm"], ec="white"))
    ax.add_patch(Rectangle((tcx, by + K - (k + 1) * K / nk), tw, K / nk, fc=CAT["norm"], ec="white"))
    ax.text(ax_ + K / 2, ay - 0.4, "A = x   [S × 4096]", ha="center", fontsize=9.5, weight="bold")
    ax.text(bx + N / 2, by + K + 0.2, "B = Wᵀ   [4096 × 12288]   (W stored row-major, 256 rows per tile)", ha="center",
            fontsize=9.5, weight="bold")
    ax.text(cx + N / 2, cy - 0.55, "C = x·Wᵀ   [S × 12288]\none CTA computes one 128 × 256 tile at a time",
            ha="center", fontsize=9.5, weight="bold")
    arrow(ax, (ax_ + (k + 0.5) * K / nk, tcy + th + 0.05), (ax_ + (k + 0.5) * K / nk, S + 0.9), color=CAT["norm"])
    ax.text(0.0, S + 1.0, "one ring slot (orange):\n128×64 of x + 256×64 of W\n= 48 KB, loaded by TMA",
            fontsize=8.5, color=INK, va="bottom")
    ax.annotate("", (tcx + tw / 2, tcy + th), (tcx + tw / 2, by), arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.6, ls=":"))
    ax.text(tcx + tw + 0.15, tcy + th / 2, "accumulate over\nK / 64 = 64 slots", fontsize=8, va="center", color=INK2)
    save(fig, "tiling")


# ------------------------------------------------------------------ 8. ring pipeline
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(10, 2.9))
    L, M, N = 3.0, 1.0, 12                  # load latency, MMA time per slot (illustrative units), iterations
    mma_end = {}
    load_issue = {}
    load_done = {}
    for i in range(4):
        load_issue[i] = 0.0
        load_done[i] = L
    t = 0.0
    for i in range(N):
        start = max(t, load_done[i])
        mma_end[i] = start + M
        t = mma_end[i]
        # slot i is released once MMA i has drained (wgmma.wait in iteration i+1): last warp issues load i+4
        rel = mma_end[i]
        load_issue[i + 4] = rel
        load_done[i + 4] = rel + L
    rows = {"TMA → slot": 2, "WG0  WGMMA": 1, "WG1  WGMMA": 0}
    for i in range(N + 4):
        s = i % 4
        if load_issue[i] > mma_end[N - 1]:
            continue
        lane = 2 + 0.22 * (s - 1.5)
        ax.broken_barh([(load_issue[i], L)], (lane - 0.1, 0.2), facecolors=C[[0, 1, 2, 6][s]], alpha=0.9,
                       edgecolors="white", lw=0.6)
    for i in range(N):
        s = i % 4
        for y in (1, 0):
            ax.broken_barh([(mma_end[i] - M, M)], (y - 0.3, 0.6), facecolors=C[[0, 1, 2, 6][s]],
                           edgecolors="white", lw=1.5)
            ax.text(mma_end[i] - M / 2, y, f"k{i}", ha="center", va="center", fontsize=8, color="white")
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["WG1  wgmma × 4", "WG0  wgmma × 4", "TMA loads\n(4 slots)"])
    ax.set_xlim(-0.2, mma_end[N - 1] + 0.3)
    ax.set_xticks([])
    ax.set_xlabel("time  (illustrative: load latency ≈ 3 × one slot of MMA work)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.annotate("last warp done with slot k0\nissues the load of k4", xy=(mma_end[0], 2 + 0.22 * -1.5), xytext=(5.8, 2.85),
                fontsize=8, color=INK2, arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8), ha="left")
    hs = [Rectangle((0, 0), 1, 1, fc=C[[0, 1, 2, 6][s]]) for s in range(4)]
    ax.legend(hs, [f"slot {s}" for s in range(4)], ncol=4, loc="upper left", bbox_to_anchor=(0.0, 1.32), fontsize=8.5,
              handlelength=1.2)
    ax.set_ylim(-0.5, 3.1)
    save(fig, "pipeline")


# ------------------------------------------------------------------ 9. warpgroups & registers
def fig_registers():
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.0), gridspec_kw={"width_ratios": [1.05, 1.3], "wspace": 0.6})
    a.set_xlim(-2.2, 8.4)
    a.set_ylim(-1.2, 4.6)
    a.set_aspect("equal")
    a.axis("off")
    for w in range(8):
        wg = w // 4
        y = 4 - (w + 1) * 0.5
        a.add_patch(Rectangle((0, y), 8, 0.5, fc=[C[0], C[6]][wg], alpha=0.35 + 0.15 * (w % 4 % 2), ec="white", lw=1))
    a.text(-0.15, 3.0, "WG0\nrows 0–63", ha="right", va="center", fontsize=8.5)
    a.text(-0.15, 1.0, "WG1\nrows 64–127", ha="right", va="center", fontsize=8.5)
    a.text(4, 4.2, "output tile: 128 rows × 256 columns, FP32", ha="center", fontsize=9, weight="bold")
    a.text(4, -0.2, "4 warps × 16 rows per warpgroup\none m64n256k16 WGMMA per 16 of K", ha="center", va="top", fontsize=8.5, color=INK2)
    parts = [("FP32 accumulator (64×256 / 128 threads)", 128, C[0]), ("SiLU(gate) kept as packed bf16", 64, C[2]),
             ("addresses, loop state, epilogue", 63, GRAY)]
    left = 0
    for lab, n, c in parts:
        b.barh(1, n, left=left, color=c, height=0.5, edgecolor="white", linewidth=2)
        b.text(left + n / 2, 1, str(n), ha="center", va="center", color="white", fontsize=9, weight="bold")
        left += n
    b.barh(0, 128, color=C[0], height=0.5, edgecolor="white", linewidth=2)
    b.barh(0, 35, left=128, color=GRAY, height=0.5, edgecolor="white", linewidth=2)
    b.text(64, 0, "128", ha="center", va="center", color="white", fontsize=9, weight="bold")
    b.text(170, 0, "163 registers", va="center", fontsize=8.5, color=INK2)
    b.axvline(255, color=INK2, lw=0.8)
    b.text(255, 1.55, "255 = hardware limit per thread", fontsize=8, color=INK2, ha="right")
    b.set_yticks([0, 1])
    b.set_yticklabels(["down kernel", "gate/up kernel"])
    b.set_xlim(0, 270)
    b.set_ylim(-0.5, 1.8)
    b.set_xlabel("32-bit registers per thread")
    b.tick_params(axis="y", length=0)
    b.spines["left"].set_visible(False)
    hs = [Rectangle((0, 0), 1, 1, fc=c) for _, _, c in parts]
    b.legend(hs, [p[0] for p in parts], loc="upper left", bbox_to_anchor=(0, -0.32), ncol=1, fontsize=8, handlelength=1.2)
    save(fig, "registers")


# ------------------------------------------------------------------ 10. gate/up in one tile
def fig_gateup():
    fig, ax = plt.subplots(figsize=(10, 2.6))
    ax.set_xlim(0, 20)
    ax.set_ylim(-0.2, 2.5)
    ax.axis("off")
    y = 1.2
    box(ax, 0.0, y, 6.5, 0.7, "gate pass: 64 k-steps  →  acc = x·W_gᵀ", fc=CAT["gemm"], ec="white", color="white", fs=9)
    box(ax, 6.6, y, 2.6, 0.7, "g = SiLU(r·acc)\n→ 64 regs bf16", fc=CAT["silu"], ec="white", color="white", fs=8.5)
    box(ax, 9.3, y, 6.5, 0.7, "up pass: 64 k-steps  →  acc = x·W_uᵀ", fc=CAT["gemm"], ec="white", color="white", fs=9)
    box(ax, 15.9, y, 4.0, 0.7, "h = g ⊙ (r·acc) → bf16\n→ smem → TMA store", fc=CAT["silu"], ec="white", color="white", fs=8.5)
    ax.text(0, 2.15, "one 128 × 256 tile of h, one CTA; the ring keeps streaming across the boundary between passes",
            fontsize=9, color=INK2)
    ax.text(0, 0.75, "x tile rows are the same for both passes (L2 hits);  gate and up are never written to memory;",
            fontsize=8.5, color=INK2)
    ax.text(0, 0.35, "only h [S, 12288] leaves the SM.   Unfused: g and u are written (2 × 96 MB at S=4096) and read back.",
            fontsize=8.5, color=INK2)
    save(fig, "gateup")


# ------------------------------------------------------------------ 11. rasterization
def fig_raster():
    import numpy as np
    rows, cols, G, nsm = 32, 48, 16, 132
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"wspace": 0.3})
    for ax, grouped in zip(axs, [False, True]):
        wave = np.zeros((rows, cols))
        for t in range(rows * cols):
            if grouped:
                g, i = divmod(t, G * cols)
                r, c = g * G + i % G, i // G
            else:
                r, c = divmod(t, cols)
            wave[r, c] = t // nsm
        first = wave == 0
        img = np.where(first, 1.0, 0.0)
        ax.imshow(img, cmap=matplotlib.colors.ListedColormap([PALE, CAT["gemm"]]), aspect="auto",
                  extent=(0, cols, rows, 0), interpolation="nearest")
        for c in range(cols + 1):
            ax.axvline(c, color="white", lw=0.4)
        for r in range(rows + 1):
            ax.axhline(r, color="white", lw=0.4)
        wcols = int(first.any(axis=0).sum())
        wrows = int(first.any(axis=1).sum())
        title = "grouped: 16 row tiles at a time (shipped)" if grouped else "row-major order"
        ax.set_title(title, fontsize=9.5, loc="left")
        ax.set_xlabel(f"weight tiles (256 rows of W each)\nfirst wave reads {wcols} of 48")
        ax.set_ylabel(f"token row tiles (128 rows)\nfirst wave: {wrows} of 32")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("gate/up at S = 4096: 32 × 48 = 1536 tiles, 132 SMs.  Blue = the first 132 tiles, running at the same time.",
                 fontsize=9, color=INK2, x=0.01, ha="left", y=1.0)
    save(fig, "raster")


# ------------------------------------------------------------------ 12. swizzle
def fig_swizzle():
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, sw in zip(axs, [False, True]):
        for r in range(8):
            for i in range(8):
                p = (i ^ r) if sw else i
                ax.add_patch(Rectangle((p, 7 - r), 1, 1, fc=C[i], ec="white", lw=1.5))
                ax.text(p + 0.5, 7.5 - r, str(i), ha="center", va="center", fontsize=8, color="white", weight="bold")
        ax.set_xlim(0, 8)
        ax.set_ylim(0, 8)
        ax.set_aspect("equal")
        ax.set_xticks([i + 0.5 for i in range(8)])
        ax.set_xticklabels([str(i) for i in range(8)], fontsize=7.5)
        ax.set_yticks([i + 0.5 for i in range(8)])
        ax.set_yticklabels([str(7 - i) for i in range(8)], fontsize=7.5)
        ax.set_xlabel("16-byte chunk slot in the 128-byte row")
        ax.set_ylabel("row of the tile")
        ax.set_title("no swizzle: column 0 of every row hits the same banks" if not sw else
                     "128B swizzle: chunk i of row r stored at i ⊕ (r mod 8)", fontsize=9, loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    save(fig, "swizzle")


# ------------------------------------------------------------------ 13. residual attempts
def fig_residual():
    items = [("no residual (reference)", 94.0, None), ("TMA reduce-add store (shipped)", 93.9, 1.874),
             ("per-thread loads of x in the epilogue", 81.0, 1.919), ("start the accumulator at x", 57.0, 2.127)]
    fig, ax = plt.subplots(figsize=(7.5, 2.4))
    for i, (lab, v, ms) in enumerate(items):
        y = len(items) - 1 - i
        c = C[0] if "shipped" in lab else GRAY
        ax.barh(y, v, height=0.55, color=c)
        txt = f"{v:.1f}%" + (f"   block {ms:.3f} ms" if ms else "")
        ax.text(v + 1, y, txt, va="center", fontsize=8.5)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([it[0] for it in items][::-1])
    ax.set_xlim(0, 118)
    ax.set_xlabel("down kernel: tensor-core time / wall time per tile (S = 4096, in-kernel cycle counters)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    save(fig, "residual")


# ------------------------------------------------------------------ 14. results
def fig_tflops(bt):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    order = ["custom_inplace", "custom", "cublas_gemms", "compile", "autotune", "eager"]
    for v in order:
        xs = sorted(bt[v])
        ys = [6 * s * HIDDEN * INTER / (bt[v][s] * 1e-3) / 1e12 for s in xs]
        ax.plot(xs, ys, "o-", color=VAR[v], lw=2, ms=6, mec="white", mew=1.2, label=LABEL[v], zorder=3)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1024, 2048, 4096, 8192, 16384])
    ax.set_xticklabels(["1K", "2K", "4K", "8K", "16K"])
    ax.set_ylim(400, 700)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_xlabel("prompt length S (tokens)")
    ax.set_ylabel("TFLOP/s  (6·S·4096·12288 / time)")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8.5)
    save(fig, "tflops")


def fig_speedup(bt):
    import numpy as np
    Ss = [1024, 2048, 4096, 8192, 16384]
    order = ["compile", "autotune", "cublas_gemms", "custom", "custom_inplace"]
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    w = 0.16
    for j, v in enumerate(order):
        xs, ys = [], []
        for i, s in enumerate(Ss):
            if s in bt[v]:
                xs.append(i + (j - 2) * w)
                ys.append(bt["eager"][s] / bt[v][s])
        ax.bar(xs, ys, width=w - 0.02, color=VAR[v], label=LABEL[v])
    for i, s in enumerate(Ss):
        y = bt["eager"][s] / bt["custom_inplace"][s]
        ax.text(i + 2 * w, y + 0.015, f"{y:.2f}×", ha="center", fontsize=7.5)
    ax.set_xticks(range(len(Ss)))
    ax.set_xticklabels([f"S = {s}" for s in Ss])
    ax.set_ylim(1.0, 1.52)
    ax.set_ylabel("speed-up over eager")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.17), fontsize=8, handlelength=1.2)
    save(fig, "speedup")


def fig_memory():
    p = RES / "memory.json"
    if not p.exists():
        print("skip memory (no results/h200/memory.json yet)")
        return None
    m = {int(k): v for k, v in json.loads(p.read_text()).items()}
    Ss = sorted(m)
    order = ["eager", "compile", "autotune", "custom_nofold", "custom", "custom_inplace"]
    colors = dict(VAR, custom_nofold=C[6])
    labels = dict(LABEL, custom_nofold="custom, unfused norm")
    fig, ax = plt.subplots(figsize=(8.5, 3.3))
    import numpy as np
    w = 0.13
    for j, v in enumerate(order):
        xs, ys = [], []
        for i, s in enumerate(Ss):
            if v in m[s]:
                xs.append(i + (j - 2.5) * w)
                ys.append(m[s][v] / 1024)
        ax.bar(xs, ys, width=w - 0.02, color=colors[v], label=labels[v])
    ax.set_xticks(range(len(Ss)))
    ax.set_xticklabels([f"S = {s}" for s in Ss])
    ax.set_ylabel("peak memory above\nweights + input (GiB)")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    ax.legend(ncol=3, loc="upper left", fontsize=8, handlelength=1.2)
    save(fig, "memory")
    return m


def fig_power():
    rows = []
    for line in (RES / "nvidia_smi_25795226.csv").read_text().splitlines():
        p = [s.strip() for s in line.split(",")]
        if len(p) < 5:
            continue
        try:
            ts = datetime.strptime(p[0], "%Y/%m/%d %H:%M:%S.%f")
            rows.append((ts, float(p[1].split()[0]), float(p[2].split()[0])))
        except ValueError:
            continue
    t0 = rows[0][0]
    t = [(r[0] - t0).total_seconds() / 60 for r in rows]
    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 3.8), sharex=True)
    a.plot(t, [r[2] for r in rows], color=C[7], lw=0.9)
    a.axhline(700, color=INK2, lw=0.8)
    a.text(t[-1], 712, "700 W cap", ha="right", fontsize=8, color=INK2)
    a.set_ylabel("power (W)")
    a.set_ylim(0, 780)
    b.plot(t, [r[1] for r in rows], color=C[0], lw=0.9)
    b.axhline(1980, color=INK2, lw=0.8)
    b.text(t[-1], 1900, "1980 MHz max", ha="right", va="top", fontsize=8, color=INK2)
    b.set_ylabel("SM clock (MHz)")
    b.set_ylim(0, 2150)
    b.set_xlabel("minutes into the benchmark job (nvidia-smi every 0.5 s)")
    for ax in (a, b):
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
    save(fig, "power")


if __name__ == "__main__":
    bt = bench_table()
    fig_block()
    fig_roofline(bt)
    fig_roofline_kernels()
    fig_stack()
    fig_fusion()
    fig_timeline()
    t = fig_traffic()
    print("traffic MB:", {k: round(sum(v.values())) for k, v in t.items()})
    fig_tiling()
    fig_pipeline()
    fig_registers()
    fig_gateup()
    fig_raster()
    fig_swizzle()
    fig_residual()
    fig_tflops(bt)
    fig_speedup(bt)
    fig_memory()
    fig_power()
