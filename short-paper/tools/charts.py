#!/usr/bin/env python3
"""Short-paper figures as vector PDFs sized for LNCS (text width 122 mm = 4.80 in;
fonts rendered by LaTeX, 7-8 pt, so they match the text). Every chart is built
from the benchmark results in bench/.

  bench/tools/.venv/bin/python short-paper/tools/charts.py   # writes short-paper/figs/results-perf.pdf
"""

import csv
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "bench"
OUT = ROOT / "short-paper" / "figs"
sys.path.insert(0, str(ROOT / "bench" / "tools"))
import benchlib as B  # noqa: E402

USED = []

FULL = 4.80  # inches: LNCS \textwidth
FS_TEXT, FS_TICK, FS_ANN, FS_LEG = 7, 6, 6, 6.0

plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{amsmath}",
    "font.family": "serif",
    "font.size": FS_TEXT, "axes.titlesize": FS_TEXT, "axes.labelsize": FS_TEXT,
    "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "legend.fontsize": FS_LEG,
    "axes.titlelocation": "left", "axes.titlepad": 3, "axes.labelpad": 2,
    "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    "legend.columnspacing": 0.9, "legend.handletextpad": 0.35, "legend.handlelength": 1.1,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5, "lines.linewidth": 1.0, "lines.markersize": 3.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.borderaxespad": 0.2,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.01,
})

INK, MUTED, GRID = "#1a1a1a", "#666666", "#e6e6e6"
CPU_C = "#00609A"
MNIST_C = "#62A8D6"
SOREL_C = "#0B2E4F"
TEXT_ON = {MNIST_C: "#2F7FB5"}
TIMEC, RAMC, VRAMC = "#999999", CPU_C, "#9ADBC0"

PROTO_CART = "cart_depth10"


def tex(s):
    return s.replace("%", r"\%").replace("&", r"\&").replace("_", r"\_")


def sec(v, _=None):
    if v >= 1000:
        return f"{v / 1000:g}k"
    return f"{v:g}"


def tsec(v):
    if v >= 1000:
        return f"{v / 1000:.1f}k" if v < 10000 else f"{v / 1000:.0f}k"
    if v >= 100:
        return f"{v:.0f}"
    if v >= 10:
        return f"{v:.1f}" if v < 20 else f"{v:.0f}"
    if v >= 1:
        return f"{v:.2f}"
    return f"{v:.3f}"


def log_axis(ax, axis="x"):
    a = ax.yaxis if axis == "y" else ax.xaxis
    (ax.set_yscale if axis == "y" else ax.set_xscale)("log")
    a.set_major_formatter(FuncFormatter(sec))
    a.set_minor_formatter(NullFormatter())


def ink_box(fig):
    fig.draw_without_rendering()
    return fig.get_tightbbox(fig._get_renderer())


def fit_width(fig, width):
    from matplotlib.transforms import Bbox
    for _ in range(6):
        b = ink_box(fig)
        if abs(b.width - width) < 0.005:
            break
        w, h = fig.get_size_inches()
        fig.set_size_inches(w + width - b.width, h)
    b = ink_box(fig)
    x0 = b.x0 - (width - b.width) / 2
    return Bbox([[x0, b.y0 - 0.01], [x0 + width, b.y1 + 0.01]])


def save(fig, name, width=FULL, final=True):
    OUT.mkdir(exist_ok=True)
    stale = sum(USED)
    if stale:
        what = f"all {len(USED)}" if stale == len(USED) else f"{stale} of {len(USED)}"
        fig.text(0.0, 1.0, rf"\textbf{{OUT OF DATE}}: {what} results not from the final protocol; "
                 "a placeholder until the rerun", ha="left", va="bottom", fontsize=6.5, color=INK,
                 bbox=dict(boxstyle="round,pad=0.25", fc="#fab219", ec="none"))
    USED.clear()
    box = fit_width(fig, width)
    out = OUT / (f"{name}.pdf" if final else f"test-{name}.pdf")
    fig.savefig(out, bbox_inches=box, metadata={"CreationDate": None})
    print("wrote", out)
    plt.close(fig)


def spread(ys, gap):
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    y = [ys[i] for i in order]
    for _ in range(200):
        for k in range(1, len(y)):
            short = gap - (y[k] - y[k - 1])
            if short > 1e-9:
                y[k - 1] -= short / 2
                y[k] += short / 2
    out = [0.0] * len(ys)
    for k, i in enumerate(order):
        out[i] = y[k]
    return out


def perf():
    """Combined side-by-side figure:
    (a) MNIST8M training time (log) and peak memory (GiB) at depth <= 10:
        our four implementations, then scikit-learn, cuML, and XGBoost;
    (b) Multicore scaling of Parallel CPU over Serial on epyc (HIGGS, MNIST8M, SOREL-20M)."""

    def runs(path):
        return [r for r in (json.loads(l) for l in open(path / "results.jsonl"))
                if r.get("status") == "ok" and r.get("kind", "run") == "run"]

    def pick(rows, impl, proto, threads=None):
        rs = [r for r in rows if r["impl"] == impl and r.get("protocol") == proto
              and (threads is None or r.get("threads") == threads)]
        assert rs, (impl, proto, threads)
        USED.append(B.rows_out_of_date(rs))
        vram = [r["gpu_peak_bytes"] for r in rs if r.get("gpu_peak_bytes")]
        return (statistics.mean(r["train_seconds"] for r in rs),
                statistics.mean(r["peak_rss_train_bytes"] for r in rs) / 2**30,
                statistics.mean(vram) / 2**30 if vram else None)

    fig = plt.figure(figsize=(FULL, 1.52))
    gs = fig.add_gridspec(1, 4, width_ratios=[0.95, 0.95, 0.36, 1.75], wspace=0.14)
    ax_t = fig.add_subplot(gs[0, 0])
    ax_m = fig.add_subplot(gs[0, 1], sharey=ax_t)
    ax_s = fig.add_subplot(gs[0, 3])

    # ---- (a) MNIST8M: our implementations, then the existing libraries
    groups = [
        ("Serial Base.", "simple", "tree_simple", PROTO_CART, None),
        ("Serial Opt.", "scaling", "tree", PROTO_CART, 1),
        ("Parallel CPU", "scaling", "tree", PROTO_CART, 48),
        ("Parallel GPU", "gpuonly", "tree_gpu_only", PROTO_CART, None),
        ("scikit-learn", "cpu", "sklearn", PROTO_CART, None),
        ("cuML", "gpulibs", "cuml", PROTO_CART, None),
        ("XGBoost", "gpulibs", "xgboost", PROTO_CART, None),
    ]
    src = {
        "cpu": runs(RES / "cluster-cpu-vs-others" / "vs-epyc-mnist8m"),
        "scaling": runs(RES / "cluster-cpu-scaling" / "cpu-epyc-mnist8m"),
        "gpuonly": runs(RES / "cluster-mnist8m" / "gpuonly-hopper-mnist8m"),
        "simple": runs(RES / "cluster-mnist8m" / "simple-epyc-mnist8m"),
        "gpulibs": runs(RES / "cluster-gpu-vs-others" / "one-tree" / "vs-hopper-mnist8m"),
    }

    t_lo, t_hi, t_ticks = 1.0, 2.2e4, [1, 100, 10000]
    m_hi, m_ticks = 112.0, [0, 40, 80]

    for yi, (label, s, impl, proto, th) in enumerate(groups):
        t, ram, vram = pick(src[s], impl, proto, th)
        ax_t.barh(yi, t - t_lo, left=t_lo, height=0.58, color=TIMEC, lw=0, zorder=2)
        ax_t.text(t * 1.32, yi, tsec(t), va="center", ha="left", fontsize=FS_ANN, color=INK)
        if vram is None:
            ax_m.barh(yi, ram, height=0.58, color=RAMC, lw=0, zorder=2)
            ax_m.text(ram + 0.03 * m_hi, yi, f"{ram:.0f}", va="center", ha="left",
                      fontsize=FS_ANN, color=INK)
        else:
            for dy, v, c in ((-0.15, ram, RAMC), (0.15, vram, VRAMC)):
                ax_m.barh(yi + dy, v, height=0.28, color=c, lw=0, zorder=2)
            ax_m.text(max(ram, vram) + 0.03 * m_hi, yi, f"{ram:.0f}/{vram:.0f}", va="center", ha="left",
                      fontsize=FS_ANN, color=INK)

    log_axis(ax_t, "x")
    ax_t.set_xlim(t_lo, t_hi)
    ax_t.set_xticks(t_ticks)
    ax_t.set_xlabel("time (s)", fontsize=FS_TICK, labelpad=1.5)

    ax_m.set_xlim(0, m_hi)
    ax_m.set_xticks(m_ticks)
    ax_m.set_xlabel("memory (GiB)", fontsize=FS_TICK, labelpad=1.5)

    for ax in (ax_t, ax_m):
        ax.grid(axis="x", color=GRID, lw=0.4, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.axhline(3.5, color=MUTED, lw=0.5, ls=(0, (3, 2)), zorder=1)

    ax_t.set_yticks(range(len(groups)), [tex(g[0]) for g in groups], fontsize=FS_TICK)
    ax_t.set_ylim(len(groups) - 0.45, -0.55)
    ax_m.tick_params(labelleft=False)

    # ---- (b) Multicore scaling on epyc (CART only)
    sets = [
        ("higgs", "o", "HIGGS", CPU_C, True),
        ("mnist8m", "s", "MNIST8M", MNIST_C, False),
        ("sorel", "^", "SOREL-20M", SOREL_C, True),
    ]
    ax_s.plot([1, 48], [1, 48], color=GRID, lw=0.8, zorder=0)
    ax_s.text(13.5, 19.0, "ideal", fontsize=FS_ANN, color=MUTED, rotation=37, ha="center")
    ax_s.axvline(24, color=MUTED, lw=0.75, ls=(0, (2.0, 2.0)), zorder=2)
    ax_s.text(25.2, 1.5, r"2nd socket $\rightarrow$", fontsize=FS_ANN - 0.4, color=MUTED, va="bottom")

    ends, texts, colours = [], [], []
    for ds, m, dl, c, filled in sets:
        f = RES / "cluster-cpu-scaling" / f"cpu-epyc-{ds}" / "scaling.csv"
        USED.append(B.rows_out_of_date([], json.load(open(f.parent / "machine.json"))))
        r = [x for x in csv.DictReader(open(f)) if x["protocol"] == PROTO_CART]
        t = [int(x["threads"]) for x in r]
        sp = [float(x["speedup"]) for x in r]
        ax_s.plot(t, sp, ls="-", color=c, lw=0.95, marker=m, ms=2.4, mfc=c if filled else "white",
                  mew=0.6, markevery=[0, 3, 7, 13])
        ends.append(sp[-1])
        texts.append(rf"{sp[-1]:.0f}$\times$")
        colours.append(TEXT_ON.get(c, c))
    for y, text, c in zip(spread(ends, 4.2), texts, colours):
        ax_s.annotate(text, (49.5, y), fontsize=FS_ANN, color=c, va="center")

    ax_s.set_xlim(0, 58)
    ax_s.set_ylim(0, 48)
    ax_s.set_xticks([1, 16, 24, 32, 48])
    ax_s.set_yticks([0, 10, 20, 30, 40])
    ax_s.set_xlabel("threads", fontsize=FS_TICK, labelpad=1.5)
    ax_s.set_ylabel("speedup over 1 thread", fontsize=FS_TICK, labelpad=1.5)
    ax_s.grid(color=GRID, lw=0.3, zorder=0)
    ax_s.set_title(r"\textbf{(b)} Multicore scaling", loc="left", pad=4)

    # Panel (a) title aligned horizontally with (b) title
    fig.canvas.draw()
    ytop = ax_t.get_position().y1
    ax_t.set_title(r"\textbf{(a)} MNIST8M", loc="left", pad=4)

    # Two compact legends, each centered under its own panel
    b = ink_box(fig)
    h_in = fig.get_size_inches()[1]
    leg_y = (b.y0 - 0.04) / h_in

    mid_a = 0.5 * (ax_t.get_position().x0 + ax_m.get_position().x1)
    h_a = [
        plt.Rectangle((0, 0), 1, 1, color=TIMEC, label="time (log)"),
        plt.Rectangle((0, 0), 1, 1, color=RAMC, label="host mem."),
        plt.Rectangle((0, 0), 1, 1, color=VRAMC, label="GPU mem."),
    ]
    fig.legend(handles=h_a, loc="upper center", bbox_to_anchor=(mid_a, leg_y),
               bbox_transform=fig.transFigure, ncol=3, handlelength=0.9, columnspacing=0.7)

    mid_b = 0.5 * (ax_s.get_position().x0 + ax_s.get_position().x1)
    h_b = [
        Line2D([], [], color=c, lw=0.95, marker=m, ms=2.4, mfc=c if filled else "white", mew=0.6, label=dl)
        for ds, m, dl, c, filled in sets
    ]
    fig.legend(handles=h_b, loc="upper center", bbox_to_anchor=(mid_b, leg_y),
               bbox_transform=fig.transFigure, ncol=3, handlelength=1.4, columnspacing=0.7)

    save(fig, "results-perf", final=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["perf"]
    for name in which:
        globals()[name]()
