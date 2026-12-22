#!/usr/bin/env python3
"""Paper figures as vector PDFs sized for LNCS (text width 122 mm = 4.80 in;
fonts rendered by LaTeX, 7-8 pt, so they match the text). Every chart is built
from the benchmark results in bench/.

  bench/tools/.venv/bin/python paper/tools/charts.py          # writes paper/figs/results-*.pdf
"""

import csv
import json
import re
import shutil
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "bench"
OUT = ROOT / "paper" / "figs"
sys.path.insert(0, str(ROOT / "bench" / "tools"))
import benchlib as B  # noqa: E402

# Whether each result a figure reads is out of date (benchlib.out_of_date: measured before the
# final protocol); save() puts a banner on the figure while any is, and starts the next figure.
USED = []

FULL = 4.80  # inches: LNCS \textwidth
# One type scale for every chart (pt, at the printed size: save() makes each figure exactly
# FULL wide, and the paper includes it at that width, so nothing is scaled).
FS_TEXT, FS_TICK, FS_ANN, FS_LEG = 7, 6, 6, 6.5  # titles/axis labels, tick labels, numbers on marks, legend

plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{amsmath}",
    "font.family": "serif",
    "font.size": FS_TEXT, "axes.titlesize": FS_TEXT, "axes.labelsize": FS_TEXT,
    "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "legend.fontsize": FS_LEG,
    "axes.titlelocation": "left", "axes.titlepad": 3, "axes.labelpad": 2,
    "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    "legend.columnspacing": 1.2, "legend.handletextpad": 0.4, "legend.handlelength": 1.2,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5, "lines.linewidth": 1.0, "lines.markersize": 3.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.borderaxespad": 0.2,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.01,
})

INK, MUTED, GRID = "#1a1a1a", "#666666", "#e6e6e6"
# Paper palette (Okabe-Ito based, colour-blind safe, distinct in grayscale where it matters);
# the TikZ diagrams use the same values (paper/tools/diagrams/common.tex). CPU = blue, GPU = green.
# Grey levels are spread so bars stay apart when printed in grayscale (printer luma 0-100):
# Hybrid 15, CPU 29, GPU 49, transfer 63, light CPU 67, lightest CPU 84.
CPU_C, CPU_L, CPU_LL, GPU_C, HYB_C, XFER_C = "#00609A", "#7AB8E0", "#C6DBEF", "#22AD7A", "#003832", "#EB9614"
MNIST_C = "#62A8D6"  # second series in a CPU chart (luma 60)
TEXT_ON = {MNIST_C: "#2F7FB5"}  # 6 pt text in a light series colour: a darker shade of it
# Implementation colours (reference palette slots, as in bench/tools/chart.py), and a
# marker each so the charts survive grayscale printing.
STYLE = {
    "simple":  ("Serial Baseline", CPU_LL, "v"),
    "serial":  ("Serial Optimized", CPU_L, "s"),
    "socket":  ("Parallel CPU 24T", CPU_L, "D"),
    "cpu":     ("Parallel CPU", CPU_C, "D"),
    "gpuonly": ("GPU-Only", GPU_C, "^"),
    "cuda":    ("Hybrid", HYB_C, "o"),
    "sklearn": ("scikit-learn", "#eb6834", "o"),
    "j48":     ("Weka J48", "#eda100", "s"),
    "cuml":    ("cuML", "#e87ba4", "^"),
    "xgboost": ("XGBoost", "#9a3412", "D"),
}
DATA = {  # key -> (label, results dir, run suffix)
    "susy": ("SUSY", "cluster-susy", "susy"),
    "higgs": ("HIGGS", "cluster-higgs", "higgs"),
    "mnist8m": ("MNIST8M", "cluster-mnist8m", "mnist8m"),
    "ecbdl": ("ECBDL'14", "cluster-ecbdl", "ecbdl"),
    "ecbdl_15m": ("ECBDL'14 15M", "cluster-ecbdl", "ecbdl_15m"),
    "sorel": ("SOREL-20M", "cluster-sorel", "sorel"),
    "sorel_4m": ("SOREL 4M", "cluster-sorel", "sorel_4m"),
    "chess_1b": ("Chess 1B", "cluster-chess", "chess_1b"),
}
PROTO = {"cart": "cart_depth10", "c45": "c45_depth10_unpruned"}


def tex(s):
    return s.replace("%", r"\%").replace("&", r"\&").replace("_", r"\_")


def summary(path):
    """-> {protocol: row} of a run directory's summary.csv (numbers as floats)."""
    rows = {}
    f = path / "summary.csv"
    if not f.exists():
        return rows
    table = list(csv.DictReader(open(f)))
    USED.append(B.rows_out_of_date([{"impl": i} for i in {r["impl"] for r in table}] or [{}],
                                   json.load(open(path / "machine.json"))))  # impl: --simple's own rule
    for r in table:
        if r["status"] != "ok":
            continue
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
        rows[r["protocol"]] = r
    return rows


def sec(v, _=None):
    if v >= 1000:
        return f"{v / 1000:g}k"
    if v >= 1:
        return f"{v:g}"
    return f"{v:g}"


def tsec(v):
    """Compact cell text for seconds."""
    if v >= 1000:
        return f"{v / 1000:.1f}k" if v < 10000 else f"{v / 1000:.0f}k"
    if v >= 100:
        return f"{v:.0f}"
    if v >= 10:
        return f"{v:.1f}" if v < 20 else f"{v:.0f}"
    if v >= 1:
        return f"{v:.2f}"
    return f"{v:.3f}"


def log_axis(ax, axis="y", lo=None, hi=None):
    a = ax.yaxis if axis == "y" else ax.xaxis
    (ax.set_yscale if axis == "y" else ax.set_xscale)("log")
    a.set_major_formatter(FuncFormatter(sec))
    a.set_minor_formatter(NullFormatter())


def ink_box(fig):
    """The figure's drawn extent (tight bbox), in inches."""
    fig.draw_without_rendering()
    return fig.get_tightbbox(fig._get_renderer())


def fit_width(fig, width):
    """Resize the figure until what it draws is exactly `width` inches wide (the text stays the
    same size, the axes take up the difference); -> the save box, that wide, centred."""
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


def axes_mid(fig):
    """Horizontal middle of the panels, as a figure fraction."""
    return (min(a.get_position().x0 for a in fig.axes) + max(a.get_position().x1 for a in fig.axes)) / 2


def legend_below(fig, handles, gap=0.04, **kw):
    """One legend row centred under everything drawn so far (axes, tick labels, x labels)."""
    b = ink_box(fig)
    h = fig.get_size_inches()[1]
    kw = dict(dict(ncol=len(handles)), **kw)
    return fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(axes_mid(fig), (b.y0 - gap) / h),
                      bbox_transform=fig.transFigure, **kw)


def save(fig, name, copy=None, width=FULL, final=True):
    """paper/figs/<name>.pdf; copy: also <copy>.pdf (the same file) and <copy>.png (for the
    benchmark's BENCHMARK.md), the figure the paper shows kept with its benchmark's data."""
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
    fig.savefig(out, bbox_inches=box, metadata={"CreationDate": None})  # no date (the font subset tags still vary)
    print("wrote", out)
    if copy:
        shutil.copyfile(out, copy.with_suffix(".pdf"))
        fig.savefig(copy.with_suffix(".png"), bbox_inches=box, dpi=300, facecolor="white")
        print("wrote", copy.with_suffix(".pdf"), copy.with_suffix(".png"))
    plt.close(fig)


# ---------------------------------------------------------------- scaling
def spread(ys, gap):
    """Label heights at least gap apart, each as near its own y as it can be (pairs that are too
    close are pushed apart about their middle, repeatedly)."""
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


SOREL_C = "#0B2E4F"  # third series in a CPU chart (navy; OKLab dE >= 18 to CPU_C and MNIST_C, about 18 under simulated CVD)


def scaling_final():
    # dark filled / light hollow / navy filled; end labels: speedup at 48 threads
    sets = [("higgs", "o", "HIGGS", CPU_C, True), ("mnist8m", "s", "MNIST8M", MNIST_C, False),
            ("sorel", "^", "SOREL-20M", SOREL_C, True)]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 1.42), sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, (node, title) in zip(axes, [("epyc", r"\texttt{epyc}: 2 $\times$ EPYC 9255"),
                                        ("dell", r"\texttt{dell}: 2 $\times$ Xeon Gold 6542Y")]):
        ax.plot([1, 48], [1, 48], color=GRID, lw=0.8, zorder=0)
        ax.text(12, 15.5, "ideal", fontsize=FS_ANN, color=MUTED, rotation=30, ha="center")
        ax.axvline(24, color=MUTED, lw=0.7, ls=(0, (1.5, 1.5)), zorder=1)
        ax.text(25, 1.5, "2nd socket $\\rightarrow$", fontsize=FS_ANN, color=MUTED, va="bottom")
        ends, texts, colours = [], [], []
        for ds, m, dl, c, filled in sets:
            f = RES / "cluster-cpu-scaling" / f"cpu-{node}-{ds}" / "scaling.csv"
            USED.append(B.rows_out_of_date([], json.load(open(f.parent / "machine.json"))))
            for algo, ls in [("cart", "-"), ("c45", "--")]:
                r = [x for x in csv.DictReader(open(f)) if x["protocol"] == PROTO[algo]]
                t = [int(x["threads"]) for x in r]
                sp = [float(x["speedup"]) for x in r]
                ax.plot(t, sp, ls=ls, color=c, lw=0.9, marker=m, ms=2.4, mfc=c if filled else "white",
                        mew=0.6, markevery=[0, 3, 7, 13])
                ends.append(sp[-1])
                texts.append(rf"{sp[-1]:.0f}$\times$")
                colours.append(TEXT_ON.get(c, c))
        for y, text, c in zip(spread(ends, 3.4), texts, colours):
            ax.annotate(text, (49.5, y), fontsize=FS_ANN, color=c, va="center")
        ax.set_xlim(0, 56)
        ax.set_ylim(0, 48)
        ax.set_xticks([1, 8, 16, 24, 32, 40, 48])
        ax.set_yticks([0, 10, 20, 30, 40])
        ax.set_title(title)
        ax.grid(color=GRID, lw=0.3, zorder=0)
    axes[0].set_ylabel("speedup over 1 thread")
    fig.supxlabel("threads", fontsize=FS_TEXT, y=-0.04)
    h = [Line2D([], [], color=c, lw=0.9, marker=m, ms=2.5, mfc=c if filled else "white", mew=0.6, label=dl)
         for ds, m, dl, c, filled in sets]
    h += [Line2D([], [], color=MUTED, lw=0.9, ls="-", label="CART"),
          Line2D([], [], color=MUTED, lw=0.9, ls="--", label="C4.5")]
    legend_below(fig, h, handlelength=1.8, gap=0.03)
    save(fig, "results-scaling", final=True)


# ---------------------------------------------------------------- power (energy per tree)
# bench/cluster-power/ecbdl_15m-depth10/summary.csv, ECBDL'14 15M, depth <= 10, unpruned. Whole-server
# energy at the PSU (each node's meter modelled from the fast sensors, bench/cluster-power/BENCHMARK.md);
# components: CPU packages (RAPL), DRAM (RAPL, Intel nodes), the GPU in use (NVML), the rest.
POWER = ROOT / "bench" / "cluster-power" / "ecbdl_15m-depth10"
POWER_DEEP = RES / "cluster-power" / "mnist8m-nodepth"
P_NODES = [("epyc1", "epyc"), ("hopper", "hopper")]  # the power benchmark's servers
P_IMPLS = [("simple", "simple"), ("serial", "serial"), ("parallel", "cpu"), ("gpuonly", "gpuonly"),
           ("cuda", "cuda")]  # (power_bench name, STYLE key)


def power_rows(folder=POWER):
    """{(STYLE key, node short name, algo): row with floats} from one power measurement's
    summary.csv (default ECBDL'14 15M at depth <= 10)."""
    out = {}
    f = folder / "summary.csv"
    shorts = {short for _, short in P_NODES}
    if f.exists():
        for r in csv.DictReader(open(f)):
            if r["node"] not in shorts:
                continue
            v = {}
            for k, x in r.items():
                try:
                    v[k] = float(x)
                except (TypeError, ValueError):
                    v[k] = x
            key = dict(P_IMPLS)[r["impl"]]
            out[(key, r["node"], r["algo"])] = v
        for host, _ in P_NODES:  # each node's power job: its machine.txt's commit
            machine = folder / host / "machine.txt"
            commit = re.search(r"^commit (\S+)", machine.read_text(), re.M) if machine.exists() else None
            USED.append(B.out_of_date(commit and commit.group(1), host))
    return out


def p_cases(rows):
    """[(STYLE key, node)] in chart order: implementation, then node."""
    return [(k, n) for _, k in P_IMPLS for _, n in P_NODES if (k, n, "cart") in rows]


def kj(v):
    """Energy in J -> TeX text."""
    if v >= 1e6:
        return rf"{v / 1e6:.2f}\,MJ"
    if v >= 1e5:
        return rf"{v / 1e3:.0f}\,kJ"
    if v >= 1e4:
        return rf"{v / 1e3:.1f}\,kJ"
    return rf"{v / 1e3:.2f}\,kJ"


def joule_axis(ax, axis="y"):
    a = ax.yaxis if axis == "y" else ax.xaxis
    (ax.set_yscale if axis == "y" else ax.set_xscale)("log")
    names = {1e3: "1\\,kJ", 1e4: "10\\,kJ", 1e5: "100\\,kJ", 1e6: "1\\,MJ", 1e7: "10\\,MJ"}
    a.set_major_locator(FixedLocator(list(names)))
    a.set_major_formatter(FuncFormatter(lambda v, _: names.get(v, "")))
    a.set_minor_formatter(NullFormatter())


def energy(algo="c45", cpu_nodes=("epyc",), gpu_nodes=("hopper",), mn_extra_cpu=("hopper",)):
    """Unified energy figure: (a) ECBDL'14 15M depth <= 10 (5 implementations) and
    (b) MNIST8M no depth limit (Parallel CPU on epyc and, for comparison, on the GPU server
    (mn_extra_cpu), GPU-only, Hybrid), sharing four aligned panels:
    time (log), server power (linear with idle tint), CPU+GPU power (linear with CPU hatch
    on GPU runs), and energy (log), plus one legend. Cases with timing runs (Table time, Fig.
    depth) show those runs' mean time and the energy at that time (analyze.py's at_timing_*
    columns); power is the energy over the time."""
    from matplotlib.transforms import offset_copy

    def on_its_node(rows):  # CPU runs on cpu_nodes, GPU runs on gpu_nodes
        return [(k, n) for k, n in p_cases(rows)
                if n in (gpu_nodes if k in ("gpuonly", "cuda") else cpu_nodes)]

    rows_ec, rows_mn = power_rows(), power_rows(POWER_DEEP)
    cases_ec, cases_mn = on_its_node(rows_ec), on_its_node(rows_mn)
    # (b): Parallel CPU also on the GPU server, whose CPUs grow Hybrid's subtrees
    extra = [("cpu", n) for n in mn_extra_cpu if ("cpu", n, algo) in rows_mn and ("cpu", n) not in cases_mn]
    i = max((j + 1 for j, (k, _) in enumerate(cases_mn) if k == "cpu"), default=0)
    cases_mn[i:i] = extra
    mn_label = {}
    if extra:  # the extra Parallel CPU rows, under the cpu_nodes one: "on <server>"
        mn_label = {("cpu", n): rf"on \texttt{{{n}}}" for _, n in extra}

    # Build top-to-bottom y positions (ECBDL top, thin gap, MNIST8M bottom)
    entries = []
    y = 0.0
    for k, node in cases_ec:
        entries.append((y, k, rows_ec[(k, node, algo)], STYLE[k][0]))
        y += 1.0
    ec_end = y - 1.0
    gap_y = y - 0.15
    y += 0.7
    mn_start = y
    for k, node in cases_mn:
        entries.append((y, k, rows_mn[(k, node, algo)], mn_label.get((k, node), STYLE[k][0])))
        y += 1.0
    mn_end = y - 1.0

    fig, axes = plt.subplots(1, 4, figsize=(FULL, 1.78 + 0.16 * len(extra)), sharey=True, gridspec_kw={"wspace": 0.14})
    ax_t, ax_p, ax_c, ax_e = axes
    IDLE_C, IDLE_E = "white", "#9E9E9E"  # white with a grey outline: apart from every bar colour
    HATCH = "/////"
    plt.rcParams["hatch.linewidth"] = 1.8
    hgt, fs = 0.68, FS_ANN

    def unused_gpus(r, k):
        """(energy J, power W, idle W) of hopper's GPUs that a one-GPU server would not have: every GPU
        but the one the GPU runs use (GPU 2), which a CPU run leaves idle (analyze.py's "without the
        unused GPUs" columns); 0 on servers without GPUs."""
        return (r["energy_J"] - r["energy_wo_unused_gpus_J"], r["power_W"] - r["power_wo_unused_gpus_W"],
                r["idle_W"] - r["idle_wo_unused_gpus_W"])

    for yi, k, r, _ in entries:
        c, lc = STYLE[k][1], IDLE_C
        de, dp, didle = unused_gpus(r, k)
        t, p, e = r["train_s"], r["power_W"] - dp, r["psu_J"] - de
        cpu = r["P_cpu0"] + r["P_cpu1"]
        gpu = r["P_gpu"] if k in ("gpuonly", "cuda") else 0.0
        if isinstance(r.get("at_timing_s"), float):  # the timing runs' time, the energy read at it
            t, e = r["at_timing_s"], r["at_timing_energy_wo_unused_gpus_J"]
            p, cpu, gpu = e / t, r["at_timing_E_cpu"] / t, r["at_timing_E_gpu"] / t
        ax_t.barh(yi, t - 1, left=1, height=hgt, color=c, lw=0, zorder=2)
        t_txt = f"{t:,.0f}".replace(",", "{,}") if t >= 100 else (f"{t:.1f}" if t >= 10 else f"{t:.2f}")
        ax_t.text(t * 1.25, yi, t_txt + r"\,s", va="center", fontsize=fs)

        idle_w = r["idle_W"] - didle
        ax_p.barh(yi, idle_w, height=hgt, fc=lc, ec=IDLE_E, lw=0.4, zorder=2)
        ax_p.barh(yi, p - idle_w, left=idle_w, height=hgt, color=c, lw=0, zorder=2)
        ax_p.text(p + 20, yi, rf"{p:.0f}\,W", va="center", fontsize=fs)

        if gpu:
            ax_c.barh(yi, cpu, height=hgt, fc=CPU_C, ec="white", lw=0, hatch=HATCH, zorder=2)
            ax_c.barh(yi, gpu, left=cpu, height=hgt, color=c, lw=0, zorder=2)
        else:
            ax_c.barh(yi, cpu, height=hgt, color=c, lw=0, zorder=2)
        ax_c.text(cpu + gpu + 18, yi, rf"{cpu + gpu:.0f}\,W", va="center", fontsize=fs)

        ax_e.barh(yi, e - 1e3, left=1e3, height=hgt, color=c, lw=0, zorder=2)
        ax_e.text(e * 1.25, yi, kj(e), va="center", fontsize=fs)

    ax_t.set_xscale("log")
    ax_t.set_xlim(1, 1.2e5)
    ax_t.set_xticks([1, 100, 1e4], [r"1\,s", r"100\,s", r"10k\,s"])
    ax_t.xaxis.set_minor_formatter(NullFormatter())
    ax_t.set_title("training time")

    ax_p.set_xlim(0, 1450)
    ax_p.set_xticks([0, 500, 1000], [r"0", r"500", r"1k\,W"])
    ax_p.set_title("server power")

    ax_c.set_xlim(0, 1050)
    ax_c.set_xticks([0, 400, 800], [r"0", r"400", r"800\,W"])
    ax_c.set_title("CPU+GPU power")

    joule_axis(ax_e, "x")
    ax_e.set_xlim(1e3, 4e7)
    ax_e.set_xticks([1e3, 1e5, 1e7])
    ax_e.set_title("energy per tree")

    for ax in axes:
        ax.grid(axis="x", color=GRID, lw=0.4, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.axhline(gap_y, color=MUTED, lw=0.6, zorder=1)

    ax_t.set_yticks([e[0] for e in entries], [e[3] for e in entries], fontsize=FS_TICK)
    ax_t.set_ylim(mn_end + 0.55, -0.55)

    fig.canvas.draw()
    renderer = fig._get_renderer()
    max_lbl_pt = max(t.get_window_extent(renderer).width for t in ax_t.get_yticklabels()) * 72.0 / fig.dpi
    line_off = -(max_lbl_pt + 5.0)
    lbl_off = line_off - 8.5
    t_line = offset_copy(ax_t.get_yaxis_transform(), fig=fig, x=line_off, y=0, units="points")
    t_lbl = offset_copy(ax_t.get_yaxis_transform(), fig=fig, x=lbl_off, y=0, units="points")
    for grp_lbl, y0, y1 in [(r"\textbf{(a)} ECBDL'14" + "\n" + r"15M, $d \le 10$", 0.0, ec_end),
                            (r"\textbf{(b)} MNIST8M" + "\n" + r"no max. depth", mn_start, mn_end)]:
        ymid = 0.5 * (y0 + y1)
        ax_t.text(0, ymid, grp_lbl, transform=t_lbl,
                  ha="center", va="center", rotation=90, fontsize=FS_LEG, color=INK, linespacing=0.95)
        ax_t.plot([0, 0], [y0 - 0.25, y1 + 0.25], transform=t_line, color=MUTED, lw=0.6, clip_on=False)

    h = [plt.Rectangle((0, 0), 1, 1, fc=IDLE_C, ec=IDLE_E, lw=0.4, label="idle server"),
         plt.Rectangle((0, 0), 1, 1, fc=CPU_C, ec="white", lw=0, hatch=HATCH,
                       label="CPU part (GPU-based)")]
    legend_below(fig, h, handlelength=2.4, handleheight=1.0, gap=0.03)
    save(fig, "results-energy", final=True, copy=POWER.parent / "paper-fig-energy")


# ================================================================ Section 5 figures (final names)
STYLE.update({
    "rpart":  ("rpart", "#8c6d31", "v"),
    "yadt":   ("YaDT", "#5b6b7a", "P"),
    "yadt48": ("YaDT 48T", "#2f3e4d", "P"),
})


# Section 5 unified phase palette (distinct from implementation colors in STYLE).
# Time-breakdown phases (Figs. gpulibs and chess share them): a slate-blue ramp for the tree
# steps, light grey for setup/other, orange for transfers. Printer luma: setup/other 90,
# presort 78, transfer 63, search 40, partition 25; neighbours in a bar at least 15 apart.
PHASE_C = {
    "setup": "#E6E6E6",
    "other": "#E6E6E6",
    "transfer": XFER_C,
    "presort": "#B5CAE3",
    "search": "#4A6A9B",
    "partition": "#2B4168",
    "gpu": GPU_C,
    "cpu": CPU_C,
}


def gpulibs():
    """One C4.5 tree on the H100 with GPU-Only and Hybrid: two panels in a row (HIGGS d<=10,
    HIGGS d<=30), each implementation one horizontal bar of its phases; concurrent phases hatched.
    Reads bench/hybrid-vs-gpu-only/{gpuonly,cuda}-hopper-higgs/results.jsonl so totals match Fig. 4."""
    import gpu_steps_chart as G
    from collections import defaultdict
    from matplotlib.patches import Patch

    tool_order = [("gpuonly", "GPU-Only"), ("cuda", "Hybrid")]
    sec_color = {
        "set-up": PHASE_C["setup"],
        "upload": PHASE_C["transfer"],
        "prepare": PHASE_C["presort"],
        "build": PHASE_C["gpu"],
        "CPU build": PHASE_C["cpu"],
    }

    def load_panel(proto):
        tools = []
        for mode, label in tool_order:
            folder = RES / "hybrid-vs-gpu-only" / f"{mode}-hopper-higgs"
            machine = json.load(open(folder / "machine.json"))
            rows = [json.loads(line) for line in open(folder / "results.jsonl")]
            mine = [r for r in rows if r.get("status") == "ok" and r.get("kind", "run") == "run"
                    and r.get("protocol") == proto and r.get("timeline")]
            assert mine, (mode, proto)
            USED.append(B.rows_out_of_date(mine, machine))
            spans, order = defaultdict(list), []
            for r in mine:
                timeline = defaultdict(list)
                for s in G.timeline_of(r):
                    name = G.BAR_OF.get(s["name"], "build")
                    if name is None:
                        continue
                    timeline[name].append((s["start"], s["end"], s.get("busy", 0.0), s.get("tasks", 0)))
                for name, pieces in timeline.items():
                    if name not in spans:
                        order.append(name)
                    spans[name].append(pieces)
            sections = []
            for name in order:
                runs = [G.joined(pieces) for pieces in spans[name]]
                if len({len(r) for r in runs}) > 1:
                    runs = [[(r[0][0], r[-1][1])] for r in runs]
                segments = [(statistics.mean(r[i][0] for r in runs),
                             statistics.mean(r[i][1] for r in runs)) for i in range(len(runs[0]))]
                sections.append({"name": name, "segments": segments})
            tools.append({"mode": mode, "label": label,
                          "mean": statistics.mean(r["train_seconds"] for r in mine),
                          "sections": sections})
        return tools

    def fmt_total(t):
        m = t["mean"]
        tt = f"{m:.2f}" if m < 10 else f"{m:.1f}"
        return rf"{tt}\,s"

    def split_intervals(tool):
        # Include 0 and train_seconds so uninstrumented stretches (between prepare and
        # build, and C4.5's post-build threshold pass) become empty active sets.
        segs, pts = [], {0.0, tool["mean"]}
        for s in tool["sections"]:
            for a, b in s["segments"]:
                segs.append((a, b, s["name"]))
                pts.add(a)
                pts.add(b)
        pts = sorted(pts)
        out = []
        for a, b in zip(pts, pts[1:]):
            if b - a < 1e-6:
                continue
            mid = 0.5 * (a + b)
            active = {name for sa, sb, name in segs if sa <= mid <= sb}
            out.append((a, b, active))
        return out

    HW = 1.45  # hatch line width (pt): with "////" the stripes take about half the bar

    def draw_bar(ax, yi, tool, h=0.5, hatch="////"):
        # Skip sub-ms float seams between abutting sections; paint real gaps as other.
        pieces = [p for p in split_intervals(tool) if p[2] or p[1] - p[0] >= 1e-3]
        # Each piece runs a hair under the next one (drawn after it): touching patches
        # without edges leave a white anti-aliasing seam in the PDF.
        eps = 0.002 * (ax.get_xlim()[1] - ax.get_xlim()[0])
        max_x = 0.0
        for i, (a, b, active) in enumerate(pieces):
            max_x = max(max_x, b)
            if i + 1 < len(pieces):
                b = max(b, pieces[i + 1][0] + eps)
            w = b - a
            if not active:
                ax.barh(yi, w, left=a, height=h, color=PHASE_C["other"], lw=0, zorder=2)
            elif "build" in active and "CPU build" in active:
                ax.barh(yi, w, left=a, height=h, fc=PHASE_C["gpu"], ec=PHASE_C["cpu"],
                        hatch=hatch, hatch_linewidth=HW, lw=0, zorder=2)
            elif "upload" in active and "prepare" in active:
                ax.barh(yi, w, left=a, height=h, fc=PHASE_C["presort"], ec=PHASE_C["transfer"],
                        hatch=hatch, hatch_linewidth=HW, lw=0, zorder=2)
            else:
                name = next(iter(active))
                ax.barh(yi, w, left=a, height=h, color=sec_color[name], lw=0, zorder=2)
        return max_x

    fig, axes = plt.subplots(1, 2, figsize=(FULL, 0.62), sharey=True,
                             gridspec_kw=dict(wspace=0.12))
    for ax, proto, title, xhi, ticks in [
        (axes[0], "c45_depth10_unpruned", r"\textbf{(a) HIGGS}, depth $\le$ 10", 0.27, [0, 0.1, 0.2]),
        (axes[1], "c45_depth30_unpruned", r"\textbf{(b) HIGGS}, depth $\le$ 30", 1.05, [0, 0.25, 0.5, 0.75, 1.0]),
    ]:
        tools = load_panel(proto)
        ax.set_xlim(0, xhi)
        for yi, t in enumerate(tools):
            end_x = draw_bar(ax, yi, t)
            ax.text(end_x + 0.018 * xhi, yi, fmt_total(t), va="center", ha="left",
                    fontsize=FS_ANN, color=INK)
            if yi > 0:
                ax.axhline(yi - 0.5, color=GRID, lw=0.4, zorder=0)
        ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
        ax.set_ylim(len(tool_order) - 0.5, -0.5)
        ax.grid(axis="x", color=GRID, lw=0.4, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, pad=2)
    axes[0].set_yticks(range(len(tool_order)), [l for _, l in tool_order], fontsize=FS_TICK)
    fig.supxlabel("seconds", fontsize=FS_TEXT, y=-0.3)

    h = [
        Patch(fc=PHASE_C["setup"], lw=0, label="setup / other"),
        Patch(fc=PHASE_C["transfer"], lw=0, label="upload"),
        Patch(fc=PHASE_C["presort"], lw=0, label="presort"),
        Patch(fc=PHASE_C["gpu"], lw=0, label="build (GPU)"),
        Patch(fc=PHASE_C["cpu"], lw=0, label="subtrees (CPU)"),
        Patch(fc="white", ec=MUTED, hatch="////", hatch_linewidth=HW, lw=0.4, label="concurrent"),
    ]
    legend_below(fig, h, handlelength=1.1, gap=0.03, ncol=6, columnspacing=0.9)
    save(fig, "results-gpulibs", final=True)


def libs():
    """Every implementation, depth <= 10, CART (top) and C4.5 (bottom), four aligned horizontal
    panels: HIGGS time (log) and peak RAM/VRAM (GiB), MNIST8M time (log) and peak RAM/VRAM (GiB).
    Sources: cluster-cpu-vs-others/vs-epyc-<ds> (the CPU libraries), cluster-cpu-scaling/cpu-epyc-<ds>
    (Serial Optimized and Parallel CPU: the 1- and 48-thread points, as in Table 1),
    cluster-final-2026-12/vs-hopper-<ds> (H100:
    ./tree's GPU-Only and Hybrid, CART and C4.5, cuML and XGBoost in one job), cluster-<ds> for
    Serial Baseline."""
    C, Q = "cart_depth10", "c45_depth10_unpruned"

    def runs(path):
        return [r for r in (json.loads(l) for l in open(path / "results.jsonl"))
                if r.get("status") == "ok" and r.get("kind", "run") == "run"]

    def pick(rows, impl, proto, threads=None):
        rs = [r for r in rows if r["impl"] == impl and r.get("protocol") == proto
              and (threads is None or r.get("threads") == threads)]
        if not rs:
            return None
        USED.append(B.rows_out_of_date(rs))
        vram = [B.gpu_peak(r) for r in rs if B.gpu_peak(r)]
        return (statistics.mean(r["train_seconds"] for r in rs),
                statistics.mean(r["peak_rss_train_bytes"] for r in rs) / 2**30,
                statistics.mean(vram) / 2**30 if vram else None)

    def fmt_mem(v, ds):
        return f"{v:.1f}" if ds == "higgs" else f"{v:.0f}"

    cart_groups = [
        ("Serial Baseline", "simple", "tree_simple", C, None),
        ("Serial Optimized", "scaling", "tree", C, 1),
        ("Parallel CPU", "scaling", "tree", C, 48),
        ("GPU-Only", "gpu", "tree_gpu_only", C, None),
        ("Hybrid", "gpu", "tree_cuda", C, None),
        ("scikit-learn", "cpu", "sklearn", C, None),
        ("rpart", "cpu", "rpart", C, None),
        ("cuML", "gpu", "cuml", C, None),
        ("XGBoost", "gpu", "xgboost", C, None),
    ]
    c45_groups = [
        ("Serial Baseline", "simple", "tree_simple", Q, None),
        ("Serial Optimized", "scaling", "tree", Q, 1),
        ("Parallel CPU", "scaling", "tree", Q, 48),
        ("GPU-Only", "gpuonly", "tree_gpu_only", Q, None),
        ("Hybrid", "cuda", "tree_cuda", Q, None),
        ("Weka J48", "cpu", "j48", Q, None),
        ("YaDT", "cpu", "yadt", Q, 1),
        ("YaDT 48T", "cpu", "yadt", Q, 48),
    ]
    # y positions (top to bottom): CART rows, small gap, C4.5 rows. GPU rows hold a host and
    # a GPU memory bar, each with its own label, so they get more height.
    GPU_SRC, DUAL_H, DUAL_OFF = ("gpu", "gpuonly", "cuda"), 1.6, 0.33

    def pitch(g):
        return DUAL_H if g[1] in GPU_SRC else 1.0

    rows_meta, seps = [], []
    y = 0.0
    for gi, groups in enumerate((cart_groups, c45_groups)):
        if gi:
            gap_y = y + 0.05
            y += 0.9
            c45_start = y
        for k, g in enumerate(groups):
            if k:
                y += 0.5 * (pitch(groups[k - 1]) + pitch(g))
            if k == 5:  # ours | other libraries
                seps.append(y - 0.5 * (pitch(groups[k - 1]) + pitch(g)) + 0.5 * pitch(groups[k - 1]))
            rows_meta.append((y, g))
        if gi == 0:
            cart_end = y
            y += 0.5 * pitch(groups[-1])
    c45_end = y

    TIMEC, RAMC, VRAMC = "#999999", CPU_C, "#9ADBC0"  # printer luma 60 / 29 / 77

    fig = plt.figure(figsize=(FULL, 3.0))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.0, 1.0, 0.14, 1.0, 1.0], wspace=0.10)
    ax_ht = fig.add_subplot(gs[0, 0])
    ax_hm = fig.add_subplot(gs[0, 1], sharey=ax_ht)
    ax_mt = fig.add_subplot(gs[0, 3], sharey=ax_ht)
    ax_mm = fig.add_subplot(gs[0, 4], sharey=ax_ht)

    panels = [
        ("higgs", "HIGGS", ax_ht, ax_hm, 0.1, 7e3, [0.1, 10, 1000], 18.5, [0, 5, 10, 15]),
        ("mnist8m", "MNIST8M", ax_mt, ax_mm, 1.0, 2e5, [1, 100, 10000], 106, [0, 40, 80]),
    ]
    fs_val = FS_ANN

    for ds, ds_title, ax_t, ax_m, t_lo, t_hi, t_ticks, m_hi, m_ticks in panels:
        d = DATA[ds][1]
        src = {"cpu": runs(RES / "cluster-cpu-vs-others" / f"vs-epyc-{ds}"),
               # ./tree's CPU bars: Table 1's runs (the 1- and 48-thread points of the scaling runs)
               "scaling": runs(RES / "cluster-cpu-scaling" / f"cpu-epyc-{ds}"),
               "gpu": runs(RES / "cluster-final-2026-12" / f"vs-hopper-{ds}"),
               "simple": runs(RES / d / f"simple-epyc-{ds}"),
               "gpuonly": runs(RES / "cluster-final-2026-12" / f"vs-hopper-{ds}"),
               "cuda": runs(RES / "cluster-final-2026-12" / f"vs-hopper-{ds}")}
        for yi, (label, s, impl, proto, th) in rows_meta:
            v = pick(src[s], impl, proto, th)
            if v is None:
                ax_t.text(t_lo * 1.2, yi, r"\textit{fails}", va="center", ha="left",
                          fontsize=fs_val, color=INK)
                ax_m.text(0.03 * m_hi, yi, r"--", va="center", ha="left",
                          fontsize=fs_val, color=INK)
                continue
            t, ram, vram = v
            ax_t.barh(yi, t - t_lo, left=t_lo, height=0.68, color=TIMEC, lw=0, zorder=2)
            ax_t.text(t * 1.28, yi, tsec(t), va="center", ha="left", fontsize=fs_val, color=INK)
            if vram is None:
                ax_m.barh(yi, ram, height=0.68, color=RAMC, lw=0, zorder=2)
                ax_m.text(ram + 0.025 * m_hi, yi, fmt_mem(ram, ds), va="center", ha="left",
                          fontsize=fs_val, color=INK)
            else:
                for dy, mv, c in ((-DUAL_OFF, ram, RAMC), (DUAL_OFF, vram, VRAMC)):
                    ax_m.barh(yi + dy, mv, height=0.48, color=c, lw=0, zorder=2)
                    ax_m.text(mv + 0.025 * m_hi, yi + dy, fmt_mem(mv, ds), va="center",
                              ha="left", fontsize=fs_val, color=INK)

        log_axis(ax_t, "x")
        ax_t.set_xlim(t_lo, t_hi)
        ax_t.set_xticks(t_ticks)
        ax_t.set_title("time (s)", loc="left", pad=2)

        ax_m.set_xlim(0, m_hi)
        ax_m.set_xticks(m_ticks)
        ax_m.set_title("memory (GiB)", loc="left", pad=2)

        for ax in (ax_t, ax_m):
            ax.grid(axis="x", color=GRID, lw=0.4, zorder=0)
            ax.set_axisbelow(True)
            ax.tick_params(axis="y", length=0)
            for sy in seps:
                ax.axhline(sy, color=MUTED, lw=0.5, ls=(0, (3, 2)), zorder=1)
            ax.axhline(gap_y, color=MUTED, lw=0.6, zorder=1)

    ax_ht.set_yticks([yi for yi, _ in rows_meta], [tex(g[0]) for _, g in rows_meta], fontsize=FS_TICK)
    ax_ht.set_ylim(c45_end + 0.55, -0.55)  # last row (YaDT 48T) is single
    for ax in (ax_hm, ax_mt, ax_mm):
        ax.tick_params(labelleft=False)

    # Dataset group titles centered over each (time, memory) pair
    fig.canvas.draw()
    for ds_title, a0, a1 in [("HIGGS", ax_ht, ax_hm), ("MNIST8M", ax_mt, ax_mm)]:
        xmid = 0.5 * (a0.get_position().x0 + a1.get_position().x1)
        ytop = a0.get_position().y1
        fig.text(xmid, ytop + 0.055, rf"\textbf{{{ds_title}}}", ha="center", va="bottom", fontsize=FS_TEXT)

    # Algorithm group labels computed dynamically from actual y-tick label widths
    from matplotlib.transforms import offset_copy
    renderer = fig._get_renderer()
    max_lbl_pt = max(t.get_window_extent(renderer).width for t in ax_ht.get_yticklabels()) * 72.0 / fig.dpi
    line_off = -(max_lbl_pt + 5.0)
    lbl_off = line_off - 7.0
    t_line = offset_copy(ax_ht.get_yaxis_transform(), fig=fig, x=line_off, y=0, units="points")
    t_lbl = offset_copy(ax_ht.get_yaxis_transform(), fig=fig, x=lbl_off, y=0, units="points")
    for grp_lbl, y0, y1 in [("CART", 0.0, cart_end), ("C4.5", c45_start, c45_end)]:
        ymid = 0.5 * (y0 + y1)
        ax_ht.text(0, ymid, rf"\textbf{{{grp_lbl}}}", transform=t_lbl,
                   ha="center", va="center", rotation=90, fontsize=FS_LEG, color=INK)
        ax_ht.plot([0, 0], [y0 - 0.25, y1 + 0.25], transform=t_line,
                   color=MUTED, lw=0.6, clip_on=False)

    h = [plt.Rectangle((0, 0), 1, 1, color=TIMEC, label="training time (log)"),
         plt.Rectangle((0, 0), 1, 1, color=RAMC, label="peak host memory"),
         plt.Rectangle((0, 0), 1, 1, color=VRAMC, label="peak GPU memory")]
    legend_below(fig, h, handlelength=1.0, gap=0.03)
    save(fig, "results-libs", final=True)


def depth_ratio():
    """Hybrid against GPU-Only by depth limit: GPU-Only time / Hybrid time (above 1: Hybrid
    faster), HIGGS, MNIST8M, SOREL 4M, H100 (filled) and A100 (hollow), CART solid, C4.5 dashed."""
    root = RES / "hybrid-vs-gpu-only"
    depths = ["5", "10", "15", "20", "25", "30", "none"]
    proto = {"cart": [f"cart_depth{d}" for d in depths[:-1]] + ["cart_full_nodepth"],
             "c45": [f"c45_depth{d}_unpruned" for d in depths[:-1]] + ["c45_unpruned"]}
    sets = [("higgs", "HIGGS"), ("mnist8m", "MNIST8M"), ("sorel_4m", "SOREL 4M")]
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.32), sharey=True, gridspec_kw={"wspace": 0.22})
    x = np.arange(len(depths))
    c_node = {"hopper": HYB_C, "ampere": GPU_C}
    for ax, (ds, name) in zip(axes, sets):
        ax.axhline(1, color=MUTED, lw=0.6, ls="--", zorder=1)
        best_r, best_c = -1.0, INK
        for node in ("hopper", "ampere"):
            hy, go = summary(root / f"cuda-{node}-{ds}"), summary(root / f"gpuonly-{node}-{ds}")
            for algo, ls in (("cart", "-"), ("c45", "--")):
                r = [go[p]["time_mean"] / hy[p]["time_mean"] for p in proto[algo]]
                ax.plot(x, r, ls=ls, color=c_node[node], marker="o" if node == "hopper" else "s",
                        mfc=c_node[node] if node == "hopper" else "white", ms=2.6, mew=0.6, lw=0.8, zorder=3)
                if r[-1] > best_r:
                    best_r, best_c = r[-1], c_node[node]
        ax.text(x[-1] + 0.25, best_r, rf"{best_r:.2f}$\times$", fontsize=FS_ANN, va="center", color=best_c)
        ax.set_xticks(x, ["5", "10", "15", "20", "25", "30", r"$\infty$"])
        ax.set_xlim(-0.4, len(depths) + 0.15)
        ax.set_ylim(0.8, 2.45)
        ax.set_yticks([1, 1.5, 2])
        ax.grid(axis="y", color=GRID, lw=0.3, zorder=0)
        ax.set_title(rf"\textbf{{{name}}}", pad=3)
    axes[1].set_xlabel("maximum depth", labelpad=1.5)
    axes[0].set_ylabel("Hybrid speedup")
    h = [Line2D([], [], color=c_node["hopper"], marker="o", ms=2.6, lw=0.8, label="H100"),
         Line2D([], [], color=c_node["ampere"], marker="s", mfc="white", ms=2.6, lw=0.8, label="A100"),
         Line2D([], [], color=MUTED, lw=0.8, ls="-", label="CART"),
         Line2D([], [], color=MUTED, lw=0.8, ls="--", label="C4.5")]
    legend_below(fig, h, handlelength=1.8, gap=0.03)
    save(fig, "results-depth", final=True)


def chess():
    """Runtime breakdown (CART, depth <= 10, profiled runs): two panels for CHESS 10M--2B
    (Parallel CPU on epyc, GPU-Only on the H100) and a third panel for real-world datasets
    (HIGGS and ECBDL'14 15M, CPU vs GPU). Source cluster-profiling."""
    import profile_share_chart as P
    chess_ds = ["chess_10m", "chess_100m", "chess_1b", "chess_2b"]
    chess_labels = ["10M", "100M", "1B", "2B"]
    real_bars = [
        (0.0, "cpu-epyc", "higgs", "CPU"),
        (0.8, "gpuonly-hopper", "higgs", "GPU"),
        (2.1, "cpu-epyc", "ecbdl_15m", "CPU"),
        (2.9, "gpuonly-hopper", "ecbdl_15m", "GPU"),
    ]
    steps = [("presort", "presort", PHASE_C["presort"]),
             ("search", "split search", PHASE_C["search"]),
             ("partition", "partition", PHASE_C["partition"]),
             ("transfer", "host--device transfer", PHASE_C["transfer"]),
             ("other", "setup and other", PHASE_C["other"])]
    cases = P.load(RES / "cluster-profiling", chess_ds + ["higgs", "ecbdl_15m"])

    def draw_stack(ax, x, mode, ds):
        case = cases[(mode, ds, "cart_depth10")]
        USED.append(case["stale"])
        parts = case["parts"]
        total = sum(parts.values())
        bottom = 0.0
        for step, _, c in steps:
            v = 100 * sum(val for (s, _), val in parts.items() if s == step) / total
            ax.bar(x, v, 0.54, bottom=bottom, color=c, lw=0, zorder=2)
            if v >= 10:
                ax.text(x, bottom + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=FS_ANN,
                        color=P.text_color(c))
            bottom += v
        t = case["row"]["train_seconds"]
        tlbl = (f"{t:.2f}" if t < 1 else tsec(t)) + r"\,s"
        ax.text(x, 102, tlbl, ha="center", va="bottom", fontsize=FS_ANN)

    fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.50), sharey=True, gridspec_kw={"wspace": 0.10})
    for ax, (mode, title) in zip(axes[:2], [("cpu-epyc", r"\textbf{CHESS}: Parallel CPU"),
                                            ("gpuonly-hopper", r"\textbf{CHESS}: GPU-Only")]):
        for x, ds in enumerate(chess_ds):
            draw_stack(ax, x, mode, ds)
        ax.set_xticks(range(len(chess_ds)), chess_labels)
        ax.set_xlim(-0.55, len(chess_ds) - 0.45)
        ax.set_title(title, pad=10)

    ax_r = axes[2]
    for x, mode, ds, _ in real_bars:
        draw_stack(ax_r, x, mode, ds)
    ax_r.axvline(1.45, color=GRID, lw=0.6, zorder=1)
    ax_r.set_xticks([x for x, *_ in real_bars], [lbl for *_, lbl in real_bars])
    ax_r.set_xlim(-0.55, 3.45)
    ax_r.set_title(r"\textbf{Real-world} (depth $\le$ 10)", pad=10)
    for xm, lbl in [(0.4, "HIGGS"), (2.5, "ECBDL'14 15M")]:
        ax_r.text(xm, -0.15, lbl, transform=ax_r.get_xaxis_transform(),
                  ha="center", va="top", fontsize=FS_TICK, color=INK)

    for ax in axes:
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel(r"share of training time (\%)")

    fig.canvas.draw()
    xmid = 0.5 * (axes[0].get_position().x0 + axes[1].get_position().x1)
    y_lbl = ax_r.transAxes.transform((0, -0.15))[1]
    y_fig = fig.transFigure.inverted().transform((0, y_lbl))[1]
    fig.text(xmid, y_fig, "number of samples", ha="center", va="top", fontsize=FS_TEXT, color=INK)

    h = [plt.Rectangle((0, 0), 1, 1, color=c, label=n) for _, n, c in steps]
    legend_below(fig, h, handlelength=1.0, gap=0.05)
    save(fig, "results-chess", final=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["gpulibs", "libs", "depth_ratio", "chess", "scaling_final", "energy"]
    for name in which:
        globals()[name]()
