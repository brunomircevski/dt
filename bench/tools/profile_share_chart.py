#!/usr/bin/env python3
"""Where ./tree's training time goes, as shares of the training wall time: one
grid (columns: Parallel CPU on epyc and on dell, Hybrid, GPU only, those of
them that ran; rows: CART and C4.5, both
grown to depth 10, unpruned), one stacked bar per dataset (the average of each
case's profiled runs), from runs made with bench/tools/cluster/profile.sh
(results.jsonl + profiles/*.json, ./tree --profile, src/core/trace.h) in <root>.

  d=bench/cluster-profiling
  bench/tools/.venv/bin/python bench/tools/profile_share_chart.py $d --out $d/chart.png
  bench/tools/.venv/bin/python bench/tools/profile_share_chart.py $d --chess --out $d/chart-chess.png

Every millisecond of the training time goes to one step (attribute()): first
to the GPU kernels running then, then to copies between host and GPU, and the
rest by what the CPU threads were doing (the 5 ms samples) or, while the
training thread drives the GPU, to staging copies or to the host's driving.
Writes the PNG and prints the numbers as a Markdown table (for BENCHMARK.md).
"""

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

import benchlib as B  # noqa: E402
from chart import GRID, INK, MUTED, NAMES, faded, out_of_date_banner  # noqa: E402

DATASETS = ["chess_10m", "chess_50m", "chess_100m", "chess_500m", "chess_1b", "chess_2b",
            "higgs", "ecbdl_15m"]
CHESS = 6  # the first CHESS datasets are chess; a divider separates them from the others
LABELS = {"chess_10m": "chess 10M", "chess_50m": "chess 50M", "chess_100m": "chess 100M",
          "chess_500m": "chess 500M", "chess_1b": "chess 1000M", "chess_2b": "chess 2000M",
          "higgs": "HIGGS", "ecbdl_15m": "ECBDL'14 15M"}
PROTOCOLS = [("cart_depth10", "CART"), ("c45_depth10_unpruned", "C4.5")]
MODES = [("cpu-epyc", "Parallel CPU (--parallel), epyc"),
         ("cpu-dell", "Parallel CPU (--parallel), dell"),
         ("cuda-hopper", "Hybrid (--hybrid)"),
         ("gpuonly-hopper", "GPU only (--gpu-only)")]

# The steps, in stacking order (bottom up), with the reference palette's
# categorical slots in order; "other" is a neutral gray.
STEPS = [
    ("presort", "Presort", "#2a78d6"),
    ("search", "Split search", "#eb6834"),
    ("partition", "Partition", "#1baf7a"),
    ("transfer", "CPU↔GPU transfer", "#eda100"),
    ("other", "Other", "#a3a29d"),
]
COLOR = {key: color for key, _, color in STEPS}
NAME = {key: name for key, name, _ in STEPS}
EXPLAIN = {
    "presort": "Sorting every feature column once, before growing starts (CPU: parallel sort of "
               "each column; GPU: gather + radix sort + distinct values). Every node after that "
               "reads its rows already in order, so no node sorts again.",
    "search": "Finding the best threshold of every feature at every node: walking the sorted "
              "values, keeping the class counts left/right of each cut and scoring it (CART: Gini; "
              "C4.5: information gain, then gain ratio), then choosing the winning feature. "
              "GPU: per-tile histograms, prefix sums and cut scans.",
    "partition": "Applying the chosen split: marking which rows go left, then moving every other "
                 "column so each child's rows are contiguous and still sorted. GPU: also gathering "
                 "the columns of small nodes it hands to the CPU (hybrid mode).",
    "transfer": "Moving data between RAM and the GPU: the upload of the dataset, the columns of "
                "small nodes sent back to the CPU (hybrid), per-level lists and cuts, and the CPU "
                "copies through page-locked buffers that feed them.",
    "other": "Everything else: GPU context and memory allocation, the host preparing and "
             "launching kernels or waiting while the GPU is idle, node bookkeeping, assembling "
             "the final tree, C4.5's tidy-up step after growing (collapsing splits that do not "
             "reduce the training errors, cuts moved onto training values; CPU threads), and "
             "time no thread was tracked in.",
}

KERNEL_STEP = {"presortGather": "presort", "presortSort": "presort", "presortDistinct": "presort",
               "markGoesLeft": "partition", "partition": "partition", "handOffGather": "partition",
               "leafRows": "other", "arrangeSort": "other", "arrangeRows": "other",
               "copyValues": "other"}  # everything else (tile*, segment*): search
# What a CPU thread does (trace Work names) -> step.
WORK_STEP = {"presort": "presort", "sweep": "search", "mark": "partition",
             "partition": "partition", "partition_sweep": "partition", "staging": "transfer",
             "page_lock": "transfer", "prune_arrange": "other", "prune": "other",
             "prune_other": "other", "build": "other", "leaves": "other", "assemble": "other",
             "gpu_host": "other", "gpu_wait": "other", "other": "other"}
# Phases in which the training thread drives the GPU: there the CPU's part is
# staging copies (transfer) or driving (other), whatever the pool does meanwhile.
DRIVING = {"gpu setup", "upload", "grow setup", "gpu levels"}
# No pruning runs here: what pruning code there is (C4.5's tidy-up, prune_other in
# the phase "c45 collapse, thresholds") is other.
PHASE_STEP = {"presort": "presort"}
BIN = 0.001  # seconds


def coverage(spans, edges):
    """Seconds of each bin [edges[i], edges[i+1]) covered by the union of spans."""
    spans = sorted((s, e) for s, e in spans if e > s)
    merged = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    if not merged:
        return np.zeros(len(edges) - 1)
    xs, ys, total = [], [], 0.0
    for s, e in merged:
        xs += [s, e]
        ys += [total, total + e - s]
        total += e - s
    cumulative = np.interp(edges, xs, ys, left=0.0, right=total)
    return np.diff(cumulative)


def attribute(trace):
    """-> {(step, device): seconds} over the training time; device GPU, CPU or ''."""
    total = trace["seconds"]
    edges = np.append(np.arange(0.0, total, BIN), total)
    width = np.diff(edges)
    centers = (edges[:-1] + edges[1:]) / 2
    out = {}

    def add(key, values):
        out[key] = out.get(key, 0.0) + float(values.sum())

    # GPU: kernels by step, overlaps shared; copies where no kernel runs.
    kernels = {}
    for name, lane, start, end in trace.get("gpu", []):
        if lane == "compute":
            kernels.setdefault(KERNEL_STEP.get(name, "search"), []).append((start, end))
    copies = [(s, e) for _, lane, s, e in trace.get("gpu", []) if lane != "compute"]
    computing = coverage([span for spans in kernels.values() for span in spans], edges)
    busy = coverage([span for spans in kernels.values() for span in spans] + copies, edges)
    per_step = {step: coverage(spans, edges) for step, spans in kernels.items()}
    summed = sum(per_step.values()) if per_step else np.zeros_like(width)
    scale = np.divide(computing, summed, out=np.zeros_like(width), where=summed > 0)
    for step, seconds in per_step.items():
        add((step, "GPU"), seconds * scale)
    add(("transfer", ""), busy - computing)
    rest = np.clip(width - busy, 0.0, None)

    # The deepest phase at every bin (nested phases come later in depth order).
    phase = np.full(len(centers), "", dtype=object)
    for p in sorted(trace["phases"], key=lambda p: p["depth"]):
        phase[(centers >= p["start"]) & (centers < p["end"])] = p["name"]

    # The CPU threads' work at every bin: the nearest earlier sample.
    samples = trace["samples"]
    times = np.array(samples["time"])
    at = np.clip(np.searchsorted(times, centers, side="right") - 1, 0, len(times) - 1)
    counts = {name: np.array(values, dtype=float)[at]
              for name, values in samples["threads"].items() if name != "idle"}
    working = sum(counts.values())
    driving = np.isin(phase, list(DRIVING))
    staging = counts["staging"] + counts["page_lock"]
    add(("transfer", "CPU"), np.where(driving & (staging > 0), rest, 0.0))
    add(("other", ""), np.where(driving & (staging == 0), rest, 0.0))
    cpu = ~driving
    shared = np.where(cpu & (working > 0), rest / np.maximum(working, 1), 0.0)
    for name, threads in counts.items():
        step = WORK_STEP[name]
        add((step, "" if step in ("other", "transfer") else "CPU"), shared * threads)
    idle = cpu & (working == 0)
    for name in set(phase[idle]):
        step = PHASE_STEP.get(name, "other")
        add((step, "" if step == "other" else "CPU"), np.where(idle & (phase == name), rest, 0.0))
    # Transfer: one segment whichever side does the copying.
    out[("transfer", "")] = out.get(("transfer", ""), 0.0) + out.pop(("transfer", "CPU"), 0.0)
    return {key: value for key, value in out.items() if value > 0}


def runs(path):
    """-> {protocol: [rows of successful runs]} of a results.jsonl."""
    rows = {}
    if path.exists():
        for line in open(path):
            row = json.loads(line)
            if row["kind"] == "run" and row["status"] == "ok":
                rows.setdefault(row["protocol"], []).append(row)
    return rows


def mean_row(rows):
    """-> the first row, with the average training time of all of them."""
    return dict(rows[0], train_seconds=sum(row["train_seconds"] for row in rows) / len(rows))


def mean_parts(traces):
    """-> the average of attribute() over the traces."""
    total = {}
    for trace in traces:
        for key, value in attribute(trace).items():
            total[key] = total.get(key, 0.0) + value
    return {key: value / len(traces) for key, value in total.items()}


def load(root, datasets):
    """-> {(mode, dataset, protocol): case}: the average of each case's profiled runs."""
    cases = {}
    for mode, _ in MODES:
        for dataset in datasets:
            run = root / f"{mode}-{dataset}"
            if not (run / "results.jsonl").exists():
                continue
            machine = json.load(open(run / "machine.json"))
            plain = runs(root / "plain" / run.name / "results.jsonl")
            for protocol, rows in runs(run / "results.jsonl").items():
                rows = [row for row in rows if "profile" in row]
                if not rows:
                    continue
                traces = [json.load(open(run / row["profile"])) for row in rows]
                cases[(mode, dataset, protocol)] = {
                    "row": mean_row(rows), "trace": traces[0], "machine": machine, "runs": len(rows),
                    "parts": mean_parts(traces), "stale": B.rows_out_of_date(rows, machine),
                    "plain": mean_row(plain[protocol]) if protocol in plain else None}
    return cases


def ordered(parts):
    keys = []
    for step, _, _ in STEPS:
        keys += [(step, device) for device in ("GPU", "CPU", "") if (step, device) in parts]
    return keys


def text_color(hex_color):
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5 else INK


def seconds_text(value):
    if value >= 100:
        return f"{value:.0f} s"
    if value >= 10:
        return f"{value:.1f} s"
    return f"{value:.2f} s"


# Inside the bars: shorter names, so labels stay within their bar.
SHORT = {"search": "Search", "transfer": "Transfer"}


def segment_label(key, share, seconds, short):
    step, device = key
    name = SHORT.get(step, NAME[step]) + (f" · {device}" if device else "")
    numbers = f"{share:.0f}% · {seconds_text(seconds)}" if share >= 9.5 else \
        f"{share:.1f}% · {seconds_text(seconds)}"
    return numbers if short else f"{name}\n{numbers}"


def tree_facts(case):
    """-> [(name, text)] of the grown tree: training accuracy, node count, depth."""
    row = case["row"]
    acc = f"{100 * row['train_accuracy']:.2f}".removesuffix(".00")
    return [("accuracy", f"train acc {acc}%"),
            ("nodes", f"{row['nodes']:,} nodes"), ("depth", f"depth {row['depth']}")]


def shared_facts(cases, mode, protocol):
    """-> {name: text} of the facts every bar of a panel has in common."""
    facts = [dict(tree_facts(c)) for (m, _, p), c in cases.items() if (m, p) == (mode, protocol)]
    if len(facts) < 2:
        return {}
    return {name: text for name, text in facts[0].items() if all(f[name] == text for f in facts)}


def draw_panel(ax, cases, datasets, mode, protocol):
    width = 0.5
    outside = []  # (x, y, text) of segments too thin to hold their label
    ax.set_xlim(-0.5, len(datasets) - 0.02)
    ax.set_ylim(0, 108)
    for x, dataset in enumerate(datasets):
        case = cases.get((mode, dataset, protocol))
        if case is None:
            ax.text(x, 50, "no run", ha="center", va="center", color=MUTED, fontsize=11)
            continue
        parts = case["parts"]
        total = sum(parts.values())
        bottom = 0.0
        for key in ordered(parts):
            share = 100 * parts[key] / total
            color = faded(COLOR[key[0]]) if case["stale"] else COLOR[key[0]]
            ax.add_patch(Rectangle((x - width / 2, bottom), width, share, facecolor=color,
                                   edgecolor="white", linewidth=1.6, zorder=2))
            if key[1] == "GPU":  # GPU work: hatched
                ax.add_patch(Rectangle((x - width / 2, bottom), width, share, facecolor="none",
                                       edgecolor=(1, 1, 1, 0.45), hatch="///", linewidth=0,
                                       zorder=3))
            if share >= 1:
                middle = bottom + share / 2
                if share >= 7:
                    ax.text(x, middle, segment_label(key, share, parts[key], False), ha="center",
                            va="center", fontsize=9.6, color=text_color(color),
                            fontweight="bold", linespacing=1.15, zorder=4,
                            bbox=dict(boxstyle="round,pad=0.12", facecolor=color, alpha=0.8,
                                      linewidth=0))  # also where the text is wider than the bar
                elif share >= 3.2:
                    ax.text(x, middle, segment_label(key, share, parts[key], True), ha="center",
                            va="center", fontsize=8.2, color=text_color(color),
                            fontweight="bold", zorder=4,
                            bbox=dict(boxstyle="round,pad=0.08", facecolor=color, alpha=0.8,
                                      linewidth=0))
                else:
                    outside.append((x, middle, f"{share:.1f}%", COLOR[key[0]]))
            bottom += share
        ax.text(x, 101.2, seconds_text(case["row"]["train_seconds"]), ha="center", va="bottom",
                fontsize=11.5, color=INK, fontweight="bold")
    # Thin segments: labels right of their bar (in the step's color), pushed apart vertically.
    by_bar = {}
    for item in outside:
        by_bar.setdefault(item[0], []).append(item)
    for x, items in by_bar.items():
        items.sort(key=lambda item: item[1])
        placed = []
        for _, y, text, color in items:
            y_text = max(y, placed[-1] + 3.2) if placed else max(y, 1.6)
            placed.append(y_text)
            ax.annotate(text, xy=(x + width / 2, y), xytext=(x + width / 2 + 0.06, y_text),
                        fontsize=7.4, linespacing=1.1, color=text_color(color), fontweight="bold", va="center",
                        ha="left", zorder=5,
                        bbox=dict(boxstyle="round,pad=0.18", facecolor=color, linewidth=0),
                        arrowprops=dict(arrowstyle="-", color=color, linewidth=1.2,
                                        shrinkA=0, shrinkB=0))
    # A small divider between the chess sets and the others.
    if len(datasets) > CHESS:
        ax.axvline(CHESS - 0.5, ymin=0, ymax=0.97, color=MUTED, linewidth=1.2,
                   linestyle=(0, (4, 3)), zorder=1)
    ax.set_xticks(range(len(datasets)))
    shared = shared_facts(cases, mode, protocol)
    ticks = []
    for dataset in datasets:
        trace = next((c["trace"] for (m, d, _), c in cases.items() if d == dataset), None)
        lines = [LABELS[dataset]]
        if trace:
            lines.append(f"{trace['rows'] / 1e6:.4g}M × {trace['features']}")
        case = cases.get((mode, dataset, protocol))
        if case:  # the tree's facts that differ between bars, under each bar
            own = [text for name, text in tree_facts(case) if name not in shared]
            lines += own
        ticks.append("\n".join(lines))
    ax.set_xticklabels(ticks, fontsize=10, color=INK, linespacing=1.25)
    ax.set_yticks(range(0, 101, 20))
    ax.set_yticklabels([f"{v}%" for v in range(0, 101, 20)], fontsize=10, color=MUTED)
    ax.set_ylabel("share of training time", fontsize=10.5, color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)


def hardware_text(cases, mode):
    case = next((c for (m, _, _), c in cases.items() if m == mode), None)
    if case is None:
        return ""
    info = B.hardware(case["machine"])
    node = case["machine"].get("host", "").split(".")[0]
    threads = case["row"]["threads"]
    runs = f"{case['runs']} runs, ./tree {case['machine']['versions'].get('tree_git', '?')}, " \
           f"{case['machine']['started'][:10]}"
    if mode.startswith("cpu-"):
        return f"{node}: {info['cpu']}, all used · {runs}"
    gpu = info["gpu"].split(",")[0] if info["gpu"] else "GPU"
    return f"{node}: {gpu} + {threads} CPU threads ({info['cpu'].split(',')[0]}) · {runs}"


def chart(cases, datasets, out):
    height = 27
    unit = 32 / height  # the text block's spacing was set for a 32-inch-high figure
    modes = [(m, t) for m, t in MODES if any(key[0] == m for key in cases)]
    fig = plt.figure(figsize=(12.7 * len(modes), height))
    grid = fig.add_gridspec(len(PROTOCOLS), len(modes), left=0.028 * 3 / len(modes), right=0.995,
                            top=0.905, bottom=0.3, hspace=0.42, wspace=0.08)
    for r, (protocol, algorithm) in enumerate(PROTOCOLS):
        for c, (mode, mode_title) in enumerate(modes):
            ax = fig.add_subplot(grid[r, c])
            draw_panel(ax, cases, datasets, mode, protocol)
            ax.set_title(f"{mode_title} · {algorithm}", loc="left", fontsize=15,
                         fontweight="bold", color=INK, pad=30)
            shared = shared_facts(cases, mode, protocol)
            same = (" · every bar: " + ", ".join(shared[n] for n in ("accuracy", "nodes", "depth")
                                                 if n in shared)) if shared else ""
            ax.text(0, 1.025, hardware_text(cases, mode) + same, transform=ax.transAxes,
                    fontsize=10.5, color=MUTED, va="bottom")
    commits = sorted({c["machine"]["versions"].get("tree_git", "?") for c in cases.values()})
    counts = sorted({c["runs"] for c in cases.values()})
    fig.suptitle("Where ./tree's training time goes: share of each step, per dataset "
                 f"(trees grown to depth 10, no pruning{'; chess only' if len(datasets) <= CHESS else ''})",
                 x=0.01, y=0.99, ha="left", fontsize=20, fontweight="bold", color=INK)
    fig.text(0.01, 0.975, "The average of each case's profiled runs "
             f"({'/'.join(map(str, counts))} "
             f"runs per case; ./tree --profile, builds {', '.join(commits)}: each panel's "
             "subtitle names its node, runs, build and date). Bar "
             "height = training wall time (100%), the total above each bar; reading the CSV is "
             "not included. Under each bar: the dataset, its training accuracy, node count and "
             "depth (what every bar of a panel shares is in the panel's subtitle).\nLabels: share "
             "and seconds, for segments of 1% or more (GPU/CPU = where it ran; segments under 3.2% "
             "beside the bar, share only, step by color)."
             + (" The dashed line separates the chess sets from the others."
                if len(datasets) > CHESS else ""),
             fontsize=11.5, color=MUTED, va="top", linespacing=1.4)
    handles = [Patch(facecolor=color, label=name) for _, name, color in STEPS]
    handles.append(Patch(facecolor="#7d7c78", hatch="///", edgecolor="white", label="hatched: on the GPU"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 0.955), ncol=7,
               frameon=False, fontsize=12.5, handlelength=2.2, handleheight=1.3,
               columnspacing=2.0)

    # The steps, explained, below the charts.
    top = 0.2
    fig.text(0.01, top + 0.006 * unit, "What each segment measures", fontsize=15,
             fontweight="bold", color=INK)
    y = top - 0.008 * unit
    for key, name, color in STEPS:
        fig.patches.append(Rectangle((0.01, y - 0.0085 * unit), 0.0052, 0.0075 * unit,
                                     transform=fig.transFigure, facecolor=color, edgecolor="none"))
        lines = textwrap.wrap(EXPLAIN[key], 330)
        fig.text(0.019, y, name, fontsize=12, fontweight="bold", color=INK, va="top")
        fig.text(0.072, y, "\n".join(lines), fontsize=11.2, color=INK, va="top", linespacing=1.35)
        y -= (0.0068 * len(lines) + 0.0075) * unit
    notes = [
        "How time is assigned: every millisecond of training goes to the GPU kernels running then "
        "(by kernel), else to a host↔GPU copy, else to what the CPU threads were doing (sampled "
        "every 5 ms, idle threads ignored, the time shared among the busy ones). While the "
        "training thread drives the GPU, its time is transfer (staging copies) or other (launching, "
        "waiting). · CPU / GPU tells which processor did the step; transfer is between them.",
        "Parallel CPU: every thread of both sockets (epyc: 2× EPYC 9255; dell: "
        "2× Xeon Gold 6542Y, 512 GB). Hybrid: the GPU grows "
        "the big nodes level by level and hands small nodes (< --handoff-rows) to the CPU threads, "
        "which grow those subtrees meanwhile; that CPU work is hidden behind the GPU and only "
        "shows when the GPU has finished and waits for it. GPU only: the GPU grows every "
        "node; the CPU only drives it.",
        "CART = cart_depth10 (Gini, -d 10, unpruned); C4.5 = c45_depth10_unpruned (gain ratio, "
        "-d 10, unpruned: only C4.5's tidy-up after growing, counted as other). Same trees in "
        "every mode.",
    ] + ([B.OUT_OF_DATE_NOTE + " (faded bars)."] if any(c["stale"] for c in cases.values()) else [])
    y -= 0.004 * unit
    for note in notes:
        lines = textwrap.wrap(note, 400)
        fig.text(0.01, y, "\n".join(lines), fontsize=10.8, color=MUTED, va="top", linespacing=1.35)
        y -= (0.0066 * len(lines) + 0.005) * unit
    fig.savefig(out, dpi=150, facecolor="white",
                **out_of_date_banner(fig, sum(c["stale"] for c in cases.values()), len(cases)))
    print(out)


def table(cases, datasets):
    print("| Mode | Algorithm | Dataset | runs | train s | without --profile s | train acc % | nodes | depth | "
          + " | ".join(f"{NAME[s]} %" for s, _, _ in STEPS) + " | GPU share % |")
    print("|---|---|---|--:|--:|--:|--:|--:|--:|" + "--:|" * len(STEPS) + "--:|")
    for mode, mode_title in MODES:
        for protocol, algorithm in PROTOCOLS:
            for dataset in datasets:
                case = cases.get((mode, dataset, protocol))
                if case is None:
                    continue
                parts = case["parts"]
                total = sum(parts.values())
                steps = [sum(v for (s, _), v in parts.items() if s == step) for step, _, _ in STEPS]
                gpu = sum(v for (_, d), v in parts.items() if d == "GPU")
                plain = case["plain"]["train_seconds"] if case["plain"] else float("nan")
                row = case["row"]
                print(f"| {mode_title} | {algorithm} | {LABELS[dataset]} | "
                      f"{case['runs']} | {row['train_seconds']:.2f} | {plain:.2f} | "
                      f"{100 * row['train_accuracy']:.2f} | {row['nodes']:,} | {row['depth']} | "
                      + " | ".join(f"{100 * v / total:.1f}" for v in steps)
                      + f" | {100 * gpu / total:.1f} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="results directory (e.g. cluster-profiling)")
    parser.add_argument("--out", type=Path, help="PNG (default: <root>/chart.png)")
    parser.add_argument("--chess", action="store_true", help="only the chess datasets")
    args = parser.parse_args()
    datasets = DATASETS[:CHESS] if args.chess else DATASETS
    cases = load(args.root, datasets)
    chart(cases, datasets, args.out or args.root / "chart.png")
    table(cases, datasets)


if __name__ == "__main__":
    main()
