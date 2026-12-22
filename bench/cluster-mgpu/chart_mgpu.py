#!/usr/bin/env python3
"""summary.csv, tables.md and one chart per dataset from results.jsonl.

    bench/tools/.venv/bin/python bench/cluster-mgpu/chart_mgpu.py

Each chart: CART (left) and C4.5 (right), depth <= 10, unpruned; x = GPUs on
hopper (H100 80 GB); a bar per backend with its mean training time over 3 runs
(label), the min-max range (whisker), OOM where the backend does not fit, and
epyc's 48-thread --parallel mean as a dashed reference line.
"""
import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent

DATASETS = {  # key -> (title, rows x features, classes)
    "mnist8m": ("MNIST8M", "8.1M rows × 784 features, 10 classes"),
    "ecbdl": ("ECBDL'14", "32.0M rows × 631 features, 2 classes"),
    "sorel": ("SOREL-20M", "12.7M rows × 2,381 features, 2 classes"),
}
ALGOS = {"cart": "CART (depth ≤ 10)", "c45": "C4.5 (depth ≤ 10)"}
PROTO = {"cart": "cart_depth10", "c45": "c45_depth10_unpruned"}

# epyc (2x EPYC 9255, 48 threads) --parallel on the same full training sets, the
# sources the paper's Table 1 uses: bench/cluster-cpu-scaling for MNIST8M and
# SOREL-20M (48-thread point), bench/cluster-ecbdl for ECBDL'14.
CPU_REF = {
    "mnist8m": BENCH / "cluster-cpu-scaling" / "cpu-epyc-mnist8m",
    "ecbdl": BENCH / "cluster-ecbdl" / "cpu-epyc-ecbdl",
    "sorel": BENCH / "cluster-cpu-scaling" / "cpu-epyc-sorel",
}

# Backend -> (legend label, colour). Reference categorical palette, fixed order.
BACKENDS = {
    "gpu-only": ("--gpu-only (1 GPU)", "#257de0"),
    "mgpu": ("--mgpu N", "#f47230"),
    "mgpu-stream": ("--mgpu-stream N", "#00b894"),
    "mgpu-compact": ("--mgpu-compact N", "#f2a600"),
}
# The slots of each GPU-count group (a backend keeps its colour everywhere).
SLOTS = {1: ["gpu-only", "mgpu", "mgpu-stream", "mgpu-compact"],
         **{n: ["mgpu", "mgpu-stream", "mgpu-compact"] for n in (2, 3, 4)}}
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"


def cpu_reference(dataset):
    """(mean, stdev, runs, sha256) of epyc's 48-thread --parallel, per algorithm."""
    out = {}
    folder = CPU_REF[dataset]
    rows = {r["protocol"]: r for r in csv.DictReader(open(folder / "summary.csv"))
            if r["threads"] == "48"}
    shas = {}
    for line in open(folder / "results.jsonl"):
        r = json.loads(line)
        if r.get("threads") == 48 and r.get("tree_sha256"):
            shas.setdefault(r["protocol"], set()).add(r["tree_sha256"])
    for algo, proto in PROTO.items():
        r = rows[proto]
        sha = shas.get(proto, set())
        out[algo] = (float(r["time_mean"]), float(r["time_stdev"]), int(r["time_reps"]),
                     next(iter(sha)) if len(sha) == 1 else None, folder.relative_to(BENCH.parent))
    return out


def load():
    latest = {}
    for line in open(HERE / "results.jsonl"):
        r = json.loads(line)
        latest[(r["dataset"], r["algo"], r["backend"], r["gpus"])] = r  # the last run of a case wins
    return latest


def summarize(results):
    rows = []
    for ds in DATASETS:
        ref = cpu_reference(ds)
        for algo in ALGOS:
            cpu_mean, cpu_std, cpu_n, cpu_sha, _ = ref[algo]
            cases = [r for (d, a, _, _), r in results.items() if d == ds and a == algo]
            ok_shas = {r["tree_sha256"] for r in cases if r["status"] == "ok"}
            for n in (1, 2, 3, 4):
                for b in SLOTS[n]:
                    r = results.get((ds, algo, b, n))
                    row = {"dataset": ds, "algorithm": algo, "backend": b, "gpus": n,
                           "status": r["status"] if r else "not run"}
                    if r and r["status"] == "ok":
                        t = r["times"]
                        ph = r["phases_last"]
                        row.update(runs=len(t), mean_s=statistics.mean(t), std_s=statistics.stdev(t),
                                   min_s=min(t), max_s=max(t),
                                   speedup_vs_epyc=cpu_mean / statistics.mean(t),
                                   tree_sha256=r["tree_sha256"],
                                   same_tree_all_gpu=len(ok_shas) == 1,
                                   same_tree_as_epyc=r["tree_sha256"] == cpu_sha,
                                   nodes=r["nodes"], depth=r["depth"],
                                   last_setup_buffers_s=ph.get("setup_buffers"),
                                   last_setup_allocate_s=ph.get("setup_allocate"),
                                   last_setup_upload_s=ph.get("setup_upload"),
                                   last_build_s=ph.get("build"), last_train_total_s=ph.get("train_total"),
                                   peak_rss_gib=r["peak_rss_kib"] / 2**20 if r["peak_rss_kib"] else None)
                    elif r:
                        row["error"] = r["error"]
                    rows.append(row)
            rows.append({"dataset": ds, "algorithm": algo, "backend": "epyc --parallel 48T (reference)",
                         "gpus": 0, "status": "ok", "runs": cpu_n, "mean_s": cpu_mean, "std_s": cpu_std,
                         "speedup_vs_epyc": 1.0, "tree_sha256": cpu_sha,
                         "same_tree_as_epyc": True, "same_tree_all_gpu": cpu_sha in ok_shas})
    fields = ["dataset", "algorithm", "backend", "gpus", "status", "runs", "mean_s", "std_s", "min_s",
              "max_s", "speedup_vs_epyc", "same_tree_all_gpu", "same_tree_as_epyc", "tree_sha256", "nodes",
              "depth", "last_setup_buffers_s", "last_setup_allocate_s", "last_setup_upload_s",
              "last_build_s", "last_train_total_s", "peak_rss_gib", "error"]
    with open(HERE / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in row.items()})
    return rows


def tables(rows):
    """Markdown tables, one per dataset: a row per (backend, GPUs), CART and C4.5 side by side."""
    out = []
    for ds, (title, shape) in DATASETS.items():
        out.append(f"### {title} ({shape})\n")
        out.append("| Backend | GPUs | CART mean ± std (s) | CART vs epyc | C4.5 mean ± std (s) | C4.5 vs epyc |")
        out.append("|---|--:|--:|--:|--:|--:|")
        keyed = {(r["algorithm"], r["backend"], r["gpus"]): r for r in rows if r["dataset"] == ds}
        order = [("epyc --parallel 48T (reference)", 0)] + [(b, n) for n in (1, 2, 3, 4) for b in SLOTS[n]]

        def cell(r):
            if r is None or r["status"] == "not run":
                return "–", ""
            if r["status"] != "ok":
                return r["status"].upper() if r["status"] == "oom" else r["status"], ""
            return f"{r['mean_s']:.3f} ± {r['std_s']:.3f}", f"{r['speedup_vs_epyc']:.2f}×"
        for b, n in order:
            c = cell(keyed.get(("cart", b, n)))
            d = cell(keyed.get(("c45", b, n)))
            name = f"`--{b}`" if n else "epyc `--parallel` (48 threads)"
            out.append(f"| {name} | {n if n else '–'} | {c[0]} | {c[1]} | {d[0]} | {d[1]} |")
        for algo in ALGOS:
            ok = [r for (a, b, n), r in keyed.items() if a == algo and n and r["status"] == "ok"]
            shas = {r["tree_sha256"] for r in ok}
            cpu = keyed[(algo, "epyc --parallel 48T (reference)", 0)]["tree_sha256"]
            verdict = ("identical" if len(shas) == 1 else f"{len(shas)} different trees")
            out.append(f"\n{ALGOS[algo]}: {len(ok)} GPU cases, {verdict}"
                       f"{', same as epyc' if shas == {cpu} else ', NOT the same as epyc'} "
                       f"(SHA-256 `{next(iter(shas))[:16]}…`)." if shas else "")
        out.append("")
    (HERE / "tables.md").write_text("\n".join(out) + "\n")


def chart(ds, results):
    title, shape = DATASETS[ds]
    ref = cpu_reference(ds)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
    width, gap = 0.19, 0.012   # bar width and the surface gap between adjacent bars
    ymax = 0.0
    for algo in ALGOS:
        for (d, a, b, n), r in results.items():
            if d == ds and a == algo and r["status"] == "ok":
                ymax = max(ymax, max(r["times"]))
        ymax = max(ymax, ref[algo][0])
    # Linear axis to 1.15x the slowest run; a bar too tall for its label above carries it inside.
    top = ymax * 1.15
    label_h = top * 0.30   # about the height of a rotated bar label
    for ax, algo in zip(axes, ALGOS):
        cpu = ref[algo][0]
        for gi, n in enumerate((1, 2, 3, 4)):
            for si, b in enumerate(SLOTS[n]):
                x = gi + (si - (len(SLOTS[n]) - 1) / 2) * width
                r = results.get((ds, algo, b, n))
                colour = BACKENDS[b][1]
                if r and r["status"] == "ok":
                    t = r["times"]
                    m = statistics.mean(t)
                    text = f"{m:.2f} s  ({cpu / m:.2f}×)" if cpu / m < 1 else f"{m:.2f} s  ({cpu / m:.1f}×)"
                    ax.bar(x, m, width - gap, color=colour, edgecolor=SURFACE, linewidth=1.0, zorder=2)
                    ax.plot([x, x], [min(t), max(t)], color=INK, lw=0.9, zorder=3)
                    for y in (min(t), max(t)):
                        ax.plot([x - 0.03, x + 0.03], [y, y], color=INK, lw=0.9, zorder=3)
                    if max(t) + label_h > top:   # no room above: the label inside the bar
                        ax.text(x, m - top * 0.035, text, rotation=90, ha="center",
                                va="top", fontsize=7.4, color=INK, zorder=6)
                    else:
                        ax.text(x, max(t) + top * 0.012, text, rotation=90, ha="center", va="bottom",
                                fontsize=7.4, color=INK, zorder=6,   # over the epyc line
                                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.2))
                else:
                    label = ("OOM" if r and r["status"] == "oom" else
                             (r["status"] if r else "not run"))
                    ax.bar(x, top * 0.035, width - gap, color="none", edgecolor=colour, hatch="////",
                           linewidth=0.8, zorder=2)
                    ax.text(x, top * 0.045, label, rotation=90, ha="center", va="bottom",
                            fontsize=7.4, color=MUTED, zorder=4)
        ax.axhline(cpu, color=INK, lw=1.3, ls=(0, (5, 3)), zorder=5)
        ax.text(3.70, cpu, f"epyc\n48-core\n{cpu:.2f} s", ha="left", va="center", fontsize=8.2,
                color=INK, fontweight="bold", clip_on=False, linespacing=1.05)
        ax.set_xticks(range(4), [f"{n} GPU" + ("s" if n > 1 else "") for n in (1, 2, 3, 4)])
        ax.set_xlim(-0.55, 3.62)
        ax.set_ylim(0, top)
        ax.set_title(ALGOS[algo], loc="left", fontsize=11, color=INK, pad=6)
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        ax.tick_params(colors=INK, labelsize=9)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(MUTED)
    axes[0].set_ylabel("training time (s)", fontsize=9, color=INK)
    fig.suptitle(f"{title} on hopper (4× H100 80 GB): multi-GPU training time — {shape}",
                 x=0.012, ha="left", fontsize=12.5, color=INK, y=0.985, fontweight="bold")
    same = all({r["tree_sha256"] for (d, a, _, _), r in results.items()
                if d == ds and a == algo and r["status"] == "ok"} == {ref[algo][3]} for algo in ALGOS)
    tree_note = ("every case builds the same tree as epyc (SHA-256)" if same
                 else "WARNING: the trees differ (see summary.csv)")
    fig.text(0.012, 0.915, "Bar label: mean of 3 runs (speed-up vs epyc 48-core --parallel); "
             f"whisker: min–max; {tree_note}", ha="left",
             va="bottom", fontsize=9, color=MUTED)
    handles = [Patch(facecolor=c, edgecolor=SURFACE, label=l) for l, c in BACKENDS.values()]
    handles.append(Patch(facecolor="none", edgecolor=MUTED, hatch="////", label="does not fit (OOM)"))
    handles.append(Line2D([], [], color=INK, lw=1.3, ls=(0, (5, 3)), label="epyc 48-core --parallel"))
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=8.6,
               bbox_to_anchor=(0.5, -0.005), handlelength=1.6, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0.065, 0.955, 0.915), w_pad=4.0)
    fig.savefig(HERE / f"chart-{ds}.png", dpi=220, facecolor=SURFACE)
    plt.close(fig)


def main():
    results = load()
    rows = summarize(results)
    tables(rows)
    for ds in DATASETS:
        if any(k[0] == ds for k in results):
            chart(ds, results)


if __name__ == "__main__":
    main()
