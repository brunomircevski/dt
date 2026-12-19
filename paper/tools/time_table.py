#!/usr/bin/env python3
"""Print the papers' training-time tables (paper Table time, short paper Table time) from
their sources in bench/, with each cell's runs and spread, and the ratios the text quotes.

    bench/tools/.venv/bin/python paper/tools/time_table.py

Sources (bench/cluster-final-2026-12/BENCHMARK.md, "Where the papers' numbers come from"):
Serial Baseline cluster-<set>/simple-epyc-<data>; Serial Optimized and Parallel CPU the 1- and
48-thread points of cluster-cpu-scaling/cpu-epyc-<data> on HIGGS, MNIST8M and SOREL-20M, else
cluster-<set>/{serial,cpu}-epyc-<data> (Serial Optimized on ECBDL'14, its 15M and SOREL 4M from
cluster-final-2026-12/serial-epyc-<data>); GPU-Only, Hybrid, cuML, XGBoost
cluster-final-2026-12/vs-hopper-<data>; scikit-learn and rpart cluster-cpu-vs-others/vs-epyc-<data>;
CHESS 1B cluster-chess/*-chess_1b; the A100 cluster-<set>/gpuonly-ampere-<data>.
"""
import json
import os
import statistics as st
from collections import defaultdict
from pathlib import Path

B = Path(__file__).resolve().parents[2] / "bench"
DATA = ["susy", "higgs", "ecbdl", "ecbdl_15m", "mnist8m", "sorel", "sorel_4m"]
NAME = {"susy": "SUSY", "higgs": "HIGGS", "ecbdl": "ECBDL'14", "ecbdl_15m": "  15M", "mnist8m": "MNIST8M",
        "sorel": "SOREL-20M", "sorel_4m": "  4M", "chess_1b": "CHESS 1B"}
SET = {"ecbdl_15m": "ecbdl", "sorel_4m": "sorel", "chess_1b": "chess"}
PROTO = {"cart": "cart_depth10", "c45": "c45_depth10_unpruned"}
SCALING = ("higgs", "mnist8m", "sorel")
# FINAL=<folder>: another copy of cluster-final-2026-12's vs-hopper-* (e.g. an earlier run, from git)
FINAL = os.environ.get("FINAL", "cluster-final-2026-12")


def runs(folder, impl, proto, threads=None):
    path = B / folder / "results.jsonl"
    if not path.exists():
        return []
    out = []
    for line in path.open():
        r = json.loads(line)
        if (r.get("kind", "run") == "run" and r.get("status", "ok") == "ok" and r["impl"] == impl
                and r["protocol"] == proto and (threads is None or r.get("threads") == threads)):
            out.append(r["train_seconds"])
    return out


def source(ds, col, algo):
    s = SET.get(ds, ds)
    p = PROTO[algo]
    if col == "base":
        return runs(f"cluster-{s}/simple-epyc-{ds}", "tree_simple", p)
    if col in ("serial", "parallel"):
        t = 1 if col == "serial" else 48
        if ds in SCALING:
            return runs(f"cluster-cpu-scaling/cpu-epyc-{ds}", "tree", p, t)
        if col == "serial" and ds in ("ecbdl", "ecbdl_15m", "sorel_4m"):
            return runs(f"cluster-final-2026-12/serial-epyc-{ds}", "tree", p, 1)
        return runs(f"cluster-{s}/{col if col == 'serial' else 'cpu'}-epyc-{ds}", "tree", p, t)
    if ds == "chess_1b" and col in ("gpuonly", "cuda"):
        return runs(f"cluster-chess/{col}-hopper-{ds}", f"tree_{'gpu_only' if col == 'gpuonly' else 'cuda'}", p)
    if col in ("gpuonly", "cuda", "cuml", "xgboost"):
        impl = {"gpuonly": "tree_gpu_only", "cuda": "tree_cuda"}.get(col, col)
        return runs(f"{FINAL}/vs-hopper-{ds}", impl, p)
    if col in ("sklearn", "rpart"):
        return runs(f"cluster-cpu-vs-others/vs-epyc-{ds}", col, p)
    if col == "a100":
        return runs(f"cluster-{s}/gpuonly-ampere-{ds}", "tree_gpu_only", p)
    raise KeyError(col)


def fmt(x):
    if x is None:
        return "--"
    if x >= 1000:
        return f"{x:,.0f}"
    if x >= 100:
        return f"{x:.0f}"
    if x >= 10:
        return f"{x:.1f}"
    if x >= 1:
        return f"{x:.2f}"
    return f"{x:.3f}"


def main():
    mean, spread = {}, []
    cols = {"cart": ["base", "serial", "parallel", "gpuonly", "cuda", "sklearn", "rpart", "cuml", "xgboost", "a100"],
            "c45": ["base", "serial", "parallel", "gpuonly", "cuda", "a100"]}
    for algo, names in cols.items():
        print(f"\n{algo}: " + " | ".join(names))
        for ds in DATA + ["chess_1b"]:
            cells = []
            for col in names:
                if ds == "chess_1b" and col not in ("base", "serial", "parallel", "gpuonly", "cuda"):
                    cells.append("")
                    continue
                if ds == "chess_1b":
                    p = PROTO[algo]
                    folder = {"base": "simple-epyc", "serial": "serial-epyc", "parallel": "cpu-epyc"}.get(col)
                    v = (runs(f"cluster-chess/{folder}-chess_1b",
                              "tree_simple" if col == "base" else "tree", p) if folder else source(ds, col, algo))
                else:
                    v = source(ds, col, algo)
                if not v:
                    cells.append("--")
                    continue
                m = st.mean(v)
                mean[(algo, ds, col)] = m
                sd = st.stdev(v) / m if len(v) > 1 else 0.0
                if col != "a100":
                    spread.append((sd, m, len(v), algo, ds, col))
                cells.append(f"{fmt(m)} [{len(v)}, {sd:.1%}]")
            print(f"{NAME[ds]:10s} " + " | ".join(cells))

    print("\nlargest standard deviation / mean: runs >= 1 s, runs < 1 s")
    for cond in (lambda m: m >= 1, lambda m: m < 1):
        for row in sorted((r for r in spread if cond(r[1])), reverse=True)[:3]:
            print("  %.2f%% mean %.4g s, %d runs, %s %s %s" % (row[0] * 100, *row[1:]))

    def ratios(label, num, den, algos=("cart", "c45"), sets=DATA):
        vals = [(mean[(a, d, num)] / mean[(a, d, den)], a, d) for a in algos for d in sets
                if (a, d, num) in mean and (a, d, den) in mean]
        lo, hi = min(vals), max(vals)
        print(f"{label}: {lo[0]:.3g}-{hi[0]:.3g} (min {lo[1]} {lo[2]}, max {hi[1]} {hi[2]})")

    print()
    gpu_sets = ["susy", "higgs", "ecbdl_15m", "mnist8m", "sorel_4m"]
    ratios("Serial Opt. over Serial Base. (both algorithms)", "base", "serial")
    ratios("Serial Opt. over Serial Base., CART", "base", "serial", ("cart",))
    ratios("Parallel CPU over Serial Opt. (both)", "serial", "parallel")
    ratios("Parallel CPU over Serial Opt., CART", "serial", "parallel", ("cart",))
    ratios("GPU-Only over Parallel CPU (real-world, both)", "parallel", "gpuonly", sets=gpu_sets)
    ratios("GPU-Only over Parallel CPU, CART", "parallel", "gpuonly", ("cart",), gpu_sets)
    ratios("H100 over A100, GPU-Only (both)", "a100", "gpuonly", sets=gpu_sets)
    ratios("Serial Opt. over scikit-learn, CART", "sklearn", "serial", ("cart",))
    ratios("Parallel CPU over scikit-learn, CART", "sklearn", "parallel", ("cart",))
    ratios("GPU-Only over scikit-learn, CART", "sklearn", "gpuonly", ("cart",), gpu_sets)
    ratios("Serial Opt. over rpart, CART", "rpart", "serial", ("cart",))
    ratios("GPU-Only over cuML", "cuml", "gpuonly", ("cart",), gpu_sets)
    ratios("GPU-Only over XGBoost", "xgboost", "gpuonly", ("cart",), gpu_sets)
    ratios("GPU-Only over cuML and XGBoost", "cuml", "gpuonly", ("cart",), gpu_sets)
    print("  (XGBoost) " + ", ".join(f"{d} {mean[('cart', d, 'xgboost')] / mean[('cart', d, 'gpuonly')]:.2f}"
                                     for d in gpu_sets))
    print("  (cuML)    " + ", ".join(f"{d} {mean[('cart', d, 'cuml')] / mean[('cart', d, 'gpuonly')]:.2f}"
                                     for d in gpu_sets))
    print("Hybrid against GPU-Only: " + ", ".join(
        f"{a} {d} {mean[(a, d, 'cuda')] / mean[(a, d, 'gpuonly')] - 1:+.1%}" for a in ("cart", "c45") for d in gpu_sets))
    print("C4.5 over CART: " + ", ".join(
        f"{c} {d} {mean[('c45', d, c)] / mean[('cart', d, c)] - 1:+.0%}" for c in ("base", "serial", "parallel", "gpuonly", "cuda")
        for d in DATA if ('c45', d, c) in mean and ('cart', d, c) in mean))


if __name__ == "__main__":
    main()
