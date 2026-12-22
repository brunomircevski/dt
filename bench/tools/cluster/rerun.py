#!/usr/bin/env python3
"""Rerun every result that a code change made out of date (benchlib.FINAL_SINCE), as it was run.

  rerun.py            # plan only: what runs where and for how long (plans/rerun-*.txt)
  rerun.py --submit   # and submit: one job per node at a time, so whoever waits for a node gets it
                      # between ours; call it again as jobs finish, until nothing is left
  rerun.py --submit --nodes epyc2,dell2   # only these nodes' jobs (leave the others to other users)

Run it on the login node from ~/dt, clean, with ./tree built by build.sh from this src/.

Each run folder of ./tree in bench/ whose rows are out of date gives one line (job.sh's
arguments: the dataset, protocols, threads, runs and flags it has now; --shm and the 2 s
warm-up as every current benchmark, full ECBDL'14 and SOREL-20M from NFS). Lines over PART_HOURS
on a CPU node become parts, one per algorithm and some of the repetitions (merge_parts.py joins
them). Results go to bench/RERUN/<the folder's path>, so nothing tracked changes while jobs
run; compare them with the old ones, then put them in place (README.md, "The rerun").
"""
import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "bench" / "tools"))
import benchlib as B  # noqa: E402

BENCH = ROOT / "bench"
PLANS = ROOT / "bench/tools/cluster/plans"
RERUN = "rerun-2026-12-22"
JOB_HOURS = 3.6   # lines are packed into jobs of about this long (never over 4 h: shared nodes)
PART_HOURS = 3.4
PER_NODE = 1      # our jobs in the queue per node, running or waiting
# the papers' sources first
GROUPS = ["cluster-final-2026-12", "cluster-cpu-scaling", "cluster-*", "cluster-cpu-vs-others",
          "hybrid-vs-gpu-only", "cluster-profiling"]
FOLDERS = ["cluster-final-2026-12/*", "cluster-cpu-scaling/cpu-*", "cluster-cpu-vs-others/vs-epyc-*",
           "cluster-susy/*", "cluster-higgs/*", "cluster-mnist8m/*", "cluster-ecbdl/*", "cluster-sorel/*",
           "cluster-chess/*", "cluster-profiling/*", "cluster-profiling/plain/*",
           "hybrid-vs-gpu-only/*", "hybrid-vs-gpu-only/profile/*"]
TREE = ("tree", "tree_cuda", "tree_gpu_only")
# measured once, copied: have_results.py split (vs-epyc-mnist8m), the others by hand
COPIES = {"cluster-mnist8m/serial-epyc-mnist8m": "cluster-cpu-vs-others/vs-epyc-mnist8m",
          "cluster-ecbdl/serial-epyc-ecbdl": "cluster-final-2026-12/serial-epyc-ecbdl",
          "cluster-ecbdl/serial-epyc-ecbdl_15m": "cluster-final-2026-12/serial-epyc-ecbdl_15m",
          "cluster-sorel/serial-epyc-sorel_4m": "cluster-final-2026-12/serial-epyc-sorel_4m"}
NODES = {"epyc": ["epyc1", "epyc2"], "dell": ["dell2", "dell3", "dell4"], "hopper": ["hopper"], "ampere": ["ampere"]}
PARTITION = {"epyc": "epyc", "dell": "dell", "hopper": "hopper", "ampere": "ampere"}
FROM_NFS = ("ecbdl", "sorel")  # full sets: staged, their copy would add its size to the peak
# the power benchmark (BENCHMARK.md there): (node, hours, submit.sh's arguments)
MNIST = [f"DATA={Path.home()}/datasets/mnist8m/train.f32", "SHM=1", "DEPTH=-1", "ALGOS=cart c45", "REPS=6"]
POWER = [
    ("epyc1", 2.6, ["-s", "2026-12-22", "epyc1", "IMPLS=serial parallel"]),
    ("epyc1", 1.0, ["-o", "bench/cluster-power/mnist8m-nodepth", "-s", "2026-12-22", "epyc1", *MNIST, "IMPLS=parallel"]),
    ("hopper", 3.4, ["-s", "2026-12-22", "hopper", "IMPLS=serial parallel gpuonly cuda", "HANDOFF=4096"]),
    ("hopper", 2.4, ["-o", "bench/cluster-power/mnist8m-nodepth", "-s", "2026-12-22", "hopper", *MNIST,
                     "HANDOFF=8192", "IMPLS=parallel gpuonly cuda"]),
]


def option(command, key, default=None):
    words = command.split()
    return words[words.index(key) + 1] if key in words else default


def stale_runs():
    """One dict per out-of-date run folder of ./tree."""
    for pattern in FOLDERS:
        for folder in sorted(BENCH.glob(pattern)):
            name = str(folder.relative_to(BENCH))
            if not (folder / "results.jsonl").exists() or (folder / "FROM.txt").exists() or name in COPIES:
                continue
            machine = json.loads((folder / "machine.json").read_text())
            rows = [r for r in map(json.loads, open(folder / "results.jsonl")) if r.get("kind") == "run"]
            mine = [r for r in rows if r["impl"] in TREE]
            if not mine or not B.rows_out_of_date(mine, machine):
                continue
            command = machine["command"]
            node = next(n for n in NODES if f"-{n}-" in folder.name)
            with_libraries = name.startswith("cluster-final-2026-12/vs-")  # interleaved: all of them again
            rows = rows if with_libraries else mine
            impls = [i for i in dict.fromkeys(option(command, "--impls").split(",") + [r["impl"] for r in rows])
                     if any(r["impl"] == i for r in rows)]
            threads = sorted({r["threads"] for r in mine})
            cases = Counter((r["protocol"], r["impl"], r["threads"]) for r in rows)
            groups = [threads] if len(threads) != 2 else [[t] for t in threads]  # vs-epyc-mnist8m: 1 and 48
            for index, group in enumerate(groups, 1):
                part = [r for r in rows if r["threads"] in group]
                runs = max(v for k, v in cases.items() if k[2] in group)
                wall = sum(r.get("wall_seconds") or 0 for r in part) / 3600
                times = [datetime.fromisoformat(r["time"]) for r in part if r.get("time")]
                span = (max(times) - min(times)).total_seconds() / 3600 if times else 0
                hours = wall * 1.1 + len(part) * 6 / 3600
                if not machine.get("parts") and hours / 2 < span < hours * 2.5:
                    hours = span + 0.03
                yield {"folder": name + (f"/parts/p{index}" if len(groups) > 1 else ""), "node": node,
                       "dataset": part[0]["dataset"], "impls": impls, "runs": runs,
                       "protocols": [p for p in option(command, "--protocols").split(",")
                                     if any(r["protocol"] == p for r in part)],
                       "threads": "scaling" if len(group) > 2 else "1" if group == [1] else "all",
                       "timeout": option(command, "--timeout", "14400"), "hours": hours,
                       "accuracy": "--test-accuracy" if "--test-accuracy" in command else "--train-accuracy-only",
                       "extra": "--profile" if "--profile" in command else "--hash-trees"}


def split_long(run):
    if run["hours"] <= PART_HOURS or run["node"] in ("hopper", "ampere"):
        return [run]
    by_algorithm = [dict(run, protocols=[p], hours=run["hours"] / len(run["protocols"])) for p in run["protocols"]]
    out = []
    for one in by_algorithm:
        at_most = max(1, int(PART_HOURS * one["runs"] / one["hours"]))  # repetitions a part
        n = -(-one["runs"] // at_most)
        shares = [one["runs"] // n + (i < one["runs"] % n) for i in range(n)]
        out += [dict(one, runs=s, hours=one["hours"] * s / one["runs"]) for s in shares]
    return [dict(p, folder=f"{run['folder']}/parts/p{i}") for i, p in enumerate(out, 1)]


def rank(run):
    top = run["folder"].split("/")[0]
    return next((i for i, g in enumerate(GROUPS) if g == top), GROUPS.index("cluster-*"))


def line(run):
    directory, name = f"{RERUN}/{run['folder']}".rsplit("/", 1)
    env = [f"ACCURACY={run['accuracy']}", f"RUN_EXTRA={run['extra']}"] + (["SHM=0"] if run["dataset"] in FROM_NFS else [])
    return " ".join(["-", directory, name, run["dataset"], ",".join(run["impls"]), str(run["runs"]),
                     ",".join(run["protocols"]), run["threads"], run["timeout"], ",".join(env)])


def jobs():
    """[(job name, node, hours, lines or power arguments)], each node's in order."""
    out = []
    for kind, nodes in NODES.items():
        parts = [p for r in sorted((r for r in stale_runs() if r["node"] == kind), key=rank) for p in split_long(r)]
        packed, load = [], 0
        for p in parts:
            if not packed or load + p["hours"] > JOB_HOURS:
                packed.append([])
                load = 0
            packed[-1].append(p)
            load += p["hours"]
        busy = {n: sum(h for node, h, _ in POWER if node == n) for n in nodes}
        count = Counter()
        for group in packed:
            node = min(busy, key=busy.get)
            hours = sum(p["hours"] for p in group)
            busy[node] += hours
            count[node] += 1
            out.append((f"{node}-{count[node]}", node, hours, [line(p) for p in group]))
        for node, hours, args in POWER:
            if node in nodes:
                count[node] += 1
                out.append((f"{node}-{count[node]}", node, hours, args))
    return out


def submit(todo, nodes):
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True)  # noqa: E731
    if git("diff", "--quiet", "HEAD", "--", "src", "Makefile", "bench/tools").returncode:
        sys.exit("uncommitted changes in src, Makefile or bench/tools: measure a commit")
    built = (ROOT / "build/COMMIT").read_text().strip()
    if built.endswith("-dirty") or git("diff", "--quiet", built.rsplit("-g", 1)[-1], "HEAD", "--", "src", "Makefile").returncode:
        sys.exit(f"./tree is built from {built}, not this src/: rebuild (build.sh)")
    os.chdir(ROOT)
    # the commit the binaries are from, the same in every row
    env = {**os.environ, "TREE_GIT_DESCRIBE": built}
    state_file = PLANS / "rerun-jobs.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    queue = subprocess.run(["squeue", "-a", "-h", "-o", "%i"], capture_output=True, text=True, check=True).stdout.split()
    waiting = defaultdict(list)
    for name, node, _, _ in todo:
        if state.get(name) in queue:
            waiting[node].append(state[name])
    for name, node, hours, what in todo:
        if name in state or len(waiting[node]) >= PER_NODE or (nodes and node not in nodes):
            continue
        after = waiting[node][-1] if waiting[node] else None
        if what[0].startswith("- "):
            kind = next(k for k, nodes in NODES.items() if node in nodes)
            evict = "bench/tools/.venv/bin/python bench/tools/cluster/evict_cache.py; " if kind in ("epyc", "dell") else ""
            command = ["sbatch", "--parsable", "-J", f"dt-{name}", "-p", PARTITION[kind], "-w", node, "--exclusive",
                       "-t", "12:00:00", "-o", str(PLANS / f"rerun-{name}.log"),
                       *([f"--dependency=afterany:{after}"] if after else []),
                       "--wrap", f"{evict}exec bench/tools/cluster/batch.sh {PLANS}/rerun-{name}.txt"]
        else:
            command = ["bench/tools/power/submit.sh", *(["-d", after] if after else []), *what]
        done = subprocess.run(command, env=env, capture_output=True, text=True)
        job = re.match(r"(\d+)" if command[0] == "sbatch" else r"\w+: job (\d+)", done.stdout)
        if done.returncode or not job:
            sys.exit(f"{name}: {done.stdout}{done.stderr}")
        state[name] = job.group(1)
        waiting[node].append(job.group(1))
        state_file.write_text(json.dumps(state, indent=1))
        print(f"{name}: job {job.group(1)}, about {hours:.1f} h{f', after {after}' if after else ''}")
    left = [n for n, *_ in todo if n not in state]
    print(f"{len(left)} jobs left to submit" if left else "every job is submitted")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--nodes", help="with --submit: only these nodes, comma-separated (default all)")
    args = parser.parse_args()
    nodes = args.nodes.split(",") if args.nodes else []
    unknown = set(nodes) - {n for group in NODES.values() for n in group}
    if unknown:
        sys.exit(f"unknown node {', '.join(sorted(unknown))}")
    todo = jobs()
    PLANS.mkdir(exist_ok=True)
    if not (PLANS / "rerun-jobs.json").exists():
        for old in PLANS.glob("rerun-*.txt"):
            old.unlink()
    total = defaultdict(float)
    for name, node, hours, what in todo:
        total[node] += hours
        power = not what[0].startswith("- ")
        if not power:
            text = "\n".join(what) + "\n"
            plan = PLANS / f"rerun-{name}.txt"
            if plan.exists() and plan.read_text() != text:
                sys.exit(f"{plan} differs from the plan submitted before")
            plan.write_text(text)
        print(f"{name:10} {hours:5.1f} h  " + (f"power {' '.join(what)}" if power else
              ", ".join("/".join(w.split()[1:3]).removeprefix(RERUN + "/") for w in what)))
    print("\n" + ", ".join(f"{n} {h:.1f} h" for n, h in total.items()) + f"; {sum(total.values()):.0f} h in all")
    if args.submit:
        submit(todo, nodes)


if __name__ == "__main__":
    main()
