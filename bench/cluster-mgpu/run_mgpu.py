#!/usr/bin/env python3
"""Multi-GPU benchmark of ./tree on hopper (4x H100 80 GB): one dataset per call.

Runs inside a SLURM job on hopper (job.sh). For each (algorithm, backend, GPU
count) case it starts ONE ./tree process:

    ./tree <backend> --<algo> -d 10 --repeat 3 --repeat-warmup 2.0 \
           --no-accuracy --dump <tmp> <staged train.f32>

./tree loads the dataset once and forks 3 fresh children, each warming all
CPUs for 2.0 s before its timed tree ("repeat i/3: train X ms"). The last
child prints the phase breakdown, kept for diagnostics. The dump of the last
tree is hashed (SHA-256) and compared across every backend and GPU count, and
with the tree epyc's --parallel built on the same data (CPU_REFERENCE).

The dataset is staged once into /dev/shm/dt-mgpu-<job>/ (./tree drops an NFS
input from the page cache after reading it, so without staging every case
would read 24-113 GiB over NFS) and removed at the end, also on failure.

Each case appends one JSON line to results.jsonl; its full output goes to
logs/<dataset>/<case>.log. A case that runs out of GPU memory is recorded with
status "oom" and the run goes on.

    run_mgpu.py mnist8m|ecbdl|sorel [--only REGEX] [--dry-run]
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent          # the repository
TREE = ROOT / "tree"
DATA = ROOT / "datasets"
RESULTS = HERE / "results.jsonl"
LOGS = HERE / "logs"

REPEAT = 3
WARMUP = 2.0
ALGOS = ["cart", "c45"]
PROTOCOL = {"cart": "cart_depth10", "c45": "c45_depth10_unpruned"}

# (backend flag, GPU counts). Every combination is attempted: those that do
# not fit stop with ./tree's own "Not enough GPU memory" error (status oom).
BACKENDS = [
    ("--gpu-only", [1]),
    ("--mgpu", [1, 2, 3, 4]),
    ("--mgpu-stream", [1, 2, 3, 4]),
    ("--mgpu-compact", [1, 2, 3, 4]),
]

# Per-case wall limit (s), generous: a slow streaming case must not be killed.
TIMEOUT = {"mnist8m": 900, "ecbdl": 1800, "sorel": 3600}

OOM_RE = re.compile(r"not enough gpu memory|out of memory|cudaErrorMemoryAllocation|"
                    r"does not fit|cannot allocate", re.I)
REP_RE = re.compile(r"repeat (\d+)/(\d+): train ([\d.]+) ms")
MS_RE = re.compile(r"^\s{2}(load|gpu setup|setup buffers|setup allocate|setup upload|"
                   r"setup finish|presort|build|prune|other|train total)\s+([\d.]+) ms$", re.M)
TREE_RE = re.compile(r"nodes (\d+), leaves (\d+), depth (\d+)")
PEAK_RE = re.compile(r"peak after training (\d+) KiB")


def case_name(algo, flag, n):
    return f"{algo}_{flag.lstrip('-')}_{n}"


def stage(name, shm_dir):
    """Copy train.f32, train.y.i32 and meta.json to /dev/shm; return the staged .f32."""
    src = DATA / name
    dst = shm_dir / name
    dst.mkdir(parents=True, exist_ok=True)
    start = time.time()
    for f in ("meta.json", "train.y.i32", "train.f32"):
        if not (dst / f).exists() or (dst / f).stat().st_size != (src / f).stat().st_size:
            # interleaved over both NUMA nodes; drop the NFS copy from the cache as we go
            subprocess.run(["numactl", "--interleave=all", "dd", f"if={src / f}", f"of={dst / f}",
                            "bs=64M", "iflag=nocache", "oflag=nocache", "status=none"], check=True)
    print(f"staged {name} in {dst} ({time.time() - start:.1f} s)", flush=True)
    return dst / "train.f32"


def staged_ok(name, shm_dir):
    src, dst = DATA / name, shm_dir / name
    try:
        return all((dst / f).stat().st_size == (src / f).stat().st_size
                   for f in ("meta.json", "train.y.i32", "train.f32"))
    except OSError:
        return False


def run_case(dataset, algo, flag, n, train_path, timeout):
    name = case_name(algo, flag, n)
    logdir = LOGS / dataset
    logdir.mkdir(parents=True, exist_ok=True)
    dump = Path(os.environ.get("TMPDIR", "/tmp")) / f"{dataset}-{name}.dump"
    dump.unlink(missing_ok=True)
    gpu_args = [flag] if flag == "--gpu-only" else [flag, str(n)]
    cmd = [str(TREE), *gpu_args, f"--{algo}", "-d", "10", "--repeat", str(REPEAT),
           "--repeat-warmup", str(WARMUP), "--no-accuracy", "--dump", str(dump), str(train_path)]
    start = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout)
        timed_out = False
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)   # the forked children too
        out, err = proc.communicate()
        timed_out = True
    wall = time.time() - start
    (logdir / f"{name}.log").write_text(f"$ {' '.join(cmd)}\n# rc {proc.returncode}, wall {wall:.1f} s\n"
                                        f"--- stdout\n{out}\n--- stderr\n{err}\n")
    reps = [float(m.group(3)) / 1000.0 for m in REP_RE.finditer(out)]
    phases = {k.replace(" ", "_"): float(v) / 1000.0 for k, v in MS_RE.findall(out)}
    tree = TREE_RE.search(out)
    peak = PEAK_RE.search(out)
    if timed_out:
        status = "timeout"
    elif proc.returncode == 0 and len(reps) == REPEAT and dump.exists():
        status = "ok"
    elif OOM_RE.search(err) or OOM_RE.search(out):
        status = "oom"
    else:
        status = "error"
    sha = hashlib.sha256(dump.read_bytes()).hexdigest() if status == "ok" else None
    dump.unlink(missing_ok=True)
    errline = next((l for l in err.splitlines() if l.strip()), "") if status != "ok" else ""
    return {
        "dataset": dataset, "algo": algo, "protocol": PROTOCOL[algo],
        "backend": flag.lstrip("-"), "gpus": n, "status": status,
        "times": reps, "phases_last": phases,
        "nodes": int(tree.group(1)) if tree else None,
        "leaves": int(tree.group(2)) if tree else None,
        "depth": int(tree.group(3)) if tree else None,
        "peak_rss_kib": int(peak.group(1)) if peak else None,
        "tree_sha256": sha, "error": errline[:400], "rc": proc.returncode,
        "wall_seconds": round(wall, 2), "command": " ".join(cmd),
        "host": socket.gethostname(), "job": os.environ.get("SLURM_JOB_ID"),
        "commit": os.environ.get("TREE_COMMIT"),
        "time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=sorted(TIMEOUT))
    ap.add_argument("--only", help="run only cases whose name matches this regex")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cases = [(a, f, n) for a in ALGOS for f, ns in BACKENDS for n in ns
             if not args.only or re.search(args.only, case_name(a, f, n))]
    if args.dry_run:
        for c in cases:
            print(case_name(*c))
        return
    job = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
    shm_dir = Path(f"/dev/shm/dt-mgpu-{job}")
    try:
        train = stage(args.dataset, shm_dir)
        for algo, flag, n in cases:
            if not staged_ok(args.dataset, shm_dir):   # logind RemoveIPC can wipe /dev/shm
                print("staged data vanished, staging again", flush=True)
                train = stage(args.dataset, shm_dir)
            rec = run_case(args.dataset, algo, flag, n, train, TIMEOUT[args.dataset])
            with open(RESULTS, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            t = " ".join(f"{x:.3f}" for x in rec["times"])
            print(f"{rec['time']} {args.dataset} {case_name(algo, flag, n)}: {rec['status']} "
                  f"[{t}] {(rec['tree_sha256'] or '')[:12]} {rec['error'][:120]}", flush=True)
    finally:
        shutil.rmtree(shm_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
