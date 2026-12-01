#!/usr/bin/env python3
"""Evict other jobs' page cache from a whole node (no root needed), so a benchmark starts
with free memory that is not fragmented by cached files.

  evict_cache.py            # every NUMA node, one after the other; run at the start of a job

Why: run.py's --drop-cache drops only the dataset's own pages. Files that earlier jobs read
stay cached, and on a node whose NUMA node fills up during a run (SOREL-20M: 338 GiB on
2 x 251 GiB), the kernel then stalls to compact memory for transparent huge pages: on
2026-11-30 the epyc SOREL thread scaling (bench/cluster-cpu-scaling/
epyc-sorel-compaction-2026-11-30) had 63-98k compaction stalls per one-thread run with
32-60 GB of foreign page cache, and presort took 211-245 s (CART) instead of 184 s.

How: for each NUMA node, a child bound to that node (numactl --membind) touches 1 GiB blocks
of anonymous memory until the node's page cache (file pages less shmem) is under 1 GiB, or it
holds the node's free memory plus that cache less 2 GiB, then exits. Past the free memory the kernel reclaims the
clean page cache to make room; when the child exits, the freed blocks merge into large free
blocks. About a minute a node. Only on a node the job has to itself (--exclusive).
"""
import re
import subprocess
import sys
from pathlib import Path

GIB = 1 << 30


def node_kib(node, key):
    text = Path(f"/sys/devices/system/node/node{node}/meminfo").read_text()
    return int(re.search(rf"Node {node} {re.escape(key)}:\s+(\d+) kB", text).group(1))


def fill(node):
    """Child: touch 1 GiB blocks (bound to this node by numactl) until the cache is gone."""
    import numpy as np
    # free + cached minus 2 GiB: past the free memory the kernel drops clean cache to make room.
    # Shmem (tmpfs) counts as file pages but cannot be dropped without swap: left out, so the
    # child never asks for more than the kernel can free
    def cache():
        return (node_kib(node, "FilePages") - node_kib(node, "Shmem")) * 1024
    budget = (node_kib(node, "MemFree") * 1024 + cache()) // GIB - 2
    blocks = []
    while len(blocks) < budget and cache() > GIB:
        blocks.append(np.ones(GIB, dtype=np.uint8))
    print(f"  node {node}: touched {len(blocks)} GiB")


def state(nodes):
    return ", ".join(f"node {n} free {node_kib(n, 'MemFree') / 2**20:.0f} GiB, "
                     f"file pages {node_kib(n, 'FilePages') / 2**20:.1f} GiB" for n in nodes)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--fill":
        fill(int(sys.argv[2]))
        return
    nodes = sorted(int(p.name[4:]) for p in Path("/sys/devices/system/node").glob("node[0-9]*"))
    print(f"evict_cache: before: {state(nodes)}", flush=True)
    for n in nodes:
        subprocess.run(["numactl", f"--membind={n}", f"--cpunodebind={n}", sys.executable, __file__,
                        "--fill", str(n)], check=False)
    print(f"evict_cache: after: {state(nodes)}", flush=True)


if __name__ == "__main__":
    main()
