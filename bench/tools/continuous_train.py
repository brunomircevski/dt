#!/usr/bin/env python3
"""The continuous training time of GPU runs recorded before it existed, from
their own timelines (results.jsonl rewritten in place).

Until the continuous timer (TrainTimings::trainSeconds, src/app/trainer.h),
./tree's "train total" was the sum of its phases (gpu setup, presort, build,
prune), which left out the time between them: the grower's construction, the
split rules' tables, C4.5's set-up. Every CUDA run of ./tree also records its
timeline, on the same clock that starts with the training ("span" lines,
src/core/timeline.h), and its "build" span ends when the grown tree is
returned; the only phase after it is "prune" (C4.5's collapse and thresholds,
any pruning), which follows at once. So for those runs

    continuous training time = end of the "build" span + prune_seconds

to within microseconds (checked against the continuous timer: every run of
the new binary agrees within 0.1 ms, see bench/cluster-timer-gap/BENCHMARK.md).

For each row of a CUDA backend (tree_cuda, tree_gpu_only) that has no
"other_seconds" (the new timer) and has a "build" span, this sets
train_seconds to that value and keeps the old one as train_seconds_phase_sum
(train_seconds_from says how it was made). Rows that already have it are left
alone, so running it twice changes nothing. CPU rows have no timeline and are
never changed.

  bench/tools/continuous_train.py bench/cluster-higgs/gpuonly-hopper-higgs [...]
"""
import json
import sys
from pathlib import Path

GPU_IMPLS = ("tree_cuda", "tree_gpu_only")
SOURCE = "timeline: build span end + prune_seconds"


def continuous(row):
    """-> the continuous training time of an old CUDA row, or None."""
    if (row.get("impl") not in GPU_IMPLS or row.get("status") != "ok" or "other_seconds" in row
            or "train_seconds_phase_sum" in row):
        return None
    build = [span for span in row.get("timeline") or [] if span["name"] == "build"]
    if len(build) != 1:
        return None
    return round(build[0]["end"] + row.get("prune_seconds", 0.0), 6)


def rewrite(path):
    lines = path.read_text().splitlines()
    out, changed = [], 0
    for line in lines:
        row = json.loads(line)
        value = continuous(row)
        if value is not None:
            if value + 1e-4 < row["train_seconds"]:  # the phases lie inside the interval
                raise ValueError(f"{path}: rep {row.get('rep')}: {value} < {row['train_seconds']}")
            row["train_seconds_phase_sum"] = row["train_seconds"]
            row["train_seconds"] = value
            row["train_seconds_from"] = SOURCE
            changed += 1
            line = json.dumps(row)
        out.append(line)
    if changed:
        path.write_text("\n".join(out) + "\n")
    return changed


def main():
    for folder in map(Path, sys.argv[1:]):
        path = folder / "results.jsonl" if folder.is_dir() else folder
        print(f"{path}: {rewrite(path)} rows")


if __name__ == "__main__":
    main()
