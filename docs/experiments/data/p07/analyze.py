"""p07: A/B medians, spread, peak RSS, and --profile thread-seconds per kind of work."""
import csv, json, re, statistics, sys
from collections import defaultdict
from pathlib import Path
P = Path("/home/bmircevski/jobs/proposals/p07/ab")
import os
for node in os.environ.get("NODES", "epyc1 epyc2 dell2 dell3 dell4").split():
    plain = P / f"{node}-plain"
    if not (plain / "times.csv").exists():
        continue
    t = defaultdict(list)
    for r in csv.DictReader(open(plain / "times.csv")):
        t[(r["case"], r["label"])].append(float(r["train_ms"]))
    rss = defaultdict(list)
    for f in (plain / "out").glob("*.txt"):
        m = re.search(r"peak after training (\d+) KiB", f.read_text())
        label, case = f.stem.split("-", 1)
        case = case.rsplit("-r", 1)[0]
        if m:
            rss[(case, label)].append(int(m.group(1)))
    print(f"\n### {node}\n")
    print("| case | ref ms | new ms | delta % | runs | ref min-max | new min-max | peak RSS ref / new MiB |")
    print("|---|--:|--:|--:|--:|--:|--:|--:|")
    for case in dict.fromkeys(c for c, _ in t):
        a, b = t[(case, "ref")], t[(case, "new")]
        if not a or not b:
            continue
        ma, mb = statistics.median(a), statistics.median(b)
        ra = max(rss[(case, "ref")], default=0) / 1024; rb = max(rss[(case, "new")], default=0) / 1024
        print(f"| {case} | {ma:.0f} | {mb:.0f} | {100*(mb-ma)/ma:+.1f} | {len(a)}/{len(b)} | {min(a):.0f}-{max(a):.0f} | {min(b):.0f}-{max(b):.0f} | {ra:.0f} / {rb:.0f} |")
    prof = P / f"{node}-profile" / "out"
    if prof.exists():
        work = defaultdict(lambda: defaultdict(list))
        for f in sorted(prof.glob("*.json")):
            label, case = f.stem.split("-", 1)
            case = case.rsplit("-r", 1)[0]
            j = json.load(open(f))
            tw = j.get("work_seconds") or {}
            for k, v in (tw.items() if isinstance(tw, dict) else []):
                work[(case, label)][k].append(float(v if not isinstance(v, dict) else v.get("seconds", 0)))
        if work:
            print(f"\n{node} --profile thread-seconds (mean of 2 runs):\n")
            print("| case | ref train s | new train s | ref partition | new partition | ref partition_sweep | new partition_sweep | ref sweep | new sweep |")
            print("|---|--:|--:|--:|--:|--:|--:|--:|--:|")
            for case in dict.fromkeys(c for c, _ in work):
                g = lambda l, k: statistics.mean(work[(case, l)].get(k, [0]))
                tr = statistics.mean([json.load(open(f))["train_seconds"] for f in prof.glob(f"ref-{case}-r*.json")]); tn = statistics.mean([json.load(open(f))["train_seconds"] for f in prof.glob(f"new-{case}-r*.json")])
                print(f"| {case} | {tr:.2f} | {tn:.2f} | {g('ref','partition'):.2f} | {g('new','partition'):.2f} | {g('ref','partition_sweep'):.2f} | {g('new','partition_sweep'):.2f} | {g('ref','sweep'):.2f} | {g('new','sweep'):.2f} |")
