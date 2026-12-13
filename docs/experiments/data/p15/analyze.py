"""p15: medians per case and variant, delta vs ref; peak RSS. usage: analyze.py <ab-dir> [base-label]"""
import csv, re, statistics, sys
from collections import defaultdict
from pathlib import Path
d = Path(sys.argv[1]); base = sys.argv[2] if len(sys.argv) > 2 else "ref"
t = defaultdict(list)
for r in csv.DictReader(open(d / "times.csv")):
    t[(r["case"], r["label"])].append(float(r["train_ms"]))
shas = defaultdict(set)
for r in csv.DictReader(open(d / "times.csv")):
    shas[r["case"]].add(r["sha256"])
rss = defaultdict(int)
for f in (d / "out").glob("*.txt"):
    m = re.search(r"peak after training (\d+) KiB", f.read_text(errors="ignore"))
    label, case = f.stem.split("-", 1)
    case = case.rsplit("-r", 1)[0]
    if m: rss[(case, label)] = max(rss[(case, label)], int(m.group(1)))
labels = list(dict.fromkeys(l for _, l in t))
print(f"| case | {base} ms | " + " | ".join(f"{l} %" for l in labels if l != base) + " | runs | trees | RSS MiB (" + "/".join(labels) + ") |")
print("|---|--:|" + "--:|" * (len(labels) - 1) + "--:|---|---|")
for case in dict.fromkeys(c for c, _ in t):
    b = t.get((case, base))
    if not b: continue
    mb = statistics.median(b)
    cells = []
    for l in labels:
        if l == base: continue
        x = t.get((case, l))
        cells.append(f"{100*(statistics.median(x)-mb)/mb:+.1f}" if x else "")
    print(f"| {case} | {mb:.0f} (IQR {statistics.quantiles(b,n=4)[0]:.0f}-{statistics.quantiles(b,n=4)[2]:.0f}) | " + " | ".join(cells) + f" | {len(b)} | {'same' if len(shas[case])==1 else 'DIFF'} | " + "/".join(str(rss[(case,l)]//1024) for l in labels) + " |")
