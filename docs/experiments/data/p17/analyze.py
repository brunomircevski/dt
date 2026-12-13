"""p17: medians per (case, label) from ab.sh dirs; delta vs ref; SHA and RSS checks.
usage: analyze.py <ab-dir> [ref-label]"""
import csv, glob, os, re, statistics, sys
from collections import defaultdict
d = sys.argv[1]; refl = sys.argv[2] if len(sys.argv) > 2 else "ref"
t = defaultdict(list); sha = defaultdict(set)
for r in csv.DictReader(open(f"{d}/times.csv")):
    t[(r["case"], r["label"])].append(float(r["train_ms"])); sha[(r["case"], r["label"])].add(r["sha256"])
rss = defaultdict(list)
for f in glob.glob(f"{d}/out/*.txt"):
    m = re.findall(r"P17RSS_KIB=(\d+)", open(f).read())
    if m:
        lab, rest = os.path.basename(f)[:-4].rsplit("-r", 1)[0], None
        rss[lab].append(int(m[-1]))
cases = list(dict.fromkeys(c for c, _ in t)); labels = list(dict.fromkeys(l for _, l in t))
print("case," + ",".join(labels) + ",  (median ms; delta% vs " + refl + "; [min-max]; sha)")
for c in cases:
    base = statistics.median(t[(c, refl)]) if (c, refl) in t else None
    refsha = sha.get((c, refl), set())
    cells = []
    for l in labels:
        v = t.get((c, l))
        if not v: cells.append("-"); continue
        m = statistics.median(v)
        same = "=" if sha[(c, l)] == refsha and len(refsha) == 1 else "SHA!" + ",".join(sorted(sha[(c, l)]))
        dl = f"{100 * (m / base - 1):+.1f}%" if base else ""
        cells.append(f"{m:.0f} {dl} [{min(v):.0f}-{max(v):.0f}] n{len(v)} {same}")
    print(c + ": " + " | ".join(f"{l}: {x}" for l, x in zip(labels, cells)))
print("peak RSS MiB (max over runs):")
for k in sorted(rss):
    print(f"  {k}: {max(rss[k]) / 1024:.0f}")
