"""p02: identity + timing summary of ab.sh times.csv files (argv: dirs)."""
import csv, sys, statistics as st, collections
for d in sys.argv[1:]:
    rows = list(csv.DictReader(open(f"{d}/times.csv")))
    t = collections.defaultdict(list); sha = collections.defaultdict(set)
    for r in rows:
        lab = r["label"]; base = lab.replace("ref", "X").replace("new", "X")
        t[(r["case"], base, lab[:3])].append(float(r["train_ms"])); sha[(r["case"], base, lab[:3])].add(r["sha256"])
    print(f"== {d}")
    bad = 0
    for (case, base, v) in sorted(t):
        if v != "ref": continue
        a = t[(case, base, "ref")]; b = t.get((case, base, "new"), [])
        sa = sha[(case, base, "ref")]; sb = sha.get((case, base, "new"), set())
        same = len(sa) == 1 and sa == sb
        bad += not same
        if not b: print(case, base, "no new"); continue
        ma, mb = st.median(a), st.median(b)
        print(f"{case:22s} {base:6s} ref {ma:10.1f} [{min(a):.0f}-{max(a):.0f}] new {mb:10.1f} [{min(b):.0f}-{max(b):.0f}] {100*(mb/ma-1):+6.2f}% n={len(a)}/{len(b)} {'same' if same else 'DIFF '+str(sa)+str(sb)}")
    print("tree mismatches:", bad)
