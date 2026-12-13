"""p06: train ms median [min-max] per case, ref vs other labels, + peak RSS (P06RSS_KIB / peak_rss_kb) and tree sha agreement. argv: ab dirs."""
import csv, sys, glob, re, collections, statistics as st
for d in sys.argv[1:]:
    t = collections.defaultdict(list); sha = collections.defaultdict(set); labs = []
    for r in csv.DictReader(open(f"{d}/times.csv")):
        t[(r["case"], r["label"])].append(float(r["train_ms"])); sha[(r["case"], r["label"])].add(r["sha256"])
        if r["label"] not in labs: labs.append(r["label"])
    rss = collections.defaultdict(list); gpu = collections.defaultdict(list)
    for f in glob.glob(f"{d}/out/*.txt"):
        n = f.rsplit("/", 1)[1][:-4]
        lab = next((l for l in sorted(labs, key=len, reverse=True) if n.startswith(l + "-")), None)
        if not lab: continue
        case = n[len(lab) + 1:].rsplit("-r", 1)[0]; s = open(f).read()
        for v in re.findall(r"(?:P06RSS_KIB=|peak_rss_kb )(\d+)", s): rss[(case, lab)].append(int(v))
        for v in re.findall(r"peak_mib (\d+)", s): gpu[(case, lab)].append(int(v))
    print("==", d)
    cases = sorted({c for c, _ in t})
    refs = [l for l in labs if l.startswith("ref")]
    for c in cases:
        for rl in refs:
            if (c, rl) not in t: continue
            a = t[(c, rl)]; ma = st.median(a)
            for l in labs:
                if l == rl or l.split("-")[1:] != rl.split("-")[1:] or (c, l) not in t: continue
                b = t[(c, l)]; mb = st.median(b)
                ra = st.median(rss[(c, rl)]) / 1048576 if rss[(c, rl)] else 0; rb = st.median(rss[(c, l)]) / 1048576 if rss[(c, l)] else 0
                g = f" GPU {st.median(gpu[(c, rl)]):.0f}/{st.median(gpu[(c, l)]):.0f} MiB" if gpu[(c, rl)] and gpu[(c, l)] else ""
                same = "same" if sha[(c, l)] == sha[(c, rl)] and len(sha[(c, rl)]) == 1 else f"SHA {sha[(c, rl)]} vs {sha[(c, l)]}"
                print(f"{c:20s} {rl:7s} {ma:9.0f} [{min(a):.0f}-{max(a):.0f}]  {l:7s} {mb:9.0f} [{min(b):.0f}-{max(b):.0f}]  {100*(mb/ma-1):+6.1f}%  n={len(a)}/{len(b)}  RSS {ra:6.2f}/{rb:6.2f} GiB {100*(rb/ra-1) if ra else 0:+5.1f}%{g}  {same}")
