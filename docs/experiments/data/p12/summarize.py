# Summarize ab.sh output dirs: median train ms, min-max, delta %, sha, peak RSS.
import csv, glob, os, re, statistics, sys
for out in sys.argv[1:]:
    rows = list(csv.DictReader(open(os.path.join(out, "times.csv"))))
    cases = sorted({r["case"] for r in rows}, key=lambda c: [r["case"] for r in rows].index(c))
    print(f"## {out}")
    print("| case | ref ms (min-max) | new ms (min-max) | delta % | runs | trees | RSS ref GiB | RSS new GiB |")
    print("|---|---|---|---|---|---|---|---|")
    for c in cases:
        v = {}
        for lab in ("ref", "new"):
            t = [float(r["train_ms"]) for r in rows if r["case"] == c and r["label"] == lab]
            s = {r["sha256"] for r in rows if r["case"] == c and r["label"] == lab}
            rss = []
            for f in glob.glob(os.path.join(out, "out", f"{lab}-{c}-r*.txt")):
                rss += [int(x) for x in re.findall(r"peak after training\s+(\d+) KiB", open(f).read())]
            v[lab] = (t, s, max(rss) / 2**20 if rss else float("nan"))
        (tr, sr, rr), (tn, sn, rn) = v["ref"], v["new"]
        if not tr or not tn:
            continue
        mr, mn = statistics.median(tr), statistics.median(tn)
        same = "same" if sr == sn and len(sr) == 1 else f"DIFF {sr} {sn}"
        print(f"| {c} | {mr:.0f} ({min(tr):.0f}-{max(tr):.0f}) | {mn:.0f} ({min(tn):.0f}-{max(tn):.0f}) | "
              f"{100 * (mn / mr - 1):+.1f} | {len(tr)}+{len(tn)} | {same} | {rr:.1f} | {rn:.1f} |")
