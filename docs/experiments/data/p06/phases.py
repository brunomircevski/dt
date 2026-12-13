"""p06: median phase seconds per case/variant from ab.sh --profile JSONs (argv: ab dirs). Repeat runs: phases repeat; summed per name / runs."""
import json, glob, sys, collections, statistics as st, re
for d in sys.argv[1:]:
    m = collections.defaultdict(lambda: collections.defaultdict(list))
    for f in sorted(glob.glob(f"{d}/out/*.json")):
        name = f.rsplit("/", 1)[1][:-5]
        lab, rest = name.split("-", 1)
        if rest.startswith(("gpu-", "hyb-")):
            lab2, rest = rest.split("-", 1); lab = lab + "-" + lab2
        case = rest.rsplit("-r", 1)[0]
        try: j = json.load(open(f))
        except Exception as e: continue
        tot = collections.defaultdict(float); cnt = collections.Counter()
        for p in j["phases"]:
            if p["depth"] <= 1:
                tot[p["name"]] += p["end"] - p["start"]; cnt[p["name"]] += 1
        runs = max(cnt.get("presort", 1), 1)
        for k, v in tot.items(): m[(case, lab)][k].append(v / runs)
    print("==", d)
    for key in sorted(m):
        ph = m[key]
        print(f"{key[0]:20s} {key[1]:8s} " + " ".join(f"{k}={st.median(v)*1000:.0f}" for k, v in ph.items() if st.median(v) > 0.002))
