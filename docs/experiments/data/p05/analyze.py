"""p05: medians per node/case/variant from <node>-*/times.csv, delta vs ref of the same backend, SHA check."""
import csv, glob, statistics as st, sys, os, json, re
P = os.path.dirname(os.path.abspath(__file__))
rows = []
for f in sorted(glob.glob(f"{P}/*-*/times.csv")):
    d = os.path.basename(os.path.dirname(f))
    if d.startswith("aborted"):
        continue
    node, stage = d.split("-", 1)
    for r in csv.DictReader(open(f)):
        r["node"], r["stage"] = node, stage
        rows.append(r)
groups = {}
for r in rows:
    if r["stage"] in ("profile", "finalprofile"):
        continue
    label, backend = r["label"].rsplit("-", 1)
    kind = "final" if r["stage"].startswith("final") else "exp"
    groups.setdefault((r["node"], kind, r["case"], backend), {}).setdefault(label, []).append((float(r["train_ms"]), r["sha256"]))
print("| node | set | case | backend | variant | median ms | min-max | delta vs ref | runs |")
print("|---|---|---|---|---|---|---|---|---|")
bad = []
for key in sorted(groups):
    g = groups[key]
    shas = {s for v in g.values() for _, s in v}
    if len(shas) != 1:
        bad.append((key, shas))
    ref = st.median(t for t, _ in g["ref"]) if "ref" in g else None
    for label in ["ref", "a", "b", "ab", "final"]:
        if label not in g:
            continue
        ts = [t for t, _ in g[label]]
        m = st.median(ts)
        delta = f"{(m / ref - 1) * 100:+.1f}%" if ref and label != "ref" else ""
        print(f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {label} | {m:.1f} | {min(ts):.0f}-{max(ts):.0f} | {delta} | {len(ts)} |")
print("\nSHA mismatches:", bad or "none", f"({len(groups)} node x case x backend groups)")
# profiles: setup_buffers, handoffs, pinned bytes, peak RSS
print("\n| node | case | variant | setup_buffers ms | handoffs | handoff MB | pinned staging MiB | peak RSS train MiB |")
print("|---|---|---|---|---|---|---|---|")
for f in sorted(glob.glob(f"{P}/*-profile/out/*.json") + glob.glob(f"{P}/*-chessnd/out/*.json") + glob.glob(f"{P}/*-bignd/out/*.json") + glob.glob(f"{P}/*-finalprofile/out/*.json") + glob.glob(f"{P}/*-finalbignd/out/*.json")):
    node = os.path.basename(os.path.dirname(os.path.dirname(f))).split("-")[0]
    d = json.load(open(f)); fa = d.get("facts", {}); t = d["timings"]
    name = os.path.basename(f)[:-5]
    m = re.match(r"(\w+)-(hyb|gpu)-(.*)-r\d+", name)
    label, backend, case = m.groups()
    pinned = fa.get("staging_pinned_bytes")
    if pinned is None:  # ref: 4 x 32 MiB, + 2 x 128 MiB with --hybrid
        pinned = (128 + (256 if backend == "hyb" else 0)) << 20
    print(f"| {node} | {case} {backend} | {label} | {t.get('setup_buffers', 0)*1000:.1f} | {fa.get('handoffs', 0):.0f} | "
          f"{fa.get('handoff_bytes', 0)/1e6:.1f} | {pinned/2**20:.0f} | {d.get('peak_rss_train_kib', 0)/1024:.0f} |")
