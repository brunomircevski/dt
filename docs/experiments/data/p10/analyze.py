import csv, sys, re, glob, statistics as st, collections, os
d = sys.argv[1]
rows = list(csv.DictReader(open(f"{d}/times.csv")))
t = collections.defaultdict(list); sha = collections.defaultdict(set)
for r in rows:
    t[(r['case'], r['label'])].append(float(r['train_ms'])); sha[(r['case'], r['label'])].add(r['sha256'])
mem = collections.defaultdict(list)
for f in glob.glob(f"{d}/out/*.txt"):
    m = re.match(r"(ref|new)-(gpu|hyb)-(.*)-r\d+\.txt", os.path.basename(f))
    s = open(f).read()
    g = re.search(r"idle_mib (\d+) peak_mib (\d+) other_apps_before (\d+)", s); r = re.search(r"peak_rss_kb (\d+)", s)
    if g: mem[(m[3], f"{m[1]}-{m[2]}")].append((int(g[2]) - int(g[1]), int(r[1]) // 1024 if r else 0, int(g[3])))
cases = list(dict.fromkeys(r['case'] for r in rows))
print("case,backend,ref_med_ms,new_med_ms,delta_pct,n,ref_min-max,new_min-max,sha_same,ref_gpu_mib,new_gpu_mib,ref_rss_mib,new_rss_mib,other_apps")
for c in cases:
    for b in ("gpu", "hyb"):
        a, n = t[(c, f"ref-{b}")], t[(c, f"new-{b}")]
        if not a or not n: continue
        same = sha[(c, f"ref-{b}")] == sha[(c, f"new-{b}")] and len(sha[(c, f"ref-{b}")]) == 1
        mr, mn = mem.get((c, f"ref-{b}"), [(0,0,0)]), mem.get((c, f"new-{b}"), [(0,0,0)])
        print(f"{c},{b},{st.median(a):.1f},{st.median(n):.1f},{100*(st.median(n)/st.median(a)-1):+.1f},{len(a)},"
              f"{min(a):.0f}-{max(a):.0f},{min(n):.0f}-{max(n):.0f},{same},{max(x[0] for x in mr)},{max(x[0] for x in mn)},"
              f"{max(x[1] for x in mr)},{max(x[1] for x in mn)},{max(x[2] for x in mr+mn)}")
