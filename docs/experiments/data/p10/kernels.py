import json, sys, glob, re, os, collections, statistics as st
d = sys.argv[1]
k = collections.defaultdict(list); b = collections.defaultdict(list)
names = set()
for f in glob.glob(f"{d}/out/*.json"):
    m = re.match(r"(ref|new)-(gpu|hyb)-(.*)-r\d+\.json", os.path.basename(f))
    j = json.load(open(f)); s = collections.Counter()
    for n, kind, a, e in j["gpu"]: s[n] += e - a
    names |= set(s)
    k[(m[3], m[2], m[1])].append(sum(v for n, v in s.items() if n.startswith("partition")))
    b[(m[3], m[2], m[1])].append(j["timings"]["build"])
print("case,backend,ref_partition_ms,new_partition_ms,delta_pct,ref_build_ms,new_build_ms,delta_pct,n")
for (c, bk, l) in sorted(k):
    if l != "ref": continue
    r, n = k[(c, bk, "ref")], k[(c, bk, "new")]; rb, nb = b[(c, bk, "ref")], b[(c, bk, "new")]
    print(f"{c},{bk},{1e3*st.median(r):.1f},{1e3*st.median(n):.1f},{100*(st.median(n)/st.median(r)-1):+.1f},"
          f"{1e3*st.median(rb):.0f},{1e3*st.median(nb):.0f},{100*(st.median(nb)/st.median(rb)-1):+.1f},{len(r)}")
print("# kernels named partition*:", sorted(x for x in names if x.startswith("partition")), file=sys.stderr)
