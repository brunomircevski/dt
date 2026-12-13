"""p02: peak RSS (median KiB) per case and variant from ab.sh out/*.txt (argv: dirs)."""
import re, sys, glob, collections, statistics as st
for d in sys.argv[1:]:
    m = collections.defaultdict(list)
    for f in glob.glob(f"{d}/out/*.txt"):
        name = f.rsplit("/", 1)[1][:-4]
        lab, rest = name.split("-", 1) if not name.split("-")[1] in ("gpu", "hyb") else ("-".join(name.split("-")[:2]), "-".join(name.split("-")[2:]))
        case = rest.rsplit("-r", 1)[0]
        for v in re.findall(r"P02RSS_KIB=(\d+)", open(f).read()):
            m[(case, lab)].append(int(v))
    print("==", d)
    for (case, lab) in sorted(m):
        if not lab.startswith("ref"): continue
        a = st.median(m[(case, lab)]); b = st.median(m.get((case, lab.replace("ref", "new")), [0]))
        print(f"{case:22s} {lab:8s} ref {a/1048576:8.2f} GiB new {b/1048576:8.2f} GiB {100*(b/a-1):+5.2f}%")
