"""p09: medians (min-max) of train ms per case and variant from ab.sh times.csv,
delta vs ref of the same mode, and whether every tree sha equals ref's.
   analyze.py <times.csv>..."""
import csv, sys, statistics as st
from collections import defaultdict
t = defaultdict(list); sha = defaultdict(set)
for f in sys.argv[1:]:
    for r in csv.DictReader(open(f)):
        t[(r['case'], r['label'])].append(float(r['train_ms'])); sha[(r['case'], r['label'])].add(r['sha256'])
cases = sorted({c for c, _ in t}, key=lambda c: (c.split('-')[0], c))
labels = sorted({l for _, l in t}, key=lambda l: (l.split('-')[1], l != 'ref-' + l.split('-')[1], l))
print('| case | mode | variant | median ms | min-max | delta vs ref | runs | tree = ref |')
print('|---|---|---|--:|--:|--:|--:|---|')
for c in cases:
    for l in labels:
        v = t.get((c, l))
        if not v: continue
        var, mode = l.split('-')
        ref = t.get((c, 'ref-' + mode)); m = st.median(v)
        d = '' if var == 'ref' or not ref else f'{100 * (m / st.median(ref) - 1):+.1f}%'
        same = 'yes' if sha[(c, l)] == sha.get((c, 'ref-' + mode)) and len(sha[(c, l)]) == 1 else f'NO {sha[(c, l)]}'
        print(f'| {c} | {mode} | {var} | {m:.0f} | {min(v):.0f}-{max(v):.0f} | {d} | {len(v)} | {same} |')
