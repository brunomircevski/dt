import csv, sys, statistics as st, collections
rows = list(csv.DictReader(open(sys.argv[1])))
t = collections.defaultdict(list); shas = collections.defaultdict(set)
for r in rows:
    lab, be = r['label'].rsplit('-', 1)
    t[(r['case'], be, lab)].append(float(r['train_ms'])); shas[(r['case'], be)].add(r['sha256'])
cases = sorted({(c, b) for c, b, _ in t})
print(f"{'case':32} {'be':6} {'ref':>9} " + ' '.join(f'{v:>15}' for v in ('ks', 'k', 's', 'off')) + '  n  shas')
for c, b in cases:
    ref = st.median(t[(c, b, 'ref')])
    out = [f'{c:32} {b:6} {ref:9.1f}']
    for v in ('ks', 'k', 's', 'off'):
        x = t.get((c, b, v))
        out.append(f'{st.median(x):8.1f} {100*(st.median(x)/ref-1):+5.1f}%' if x else ' ' * 15)
    print(' '.join(out), len(t[(c, b, 'ref')]), len(shas[(c, b)]))
