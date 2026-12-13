"""p09: sum the GPU time of the split kernels per (case, variant) from --profile JSONs.
   kernels.py <out-dir>..."""
import json, glob, os, re, sys, statistics as st
from collections import defaultdict
K = ('tileBound', 'tileExact', 'tileExactSmall')
acc = defaultdict(list)
for d in sys.argv[1:]:
    for f in glob.glob(os.path.join(d, '*.json')):
        m = re.match(r'(\w+)-(gpu|hyb)-(.+)-r\d+\.json', os.path.basename(f))
        if not m: continue
        g = json.load(open(f))['gpu']
        s = {k: 0.0 for k in K}
        for name, kind, a, b in g:
            if name in s: s[name] += b - a
        acc[(m.group(3), m.group(2), m.group(1))].append(s)
print('| case | mode | variant | ' + ' | '.join(f'{k} ms' for k in K) + ' | sum ms | sum vs ref |')
print('|---|---|---|' + '--:|' * (len(K) + 2))
for (c, mode, v) in sorted(acc, key=lambda x: (x[0], x[1], x[2] != 'ref', x[2])):
    rows = acc[(c, mode, v)]
    med = {k: st.median(r[k] for r in rows) * 1e3 for k in K}
    tot = sum(med.values())
    ref = acc.get((c, mode, 'ref'))
    rt = sum(st.median(r[k] for r in ref) * 1e3 for k in K) if ref else None
    d = '' if v == 'ref' or not rt else f'{100 * (tot / rt - 1):+.1f}%'
    print(f'| {c} | {mode} | {v} | ' + ' | '.join(f'{med[k]:.1f}' for k in K) + f' | {tot:.1f} | {d} |')
