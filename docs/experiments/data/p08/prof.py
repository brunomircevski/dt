import json, glob, collections, os, sys
d = sys.argv[1]
rows = collections.defaultdict(dict)
for f in sorted(glob.glob(f'{d}/out/*.json')):
    j = json.load(open(f))
    name = os.path.basename(f)[:-8]
    lab, be, case = name.split('-', 2)
    part = sum(e - s for n, lane, s, e in j['gpu'] if n == 'partition')
    mark = sum(e - s for n, lane, s, e in j['gpu'] if n == 'markGoesLeft')
    fa = j['facts']
    rows[(case, be)][lab] = (part * 1e3, mark * 1e3, fa.get('partition_entries_read', 0), fa.get('partition_entries_written', 0), j['train_seconds'] * 1e3)
print(f"{'case':24}{'be':7}{'ref part ms':>12}{'ks':>9}{'k':>9}{'s':>9}{'off':>9}   written/read (ks, k, s, off)")
for (case, be), r in sorted(rows.items()):
    ref = r.get('ref')
    if not ref: continue
    out = f'{case:24}{be:7}{ref[0]:12.1f}' + ''.join(f'{r[v][0]:9.1f}' if v in r else ' ' * 9 for v in ('ks', 'k', 's', 'off'))
    out += '   ' + ' '.join(f'{r[v][3] / r[v][2]:.2f}' if v in r and r[v][2] else '-' for v in ('ks', 'k', 's', 'off'))
    print(out)
