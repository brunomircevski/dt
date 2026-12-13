import csv, glob, os, re, statistics, sys
J='/home/bmircevski/jobs/proposals/p03'
for node in sys.argv[1:]:
    for part in ['d10','deep','serial']:
        d=f'{J}/final-{node}/{part}'
        if not os.path.exists(d+'/times.csv'): continue
        rows=list(csv.DictReader(open(d+'/times.csv')))
        cases=[]; [cases.append(r['case']) for r in rows if r['case'] not in cases]
        for c in cases:
            t={v:[float(r['train_ms']) for r in rows if r['case']==c and r['label']==v] for v in ('ref','new')}
            sh={v:{r['sha256'] for r in rows if r['case']==c and r['label']==v} for v in ('ref','new')}
            rss={}
            for v in ('ref','new'):
                m=[int(x) for f in glob.glob(f'{d}/out/{v}-{c}-r*.txt') for x in re.findall(r'maxrss_kb=(\d+)',open(f).read())]
                rss[v]=max(m)/1048576 if m else float('nan')
            if not t['ref'] or not t['new']: continue
            a,b=statistics.median(t['ref']),statistics.median(t['new'])
            same = 'same' if len(sh['ref'])==1 and sh['ref']==sh['new'] else f"DIFF {sh}"
            print(f"| {node} | {c} | {a:.0f} ({min(t['ref']):.0f}-{max(t['ref']):.0f}) | {b:.0f} ({min(t['new']):.0f}-{max(t['new']):.0f}) | {100*(b-a)/a:+.1f}% | {len(t['ref'])}/{len(t['new'])} | {rss['ref']:.1f} | {rss['new']:.1f} | {same} |")
