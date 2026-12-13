"""markdown table ref vs new (and nt0) per ab dir: median train ms, delta, min-max, runs; peak RSS ref/new."""
import csv,glob,os,re,statistics,sys
from collections import defaultdict
for d in sys.argv[1:]:
    t=defaultdict(list)
    for r in csv.DictReader(open(f'{d}/times.csv')): t[(r['case'],r['label'])].append(float(r['train_ms']))
    rss=defaultdict(int)
    for f in glob.glob(f'{d}/out/*.txt'):
        m=re.findall(r'P17RSS_KIB=(\d+)',open(f).read())
        if m:
            b=os.path.basename(f)[:-4].rsplit('-r',1)[0]; lab,case=b.split('-',1); rss[(case,lab)]=max(rss[(case,lab)],int(m[-1]))
    labs=[l for l in ['ref','new','nt0'] if any(k[1]==l for k in t)]
    print(f'\n{d}\n\n| case | '+' | '.join(f'{l} ms (min-max, n)' for l in labs)+' | new Δ | '+('nt0 Δ | ' if 'nt0' in labs else '')+'RSS ref → new MiB |')
    print('|---|'+'--:|'*(len(labs)+1+('nt0' in labs)+1))
    for c in dict.fromkeys(k[0] for k in t):
        med={l:statistics.median(t[(c,l)]) for l in labs if t.get((c,l))}
        cells=[f'{med[l]:.0f} ({min(t[(c,l)]):.0f}-{max(t[(c,l)]):.0f}, {len(t[(c,l)])})' if l in med else '-' for l in labs]
        dl=lambda l: f'{100*(med[l]/med["ref"]-1):+.1f}%' if l in med and 'ref' in med else '-'
        r=f'{rss[(c,"ref")]/1024:.0f} → {rss[(c,"new")]/1024:.0f}' if rss[(c,'ref')] and rss[(c,'new')] else '-'
        print(f'| {c} | '+' | '.join(cells)+f' | {dl("new")} | '+(f'{dl("nt0")} | ' if 'nt0' in labs else '')+r+' |')
