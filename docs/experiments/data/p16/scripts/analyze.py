# analyze.py <ab out dir> [ref label]: median train ms (min-max) per case x variant,
# delta vs ref, tree sha agreement; from <dir>/profile/out/*.json the partition
# kernel ms (sum over levels; median of rounds).
import csv,sys,json,glob,os,statistics as st,collections
d=sys.argv[1]; ref=sys.argv[2] if len(sys.argv)>2 else 'ref'
T=collections.defaultdict(list); S=collections.defaultdict(set)
for r in csv.DictReader(open(d+'/times.csv')):
    T[(r['case'],r['label'])].append(float(r['train_ms'])); S[(r['case'],r['label'])].add(r['sha256'])
P=collections.defaultdict(list)
for f in glob.glob(d+'/profile/out/*.json'):
    b=os.path.basename(f)[:-5]; label,rest=b.split('-',1); case=rest.rsplit('-r',1)[0]
    try: j=json.load(open(f))
    except Exception: continue
    P[(case,label)].append(sum(e-s for n,k,s,e in j['gpu'] if n=='partition')*1e3)
cases=list(dict.fromkeys(c for c,_ in T)); labels=list(dict.fromkeys(l for _,l in T))
print('| case | variant | runs | train ms median (min-max) | vs ref | partition ms | vs ref | sha |')
print('|---|---|--:|--:|--:|--:|--:|---|')
for c in cases:
    rm=st.median(T[(c,ref)]) if T[(c,ref)] else None
    rp=st.median(P[(c,ref)]) if P[(c,ref)] else None
    for l in labels:
        t=T[(c,l)]
        if not t: continue
        m=st.median(t); p=P[(c,l)]; pm=st.median(p) if p else None
        sha='same' if S[(c,l)]==S[(c,ref)] and len(S[(c,l)])==1 else 'DIFF '+','.join(S[(c,l)])
        print(f"| {c} | {l} | {len(t)} | {m:.0f} ({min(t):.0f}-{max(t):.0f}) | {100*(m/rm-1):+.1f}% | "
              + (f"{pm:.1f} | {100*(pm/rp-1):+.1f}% |" if pm and rp else " | |") + f" {sha} |")
