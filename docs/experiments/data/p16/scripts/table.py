# table.py <ab dir> <new label>: compact ref vs new table (train medians, spread, partition kernel)
import csv,sys,json,glob,os,statistics as st,collections
d,new=sys.argv[1],sys.argv[2]
T=collections.defaultdict(list); P=collections.defaultdict(list); S=collections.defaultdict(set)
for r in csv.DictReader(open(d+'/times.csv')): T[(r['case'],r['label'])].append(float(r['train_ms'])); S[(r['case'],r['label'])].add(r['sha256'])
for f in glob.glob(d+'/profile/out/*.json'):
    b=os.path.basename(f)[:-5]; l,rest=b.split('-',1); c=rest.rsplit('-r',1)[0]
    try: P[(c,l)].append(sum(e-s for n,k,s,e in json.load(open(f))['gpu'] if n=='partition')*1e3)
    except Exception: pass
print('| case | ref ms (min-max) | new ms (min-max) | delta | runs | partition ms ref → new | trees |')
print('|---|--:|--:|--:|--:|--:|---|')
for c in dict.fromkeys(c for c,_ in T):
    a,b=T[(c,'ref')],T[(c,new)]
    if not a or not b: continue
    ma,mb=st.median(a),st.median(b)
    p=f"{st.median(P[(c,'ref')]):.0f} → {st.median(P[(c,new)]):.0f} ({100*(st.median(P[(c,new)])/st.median(P[(c,'ref')])-1):+.1f}%)" if P[(c,'ref')] and P[(c,new)] else ''
    same='same' if S[(c,'ref')]==S[(c,new)] and len(S[(c,new)])==1 else 'DIFFERENT'
    print(f"| {c} | {ma:.0f} ({min(a):.0f}-{max(a):.0f}) | {mb:.0f} ({min(b):.0f}-{max(b):.0f}) | {100*(mb/ma-1):+.1f}% | {len(a)}+{len(b)} | {p} | {same} |")
