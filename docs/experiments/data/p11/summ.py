import csv,collections,glob,re,statistics as st,sys,os
d=sys.argv[1]
t=collections.defaultdict(list); sha=collections.defaultdict(set)
for r in csv.DictReader(open(f'{d}/times.csv')):
    t[(r['case'],r['label'])].append(float(r['train_ms'])); sha[r['case']].add(r['sha256'])
pr=collections.defaultdict(list); rss=collections.defaultdict(list)
for f in glob.glob(f'{d}/out/*.txt'):
    lab,case=os.path.basename(f).split('-')[:2]
    s=open(f).read()
    m=re.findall(r'^\s*prune\s+([\d.]+) ms',s,re.M)
    if m: pr[(case,lab)].append(float(m[-1]))
    m=re.findall(r'MAXRSS_KIB=(\d+)',s)
    if m: rss[(case,lab)].append(int(m[-1]))
print('case,ref_train_med,new_train_med,delta%,ref_range,new_range,n,ref_prune_med,new_prune_med,prune_delta%,prune_n,ref_rss_max_MiB,new_rss_max_MiB,trees')
for case in sorted({c for c,_ in t}):
    a,b=t[(case,'ref')],t[(case,'new')]; pa,pb=pr[(case,'ref')],pr[(case,'new')]
    ma,mb=st.median(a),st.median(b); qa,qb=st.median(pa),st.median(pb)
    print(f'{case},{ma:.0f},{mb:.0f},{100*(mb-ma)/ma:+.1f},{min(a):.0f}-{max(a):.0f},{min(b):.0f}-{max(b):.0f},{len(a)},{qa:.0f},{qb:.0f},{100*(qb-qa)/qa:+.1f},{len(pa)},{max(rss[(case,"ref")])//1024},{max(rss[(case,"new")])//1024},{"same" if len(sha[case])==1 else "DIFF"}')
