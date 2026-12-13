import csv,collections,sys
P='/home/bmircevski/jobs/proposals/p11'
rows=[]
for f in ['ident-cpu','ident-gpu','ident-gpu2']:
    try: rows+=list(csv.DictReader(open(f'{P}/{f}/results.csv')))
    except FileNotFoundError: pass
fail=[r['name'] for r in rows if r['status']!='0']
print('failed:',fail)
# key: ds-depth-pruned -> {label-backend: sha}
g=collections.defaultdict(dict)
for r in rows:
    lab,ds,bk,d,p=r['name'].split('-')
    if r['status']=='0': g[(ds,d,p)][f'{lab}-{bk}']=r['sha256']
bad=0
for k,v in sorted(g.items()):
    s=set(v.values())
    if len(s)!=1: bad+=1; print('DIFF',k,v)
print(len(g),'groups,',bad,'with differing sha; runs compared',sum(len(v) for v in g.values()))
mis=[r['name'] for r in rows if 'MISMATCH' in r['check'] or ('mismatches 0' not in r['check'] and r['name'].startswith('check'))]
print('check problems:',mis)
for r in rows:
    if r['name'].startswith('check'): print(r['name'],r['check'])
