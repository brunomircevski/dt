import re,sys,subprocess
def parse(path):
    out={}; arch=None; fn=None
    for line in open(path):
        m=re.match(r'arch = (sm_\d+)',line)
        if m: arch=m.group(1); continue
        m=re.match(r'\s*Function (\S+):',line)
        if m: fn=m.group(1); continue
        m=re.search(r'REG:(\d+)\s+STACK:(\d+)',line)
        if m and fn:
            if re.search(r'tileExact|tileBound',fn):
                dem=subprocess.run(['c++filt'],input=fn,capture_output=True,text=True).stdout.strip()
                dem=re.sub(r'dt::\(anonymous namespace\)::','',dem)
                for i,n in enumerate(('Runtime','Gini','Entropy')): dem=dem.replace(f'(KernelCriterion){i}',n)
                dem=dem.replace('(dt::Criterion)0','Gini').replace('(dt::Criterion)1','Entropy')
                dem=re.sub(r'\(.*','',dem).replace('void ','')
                out[(arch,dem)]=(int(m.group(1)),int(m.group(2)))
            fn=None
    return out
labels=sys.argv[1:]
d={l:parse(f'{l}/resources.txt') for l in labels}
keys=sorted(set().union(*[set(x) for x in d.values()]))
for arch in ('sm_80','sm_90'):
    print('##',arch)
    for k in keys:
        if k[0]!=arch: continue
        print(f'{k[1]:55s}', '  '.join(f'{l}:{d[l].get(k,("-","-"))[0]}' for l in labels))
