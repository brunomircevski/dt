import json,sys,collections
for f in sys.argv[1:]:
    d=json.load(open(f))
    s=collections.Counter()
    for name,kind,a,b in d['gpu']:
        s[name]+=b-a
    tot=sum(s.values())
    print(f.split('/')[-3], f.split('/')[-1], 'build=%.3f'%d['timings']['build'], 'rows',d['rows'],'feat',d['features'])
    for k,v in s.most_common(8): print('   %-16s %8.1f ms %5.1f%% of build'%(k,v*1e3,100*v/d['timings']['build']))
