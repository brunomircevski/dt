# usage: regs.py <tree binary> [filter]  -> arch, kernel (demangled-short), REG, STACK, SHARED
import subprocess,sys,re
out=subprocess.run(['/usr/local/cuda/bin/cuobjdump','--dump-resource-usage',sys.argv[1]],capture_output=True,text=True).stdout
flt=sys.argv[2] if len(sys.argv)>2 else 'partitionKernel'
arch=None;fn=None
for line in out.splitlines():
    m=re.search(r'arch = (sm_\d+)',line)
    if m: arch=m.group(1); continue
    m=re.search(r'Function (\S+):',line)
    if m: fn=m.group(1); continue
    if fn and 'REG:' in line:
        if flt in fn and arch in ('sm_80','sm_90'):
            name=subprocess.run(['c++filt'],input=fn,capture_output=True,text=True).stdout.strip()
            name=re.search(r'(\w+<[^>]*>)\(',name).group(1)
            r=dict(re.findall(r'(\w+):(\d+)',line))
            print(arch, name, 'REG',r.get('REG'),'STACK',r.get('STACK'),'SHARED',r.get('SHARED'))
        fn=None
