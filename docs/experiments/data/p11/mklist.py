import sys
H='/home/bmircevski/datasets'
DS={'covertype':f'{H}/covertype/train.f32','susy':f'{H}/susy/train.f32','higgs':f'{H}/higgs/train.f32',
 'ecbdl15m':f'--rows 15000000 {H}/ecbdl/train.f32','sorel4m':f'--rows 4000000 {H}/sorel/train.f32',
 'mnist8m':f'{H}/mnist8m/train.f32','chess100m':f'--rows 100000000 {H}/chess/chess_2b.f32',
 'ecbdlfull':f'{H}/ecbdl/train.f32'}
BK={'mc':'--parallel','ser':'--optimized','gpu':'--gpu-only','hyb':'--hybrid'}
def line(label,binary,ds,bk,depth,pruned):
    d='' if depth=='u' else f'-d {depth}'
    pr='--prune 0.25' if pruned else ''
    name=f'{label}-{ds}-{bk}-d{depth}-{"p" if pruned else "u"}'
    return f'{name}|{binary}|{BK[bk]} --c45 {pr} {d} {DS[ds]}'.replace('  ',' ')


B='/home/bmircevski/jobs/proposals/p11/bin'
cpu=[];gpu=[]
order=['covertype','susy','higgs','chess100m','mnist8m','ecbdl15m','sorel4m']
for ds in order:
    for d in ['u','10','15','20']:
        for lab in ['ref','new','check']:
            cpu.append(line(lab,f'{B}/{lab}/tree_cpu',ds,'mc',d,True))
        for lab in ['ref','new']:
            cpu.append(line(lab,f'{B}/{lab}/tree_cpu',ds,'mc',d,False))
        if ds in ('covertype','susy','higgs') or d=='10':
            for lab in ['ref','new','check']:
                cpu.append(line(lab,f'{B}/{lab}/tree_cpu',ds,'ser',d,True))
        gpu.append(line('ref',f'{B}/ref/tree',ds,'gpu',d,False))
        for lab in ['ref','new']:
            gpu.append(line(lab,f'{B}/{lab}/tree',ds,'gpu',d,True))
    for lab in ['ref','new']:
        gpu.append(line(lab,f'{B}/{lab}/tree',ds,'hyb','u',True))
for lab in ['ref','new','check']:
    cpu.append(line(lab,f'{B}/{lab}/tree_cpu','ecbdlfull','mc','u',True))
open('/home/bmircevski/jobs/proposals/p11/cpu.list','w').write('\n'.join(cpu)+'\n')
open('/home/bmircevski/jobs/proposals/p11/gpu.list','w').write('\n'.join(gpu)+'\n')
print(len(cpu),len(gpu))
