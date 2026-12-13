"""p09: write the A/B cases files (case|args|dataset) per GPU node.
   make_cases.py <node> <dataset>...  -> stdout"""
import json, sys
node, sets = sys.argv[1], sys.argv[2:]
D = '/home/bmircevski/datasets'
H = json.load(open('/home/bmircevski/.t3/worktrees/dt/t3-8d72159e-c2adc3004f1405e0/bench/tools/handoff/handoff_rows.json'))[node]
data = {'higgs': f'{D}/higgs/train.f32', 'susy': f'{D}/susy/train.f32',
        'ecbdl_15m': f'--rows 15000000 {D}/ecbdl/train.f32',
        'sorel_4m': f'--rows 4000000 {D}/sorel/train.f32',
        'mnist8m': f'{D}/mnist8m/train.f32',
        'chess_100m': f'--rows 100000000 {D}/chess/chess_2b.f32',
        # prefixes that fit an A100 40 GB (8 bytes per value plus a spare column)
        'ecbdl_6m': f'--rows 6000000 {D}/ecbdl/train.f32',
        'sorel_1600k': f'--rows 1600000 {D}/sorel/train.f32',
        'mnist8m_5m': f'--rows 5000000 {D}/mnist8m/train.f32'}
for s in sets:
    for alg in ('cart', 'c45'):
        for depth, key in (('10', 'depth10'), ('-1', 'nodepth')):
            rows = H.get(s, {}).get(key)
            hand = f' --handoff-rows {rows}' if rows else ''
            name = f'{s}-{alg}-{"d10" if depth == "10" else "nodepth"}'
            print(f'{name}|--{alg} -d {depth} --no-accuracy{hand}|{data[s]}')
