# gencases.py <node> <which> : identity or timing cases for ident.sh / ab.sh
import json, sys
node, which = sys.argv[1], sys.argv[2]
H = json.load(open('/home/bmircevski/dt/bench/tools/handoff/handoff_rows.json'))[node]
D = '/home/bmircevski/datasets'
data = {
  'susy': ('', f'{D}/susy/train.f32'),
  'higgs': ('', f'{D}/higgs/train.f32'),
  'mnist8m': ('', f'{D}/mnist8m/train.f32'),
  'ecbdl_15m': ('--rows 15000000', f'{D}/ecbdl/train.f32'),
  'sorel_4m': ('--rows 4000000', f'{D}/sorel/train.f32'),
  'chess_100m': ('--rows 100000000', f'{D}/chess/chess_2b.f32'),
  'chess_500m': ('--rows 500000000', f'{D}/chess/chess_2b.f32'),
  'chess_2b': ('', f'{D}/chess/chess_2b.f32'),
}
def handoff(ds, depth):
  e = H.get(ds, {})
  key = f'depth{depth}' if depth else 'nodepth'
  if key in e: return f' --handoff-rows {e[key]}'
  if depth and 'depth10' in e and depth == 10: return f' --handoff-rows {e["depth10"]}'
  return ''
def line(name, ds, alg, depth, extra=''):
  rows, path = data[ds]
  d = f' -d {depth}' if depth else ''
  args = f'{rows} --{alg}{d}{extra}{handoff(ds, depth)}'.strip()
  print(f'{name}|{args}|{path}')
sets = sys.argv[3].split(',') if len(sys.argv) > 3 else list(data)
# name=rows: a --rows prefix instead (for a 40 GB GPU), e.g. ecbdl_15m=6000000
for i, ds in enumerate(sets):
  if '=' in ds:
    ds, rows = ds.split('=')
    data[ds] = (f'--rows {rows}', data[ds][1].replace('chess_2b.f32', 'chess_2b.f32'))
    sets[i] = ds
    data[ds + '@'] = rows
def label(ds):
  return f'{ds}@{data[ds + "@"]}' if ds + '@' in data else ds
if which == 'ident':
  for ds in sets:
    for alg in ('cart', 'c45'):
      for depth in (10, 0):
        line(f'{label(ds)}-{alg}-{"d10" if depth else "nod"}', ds, alg, depth)
    line(f'{label(ds)}-c45-d10-pruned', ds, 'c45', 10, ' --prune 0.25')
elif which == 'time':
  for ds in sets:
    for alg in ('cart', 'c45'):
      line(f'{label(ds)}-{alg}-d10', ds, alg, 10)
  for alg in ('cart', 'c45'):
    if 'higgs' in sets: line(f'higgs-{alg}-nod', 'higgs', alg, 0)
