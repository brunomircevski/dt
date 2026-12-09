#!/usr/bin/env python3
"""Schematic diagram: Hybrid over time.

GPU processes tree levels breadth-first and hands off children with fewer than
m samples asynchronously to CPU threads, which build their subtrees depth-first
while the GPU continues with the remaining large nodes.

  python3 paper/tools/diagrams/small_nodes.py   # writes paper/figs/diagram-small-nodes.pdf
Needs pdflatex with TikZ and lmodern.
"""
import heapq
import os
import shutil
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))

# Match task_parallel.py width (119.9 mm) and typography so Fig. 1 and Fig. 2 pair cleanly.
RIGHT = 119.9
LAB = 11.5
X = LAB
LW = RIGHT - X

LH = 2.9       # lane height (mm), matching task_parallel.py
GAP = 1.1      # gap between CPU lanes (mm)
GPU_GAP = 2.6  # slightly wider gap below GPU lane for async handoff copy bars

lanes = ['GPU', 'CPU 1', 'CPU 2', 'CPU 3', 'CPU 4']
ys = [0.0]
ys.append(ys[0] - LH - GPU_GAP)
for _ in range(3):
    ys.append(ys[-1] - LH - GAP)

# Schematic schedule (arbitrary time units):
# GPU processes levels 0..7; from level 3 onward, small children (< m) are copied
# asynchronously while the GPU moves on, and CPU threads start their subtrees once
# each copy finishes.
levels = [6.0, 5.5, 5.0, 4.4, 3.6, 2.7, 1.9, 1.3]
handoff_from = 3
copy_dur = 0.85
tasks_per_handoff = [
    [2.8, 2.2, 1.8],
    [3.4, 2.7, 2.2, 1.7],
    [3.0, 2.4, 1.9, 1.4],
    [2.3, 1.9, 1.5, 1.2],
    [1.8, 1.5, 1.2],
]

# Compute exact end time to scale nicely to LW.
gpu_blocks = []
handoffs = []
t = 0.0
for d, w in enumerate(levels):
    gpu_blocks.append((d, t, t + w - 0.28))
    t += w
    if d >= handoff_from:
        handoffs.append((t - 0.14, t - 0.14 + copy_dur))

free = [(0.0, i) for i in range(4)]
cpu_blocks = []
for (_, ready), ts in zip(handoffs, tasks_per_handoff):
    for w in ts:
        f, i = heapq.heappop(free)
        s = max(f, ready + 0.1)
        cpu_blocks.append((i, s, s + w - 0.22))
        heapq.heappush(free, (s + w, i))

end = max(max(b[2] for b in gpu_blocks), max(b[2] for b in cpu_blocks)) + 0.8
K = LW / end

o = []

# Lanes and labels
for i, label in enumerate(lanes):
    y = ys[i]
    o.append(rf'\fill[lane,rounded corners=0.6mm] ({X:.2f}mm,{y:.2f}mm) rectangle ++({LW:.2f}mm,{-LH:.2f}mm);')
    o.append(rf'\node[font=\sixpt,anchor=east,inner sep=0,text=ink] at ({X - 1.4:.2f}mm,{y - LH/2:.2f}mm) {{{label}}};')

# GPU level blocks
for d, a, b in gpu_blocks:
    w_mm = (b - a) * K
    o.append(rf'\fill[gpu,rounded corners=0.7mm] ({X + a*K:.2f}mm,{ys[0]:.2f}mm) rectangle ++({w_mm:.2f}mm,{-LH:.2f}mm);')
    lbl = f'level {d}' if d == 0 else f'{d}'
    o.append(rf'\node[font=\sixpt,text=white,inner sep=0] at ({X + (a+b)/2*K:.2f}mm,{ys[0] - LH/2:.2f}mm) {{{lbl}}};')

# Async handoff bars (between GPU and CPU 1)
yh = ys[0] - LH - GPU_GAP / 2
HH = 1.0
for a, b in handoffs:
    o.append(rf'\fill[xfer,rounded corners=0.35mm] ({X + a*K:.2f}mm,{yh + HH/2:.2f}mm) rectangle ++({(b-a)*K:.2f}mm,{-HH:.2f}mm);')

# CPU subtree blocks
for i, a, b in cpu_blocks:
    y = ys[i + 1]
    o.append(rf'\fill[cpu,rounded corners=0.7mm] ({X + a*K:.2f}mm,{y:.2f}mm) rectangle ++({(b-a)*K:.2f}mm,{-LH:.2f}mm);')

# Bottom row: time arrow + legend (matching task_parallel.py layout)
yb = ys[-1] - LH - 2.4
KW = 76.5
o.append(
    rf'\draw[-{{Latex[length=1.1mm]}},muted] ({X:.2f}mm,{yb:.2f}mm) -- ({X + LW - KW:.2f}mm,{yb:.2f}mm) '
    rf'node[pos=0,anchor=east,font=\scriptsize,inner sep=0.8mm,text=ink] {{time}};'
)

lx = X + LW - KW + 3.0
# Item 1: GPU levels
o.append(rf'\fill[gpu,rounded corners=0.3mm] ({lx:.2f}mm,{yb - 0.9:.2f}mm) rectangle ++(2.2mm,1.8mm);')
o.append(rf'\node[font=\legendfont,anchor=west,inner sep=0,text=ink] at ({lx + 2.8:.2f}mm,{yb:.2f}mm) {{GPU levels}};')
# Item 2: handoff copy
lx2 = lx + 19.5
o.append(rf'\fill[xfer,rounded corners=0.25mm] ({lx2:.2f}mm,{yb - 0.55:.2f}mm) rectangle ++(2.8mm,1.1mm);')
o.append(rf'\node[font=\legendfont,anchor=west,inner sep=0,text=ink] at ({lx2 + 3.4:.2f}mm,{yb:.2f}mm) {{handoff copy (nodes ${{<}}\,m$)}};')
# Item 3: CPU subtrees
lx3 = lx2 + 36.5
o.append(rf'\fill[cpu,rounded corners=0.3mm] ({lx3:.2f}mm,{yb - 0.9:.2f}mm) rectangle ++(2.2mm,1.8mm);')
o.append(rf'\node[font=\legendfont,anchor=west,inner sep=0,text=ink] at ({lx3 + 2.8:.2f}mm,{yb:.2f}mm) {{CPU subtrees}};')

tex = r'''\documentclass[border=1pt]{standalone}
\input{common}
\begin{document}\footnotesize
\begin{tikzpicture}
''' + '\n'.join(o) + r'''
\end{tikzpicture}
\end{document}'''

with tempfile.TemporaryDirectory() as tmp:
    with open(os.path.join(tmp, 'd.tex'), 'w') as f:
        f.write(tex)
    shutil.copy(os.path.join(HERE, 'common.tex'), tmp)
    r = subprocess.run(['pdflatex', '-interaction=nonstopmode', 'd.tex'], cwd=tmp, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stdout[-2000:])
    out = os.path.normpath(os.path.join(HERE, '..', '..', 'figs', 'diagram-small-nodes.pdf'))
    shutil.copy(os.path.join(tmp, 'd.pdf'), out)
print('wrote', out)
