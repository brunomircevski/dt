#!/usr/bin/env python3
"""Render proposed text changes as a side-by-side HTML page with word-level highlights.

Usage: python3 -I side_by_side.py changes.json out.html

changes.json:
{
  "title": "Main paper <- short paper: proposed changes",
  "subtitle": "Changes 1-16 are in the main paper ...",       (optional)
  "changes": [
    {"id": "1", "where": "Main · Introduction ¶2", "item": "Item 4",   (item optional)
     "current": "old text ...", "proposed": "new text ...",
     "note": "why / anything beyond the request"}                     (note optional)
  ]
}

The page uses T3 Code theme variables (with fallbacks), so it works with html_preview/html_render
and as a standalone file. Left column: current text, removed words struck through in red.
Right column: proposed text, added words highlighted in green.
"""
import difflib
import html
import json
import re
import sys

CSS = """
:root{--sbs-del:color-mix(in srgb,var(--destructive,#c0392b) 18%,transparent);
--sbs-ins:color-mix(in srgb,var(--success,#1e8449) 20%,transparent)}
main{padding:0}
h1{font-size:18px;margin:0 0 4px}
.sub{color:var(--muted-foreground,#666);margin:0 0 16px;font-size:13.5px}
.card{background:var(--card,transparent);border:1px solid var(--border,#ddd);border-radius:var(--radius,8px);padding:16px;margin:0 0 12px}
header{display:flex;gap:10px;align-items:baseline;flex-wrap:wrap;margin-bottom:10px}
.num{font-weight:700;color:var(--primary,#3a5ba0);font-variant-numeric:tabular-nums}
.where{font-weight:600}
.item{color:var(--muted-foreground,#666);font-size:12.5px}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:14px}
@media (max-width:560px){.cols{grid-template-columns:1fr}}
.lab{font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted-foreground,#666);margin-bottom:4px}
.col p{margin:0;font-family:Georgia,"Times New Roman",serif;font-size:14.5px;line-height:1.5}
del{background:var(--sbs-del);color:var(--destructive,#c0392b);text-decoration:line-through;border-radius:2px}
ins{background:var(--sbs-ins);color:var(--success,#1e8449);text-decoration:none;border-radius:2px}
.note{margin:10px 0 0;padding-top:8px;border-top:1px dashed var(--border,#ddd);color:var(--muted-foreground,#666);font-size:13px}
"""


def tokens(s):
    return re.findall(r"\s+|[^\s]+", s)


def word_diff(a, b):
    A, B = tokens(a), tokens(b)
    left, right = [], []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, A, B, autojunk=False).get_opcodes():
        x, y = html.escape("".join(A[i1:i2])), html.escape("".join(B[j1:j2]))
        if op == "equal":
            left.append(x)
            right.append(y)
            continue
        if x:
            left.append(f"<del>{x}</del>")
        if y:
            right.append(f"<ins>{y}</ins>")
    return "".join(left), "".join(right)


def card(c):
    left, right = word_diff(c["current"], c["proposed"])
    item = f'<span class="item">{html.escape(c["item"])}</span>' if c.get("item") else ""
    note = f'<p class="note">{html.escape(c["note"])}</p>' if c.get("note") else ""
    return (f'<section class="card"><header><span class="num">{html.escape(str(c["id"]))}</span>'
            f'<span class="where">{html.escape(c["where"])}</span>{item}</header>'
            f'<div class="cols"><div class="col"><div class="lab">Current</div><p>{left}</p></div>'
            f'<div class="col"><div class="lab">Proposed</div><p>{right}</p></div></div>{note}</section>')


def main():
    spec = json.load(open(sys.argv[1], encoding="utf-8"))
    sub = f'<p class="sub">{html.escape(spec["subtitle"])}</p>' if spec.get("subtitle") else ""
    doc = ('<!doctype html><html><head><meta charset="utf-8">'
           '<meta name="viewport" content="width=device-width,initial-scale=1">'
           f'<title>{html.escape(spec.get("title", "Proposed changes"))}</title><style>{CSS}</style></head>'
           f'<body><main><h1>{html.escape(spec.get("title", "Proposed changes"))}</h1>{sub}'
           + "".join(card(c) for c in spec["changes"]) + "</main></body></html>")
    open(sys.argv[2], "w", encoding="utf-8").write(doc)


if __name__ == "__main__":
    main()
