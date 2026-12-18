---
name: side-by-side
description: Show proposed text changes (paper, short paper, docs, any prose) as a side-by-side Current | Proposed comparison with word-level red/green highlights, before editing. Use whenever the user asks for a side-by-side comparison, asks to see changes before approving them, or when proposing several wording or number changes to paper/ or short-paper/.
---

# Side-by-side change review

When the user asks for a side-by-side comparison, or asks to approve changes before they are made, show **every** proposed change in this format, and edit no file until they approve.

## Format

One card per change, numbered 1..N, in document order (main paper first, then the short paper):

- **Header:** number, location (`Main · 5.2 Comparison with Existing Libraries`, `Short paper · Conclusion ¶1`), and which request item it comes from (`Item 11`, `Timing rule`, `New: found while checking`).
- **Two columns:** `Current` on the left (removed words in red, struck through) and `Proposed` on the right (added words in green). Use a word-level diff, not a whole-paragraph swap.
- **Enough context:** quote whole sentences, or the whole paragraph if it is rewritten. Use `…` to cut unchanged text at the edges.
- **Readable prose, not LaTeX:** macros by their printed name (`\ImplGpu{}` → GPU-Only), `$\times$` → ×, `--` → –, `\,\%` → %, and citations as `[n]` using the numbers from the built PDF.
- **Note line** under a card, only when needed: where a number comes from, why a value differs from the other paper, or anything beyond what the user asked for. Changes the user did not ask for get their own card labeled `New: found while checking`.
- **Subtitle:** say which cards touch which file, and list what is deliberately *not* changed (for example "abstract unchanged", or items waiting on a rerun).

## Before building the page

- Verify every number in the proposed text against the bench data (`bench/.../summary.csv`, `scaling.csv`, `report.csv`) and recompute ranges from the values the text cites (the text must match the tables).
- Draft the final wording, ready to paste: the user approves exactly what the card shows.

## Building and showing it

1. Write the changes as JSON in the scratchpad (schema in the docstring of `side_by_side.py`).
2. `python3 -I .claude/skills/side-by-side/side_by_side.py changes.json changes.html`
3. In T3 Code: `html_preview` with the HTML file path, then `html_render` (title "Proposed paper changes", height 2000). Elsewhere, publish or open the HTML file.
4. In the reply, list only what needs attention (deviations from the request, new findings, caveats) and ask which changes to apply.

## After approval

Apply exactly the approved wording (an exact-match replace script that fails if a string is not found once is safest). Reflow only if a sentence's meaning breaks, and say so. Then rebuild `paper/main.pdf` and/or `short-paper/main.pdf`.
