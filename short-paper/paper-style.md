# Paper Style Sheet

Working note for `short-paper/main.tex` and `short-paper/sections/*.tex` (per `paper-writing` skill §2). Do not `\input` this file or copy it into `.tex` comments.

## Template & Formatting
- Document class: `llncs` (`\documentclass[runningheads]{llncs}`), bibliography style `splncs04`. Never adjust margins, font sizes, or `\vspace` to meet page limits.
- `.tex` layout: one line per paragraph, `\item`, `\caption`, and `\plan{...}` (no hard line wrapping).
- Quotes: US style (` ``quotes'' `) with periods and commas inside closing quotes.
- Punctuation: US English spelling; serial comma ("CPUs, GPUs, and FPGAs"); "e.g.," and "i.e.," with comma; en-dash (`--`) for numeric ranges (`4.5--32`) and compound modifiers (`CPU--GPU`, `host--device`).
- Cross-references: `Section~\ref{...}`, `Table~\ref{...}`, `Figure~\ref{...}` at the start of a sentence and `Fig.~\ref{...}` mid-sentence (Springer `llncs` convention).
- Citations: `~\cite{...}` with non-breaking space; name the work, not only its authors or citation number.
- Numbers: spell out one to ten in prose except depths, parameter values, measurements, and units (`\,\%`, `\,GiB`, `\,s`, `$\times$`).

## Voice & Tense
- Pronoun: `"we"` everywhere.
- Tense: present tense for paper narrative, methods, results, and conclusion; past tense where historically appropriate (e.g., "Fayyad and Irani showed").
- Active voice for author actions ("we evaluate", "we subsample"); concise passive is fine for algorithm/system behavior.
- Plain, direct language; no colloquialisms ("cheap", "blew up") and no empty hype words ("novel", "powerful", "delve", "seamlessly").
- Keep subject--verb agency and comparisons strictly literal: attribute actions to the right actor (implementations *store* data; optimizations *require storing* it), compare only like-for-like categories, and verify generalizations against the figures and tables.
- Keep sentences short and readable: generally at most two rendered lines in `llncs` (~24 words / ~145 characters), verified with `pdftotext` after building.

## Chosen Terminology (One Term per Concept)
| Concept | Chosen term | Avoid |
|---|---|---|
| Dataset row | sample | record, row, instance |
| Dataset column | attribute | feature, column |
| Tree creation | build / induce ("tree induction", "tree building") | grow |
| Node work | process | — |
| Our code | implementation(s) (macros: `\ImplSerial`, `\ImplParallel`, `\ImplGpu`) | tool(s) |
| External code | existing libraries | tools |
| CPU architecture | multicore CPU(s) | multicore processor(s) |
| Device / host RAM | GPU memory / host memory | VRAM |
| Machine in experiments | server | cluster node / node (reserved for tree nodes) |
| Depth cap | maximum depth | depth limit |
| Split finding | split search ("exact" used sparingly) | — |
| Core induction family | classical top-down (decision) tree induction | greedy top-down induction |
| Threshold pair wording | adjacent distinct values | consecutive distinct values |
| Runtime metric | training time | runtime |
| Startup overhead | fixed setup cost | overhead (for fixed GPU setup) |
| Sorted attribute pass | scan / scanning | sweep / sweeping |

## Scope & Narrative Framing
- Scope: CART only (no C4.5), three implementations (`Serial`, `Parallel CPU`, `Parallel GPU` — no unoptimized serial baseline and no hybrid mode), no profiling breakdowns, no CHESS dataset, no energy measurements, servers `epyc` and `hopper` only (described in prose without a hardware table), external comparison with scikit-learn only (accuracy on all five datasets; training time and peak memory on MNIST8M).
- Main message: fast multicore CPU and GPU implementations of classical top-down CART decision tree induction, using the GPU when data fits in GPU memory and the CPU otherwise.
- Section 3 contains no measured numbers, dataset names, or unexplained tuning constants.
- Target length: approximately 8 pages.
