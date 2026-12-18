# Paper Style Sheet

Working note for `short-paper/main.tex` (per `paper-writing` skill §2). Do not `\input` this file or copy it into `.tex` comments.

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
- Keep subject--verb agency and comparisons strictly literal: attribute actions to the right actor (implementations *store* data; optimizations *require storing* it), compare only like-for-like categories, and verify generalizations (e.g., "most existing libraries") against the figures and tables.
- Keep verbs, objects, and domain words explicit in context: name what an action operates on and why (scan *sorted attributes* or *thresholds*, never *nodes* or *children*; use *split search* when bare *scanning* would be unclear). Never overload a core domain word with a second meaning (*split* = tree split, not dividing work; *partition* = routing a node's samples to children, not cluster data placement; *gain* = split criterion gain, not speedup). Ensure every shorthand term (e.g., *blocks*, *tiles*, *exact ties*, *sorted order*) is explicitly defined on first use and remains defined if earlier sections are edited.
- Never write "exact CART" or "exact trees": there is no "exact CART", and our implementations perform classical top-down CART induction. "Exact split search" (every candidate threshold evaluated, unlike histogram binning) is fine, and so are "exact" uses such as "exact split-score ties". Do not add "without binning" next to "classical top-down CART induction".
- Keep sentences short and readable: generally at most two rendered lines in `llncs` (~24 words / ~145 characters), verified with `pdftotext` after building.

## Chosen Terminology (One Term per Concept)
| Concept | Chosen term | Avoid |
|---|---|---|
| Dataset row | sample | record, row, instance |
| Dataset column | attribute | feature, column |
| Tree creation | build / induce ("tree induction", "tree building") | grow |
| Node work | process | — |
| Our code | implementation(s) (macros: `\ImplSerialBase`, `\ImplSerial`, `\ImplParallel`, `\ImplGpu`) | tool(s) |
| External code | existing libraries | tools |
| CPU architecture | multicore CPU(s) | multicore processor(s) |
| Device / host RAM | GPU memory / host memory | VRAM |
| Machine in experiments | server | cluster node / node (reserved for tree nodes) |
| Depth cap | maximum depth | depth limit |
| Split finding | split search ("exact split search" is fine) | "exact CART", "exact trees" |
| Core induction family | classical top-down (decision) tree induction | greedy top-down induction |
| Threshold pair wording | adjacent distinct values | consecutive distinct values |
| Runtime metric | training time | runtime |
| Startup overhead | fixed setup cost | overhead (for fixed GPU setup) |
| Sorted attribute pass | scan / scanning (on attributes or thresholds, never nodes) | sweep / sweeping, "sorted scan", "scan nodes/children" |
| Dividing work across threads/workers | divide / distribute | split (reserved for tree splits), partition (reserved for node samples) |
| Runtime improvement | speedup | gain (reserved for information/split gain) |

## Scope & Narrative Framing
- Scope: CART only (no C4.5), four implementations (`Serial Baseline`, `Serial Optimized`, `Parallel CPU`, `Parallel GPU` — no hybrid mode), no profiling breakdowns, no CHESS dataset, no energy measurements, servers `epyc` and `hopper` only (described in prose without a hardware table), external comparison with scikit-learn (accuracy on all five datasets; training time on all datasets; peak memory on MNIST8M) and the GPU libraries cuML and XGBoost (accuracy on all five datasets; training-time columns pending a rerun of the missing datasets).
- Main message: fast multicore CPU and GPU implementations of classical top-down CART decision tree induction, using the GPU when data fits in GPU memory and the CPU otherwise.
- Section 3 contains no measured numbers, dataset names, or unexplained tuning constants.
- Target length: approximately 8 pages.
