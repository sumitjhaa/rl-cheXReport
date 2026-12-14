# PROGRESS

**Goal:** RL-ACRGNet v2 (`OBJECTIVE.md`), done the `WORKFLOW.md` way. Decisions, made and open: OBJECTIVE §8.

**State (2026-12-14):** the engine (`smallrl/`) is built and tested: `STAGE=checks` 6 PASS; pytest 52 pass and
11 errors, all from `keras` missing for the MultiFusionNet tests. v1 is reproduced (`papers/3-rl-acrgnet.md` §11).
No v2 runs yet. Merged into main and pushed on 2026-12-14, except `OBJECTIVE.md` (local until decided).

**Done 2026-12-14**
- Literature rounds 10–14 and 18: 713 numbered cards (R001–R713) in LITERATURE.md; maths in METHODS.md.
- Rounds 12–14 (2026-12-14): 58 new cards R646–R703 from the arXiv API (RL, report generation, medical, CNNs,
  evaluation, efficiency, and quantized against full-precision training). Section A of LITERATURE.md is the newest
  work as one line per paper; section B is the measured gap table.
- Quantized and non-quantized routes: Part 4 opens with a table of eleven routes (full fine-tune, LoRA, QLoRA,
  layer streaming, binary adapters, GPTQ, AWQ, SmoothQuant, LLM.int8(), FP8, FP4 and mixed-precision KV), with the
  card that covers each.
- The `knowledge/` folder was removed: its notes repeated the cards without the numbers. Section A and the parts
  of LITERATURE.md now hold that content.
- Card repairs: 16 cards rewritten (7 that named the wrong paper, 9 that were fragments or empty), 30 cards given
  a link, R624 and R625 marked as bad IDs.
- Rounds 15–17 (2026-12-14): all 220 one-line cards were rebuilt from their arXiv abstracts, and every card was
  screened for a number, a caveat, a setup line and a technical line. Now, of 703 cards: 567 carry a number,
  604 a Watch line, 309 a Setup line (datasets, models, sizes) and 120 a Technical line (what the method does).
  0 are one-line notes. Several weak sentences were added and then removed, so the counts fell from a first peak
  of 600; every remaining line was screened for a real comparison.
- Fragments and LaTeX cleaned (2026-12-14): the last 14 short What lines were rewritten (R174, R184, R216, R228,
  R229, R231, R233, R236, R239, R243, R349, R356, R413, R452); no card is a fragment now. Backslash LaTeX left in
  some Result lines was cleaned, and eight damaged lines were repaired by hand (R215 among them).
- Round 18 (2026-12-14): ten new cards R704–R713 from a fresh arXiv search, in Part 6 with one line each in
  section A. 21 result lines were checked against the paper's table markup and now say "table checked"; 16 say the
  number is not in a table.
- Number gap closed (2026-12-14): 613 cards quote a number. The full text of 106 arXiv papers was opened for the
  cards without one; 37 gave a usable result sentence (marked "paper text, 2026-12-14"). The other 100 say in the
  card why they have none (no score in the text, or no abstract or full text). Nothing was invented.
- Links (2026-12-14): 23 cards that had no link now have one (arXiv, Crossref, CVF, NeurIPS, ICLR, ACM, OpenReview),
  each matched on the paper title and opened once. 16 still have none: 14 say why in the card, and R624/R625 are
  known bad IDs.
- Provenance is on every card, one line only: "Round 15", "16" or "17" means abstract only, not read in full.
- OBJECTIVE, WORKFLOW, GLOSSARY §8; the authors' notebook reviewed (`papers/private/`, local only).
- Repo flattened: one file per subject; code files numbered C01–C27 (README). Moves: WORKFLOW §8.

**Next**
1. Fix the reward mixing before any E17 run: batch-normalise in `rewards.mix` and skip the group-std
   division after a multi-term mix (METHODS §12; DARA currently equals GDPO). Add a check.
2. Read the T4 probe (`smallrl-probe-t4`; last checked 2026-12-09): set `PRECISION` and the decoder.
3. Ladder L0 and L2 (WORKFLOW §3), then L3 with the random-reward control.
4. Code E24 (value head with PAC's soft-target loss, METHODS §3.3), E26, E34, each with a check.

**Open (besides OBJECTIVE §8):** publish `OBJECTIVE.md`? Its §2 names the editor's and reviewers' concerns.
