# PROGRESS

**Goal:** RL-ACRGNet v2 (`docs/OBJECTIVE.md`), done the `docs/WORKFLOW.md` way. Decisions, made and open: OBJECTIVE §8.

**State (2026-12-15):** the whole of v2 is one notebook, `smallrl/chexreport_v2.ipynb` (C28), the only file in
`smallrl/`. It runs end to end in smoke mode (tiny models, synthetic images, CPU/MPS), and `pytest scripts/` checks
its maths and loaders (44 tests). Documents are in `docs/`, helpers in `scripts/`, the split and BibTeX in `data/`.
`docs/OBJECTIVE.md` §9 explains every technique (what, why, how, W-questions); it is still local until decided.

**Done 2026-12-15**
- Reward mixing fixed (commit a1e7c6a): batch-normalised GDPO/DARA, no group-std division after it.
- One notebook: value head with PAC targets (E24), per-sentence credit (E26), reference in the group (E62),
  Clip-Cov (E60), on-policy distillation from Qwen3-1.7B (E61), value beam and best-of-n (E34, E35), findings
  probe (E12), dynamic sampling for every objective (E29), the RFT rival (E33), an annotation-file loader and a
  memmap cache for MIMIC-sized data, paired bootstrap, seed summary, curves, wording and failure analysis.
- Old engine removed (C01–C19, in git history at a1e7c6a); the watch script, split and tests came back as
  `scripts/` and `data/` files (C29–C33). `refs.bib` → `data/`; root documents → `docs/`.
- LITERATURE Part 7: R714–R720 (on-policy distillation); LUFFY, Clip-Cov, REINFORCE++ marked as used in v2.

**Next**
1. Kaggle canary: `python scripts/kaggle_push.py canary` (~40 min on a T4); check memory, time, finite losses.
2. Full IU-Xray run: `python scripts/kaggle_push.py full` (~7–8 h): every variant, one seed; then seeds 1–2 for
   the best rows.
3. Read the results against OBJECTIVE §9; decide which variants go to MIMIC-CXR (approved hardware only).

**Open (besides OBJECTIVE §8):** commit `docs/OBJECTIVE.md`? Its §2 names the editor's and reviewers' concerns.
