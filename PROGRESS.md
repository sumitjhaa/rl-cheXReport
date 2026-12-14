# PROGRESS

**Goal:** RL-ACRGNet v2 (`OBJECTIVE.md`), done the `WORKFLOW.md` way. Decisions, made and open: OBJECTIVE §8.

**State (2026-12-14):** the engine (`smallrl/`) is built and tested: `STAGE=checks` 6 PASS; pytest 52 pass and
11 errors, all from `keras` missing for the MultiFusionNet tests. v1 is reproduced (`papers/3-rl-acrgnet.md` §11).
No v2 runs yet. Merged into main and pushed on 2026-12-14, except `OBJECTIVE.md` (local until decided).

**Done 2026-12-14**
- Literature rounds 10–11: 645 numbered cards (R001–R645) in LITERATURE.md; maths in METHODS.md.
- OBJECTIVE, WORKFLOW, GLOSSARY §8; the authors' notebook reviewed (`papers/private/`, local only).
- Repo flattened: one file per subject; code files numbered C01–C27 (README). Moves: WORKFLOW §8.

**Next**
1. Fix the reward mixing before any E17 run: batch-normalise in `rewards.mix` and skip the group-std
   division after a multi-term mix (METHODS §12; DARA currently equals GDPO). Add a check.
2. Read the T4 probe (`smallrl-probe-t4`; last checked 2026-12-09): set `PRECISION` and the decoder.
3. Ladder L0 and L2 (WORKFLOW §3), then L3 with the random-reward control.
4. Code E24 (value head with PAC's soft-target loss, METHODS §3.3), E26, E34, each with a check.

**Open (besides OBJECTIVE §8):** publish `OBJECTIVE.md`? Its §2 names the editor's and reviewers' concerns.
