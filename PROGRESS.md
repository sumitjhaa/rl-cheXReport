# PROGRESS

**Goal:** RL-ACRGNet v2 (`docs/OBJECTIVE.md`), done the `docs/WORKFLOW.md` way. Decisions, made and open: OBJECTIVE §8.

**State (2026-12-23 16:05 IST):** 69 tests pass (`PYTHON=~/miniforge3/envs/chexrepro/bin/python bash gate.sh`).
Local commits on `main`, not pushed.
- IU X-Ray seeds (X43): seeds 0 and 1 complete; seed 2 at 13 of 17. `sumitjhaa/seeds-f` (Kaggle, second account,
  from seeds-d's output) runs value_sentence, distill_only, privileged, g2, ~20:30 12-23; then rerun
  `scripts/seed_summary.py docs/reports/seeds-summary.md runs/kaggle-full-part4/v2/results.json
  runs/kaggle-seeds-{d,e,f}/v2/results.json`, file the report, rebuild comparison.md.
- Findings 12-23: SFT's IU score (0.176) is a CheXbert trap on IU's masked sentence "The heart and lungs have XXXX
  XXXX in the interval." (read as cardiomegaly; SFT writes it for 59% of studies) (X45). On abnormal studies `sum`,
  `rft`, `value_sentence` beat dapo by ~+0.06 (headline columns in seeds-summary.md).
- Notebook 12-23 (all off by default): `CLEAN_XXXX`, E19 `findings` reward + variant, per-variant `rewards`,
  `MAX_EVAL`. `hpc_check.py`: every image looked up, MAX_EVAL caps, resume refused when a new setting is on.
- Cluster (one GPU per user, so in order): 296452 canary-chexpert_plus abnormal_s0 (running, ~16:30); X45 IU
  CLEAN_XXXX=1 (296457) then =0 (296459), P100, ~7 h each; X46 FORA 30k train / 2k test (296462), ~18 h.
  Watchers: `scripts/hpc_watch.sh <job> runs/slurm-<name>-<job>.out` (exits on each report: re-arm).
- Kaggle: first account `KAGGLE_USER=sumitjha57 KAGGLE_API_TOKEN=~/.kaggle/access_token2057` (~1.5 h left);
  second `KAGGLE_USER=sumitjhaa KAGGLE_API_TOKEN=~/.kaggle/access_token`. CLI `~/.venvs/kaggle/bin/kaggle`.
  Reset Sat 2026-12-26 05:30.

**Next:** when X45 lands: does CLEAN_XXXX lift SFT and the RL rows? If so, seeds 1-2 of the clean arm on Kaggle
after the reset. Code not built yet (TODO §3): E54 numbers script (overdue), E29 refill, E31.
`docs/TODO.md` holds every open item.

**Where things are recorded:** `docs/EXPERIMENTS.md` (X01–X46), `docs/TODO.md`, `docs/reports/`,
`docs/hpc/LOG.md`, `docs/METHOD_LOG.md` (M0–M31, F1–F12). Project guide PDF: `docs/guide/build.py`.
