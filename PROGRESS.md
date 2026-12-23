# PROGRESS

**Goal:** RL-ACRGNet v2 (`docs/OBJECTIVE.md`), done the `docs/WORKFLOW.md` way. Decisions, made and open: OBJECTIVE §8.

**State (2026-12-22 22:00 IST):** 68 tests pass (gate). Local commits on `main`, not pushed.
Kaggle (seed 0 done in 3 sessions, X41; session 3's 5 variants sit on another SFT):
- Done (X42): part4 (seed 0's last 5 from session 1's SFT, 7.4 h), so all 17 share one SFT; ext_medgemma scored
  (part3-ext); comparison.md rebuilt from part4 + `ext:` part3-ext, no session labels. R2GenCMN's 590 reports done (v3, 140 s).
- Seeds (X43): seeds-a, -b done (seed 1's first 13 variants; `runs/kaggle-seeds-{a,b}/`, table rebuilt from -b).
  seeds-c done (privileged, g2: 15 of seed 1's 17; `runs/kaggle-seeds-c/`, table rebuilt from -c). Running on the
  second account from seeds-c's output uploaded as `sumitjhaa/chexreport-v2-seeds-c-out`: seeds-d, -e (14 variants,
  ~12:00 12-23); then seed 2's last 5.
  First account: `KAGGLE_USER=sumitjha57 KAGGLE_API_TOKEN=~/.kaggle/access_token2057`; second: `KAGGLE_USER=sumitjhaa`.
  Kaggle refuses a 3rd GPU session per account.
IITGN cluster (SLURM, V100/P100): IU canary job 290037 ran 2026-12-21 on a V100, ~2.7x a T4; last cell failed
  (matplotlib), rows saved in `~/CheXReport/runs/canary-iu` (X38). Failsafe built and tested (X39, commit 6bd1427):
  `hpc_check.py pre --fix` on the login node before every `sbatch`; `docs/hpc/FAILSAFE.md`. FORA and CheXpert Plus
  data checked (X37, X39). FORA + CheXpert Plus canaries: 290992 failed at launch
  after the GPU nodes' reboot; resubmitted as 293127, running since 12-22 13:01 on gpu03, FORA done 12-23 00:27
  (`runs/hpc-canary-fora/`), CheXpert Plus done 12-23 11:36 (`runs/hpc-canary-chexpert_plus/`), 17 of 18 rows, abnormal_s0 skipped by the time budget (X40); GPU free. Submit with `hpc_submit.sh` from now on (launch guard, X44). Seed 0 complete (3 sessions), table in docs/reports/comparison.md (X41): 2-25 distinct reports; SFT does
  not reproduce across sessions. H3 waits for a talk with Yogesh sir (TODO §2).
  Plan, roadmap, log: `docs/hpc/`.
GPU quota: 13.02 h left before session 2's ~12. Refresh 2026-12-19 00:00 UTC. Two GPU sessions at most at once.
**Until the full run's 3 sessions finish, notebook changes stay additive and off by default.**

**Next:** `docs/TODO.md` holds every open item: runs in progress with their commands, what needs the user, code not
built, checks owed. Tick items there as they finish. `docs/METHOD_LOG.md` has a picture per method (C39 draws
`figures/m*.svg`) and a text sketch per failure.

**Where things are recorded:** `docs/EXPERIMENTS.md` (X01–X41), `docs/TODO.md`, `docs/reports/`, `docs/METHOD_LOG.md` (M0–M31, F1–F12).
