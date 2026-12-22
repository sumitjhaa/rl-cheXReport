# IITGN HPC: roadmap

What I run on the IITGN cluster, in order, with the GPU-hours each takes and when it should finish. How: [PLAN.md](PLAN.md).
Steps taken: [LOG.md](LOG.md). The whole project's ETA stays in `docs/TODO.md` §0, which points here for these rows.

Updated 2026-12-21 17:55 IST. Times in IST. Estimates until the run named has finished.

## 1. Hours mapping

All the measured numbers are Kaggle T4 hours. The cluster numbers are guesses until the canary measures them.

| Unit | T4 (measured) | V100 32 GB | P100 16 GB | Source |
| --- | --- | --- | --- | --- |
| One variant | ~1.5 h | ~0.75 h? | ~1.2-1.5 h? | X19 (session 1) |
| SFT + teacher, once per seed | ~2.8 h | ~1.4 h? | ~2.5 h? | session 3 (TODO §0) |
| One seed, 17 variants | ~27 h | ~14 h? | ~22-27 h? | X19, X33 |

How the guesses were made: the V100 has about twice a T4's fp16 tensor throughput and nearly three times its memory
bandwidth, so I assume about 2× (unconfirmed). The P100 has no tensor cores, so I assume a T4's speed or a little
better (unconfirmed). The canary replaces the "?" with measured numbers.

Real time = queue wait + GPU-hours. The queue wait is unknown (PLAN §5).

## 2. Runs, in order

| # | Run | GPU-hours (V100 guess) | Depends on | ETA |
| --- | --- | --- | --- | --- |
| H2 | Canary, `RUN=canary`: GPU, driver, timing of one variant (X38) | ~1 | **done** 2026-12-21, job 290037 on a V100: 1.00 h; an RL row 1.0-1.3 min (2.9-3.3 on a T4); peak 7.5 GB; last cell failed (matplotlib), every row saved (X38). Failsafe since: `docs/hpc/FAILSAFE.md` (X39) | done |
| H2b | Canaries on FORA and CheXpert Plus, `RUN=canary MAX_STUDIES=2000`, `DATA=annotation` (PLAN §5): seconds and GB a study, memory, report length | ~5-8 each? (guess) | H2 (passed); the annotation CSVs (X37), checked by `hpc_check.py` (X39) | **running**: job 293127 since 2026-12-22 13:01 on gpu03; FORA done 12-23 00:27 (11.4 h, X40), CheXpert Plus ~12:30 (290992 failed at launch, X40); submit with `hpc_submit.sh` from now on (X44) |
| H2c | Decide the full scale with Yogesh sir: FORA studies, `MAX_NEW`, the RL subset, test sets | 0 | H2b's numbers | after H2b |
| H3 | Seeds 1 and 2, all 17 variants (`SEEDS=1,2`), one job, resumed if stopped | ~20-28 (54 on a T4; the canary's RL rows ran 2.7x faster) | H2 (passed) | **moved to Kaggle** 2026-12-22 (X43): the cluster's GPUs down |
| H4 | R2GenCMN baseline, if Kaggle has not run it by then (X34) | ~1-2? | H2 | with H3's gaps |
| H5 | 10 seeds for the final two rows, sensitivity sweeps | ~17 (34 on a T4) | my seed decision (TODO §2) | ~2026-12-22 + queue |
| H6 | MIMIC-CXR: the minimum plan / the full plan | ~63 / ~150 (125 / 300 on a T4) | PhysioNet credentialing, data on the cluster | 2027-01 or later |

H3 on the cluster replaces "seeds 1 and 2 on Kaggle, 2027-01-03 to 01-04" in TODO §0: about two weeks sooner, and
Kaggle's weekly quota goes to the baselines instead.

## 3. Done

| # | Run | GPU-hours | Finished | Record |
| --- | --- | --- | --- | --- |
| H1 | Setup: env, torch 2.14.1+cu126, pins, IU X-Ray (PLAN §3) | 0 | 2026-12-16 22:21 | LOG.md |
