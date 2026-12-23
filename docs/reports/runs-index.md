# Runs on this Mac

Rebuilt by `scripts/runs_index.py` after every `scripts/fetch_results.sh` (the watchers call it). One row per `results.json` under `runs/` (git-ignored: the files stay on this Mac). Best: the trained row with the highest CheXbert-F1-micro-14; abnormal-only and per-seed comparisons: `scripts/seed_summary.py`.

| Folder | Where | Started | Commit | Run | Data | Rows (trained) | SFT F1-14 | Best trained row (F1-14) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `canary/v2` | Kaggle/local |  |  |  |  | 17 (12) | 0.534 | `dapo_s0` 0.538 |
| `canary2/v2` | Kaggle/local |  |  |  |  | 11 (6) | 0.538 | `dapo_s0` 0.538 |
| `canary3/v2` | Kaggle/local | 2026-12-15 03:11 | ff87755 | canary | iu ≤64 | 12 (6) | 0.538 | `dapo_s0` 0.538 |
| `full/v2` | Kaggle/local | 2026-12-15 05:37 | 09ea8e4 | full | iu | 11 (5) | 0.176 | `sum_s0` 0.589 |
| `full-part2/v2` | Kaggle/local | 2026-12-16 00:52 | b8f90ed | full | iu | 22 (12) | 0.176 | `sum_s0` 0.589 |
| `hpc-canary-chexpert_plus` | cluster | 2026-12-23 10:09 |  | canary | chexpert_plus ≤2000 | 23 (17) | 0.292 | `abnormal_s0` 0.333 |
| `hpc-canary-fora` | cluster | 2026-12-22 07:32 |  | canary | fora ≤2000 | 23 (17) | 0.388 | `vcrl_s0` 0.455 |
| `hpc-canary-iu` | cluster | 2026-12-21 05:17 |  | canary | iu ≤64 | 23 (17) | 0.534 | `value_s0` 0.554 |
| `hpc-iu-clean0` | cluster | 2026-12-23 17:18 |  | full | iu | 0 (0) | – | – |
| `hpc-iu-clean1` | cluster | 2026-12-23 10:50 |  | full | iu clean | 9 (4) | 0.576 | `findings_s0` 0.578 |
| `kaggle-canary-new/v2` | Kaggle | 2026-12-23 11:37 | b785ad5 | canary | iu ≤64 | 9 (4) | 0.538 | `sum_s0` 0.538 |
| `kaggle-full-part3/v2` | Kaggle | 2026-12-16 12:17 | e77e7bd | full | iu | 11 (5) | 0.578 | `distill_only_s0` 0.583 |
| `kaggle-full-part3-ext/v2` | Kaggle | 2026-12-21 18:43 | 6812713 | full | iu | 12 (5) | 0.578 | `distill_only_s0` 0.583 |
| `kaggle-full-part4/v2` | Kaggle | 2026-12-21 18:43 | 6812713 | full | iu | 27 (17) | 0.176 | `sum_s0` 0.589 |
| `kaggle-rl-acrgnet-r2gen` | Kaggle |  |  |  |  | 0 (0) | – | – |
| `kaggle-rl-acrgnet-reproduction` | Kaggle |  |  |  |  | 0 (0) | – | – |
| `kaggle-seeds-a/v2` | Kaggle | 2026-12-21 18:48 | f48df17 | full | iu | 29 (19) | 0.176 | `sum_s0` 0.589 |
| `kaggle-seeds-b/v2` | Kaggle | 2026-12-22 04:40 | 23513da | full | iu | 36 (25) | 0.176 | `sum_s0` 0.589 |
| `kaggle-seeds-c/v2` | Kaggle | 2026-12-22 13:56 | 9409cce | full | iu | 38 (27) | 0.176 | `sum_s0` 0.589 |
| `kaggle-seeds-d/v2` | Kaggle | 2026-12-22 20:16 | 4b83356 | full | iu | 46 (35) | 0.176 | `value_s2` 0.590 |
| `kaggle-seeds-e/v2` | Kaggle | 2026-12-22 20:15 | 4b83356 | full | iu | 45 (34) | 0.176 | `sum_s0` 0.589 |
| `kaggle-seeds-f/v2` | Kaggle | 2026-12-23 08:36 | 57cca93 | full | iu | 50 (39) | 0.176 | `value_s2` 0.590 |
| `kaggle-smallrl-m0-spike` | Kaggle |  |  |  |  | 0 (0) | – | – |
| `kaggle-smallrl-probe-t4` | Kaggle |  |  |  |  | 0 (0) | – | – |
| `probe-t4` | Kaggle/local |  |  |  |  | 0 (0) | – | – |
| `rl-acrgnet-r2gen` | Kaggle/local |  |  |  |  | 0 (0) | – | – |
