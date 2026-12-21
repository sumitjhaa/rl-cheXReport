# To do

Everything still to do, in one list (2026-12-15). One line per item, with a pointer to the details: E## is a row of
OBJECTIVE's experiment table (its priority: Must, Should or Could), X## an entry of EXPERIMENTS, M## of METHOD_LOG.
When an item is done, record the result where the pointer says and delete the item.

## 0. ETA

Updated 2026-12-22 00:15 IST (cluster GPUs down since 2026-12-21 20:08; three Kaggle runs started, X42). Times in IST; estimates until the run named has finished. Kaggle gives
about 30 GPU-hours a week, reset on Saturdays at 05:30 IST; two GPU sessions at once.

| What | Expected | Depends on |
| --- | --- | --- |
| Seed 0's 5 variants again from session 1's SFT, `sumitjha57/chexreport-v2-full-part4` (X42) | 2026-12-22 ~08:00 | started 00:08; ~1.5 h a variant |
| MedGemma scored as `ext_medgemma`, `sumitjhaa/chexreport-v2-full-part3-ext` (X42) | 2026-12-22 ~01:30 | started 00:11; scoring only |
| R2GenCMN 16-study timing, `sumitjha57/baselines-r2gencmn` v2 (X42); then its test set | timing ~01:00; test set after it | its environment build (uv) |
| R2GenCMN on a T4 (X34) | 2026-12-19, ~07:00 | the quota reset at 05:30; its T4 speed (75 min a batch on a CPU) |
| Final code (the E54 numbers script, fixes from session 1) | 2026-12-20 | seed 0's results |
| FORA and CheXpert Plus canaries, **job 290992**, one job: FORA then CheXpert Plus (ROADMAP H2b, X40) | start: unknown, no GPU node has responded since 2026-12-21 20:08 (no maintenance announced; SLURM's estimate before that: 2026-12-23 01:43); results ~10-16 h after it starts (on a V100, my guess) | the admins bringing gpu01-06 back (gpu03 down since 12-08), then the GPU queue |
| Seeds 1 and 2 on the IITGN cluster (~54 T4-hours, ~20-28 V100-hours; `docs/hpc/ROADMAP.md` H3) | after the canaries (one GPU job at a time), then ~1-1.5 days | seed 0 writes 2-25 distinct reports for 590 test studies (X40): talk to Yogesh sir before two more seeds of it |
| 10 seeds for the final two rows, sensitivity sweeps (~34 GPU-hours) | ~2027-01-10 | my seed decision (§2) |

## 1. Runs in progress (as each one ends)

- [ ] **R2GenCMN on a T4** (the 16-study timing is running, X42), after the reset, beside MedGemma (X34: 75 min a batch on a CPU, ~46 h for the test set):
      first `LIMIT=16` to time it, then the test set: `python3 scripts/kaggle_push.py script reproduce/baselines.py
      baselines-r2gencmn SPLIT_JSON=@data/iu_r2gen_split.json ONLY=r2gencmn`.
- [ ] **Score MedGemma's reports** (`sumitjhaa/baselines-medgemma`, COMPLETE on the full test set, 2026-12-16) as an
      `ext_` row of the comparison table: session 3 ran without `EXTERNAL`, so no session scored them yet. Running: X42.

## 2. Needs me

- [ ] Start PhysioNet credentialing for MIMIC-CXR (reports) and MIMIC-CXR-JPG (images), with Yogesh sir as my
      reference (E2, OBJECTIVE §8.1, DATASETS.md). Free, but credentialed rather than open: a course, a reference,
      an approval and a signed data use agreement per person. The data stays on institutional hardware.
- [ ] Ask Yogesh sir for compute. Estimates of 2026-12-15 (session 1 confirmed ~1.5 h a variant, X19): the rest of the IU X-Ray
      plan ~86 T4-hours (about 22 on an A100); MIMIC-CXR ~125 T4-hours for the minimum (SFT, continued SFT, random
      control, DAPO and the best two rows, 3 seeds) or ~300 for the full plan; a GPU with 16 GB or more; ~0.7 TB of
      disk for MIMIC; an account with internet access.
- [ ] Talk to Yogesh sir about seed 0 (X41, `docs/reports/comparison.md`) before seeds 1 and 2: every variant writes
      2-25 distinct reports for 590 test studies, label F1 at the always-the-most-common-report floor; and SFT does
      not reproduce across sessions (same seed: CheXbert example F1 0.16 vs 0.56), so session 3's 5 variants start
      from another SFT than the other 12. Those 5 are running again from session 1's SFT (X42); still to
      decide: give every later seed that one SFT, or count SFT in each seed's spread.
- [ ] Decide which rows get seeds 1 and 2, and the two rows for 10 seeds (OBJECTIVE §8.5, WORKFLOW §3).
- [ ] Decide the target journal (OBJECTIVE §8.6).
- [ ] Decide on the external test: email ReXrank, or CheXpert Plus (E53, OBJECTIVE §8.2).
- [ ] Decide on a PRISMA 2020 systematic review as a separate paper (OBJECTIVE §8.3).
- [ ] Decide whether to build the four Should items in §3.
- [ ] Get the full text of LHR-RFL (IEEE TMI 2025) and FiR-rad (IEEE TMI 2026) through my university library,
      to quote their IU X-Ray rows (`data/quoted_iu_xray.json`; they were not readable here).

## 3. Code not built

**Must**
- [ ] E54: a script that fills every number in the paper's text from the run records (the LaTeX tables and the
      curves are already written by the notebook).
- [ ] E29, the optional part: refill the groups skipped for equal rewards (the skip exists).

**Should**
- [ ] E8: v1's LSTM writer on RAD-DINO features (a switch in `reproduce/rl_acrgnet.py`), to separate the encoder's
      gain from the writer's.
- [ ] E16: an image–report agreement reward from a frozen, pretrained chest X-ray image–text model.
- [ ] E33: the DPO and KTO rivals (RFT exists).
- [ ] E43: RadSEM as the headline clinical metric, outside the reward; GREEN or CRIMSON if a bigger GPU than a T4
      is available.

**Could** (optional)
- [ ] E5: drop training studies whose report and labels disagree on a critical finding.
- [ ] E18: a severity weight per finding.
- [ ] E19: a three-way evidence term: found, missed, invented.
- [ ] E25: two to four small value heads; mask the advantage where they disagree.
- [ ] E27: weight each token by how much it depends on the image.
- [ ] E28: weight clinically important tokens.
- [ ] E31: when a whole group scores zero, a small DPO step toward the reference report.
- [ ] E36: contrastive decoding (CCD) or against a weaker pass.
- [ ] E37: section forcing, findings before impression.
- [ ] E39: merge adapters or average checkpoints at the end.
- [ ] E40: a retention check, the worst drop on held-out text.
- [ ] E41: lighter RL if a T4 runs out of memory or time.
- [ ] E52: subgroup rows (sex, age band) and the share of unique reports.
- [ ] E53: an external test (ReXrank or CheXpert Plus); see §2.
- [ ] E59: lesion-aware token selection or detector regions.

**Only off Kaggle** (on Yogesh sir's machine; set `HOURS` above Kaggle's 11.5 there)
- [ ] MIMIC-CXR: a smoke run on a slice (`MAX_STUDIES`) once access comes; the loader exists but has never run at
      that size.

## 4. Checks owed before writing the results

- [ ] A wide novelty search for value-guided decoding (E24, E34); one more search found none (X25).
- [ ] Re-read the ReXrank rows (the IU X-Ray rows were re-read in X25).
- [ ] Read in full the cards LITERATURE §B lists.
- [ ] Re-run X03's count with a saved script before citing it.
- [ ] Leakage: Qwen3-0.6B's perplexity on test against training reports (OBJECTIVE's risk table); whether
      CheXagent-2-3b saw IU X-Ray, which its card does not say (X25).

## 5. Paper

- [ ] E56: drop the Grad-CAM region tags (IU X-Ray has no boxes to test them against).
- [ ] E57: the introduction: the task, then v1's three limits.
- [ ] Compare clinical F1 only with papers that define it as I do: my 14-label micro-F1 counts No Finding (X13); the
      comparison table prints the 5-label F1 and the abnormal studies beside it (X31).
- [ ] Every number from the E54 script; nothing typed by hand.
