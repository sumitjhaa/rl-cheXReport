# Every experiment so far, and how they compare

Status at 2026-12-23 16:45 IST. Built from `docs/EXPERIMENTS.md` (X01–X47), `docs/reports/seeds-summary.md` and the
run files listed in `docs/reports/runs-index.md`. Scores are CheXbert-F1-micro-14 (14 findings, a corpus score)
unless named: **micro-5** = the 5 main findings; **abnormal F1** = per-study CheXbert F1 on the 171 IU test studies
with a pathology, where "always normal" scores 0.

## 1. All experiments

| X | Date | Experiment | Where | Outcome | Verdict / lesson |
| --- | --- | --- | --- | --- | --- |
| X01 | 12-08 | v1 (RL-ACRGNet) reproduced | Kaggle T4 | BLEU-4 0.129 / 0.147 / 0.172 vs paper 0.276; RL lowered CIDEr 0.289 → 0.236 | v1's claims do not reproduce |
| X02 | 12-08 | Papers 1–2 (MultiFusionNet, CNN-O-ELMNet) | Mac | Code written, never run on data | Inconclusive; not needed by v2 |
| X03 | 12-09 | Decision-aware reward on IU X-Ray | Mac | ≤372 of 3,851 usable reports | Failed: too few; thesis moved to small-model RL |
| X04 | 12-08 | M0 spike: v1 pipeline on a T4 | Kaggle | fp16 NaN while sampling | Failed → fp16 probes (X07, X08) |
| X05 | 12-08 | Kaggle jobs queued for hours | Kaggle | P100 retired | Fixed: always ask for a T4 |
| X06 | 12-09 | Do the scorers score correctly? | Mac | Broke under transformers 5; pinned 4.57.6 | Works after the pin |
| X07 | 12-09 | fp16 headroom | Mac | No overflow seen | Inconclusive (Mac ≠ T4) |
| X08 | 12-09 | fp16 probe | Kaggle T4 | Qwen3-0.6B safe (peak 6,444); SmolLM2 overflows | Writer = Qwen3-0.6B in fp16 |
| X09 | 12-09 | v1 canary 1–2 | Kaggle | Out of memory | RadGraph base, not XL |
| X10 | 12-09–14 | v1 canary 3 | Kaggle | Ran, 7.9 h, mostly METEOR in bootstrap | Engine checks pass; eval made cheap |
| X11 | 12-14 | DARA check | Mac | DARA was GDPO in disguise | Bug fixed, test added |
| X12 | 12-14–15 | Local smoke runs | Mac | Whole notebook runs on CPU | The smoke test every change passes |
| X13 | 12-15 | Canary 1: every v2 row | Kaggle T4 | 64 min, no error, peak 8 GB | Pipeline works end to end |
| X14 | 12-15 | Literature vs code | Mac | 3 real code issues (GAE λ, checkpoint rule, seeing check) | Fixed |
| X15 | 12-15 | Canary 2: research variants | Kaggle T4 | g2 halves cost; privileged gap tiny | Works |
| X16 | 12-15 | Canary 3: literature methods | Kaggle T4 | 46 min, all tables written | Works |
| X17 | 12-15 | Probe not seeded | Mac | Reruns differed | Fixed |
| X18 | 12-15 | Run reports | Kaggle/Mac | Reports for every run | Works |
| X19 | 12-15 | **IU full, seed 0, session 1** | Kaggle T4 | SFT + teacher + 5 variants in 11.3 h | ~1.5 h a variant on a T4 |
| X20 | 12-15 | Comparison-table plumbing | Kaggle | Other methods scored by the notebook | Works; CheXbert blind to left/right |
| X21 | 12-15 | v1 on v2's split | Kaggle T4 | BLEU-4 0.113 / 0.127 / 0.162 | v1 baseline rows |
| X22–X23 | 12-15 | R2Gen, R2GenCMN baselines | Kaggle CPU | R2Gen 590 reports; R2GenCMN hung | R2Gen done |
| X24, X27 | 12-15 | CheXagent-2-3b | Kaggle T4 | 590 reports, 1.9 GPU-h | Baseline row |
| X25 | 12-15 | Leakage and novelty checks | web | RAD-DINO and CheXagent never saw IU X-Ray | Clean |
| X26, X28 | 12-15 | MedGemma 1.5 4B | Kaggle | Found as keras/medgemma; canary ran | Baseline possible |
| X29, X32 | 12-15 | GitHub CI | GitHub | SHA-256 repo broke checkout; then 2 tests failed | Fixed |
| X30–X31 | 12-15 | Where Kaggle mounts outputs | Kaggle | Two mount paths | Resume paths fixed |
| X33 | 12-16 | **IU full, seed 0, session 2** | Kaggle T4 | 7 more variants + 4 external rows | 12 of 17 |
| X34 | 12-16 | Baselines attempt 3 | Kaggle CPU | R2Gen repeatable; R2GenCMN 37× slower | R2GenCMN needs a GPU |
| X35 | 12-16 | IU full, seed 0, session 3 | Kaggle (2nd account) | Last 5 variants, but a new SFT | Not comparable (see X41) |
| X36 | 12-17–18 | FORA + CheXpert Plus images | Cluster | 302,772 + 59,441 images, shrunk to 52 GB | Data ready |
| X37 | 12-18 | Annotation CSVs | Cluster | Loader-ready CSVs | Works |
| X38 | 12-18 | Cluster canary, IU X-Ray | Cluster V100 | Kernel start timeout on slow disk | Fixed (timeout 1800 s) |
| X39 | 12-21 | Cluster failsafe | Cluster | Checks, retry, requeue, watchdog all pass | Works |
| X40 | 12-21–23 | **FORA + CheXpert Plus canaries** | Cluster V100 | 18/18 rows each; FORA 11.4 h, CheXpert Plus 11.1 h + 42 min | See table 3 |
| X41 | 12-21 | Seed 0 complete + comparison table | Kaggle | **SFT does not reproduce across sessions** | Rows from different SFTs not compared |
| X42 | 12-22 | Seed 0's last 5 on session 1's SFT; MedGemma; R2GenCMN | Kaggle | All 17 on one SFT; MedGemma 590 reports | Seed 0 complete and comparable |
| X43 | 12-22–23 | **Seeds 1 and 2** (seeds-a … -f) | Kaggle, 2 accounts | Seeds 0–1 complete, seed 2 13/17; seeds-f running | See table 2 |
| X44 | 12-22 | Launch guard for failed SLURM jobs | Cluster | 2 faults found, fixed, retested | Works |
| X45 | 12-23 | **SFT's low IU score explained**; clean-data test | Cluster P100 | CheXbert reads a masked IU sentence as cardiomegaly; SFT wrote it for 59% of studies | Test running (job 296457, then 296459) |
| X46 | 12-23 | FORA at 30,000 training studies | Cluster | Queued (job 296462) | Pending |
| X47 | 12-23 | New methods vs entropy collapse (UCPO, NSR) | Mac → Kaggle | Smoke passed; IU canary running | Pending |

## 2. IU X-Ray, full data, seeds 0–2 (the main comparison)

All rows start from the same SFT (session 1). Ranked by overall F1-micro-14. "vs dapo": paired bootstrap 95% CI,
* = excludes 0. Distinct reports: per seed, out of 590.

| Variant | Seeds | F1-14 mean ± sd | Abnormal F1 | Abnormal vs dapo | Micro-5 | Distinct reports | Overall vs dapo |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `sum` | 3 | 0.584 ± 0.005 | 0.129 | +0.065 [+0.042, +0.091] * | 0.313 | 12/13/12 | +0.014 [+0.005, +0.023] * |
| `value_sentence` | 2 | 0.582 ± 0.003 | 0.120 | +0.056 [+0.036, +0.078] * | 0.311 | 9/17 | +0.012 [+0.005, +0.019] * |
| `rft` | 3 | 0.579 ± 0.003 | 0.124 | +0.060 [+0.041, +0.081] * | 0.241 | 21/14/24 | +0.012 [+0.001, +0.022] * |
| `abnormal` | 3 | 0.577 ± 0.005 | 0.100 | +0.036 [+0.021, +0.052] * | 0.289 | 17/4/4 | +0.008 [+0.003, +0.014] * |
| `g2` | 2 | 0.575 ± 0.009 | 0.094 | +0.029 [+0.016, +0.045] * | 0.271 | 12/13 | +0.008 [+0.003, +0.013] * |
| `value` | 3 | 0.570 ± 0.026 | 0.086 | +0.022 [+0.010, +0.037] * | 0.209 | 7/12/13 | +0.005 [+0.000, +0.009] * |
| `dara` | 3 | 0.565 ± 0.016 | 0.063 | -0.001 [-0.013, +0.010] | 0.198 | 3/5/15 | +0.001 [-0.003, +0.005] |
| `dapo` | 3 | 0.564 ± 0.020 | 0.065 | – | 0.189 | 7/2/4 | – |
| `ref` | 3 | 0.561 ± 0.018 | 0.080 | +0.015 [-0.020, +0.050] | 0.080 | 15/9/16 | -0.001 [-0.014, +0.012] |
| `clipcov` | 3 | 0.560 ± 0.015 | 0.052 | -0.013 [-0.023, -0.003] * | 0.168 | 9/16/8 | -0.002 [-0.006, +0.001] |
| `distill` | 3 | 0.553 ± 0.007 | 0.040 | -0.025 [-0.057, +0.007] | 0.010 | 11/8/16 | -0.005 [-0.016, +0.005] |
| `vcrl` | 3 | 0.551 ± 0.013 | 0.021 | -0.043 [-0.064, -0.025] * | 0.085 | 2/2/5 | -0.008 [-0.015, -0.001] * |
| `align_sentence` | 3 | 0.540 ± 0.000 | 0.000 | -0.065 [-0.090, -0.041] * | 0.000 | 2/1/1 | -0.014 [-0.023, -0.005] * |
| `privileged` | 2 | 0.540 ± 0.000 | 0.000 | -0.065 [-0.090, -0.041] * | 0.000 | 1/2 | -0.014 [-0.023, -0.005] * |
| `sft_more` | 3 | 0.540 ± 0.036 | 0.064 | -0.000 [-0.031, +0.030] | 0.076 | 25/41/10 | -0.020 [-0.041, +0.001] |
| `distill_only` | 2 | 0.537 ± 0.003 | 0.010 | -0.054 [-0.082, -0.028] * | 0.008 | 11/14 | -0.016 [-0.027, -0.005] * |
| `random` | 3 | 0.297 ± 0.175 | 0.120 | +0.056 [+0.027, +0.088] * | 0.103 | 12/9/25 | -0.266 [-0.296, -0.236] * |

Reference rows (seed 0's test set, one scorer):

| Row | F1-14 | Micro-5 | Abnormal F1 | What it is |
| --- | --- | --- | --- | --- |
| floor_most_common | 0.540 | 0.000 | 0.000 | the same normal report for everyone |
| floor_nearest | 0.364 | 0.129 | 0.083 | the nearest training study's report |
| template | 0.402 | 0.318 | 0.185 | a fixed report built from the predicted labels |
| sft | 0.176 | 0.138 | 0.164 | the writer before RL (hurt by the XXXX trap, X45) |
| teacher_sft | 0.565 | 0.352 | 0.129 | the 1.7B teacher after SFT |
| ext_v1 (RL-ACRGNet) | 0.309 | 0.042 | 0.011 | the paper this project rebuilds |
| ext_v1_base | 0.529 | 0.000 | 0.000 | v1 without RL |
| ext_r2gencmn | 0.543 | 0.061 | 0.035 | released baseline |
| ext_chexagent (2-3B) | **0.593** | **0.378** | **0.332** | zero-shot chest X-ray model |
| ext_medgemma (1.5 4B) | 0.582 | 0.269 | 0.102 | zero-shot medical model |

## 3. Three datasets, canaries (seed 0, 4 RL steps: tests the pipeline, not which method is best)

| Row | IU X-Ray canary (64 studies) | FORA canary (2000) | CheXpert Plus canary (2000) | FORA micro-5 | CheXpert Plus micro-5 |
| --- | --- | --- | --- | --- | --- |
| `floor_most_common` | 0.538 | 0.362 | 0.032 | 0.000 | 0.000 |
| `floor_nearest` | 0.273 | 0.406 | 0.458 | 0.413 | 0.402 |
| `template` | 0.215 | 0.403 | 0.576 | 0.527 | 0.552 |
| `sft` | 0.534 | 0.388 | 0.292 | 0.207 | 0.277 |
| `teacher_sft` | 0.550 | 0.364 | 0.355 | 0.026 | 0.382 |
| `dapo` | 0.538 | 0.377 | 0.299 | 0.155 | 0.257 |
| `sum` | 0.538 | 0.376 | 0.301 | 0.137 | 0.265 |
| `dara` | 0.534 | 0.379 | 0.293 | 0.159 | 0.249 |
| `value` | 0.554 | 0.454 | 0.300 | 0.484 | 0.265 |
| `value_sentence` | 0.543 | 0.411 | 0.307 | 0.320 | 0.265 |
| `align_sentence` | 0.534 | 0.389 | 0.284 | 0.250 | 0.274 |
| `ref` | 0.538 | 0.396 | 0.330 | 0.263 | 0.295 |
| `clipcov` | 0.538 | 0.376 | 0.306 | 0.146 | 0.260 |
| `random` | 0.543 | 0.397 | 0.282 | 0.268 | 0.266 |
| `rft` | 0.538 | 0.370 | 0.242 | 0.016 | 0.137 |
| `sft_more` | 0.543 | 0.441 | 0.308 | 0.399 | 0.205 |
| `distill` | 0.538 | 0.423 | 0.294 | 0.389 | 0.263 |
| `distill_only` | 0.538 | 0.433 | 0.298 | 0.411 | 0.303 |
| `privileged` | 0.538 | 0.394 | 0.291 | 0.260 | 0.259 |
| `g2` | 0.534 | 0.362 | 0.285 | 0.055 | 0.243 |
| `vcrl` | 0.534 | 0.455 | 0.303 | 0.485 | 0.262 |
| `abnormal` | 0.538 | 0.390 | 0.333 | 0.239 | 0.267 |

## 4. What works, what does not

| Finding | Evidence | Keep / drop |
| --- | --- | --- |
| Plain reward sum beats GDPO mixing | sum vs dapo, abnormal F1 +0.065 [+0.042, +0.091], 3 seeds | **Keep `sum`** as the base |
| RFT and value-head per-sentence credit help | rft +0.060, value_sentence +0.056 on abnormal studies | **Keep** |
| Abnormal-study sampling, 2 samples per study | +0.036, +0.029 | Keep (small) |
| DARA, Clip-Cov, LUFFY reference, distillation | ≈ 0 or worse | Drop |
| VCRL, align_sentence, privileged, distill_only | collapse to the normal template (abnormal F1 0.00–0.02) | **Drop** |
| SFT continued instead of RL | no better than dapo, very seed-dependent (0.50–0.57) | RL is worth it, barely |
| Every RL variant on IU X-Ray | 1–41 distinct reports of 590; entropy 1.28 → 0.35–0.64 | **The main problem**: collapse (X47 targets it) |
| Groups never all-equal | `kept` 1.0 every step | Drop E29 / E31 / OraPO fallbacks |
| SFT's low score | CheXbert misreads IU's masked sentence (X45) | Clean the data (running) |
| SFT is not reproducible across runs | X41 | Compare only rows from one SFT |
| More data helps | FORA canary (2000 studies) beats its floor by up to +0.09; IU by +0.02–0.03 | Scale up (X46 queued) |
| CheXpert Plus is hard for this writer | every RL row (0.24–0.33) under the template (0.576) | Needs the larger run |
| Zero-shot CheXagent beats all our rows | F1-14 0.593, abnormal 0.332 | The bar to beat |
| v1 does not reproduce | X01, X21 | The paper's claim is unsupported |

## 5. Running now

| What | Where | ETA |
| --- | --- | --- |
| Seed 2's last 4 variants (seeds-f) | Kaggle | ~20:30 12-23 |
| New methods canary: findings, ucpo, nsr (X47) | Kaggle T4 | ~17:30 12-23 |
| X45 clean-data test, two arms | Cluster P100 | ~08:00 12-24 |
| X46 FORA 30k | Cluster | ~03:00 12-25 |
