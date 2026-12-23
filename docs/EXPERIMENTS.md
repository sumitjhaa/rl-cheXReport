# Experiment log

Every run, probe and check from 2026-12-07 to 2026-12-16 (X01–X34): what was tried, what it showed, and what changed
because of it. Write the paper's implementation details, negative results and limitations from here.

- **One entry per run or check, numbered X01, X02, ...** A number never changes; a new run takes the next one.
- **Same fields in every entry:** Tried · Setup · Result · Verdict · Changed · Evidence.
- **Verdict** is one word: *works*, *failed*, *fixed*, *inconclusive* or *pending*.
- **Evidence** names the commit or file that holds the numbers. Kaggle outputs sit in `runs/<run>/`, which git
  ignores because it holds features and weights (hundreds of MB). A number given without a file came from a
  session's own output and is marked *(session)*.
- **After every run or check:** add an entry here, update §1, and record a new fact in the notebook's "Checked
  facts" cell.
- **Each run's full numbers:** its report in `docs/reports/`, written by the notebook at the end of the run
  (`scripts/run_report.py` for older runs). A method that fails also goes in METHOD_LOG §3.

## 1. Summary for the paper

**Works (checked on a T4 unless marked)**
- Qwen3-0.6B-Base with LoRA trains in fp16 on a T4: activations peak at 6,444, far below fp16's 65,504 (X08).
- Cost at the full run's batch (B = 8 studies, G = 4 samples): 32 s per RL step. Peak memory is 4.75 GB for RL,
  5.27 GB for RFT and 8.04 GB with the 1.7B teacher (X13).
- All 19 variants in the table have run end to end on a T4 (X13, X15, X16).
- 2-GRPO (G = 2) uses half the rollout tokens of G = 4 (3,101 against 6,671) and 63% of the time (X15).
- The engine's checks hold on a T4: identical advantages for 7 objectives, the guard, the random reward and set
  distance (X10).
- The scorers: a paraphrase gets full CheXbert credit and wrong findings get none (Mac, X06).
- **Reward blind spots, measured with the real scorers (X16):**
  - only CheXbert notices an invented or negated finding (0.28 and 0.32);
  - set distance and BLEU barely move for any clinical error;
  - no term notices a left/right swap (every score 0.92 or higher).
- RL-ACRGNet's direction reproduces: RL beats its base and attention helps (X01, and again on R2Gen's split,
  X21).
- Zero-shot baselines: CheXagent-2-3b wrote all 590 test reports on a T4 in 1.9 h (X27); MedGemma 1.5 4B runs from
  Kaggle's KerasHub copy (a 3-study CPU canary, X28).

**Failed or dropped**
- RL-ACRGNet's gains: BLEU-4 0.172, not its 0.276. Its METEOR is not the official one (X01). On R2Gen's split:
  0.162, and its writers repeat a few reports, 28 to 125 distinct ones for 590 studies (X21).
- SmolLM2-360M as the writer: fp16 overflow after the image prefix (X04, X08).
- RadGraph-XL next to the writer and CheXbert on one T4: out of memory (X09).
- METEOR inside the bootstrap: the evaluation took 7.9 h (X10).
- DARA as first coded: identical to GDPO (X11).
- The decision-aware thesis on IU-Xray: too few next-step sentences (X03).
- The omission-aware probe (E3) on 64 studies: worse than the plain probe (X15). Validation now picks between
  them.
- DAPO's overlong filtering and PiSSA: rejected on design grounds (X14, §4).

**Open**
- **Does RL beat SFT, continued SFT and the random reward?** No run so far could show it: at canary size (64
  studies, 4 RL steps) every row writes normal reports and scores the floor (X13, X15, X16). Seed 0's first
  session (X19): its 5 RL rows beat SFT by 0.38 to 0.41 example F1, but SFT is below the constant normal report, and
  the RL rows sit on it (0.538 to 0.569, 3 to 12 distinct reports; below SFT on abnormal studies). Continued SFT,
  the random reward and the `abnormal` variant run in sessions 2 and 3.
- The checks still owed before the results section: TODO.md §4.

## 2. Runs and checks, in date order

### X01 · 2026-12-08 · RL-ACRGNet reproduction on a Kaggle T4
- **Tried:** a re-implementation of RL-ACRGNet on IU-Xray, as the baseline:
  - frozen DenseNet-121 features and an RNN writer with attention;
  - a reward network, and RL on a BLEU, METEOR and ROUGE-L reward.
- **Setup:**
  - `reproduce/rl_acrgnet.py`, kernel `rl-acrgnet-reproduction`, one T4 session of 85 min.
  - A seeded 70/10/20 split by report over the 3,666 studies with a frontal image; 734 test studies.
- **Result:**
  - BLEU-4 0.129 (base), 0.147 (RL without attention) and 0.172 (RL with attention), against the paper's 0.276.
  - METEOR: the paper's 0.384 sits next to our simple METEOR (0.391). The official METEOR 1.5 of the same reports
    is 0.195.
  - RL lowered CIDEr from 0.289 to 0.236.
- **Verdict:** works for the direction, failed for the size of the gain.
- **Changed:**
  - v2 takes BLEU, METEOR and ROUGE out of the reward.
  - METEOR is always the official one.
  - Published numbers are quoted apart from our re-implementations.
- **Also:** the first push failed with "cudnn RNN backward can only be called in training mode". The fix (train
  mode) came with a test.
- **Evidence:** `papers/3-rl-acrgnet.md` §11; `reproduce/rl_acrgnet_results_iu_xray_2026-12-08.json`; ce957ef.

### X02 · 2026-12-08 · Reproducing papers 1 and 2 (MultiFusionNet, CNN-O-ELMNet)
- **Tried:** one script per paper, with unit tests.
- **Result:**
  - Both scripts were written and unit-tested but never run on real data, so they produced no numbers.
  - The MultiFusionNet tests need `keras`, which the local environment lacks (11 test errors).
- **Verdict:** inconclusive (not run).
- **Changed:** nothing; v2 does not depend on them.
- **Evidence:** `reproduce/multifusionnet.py`, `reproduce/cnn_o_elmnet.py`, `reproduce/tests/`.

### X03 · 2026-12-09 · Can IU-Xray support a decision-aware reward?
- **Tried:** the first thesis. A report would be rewarded for leading to the radiologist's next step (8 action
  classes), with conformal miss-rate guarantees.
- **Setup:** count the IU-Xray reports that contain a next-step (recommendation) sentence.
- **Result:** 372 of 3,851 reports at most. This is an upper bound *(session)*.
- **Verdict:** failed. That is too few for 8 classes, and MIMIC-CXR, which would have more, may not go to Kaggle
  (DATASETS).
- **Changed:**
  - The small-model RL study replaced the thesis.
  - Its draft and code are in git history (677186e).
- **Evidence:** the counting script was not kept; re-run the count before citing it.

### X04 · 2026-12-08 · M0 spike: does the v1 pipeline run on a T4?
- **Tried:** RAD-DINO features, then SFT and RL of a SmolLM2-360M writer, timed on a T4.
- **Setup:** `smallrl/m0_spike.py` (in git at a1e7c6a), kernel `smallrl-m0-spike`.
- **Result:**
  - SFT ran in 35.9 s and the encoder in 85.4 s *(session)*.
  - RL sampling then hit a CUDA device-side assert ("probability tensor contains either inf, nan or element < 0").
    The assert poisoned the CUDA context, so no results file was written.
- **Verdict:** failed (fp16 NaN while sampling).
- **Changed:**
  - A second spike ran each model and precision in its own process and wrote results after each part.
  - X08's probe then settled the question.
- **Evidence:** ef9a6bd (`m0_spike.py`).

### X05 · 2026-12-08 · Kaggle jobs queued for hours
- **Result:** jobs pushed without an accelerator waited over 2 h. Kaggle retired the P100, the CLI's default.
- **Verdict:** fixed.
- **Changed:**
  - The stuck jobs were deleted and pushed again with `--accelerator NvidiaTeslaT4`; `scripts/kaggle_push.py`
    always passes it.
  - The watcher used to die on a DNS error. It now stops only on COMPLETE, ERROR or CANCEL
    (`scripts/kaggle_watch.sh`).
- **Evidence:** notebook "Checked facts" (Kaggle).

### X06 · 2026-12-09 · Do the scorers score what they should? (Mac)
- **Tried:** CheXbert (f1chexbert 0.0.2) and RadGraph (radgraph 0.1.18) on sentences with known findings.
- **Result:**
  - **Loading:** both failed under transformers 5, which removed `encode_plus`. Pinning 4.57.6 (with peft 0.18.1 and
    huggingface_hub < 1.0) fixed it.
  - **CheXbert:** after the pin, it labelled every test sentence correctly. A same-findings paraphrase scored
    example F1 1, and wrong findings scored 0.
  - **RadGraph:** partial F1 was 0.545 for a paraphrase and 1 for an exact copy.
- **Traps found in the scorers' source:**
  - f1chexbert downloads with an argument huggingface_hub dropped.
  - Its "rrg" mapping counts uncertain findings as positive.
  - radgraph defaults to batch size 1 and takes the references first.
- **Verdict:** works after the pin.
- **Changed:**
  - The pin.
  - `chexbert.pth` is linked into the cache.
  - Labelling is batched, and the reference graphs are cached.
- **Also:**
  - Without Java, METEOR hung forever: pycocoevalcap's destructor waits on its lock. `nlg` now checks for Java first.
  - Padding could turn the SFT loss into NaN; fixed.
  - Image loading was slow (no fast RAD-DINO processor in 4.57.6, about 40 ms per image). Images are now decoded in
    parallel.
- **Evidence:** notebook "Checked facts" (Packages and scorers); ef9a6bd.

### X07 · 2026-12-09 · fp16 headroom, measured on the Mac
- **Tried:** the largest activation of every sublayer, in an fp32 forward pass.
- **Result:** no sublayer passed fp16's 65,504.
  - SmolLM2-360M peaked near 20,000 with text.
  - Qwen3-0.6B peaked at 6,400 with text and 489 after the image prefix.
- **Verdict:** inconclusive. The Mac did not reproduce the T4's NaN (X04); text alone missed the overflow that X08
  found after the image prefix.
- **Evidence:** notebook "Checked facts" (fp16 on the T4).

### X08 · 2026-12-09 (read 2026-12-14) · fp16 probe on a T4
- **Tried:** each candidate writer (SmolLM2-360M, Qwen3-0.6B-Base, Qwen3-1.7B-Base) in three precisions, each with
  and without PyTorch's reduced-precision fp16 reductions:
  - fp16;
  - fp32 weights with fp16 autocast;
  - fp32.

  For each, the probe recorded peak activations on text, after the image prefix, on a run of EOS tokens and on a
  padded batch.
- **Setup:** `smallrl/fp16_probe.py` (git a1e7c6a), kernel `smallrl-probe-t4`.
- **Result:**
  - **Qwen3-0.6B-Base in fp16:** peaks of 6,444 on text, 513–514 after the image prefix, 768–770 on EOS runs and 520
    on a padded batch. No inf or NaN, with or without fp16 reductions.
  - **SmolLM2-360M**, measured in fp32: 83,047 in layers 30–31 after the image prefix, above fp16's limit. Its fp16
    and autocast runs hit inf, and the probe crashed while formatting the inf.
  - **Every run then ended in an error** after its measurements: the inf above, or out of memory in the probe's later
    steps (allocations of up to 4.23 GiB). Training does not hit this: the 1.7B model later trained as the teacher
    in 8.04 GB (X13).
- **Verdict:** works for Qwen3-0.6B-Base in fp16; failed for SmolLM2-360M.
- **Changed:**
  - The writer is Qwen3-0.6B-Base in fp16.
  - The SFT cell stops if the validation NLL is not finite; `PRECISION="fp32"` is the fallback.
- **Also:** view embeddings start at zero. The default N(0, 1) start made image vectors 8–33× larger than word
  vectors, which overflowed fp16.
- **Evidence:** `runs/probe-t4/` (`results.json`, `probe_*.json`, log).

### X09 · 2026-12-09 · v1 canary, attempts 1 and 2: out of memory
- **Tried:** the v1 study package on a T4.
- **Result:** the GPU filled before the first step, twice. RadGraph-XL alone did not fit beside the writer and
  CheXbert on 15 GB.
- **Verdict:** failed.
- **Changed:**
  - The base RadGraph model is the default.
  - The canary runs in fp16 with a batch of two (708409d).
- **Also, in the same commit:** CXRMate already trains a 0.2B generator with SCST, so the claim "no RL under 1B"
  became "the 2025–26 group-RL family is untested under 1B".

### X10 · 2026-12-09 to 2026-12-14 · v1 canary, attempt 3: ran, in 7.9 h
- **Setup:**
  - Qwen3-0.6B-Base in fp16, kernel `smallrl-v2-canary-dapo`.
  - DAPO with GDPO mixing of set distance, CheXbert and RadGraph.
  - 32 studies, SFT batch 2, and 2 RL steps of 4 studies × 4 samples.
  - 1,000 bootstrap resamples.
- **Result:**
  - **Time:** 476.2 min in all; SFT 105.7 s; 24.4 s per RL step; peak 9.61 GB.
  - **Why so slow:** nearly all of it was evaluation. The BLEU-4 bootstrap re-ran METEOR's Java process for each of
    the 1,000 resamples.
  - **The six engine checks passed on the T4:**
    - the advantages match the reference code for 7 objectives (largest absolute difference 0);
    - the shrinkage baseline interpolates;
    - DARA keeps the rare term (spread 1.41, against GDPO's 1.00);
    - stuffing entities is penalised;
    - the random reward is uncorrelated (r = −0.152 over 64 samples);
    - set distance prefers the paraphrase (0.919 against 0.765).
  - **Scores** on 32 studies mean nothing: CheXbert micro-F1 is 0.70 for the RL writer, and 0.0 and 0.375 for the
    two floors.
- **Verdict:** works, but the evaluation was unusable.
- **Changed:** the bootstrap interval is computed for BLEU-4 alone (a1e7c6a).
- **Evidence:** `runs/v1-canary/canary.json` and its log.

### X11 · 2026-12-14 · DARA was GDPO in disguise
- **Found:** while writing METHODS §5.5. In a group where only one reward term varies, dividing by the group's
  standard deviation after the mix cancels DARA's weights. With the repo's own functions, DARA and GDPO gave
  identical advantages.
- **Why the check missed it:** X10's "DARA keeps the rare term" tested the mix, not the advantages after the group
  step.
- **Verdict:** fixed.
- **Changed:**
  - The mix is normalised over the batch, with DARA's paper weights.
  - There is no group-std division after a mix of several terms.
  - The check now tests the final advantages (a1e7c6a).
- **Lesson:** a check must test the quantity the gradient sees, not an intermediate.

### X12 · 2026-12-14 to 2026-12-15 · Local smoke runs of the one notebook
Tiny models (SmolLM-135M writer, SmolLM2-360M teacher), synthetic images, the CPU or MPS, and a set-distance plus
unigram reward. They check that every code path runs, not that anything learns.

| Run | Rows | Result | What it caught or showed |
|---|---|---|---|
| #1 | 11 variants | passed | End to end with search, reports and curves; RL rows equal SFT at this size |
| #2 | – | failed | TypeError from a float `R["sft_val"]` in the rows filter. Five fixes had been made to part files in memory only; since then the assembled script is the single source |
| #4 | all | passed | – |
| #5 | all | misleading | "All rows done in 0.00 h": it reused the rows an earlier run had stored. Every smoke run now uses a fresh `OUT` |
| #6, #7 | 16 variants | passed | #7, on the extended notebook: 0 errors, 0 tracebacks, 0 warnings; all rows in 0.08 h |
| #8 | 19 variants | passed | 17 LaTeX tables, `rl_curves.pdf`, provenance, and per-step `adv_rms` and `truncated`; `sft_more` picked its epoch by validation reward. E70's perturbations on the smoke scorers: shuffled sentences kept set distance at 1.0, swapped sides 0.98 (a blind spot), a dropped sentence 0.82, an inserted finding 0.92 |
| #9 | 2 variants | passed | The probe chosen by validation AUROC (X15); a tie keeps the omission-aware one |

- **Also fixed along the way:**
  - the loader had lost its validation errors in the move (restored, and tested on a fake dataset);
  - peft warned about several adapters (fixed by deleting `peft_config` after the merge);
  - `float(loss)` warned about gradients (fixed with `.item()`).
- Smoke run #3 was not recorded.
- **Evidence:** *(session)*; c7b1372, c4a91c3, f8f7d08.

### X13 · 2026-12-15 · Canary 1: every v2 row on a T4
- **Setup:**
  - Kernel `chexreport-v2-canary`, the one-notebook code of eb71773, before the research extensions.
  - 64 studies per split, 1 SFT epoch and 4 RL steps at the full run's B = 8 and G = 4.
  - All 12 variants of the table then, plus SFT, the teacher, two floors and the template.
- **Result:**
  - **Time:** 64 min in all, no traceback. RL steps take 32 s each (dapo's step ends: 32.9, 65.2, 121.6 and
    153.9 s, with an evaluation after step 2).
  - **Memory:** 2.9–3.3 min per RL row; peak 4.75 GB for RL, 4.77 GB with the value head, 5.27 GB for RFT and
    8.04 GB with the 1.7B teacher.
  - **No learning signal, as expected at this size:**
    - every RL row scored CheXbert micro-F1 0.5385, the same as the most-common-report floor;
    - `random` scored 0.5303 and SFT 0.5344;
    - after one epoch, the teacher wrote 64-word reports (micro-F1 0.315).
  - **Probe** (plain, before E3): validation AUROC 0.726.
- **Verdict:** works for the mechanics; the scores are inconclusive by design.
- **Changed:**
  - Cost: 1.5 h per variant, so about 28 GPU-hours per seed of the 17 default variants. That is three 12-h sessions
    with `RESUME_FROM`, not the "about 8 h" first estimated.
  - The facts cell was updated (ffab5f1).
- **Evidence:** `runs/canary/` (`v2/results.json`, log); report [2026-12-14-canary1.md](reports/2026-12-14-canary1.md).

### X14 · 2026-12-15 · The literature checked against the code
- **Tried:** five readers went through all 720 cards in LITERATURE.md and proposed what the notebook lacked. Every
  claim about our code was checked against the code before it was used.
- **Result:** about 50 proposals. Three claims about the code were true:
  - GAE λ was 1, where PAC (which we cite) uses 0.9;
  - SFT chose its checkpoint by validation NLL, but RL chose by validation reward;
  - the seeing check swapped image and label words together, so it could not tell which one the writer used.
- **Verdict:** works.
- **Changed:**
  - **Added** E67–E77: strata, seeing by route, the value head's image AUC, the metric check on perturbed
    references, loops and hedges, Kendall τ, best-of-k, λ 0.9 (with `value_mc` at λ 1), label dropout, continued
    SFT and the analysis plan (c4a91c3).
  - **Deferred, with reasons:**
    - RaTEScore (a new dependency);
    - the planted-marker audit (needs the full run's outputs);
    - blending SFT and RL weights, and matched-norm noise (both need exact LoRA bookkeeping);
    - 14 smaller items.
  - **Rejected:** DAPO's overlong filtering. Here a cut-off report is usually a repetition loop, which the guard
    must still penalise.
  - **Recorded:** the cards to read in full before submission, and three gaps (LITERATURE §B, 007e2e1).
- **Evidence:** c4a91c3; METHOD_LOG M19–M29.

### X15 · 2026-12-15 · Canary 2: the research-extension variants
- **Setup:**
  - Kernel `chexreport-v2-canary2`, code of c7b1372, sizes as in canary 1.
  - Rows `dapo`, `value`, `privileged`, `g2`, `vcrl` and `abnormal`, plus the floors, the template and SFT.
- **Result:**
  - **Time and memory:** 32 min in all, no traceback; 2.6–2.8 min per RL row; peak 4.73–4.77 GB.
  - **`g2` (G = 2):** 1.7 min against `dapo`'s 2.7, and 3,101 rollout tokens against 6,671.
  - **`privileged`:** its logged gap (mean log p(token | true labels) − log p(token | probe labels)) was −0.007 to
    −0.010 per step. The sampled reports are slightly less likely when the writer sees the true labels.
  - **`vcrl` and `abnormal`:** every group was kept at every step, because 4 steps are too few for the samplers to
    matter.
  - **Scores:** every row at the floor again (micro-F1 0.5385).
  - **E3's probe**, omission-aware against plain:
    - validation AUROC 0.547 against 0.718;
    - test AUROC 0.563 against 0.625;
    - ECE 0.498 against 0.191.
- **Verdict:** works for the mechanics; failed for E3 at 64 studies.
- **Changed:**
  - The probe is trained both ways, and the writer gets the one with the higher validation AUROC.
  - The analysis plan records the amendment, dated before the full run (f8f7d08).
- **Evidence:** `runs/canary2/` (`v2/results.json`, log); report [2026-12-15-canary2.md](reports/2026-12-15-canary2.md).

### X16 · 2026-12-15 · Canary 3: the methods from the literature check
- **Setup:**
  - Kernel `chexreport-v2-canary3`, code of c4a91c3, sizes as in canary 1.
  - Rows `dapo`, `value_sentence`, `value_mc`, `sft_more`, `labeldrop` and `distill`, plus the floors, the
    template, SFT and the teacher.
- **Result:**
  - **Mechanics:** 46 min in all, no traceback; the only warnings were library deprecation notices.
    - The provenance record holds commit c4a91c3, the Tesla T4, Python 3.13.16, torch 2.11.0, transformers 4.57.6,
      peft 0.18.1, f1chexbert 0.0.2 and radgraph 0.1.18.
    - All 16 LaTeX tables and `rl_curves.pdf` were written.
  - **Cost:**
    - 2.8–3.1 min and 4.75–4.77 GB per RL row;
    - `distill` peaked at 8.04 GB, with the teacher trained before the loop;
    - `sft_more`: 0.8 min and 5.27 GB.
  - **Reward blind spots** (E70, the real scorers on the 64 test references). Each figure is the score of the
    changed reference against the original, so 1 means the error went unnoticed:

    | Error planted (studies changed) | Set distance | CheXbert | RadGraph | BLEU-4 |
    |---|---|---|---|---|
    | sentences reversed (64) | 0.998 | 0.931 | 0.923 | 0.818 |
    | left and right swapped (13) | 0.995 | 0.991 | 0.955 | 0.915 |
    | negations removed (55) | 0.938 | 0.315 | 0.890 | 0.860 |
    | first sentence dropped (64) | 0.916 | 0.833 | 0.768 | 0.698 |
    | "large right pneumothorax" added (64) | 0.957 | 0.284 | 0.880 | 0.816 |

    Only CheXbert sees invented or negated findings. No term sees a left/right swap, and set distance and BLEU
    barely move for any clinical error.
  - **The 14-label score is all "No Finding":** every model row has CheXbert micro-F1 0.000 over the 5 main
    findings and 0.5385 over 14. The wrong-patient floor, which uses real reports, scores 0.143 over 5.
  - **Repetition loops (E71):**
    - after one epoch, 84% of SFT's reports and 97% of the teacher's repeat a 4-word phrase, against 0% for real
      reports;
    - RL rows: 44–70%;
    - `sft_more`: 3%.
  - **Continued SFT (E72):** its one canary epoch lowered the validation reward from 1.321 to 1.306. It still
    returns that epoch, because, like RL, it never returns the starting SFT weights.
  - **Best-of-k (E74),** on 8 studies × 4 samples, per-sample CheXbert example F1: SFT 0.094 / 0.188 / 0.375 for
    k = 1 / 2 / 4, `dapo` 0.219 / 0.396 / 0.625. Greedy decoding scores 0.547, so samples are far noisier than
    greedy output at this size.
  - **Seeing by route (E68) and the value head's image AUC (E69):**
    - the writer followed 50% of swapped label words, and swapping the image alone changed nothing;
    - both critics ranked their own image first for 34 of 64 studies (AUC 0.531), with mean gaps below 0.001;
    - at this size none of these can separate rows.
  - **Strata (E67):** abnormal 19, normal 45, unseen 61, seen 3. Every trained row's paired difference from SFT is
    exactly 0, because all write the same reports.
  - **E3 again:** the omission-aware probe scored validation AUROC 0.560, against 0.706 for the plain one. This
    repeats X15 on a second run.
- **Verdict:** works for every new path; the scores are inconclusive by design. The blind-spot table is a result in
  its own right, because the scorers are not trained.
- **Changed:** see X17.
- **Evidence:** `runs/canary3/` (`v2/results.json`, `v2/tables/*.tex`, log); report [2026-12-15-canary3.md](reports/2026-12-15-canary3.md).

### X17 · 2026-12-15 · The probe was not seeded, so reruns differed
- **Found:** comparing canaries 2 and 3 on identical data:
  - the deterministic rows matched to four decimals (the floors);
  - the probe did not: validation AUROC 0.547 against 0.560 with omission, 0.718 against 0.706 without;
  - the template, built from the probe's labels, moved with it.
- **Why it matters:**
  - The probe's thresholds choose the label words, and SFT and every RL row are trained on those words. An
    unseeded probe makes the whole pipeline differ from run to run.
  - E3's two probes also started from different random states, so the comparison did not isolate the mask.
- **Not the cause:** SFT's own refactor (diffed: the default path is unchanged), and the order of the cells before
  SFT (SFT is seeded right before it trains).
- **Changed:** `seed_all(0)` before each probe fit, so both start from the same initialisation and batch order. GPU
  arithmetic can still differ slightly between runs; deterministic kernels are not forced.
- **Verdict:** fixed.

### X18 · 2026-12-15 · Run reports for every run, and for canaries 1–3
- **Tried:** a dated Markdown report per run (METHOD_LOG M30). It holds when and where the run happened, its
  settings, each row's scores, cost and finish time, observations found by fixed rules, and every results table.
- **Setup:**
  - The notebook writes `report_<run>_<UTC time>.md` beside `results.json` at the end of each session.
  - A smoke run on the Mac (`RUN=smoke`, `VARIANTS=dapo,sft_more`).
  - `scripts/run_report.py` on the three canaries' `results.json` and Kaggle logs.
- **Result:**
  - The smoke run wrote its report, with all 14 results tables, and no traceback.
  - Canaries 1 and 2 predate the provenance record. Their headers come from the Kaggle metadata, and each row's
    finish time is minutes from the session's start, read from the log.
  - What the rules found in the canaries:
    - every trained row scores the most-common floor (0.547 example F1), except canary 1's `random_s0` at 0.542:
      0.005 below, the rule's margin;
    - every SFT, teacher and RL row has a 5-label F1 of 0, so its 14-label score is No Finding credit;
    - in canary 3, 4-word loops in 44–70% of each RL row's reports, 84% of SFT's and 3% of `sft_more`'s;
    - in canary 3, reordering sentences moves only BLEU-4 below 0.9 (0.82).
- **Verdict:** works.
- **Changed:**
  - `run_report` and `observations` are in the notebook's library part.
  - `row()` records each row's UTC finish time, and the provenance start time is UTC.
  - The tests and the script share one loader (`notebook_namespace`), and there is one new test.
- **Evidence:** `docs/reports/` ([canary 1](reports/2026-12-14-canary1.md), [canary 2](reports/2026-12-15-canary2.md),
  [canary 3](reports/2026-12-15-canary3.md)).

### X19 · 2026-12-15 · Full run, seed 0, session 1 of 3
- **Tried:** the full run: all of IU-Xray on the R2Gen split, the 17 default variants, seed 0.
- **Setup:**
  - Kernel `chexreport-v2-full`, code of 8fc5332, `RUN=full`. SFT runs up to 8 epochs (patience 2) and the
    teacher's SFT 4. Each variant gets 150 RL steps at B = 8 and G = 4, with validation every 30 steps.
  - A variant starts only if it can end before 11.5 h. Sessions 2 and 3 continue with `RESUME_FROM`.
- **Result:**
  - The session ran 11.30 h (05:37 to 16:55 UTC) and stopped starting rows at its time budget; the report was
    written. Done: the three floors, the template, SFT, the teacher's SFT and 5 of the 17 variants (dapo, sum, dara,
    value, value_sentence). The other 12 wait for sessions 2 and 3 (X33).
  - Times: floors and template 22 min, SFT 63, the teacher's SFT 86. A variant took 84 to 118 min from its start to
    its row (70 to 77 of them training); the two value rows' test-time search (E34, E35) adds about 28.
  - CheXbert example F1 on the 590 test studies: SFT 0.161, the constant normal report (`floor_most_common`) 0.538,
    the template 0.425, the teacher's SFT 0.565, the RL rows 0.538 to 0.569. Every RL row beats SFT by 0.38 to 0.41
    (Holm p < 0.001), and none beats the constant report by more than 0.031.
  - The RL rows write 3 to 12 distinct reports for 590 studies. value_s0 scores exactly what the constant report
    scores (its 5-label F1 is 0), and dara_s0 almost (0.061).
  - On the 171 abnormal studies, every RL row's mean is below SFT's (-0.02 to -0.16 example F1; sum_s0's interval
    includes 0). The gain comes from the 419 normal studies (+0.58 to +0.60).
  - Best of 8 samples (first 100 studies): SFT 0.767, the RL rows 0.556 to 0.655. RL narrowed what the writer
    samples (E74).
  - The findings probe: the omission-aware one lost again on the full split, validation AUROC 0.708 against the
    plain one's 0.783 (test 0.713 against 0.791), so the plain one wrote the label words (E3, F8).
  - The value heads do not rank samples (AUC 0.51 and 0.49). Search with them scores within 0.016 of greedy
    decoding (E34, E35).
  - The measures: RadGraph and setdist rank the rows opposite to example F1 on abnormal studies (Kendall tau -0.86
    and -0.64, E73). A left/right swap leaves all four measures at 0.91 or more, and setdist misses a negation
    (0.94, E70).
  - Seed cost: a variant without a value head takes about 90 min, so the 12 left need about 18 h, two sessions. A
    seed's 17 variants take about 27 GPU-hours, so seeds 1 and 2 need about 54 (56 estimated).
- **Verdict:** the run works; the method does not yet. RL found the constant normal report: a higher score than
  SFT's, reached with fewer findings. The remaining variants (`abnormal` among them) run as planned, and changes
  wait for seed 0's end.
- **Changed:** nothing in the notebook, so all of seed 0's rows come from one code. The dated report:
  `docs/reports/2026-12-15-full-session1.md` (the notebook's own end-of-session report, plus the kernel's name).
- **Evidence:** `runs/full/` (results, report and log; the adapters and features stay on Kaggle), kernel
  `chexreport-v2-full` version 1.

### X20 · 2026-12-15 · Comparison-table plumbing: v1 on v2's split, other methods scored by the notebook
- **Tried:** the parts of the comparison table (E51) that need no GPU yet (METHOD_LOG M31).
- **Setup:**
  - `reproduce/rl_acrgnet.py` in smoke mode (synthetic data).
  - The notebook in smoke mode, resumed from the X18 smoke run, with `EXTERNAL` pointing at a hand-made
    `external.json` for its 4 test studies.
  - The Kaggle quota on the same day: 27.46 of 30 GPU-hours left, refreshed on 2026-12-19 at 00:00 UTC.
- **Result:**
  - The reproduction wrote `external.json`: rows `v1_base`, `v1` and `v1_rl_no_attention`, 11 test studies each.
  - The notebook scored `ext_v1` with no traceback. It appears in the run report's rows and main table.
  - The hand-made reports differ from the references only in left and right, in 2 of the 4 studies. CheXbert's
    14-label, 5-label and example F1 are all 1.000: the laterality blind spot again (X16).
  - One seed of the full run (about 28 GPU-hours) does not fit this week's quota, so its third session waits for
    the refresh. That leaves about 4.5 GPU-hours this week for other runs at no cost to the full run.
- **Verdict:** works.
- **Changed:** M31. The reproduction's `evaluate` also returns the reports; its two test calls were updated.
- **Evidence:** the commit, and the tests named in M31.

### X21 · 2026-12-15 · v1 reproduced on v2's split (E51)
- **Tried:** v1 (our re-implementation, X01) on the R2Gen split with findings only, so that v2 and v1 share a
  split (Done-means criterion 2).
- **Setup:** kernel `rl-acrgnet-r2gen`, code of 08dd189, `SPLIT_JSON` from `data/iu_r2gen_split.json`. It runs on a
  T4 beside the full run's first session: Kaggle ran both at once.
- **Result:** 83 minutes on the T4, 2,955 studies (2,069 / 296 / 590). The script's own scorer, on the 590 test
  studies:
  - BLEU-4 0.113 (base), 0.127 (RL without attention, λ = 1.0) and 0.162 (RL with attention, λ = 0.5), against
    X01's 0.129, 0.147 and 0.172 on our 70/10/20 split, and the paper's 0.114, 0.287 and 0.276 on its own split.
  - ROUGE-L 0.333, 0.366 and 0.403. The script's METEOR (0.292 to 0.441) is about twice the official one, so it
    is not quoted.
  - The writers repeat a few reports: 28, 34 and 125 distinct reports for 590 studies.
  - `external.json` holds each row's 590 reports, with the test split's ids and none empty. The full run's next
    session scores them with v2's scorer as rows `ext_v1`, `ext_v1_base` and `ext_v1_rl_no_attention`
    (`EXTERNAL_FROM=rl-acrgnet-r2gen`).
- **Verdict:** works. X01's order holds on R2Gen's split, and so does the gap to the paper. v1's reports are ready
  for the comparison table.
- **Evidence:** `runs/rl-acrgnet-r2gen/` (`results.json`, `external.json`, the Kaggle log); the report
  [2026-12-15-v1-r2gen-split.md](reports/2026-12-15-v1-r2gen-split.md).

### X22 · 2026-12-15 · Released baselines, attempt 1: both failed
- **Tried:** R2Gen and R2GenCMN from the authors' code and released IU X-Ray models on v2's test split (E51,
  `reproduce/baselines.py` at 1dd244e).
- **Setup:** kernel `baselines-r2gen`, on a CPU session (`GPU=0`). Kaggle runs two GPU sessions at once, and the full
  run (X19) and v1 (X21) held both. The first push printed "Maximum batch GPU session count of 2 reached" but exited
  0, so `kaggle_push` reported a push that never happened (fixed in f7c80c1).
- **Result:**
  - R2Gen passed their parser, tokenizer, data loader and checkpoint (read by torch's safe loader). It then stopped in
    beam search: `AssertionError: Torch not compiled with CUDA enabled` at `it.cuda()`
    (`modules/caption_model.py:194`).
  - R2GenCMN: `StopIteration`. Its checkpoint is a torch zip, which the wrapper took for an archive with a .pth inside.
  - The clones and checkpoints were saved as the kernel's output: 1.5 GB to download.
- **Verdict:** failed, through the wrapper and a GPU-only code path, not the models.
- **Changed:** 953c452.
  - Without a GPU, `.cuda()` returns the tensor itself.
  - Only a zip that holds a .pth is unpacked.
  - Code and downloads go to a temporary folder.
  - Full stops are joined to the word before, since R2Gen writes them as words.
- **Evidence:** the kernel's version 1 on Kaggle. The traceback was read from its log; the downloaded files, the
  log among them, were deleted, since they held the third-party checkpoints.

### X23 · 2026-12-15 · Released baselines, attempt 2, on a CPU
- **Tried:** X22 again with its fixes: `ONLY=r2gen,r2gencmn GPU=0`, code of 953c452.
- **Result:**
  - R2Gen wrote its 590 reports in 88 min (`r2gen ok: 590 reports`) and `external_r2gen.json`: all 590 test studies,
    21 distinct reports, 28.9 words on average.
  - R2GenCMN built its model and then printed nothing for 10.4 h, until Kaggle stopped the session at 12 h. Its
    status, `CANCEL_ACKNOWLEDGED`, was not one `kaggle_watch.sh` stopped on, so the watcher kept polling.
  - Other kernels get this kernel's version 1 (X22's clones and checkpoints), not version 2, which was stopped at
    12 h (the probe of X33; seen once). So session 2 started without R2Gen.
- **Verdict:** R2Gen works on a CPU. R2GenCMN: slow or stuck, not known, since the runner printed nothing per batch
  (X34: slow, about 37 times R2Gen's time per batch).
- **Changed:** 5ac8e28. The runner prints its progress after each batch, `LIMIT` reaches the R2Gen models, and the
  watcher stops on `CANCEL_ACKNOWLEDGED`. X34 runs R2Gen again alone and times R2GenCMN on 16 studies.
- **Evidence:** `runs/baselines-r2gen/`: the log and the reports (the annotation file, which holds the dataset's
  reports, stays local), kernel `baselines-r2gen` version 2.

### X24 · 2026-12-15 · CheXagent-2-3b canary: 3 test studies on a CPU
- **Tried:** the zero-shot runner (`ONLY=chexagent LIMIT=3 GPU=0`) before any GPU time is spent. Does its remote
  code load on Kaggle, and what does it write?
- **Why a canary:** the full test set needs a GPU for an estimated 1–2 hours (not measured). This week's quota is
  kept for the full run's second session, so the full CheXagent run waits for the refresh on 2026-12-19.
- **Result:**
  - Attempt 1 (953c452, transformers 4.46.3): stopped while loading, at CheXagent's own
    `assert transformers.__version__ == "4.40.0"` (`modeling_visual.py` line 25, `modeling_chexagent.py` line 52).
    The earlier look at its code had read its imports, not its module-level asserts.
  - Attempt 2 (14221a1, the authors' versions in a Python 3.10 virtual environment): ran. Three sensible reports of
    24–39 words, in its structured format, for example "[Breathing: Lungs] The lungs are clear. [Breathing:
    Pleura] There is no pleural effusion or pneumothorax. [Cardiac: Heart Size] The heart size is normal.
    [Everything else: Mediastinal] \*\*Calcified mediastinal lymph nodes are noted.\*\*" `status.json`: "partial: 3
    of 590 test studies, so no external file", as designed.
- **Verdict:** works. The full test set runs on a GPU (WORKFLOW).
- **Changed:** 14221a1, the environment; the pinned set resolves for Linux on Python 3.10 (`uv pip compile`, run
  locally). Then the bracketed section labels and markdown bold are removed before scoring
  (`plain_text`), so the format does not cost it BLEU; the sentences are kept as written.
- **Evidence:** `runs/baselines-chexagent/canary-attempt2/`.

### X25 · 2026-12-15 · Leakage, novelty and quoted-row checks
- **Tried:** the open checks of §6 that need no GPU: did a pretrained part see IU X-Ray, and are the quoted numbers
  the papers' own?
- **Result:**
  - **RAD-DINO:** its model card (Hugging Face, read 2026-12-15) lists five training sets: MIMIC-CXR, CheXpert,
    NIH-CXR, PadChest and BRAX (882,775 images). IU X-Ray is not among them.
  - **CheXagent:** its paper says "the OpenI dataset was entirely held out during the training of CheXagent" (arXiv
    2401.12208). The CheXagent-2-3b card does not list its training data.
  - **MedGemma:** its technical report (arXiv 2507.05201) never mentions IU X-Ray, Open-i or Indiana. Silence is not
    proof that the data was left out.
  - **Qwen3-0.6B-Base:** not checkable from its card. The perplexity test in OBJECTIVE's risk table stays open.
  - **Value-guided decoding:** one more web search found no report-generation paper that guides decoding with a value
    model. The closest are group-RL papers that avoid a value model, and LEAD (arXiv 2602.04617), whose method was not
    read.
  - **Quoted rows:** each number in `data/quoted_iu_xray.json` was found, in order, in the named table of the
    paper's arXiv HTML. A subagent had read DART's split as "77:11:22": the HTML repeats each number, and the split
    is 7:1:2.
- **Verdict:** the image encoder did not see IU X-Ray images, per its card. CheXagent's paper holds IU out, but the
  2-3b release does not say. The quoted rows are the papers' own; only METransformer, KiUT and DART share R2Gen's
  split.
- **Evidence:** the RAD-DINO card; the papers named; `data/quoted_iu_xray.json` ("checked").

### X26 · 2026-12-15 · Where MedGemma comes from on Kaggle (E51)
- **Tried:** find where MedGemma's licence is accepted on Kaggle, for the zero-shot row.
- **Result:**
  - `google/medgemma`, the address noted before, does not exist. Kaggle's API answers 403 for it and for a made-up
    name alike, and a search by owner `google` finds no MedGemma (it does find `google/gemma`).
  - Kaggle's copy is `keras/medgemma`, by the Keras team, in Keras format only: MedGemma 4B (pretrained and
    instruction-tuned), MedGemma 1.5 4B (instruction-tuned) and two 27B variants. The other matches are personal
    re-uploads.
  - One file of MedGemma 1.5 4B (`metadata.json`) downloads with the project's Kaggle account; nothing was
    accepted on the model page.
  - Joining the MedGemma Impact Challenge (closed 2026-02-24) opens nothing more: its data is one empty file, and
    `google/medgemma` still answers 403.
  - The Hugging Face copies (`google/medgemma-4b-it`, `google/medgemma-1.5-4b-it`) are gated: agree to the Health
    AI Developer Foundations terms, and access is immediate.
- **Verdict:** Kaggle has no licence step for MedGemma. The runner loads `keras/medgemma` with KerasHub, not
  transformers; MedGemma 1.5 4B is the newer 4B model.
- **Changed:** TODO.md and OBJECTIVE's E51 status. The earlier note that Kaggle blocks MedGemma until its licence is
  accepted was wrong: a 403 from Kaggle's API means "not found or no access", not "gated".
- **Evidence:** `kaggle models get`, `kaggle models list --search medgemma`, `kaggle competitions list --search
  medgemma` and `kagglehub.model_download(..., path="metadata.json")`, all on 2026-12-15.

### X27 · 2026-12-15 · CheXagent-2-3b on the full test set (E51)
- **Tried:** CheXagent's zero-shot reports for all 590 test studies, after its canary (X24).
- **Setup:** kernel `baselines-chexagent` version 3, `ONLY=chexagent`, a T4, started 07:23 UTC beside the full run's
  first session, on the GPU slot the v1 run (X21) freed. Moved ahead of session 2 so that session 2 scores it.
- **Result:**
  - 1 h 55 min on the T4 (6,880 s, 1.9 GPU-hours): about 6 minutes to build the environment and load the model,
    then 11 s per study.
  - `status.json`: "ok: 590 reports". `external_chexagent.json` has one report for each of the 590 test studies,
    with the split's ids and none empty.
  - After its labels and bold are removed (525 raw reports had section labels, 246 had bold): 3 to 249 words, median
    24; 343 distinct reports for 590 studies. The most common is "No significant findings." (40 studies).
  - 2 reports repeat one sentence until the 512-token cap.
- **Verdict:** works. Session 2 scores it as `ext_chexagent` (`EXTERNAL_FROM=...,baselines-chexagent`).
- **Changed:** nothing. `plain_text` was extended afterwards for MedGemma (X28); re-run on the raw reports, it
  leaves all 590 CheXagent rows as they were (checked).
- **Evidence:** `runs/baselines-chexagent/` (`external_chexagent.json`, `chexagent_reports.json`, the Kaggle log).
  The canary's files (X24) are in `runs/baselines-chexagent/canary-attempt2/`.

### X28 · 2026-12-15 · MedGemma 1.5 4B canary: 3 test studies on a CPU (E51)
- **Tried:** the new MedGemma runner (`reproduce/baselines.py`, `ONLY=medgemma`): Kaggle's `keras/medgemma` copy
  (X26) through KerasHub with the torch backend, float32, both views and the indication in Gemma's chat format.
- **Setup:** kernel `baselines-medgemma`, `LIMIT=3 GPU=0` (no GPU quota); version 1, then 2, then 3.
- **Result:**
  - Attempt 1 failed in its first minute: a batch session cannot download a model that is not attached ("New
    Models cannot be attached in non-interactive sessions"). Unrelated, and harmless here: upgrading keras-hub to
    0.34.1 breaks Kaggle's keras-nlp 0.26.0 pin, which nothing imports.
  - Fix: `kaggle_push.py` takes `MODEL_FROM=<owner/model/framework/variation/version>` and lists it in the kernel's
    `model_sources`; the runner reads the attached copy.
  - Attempt 2 (about 24 minutes on the CPU) loaded the attached copy, then failed at the first study's first
    generation step: "shape mismatch: value tensor of shape [1024, 2560] cannot be broadcast to indexing result of
    shape [512, 2560]". The vision encoder had 4 images (4 × 256 tokens) for a prompt with 2 image slots (512).
  - Cause, read in KerasHub 0.34.1's source: `CausalLM.generate` makes a bare prompt string a batch of one but
    leaves the image array as it is, so the preprocessor took the (2, 896, 896, 3) array as 2 prompts of one image
    each and padded each to `max_images_per_prompt` = 2. Fix: images `[None]`, prompt `[prompt]`, output `[0]`.
  - Attempt 3 (version 3, dd695d6) ran: 22 minutes on the CPU (1,345 s), the first report at 639 s, then about
    6 minutes per study. `status.json`: "partial: 3 of 590 test studies, so no external file", as designed.
  - KerasHub returns the prompt with the answer. The answer follows `<start_of_turn>model`, and each generation
    stopped at `<end_of_turn>` (read in the printed text), so the runner's split is right.
  - The three reports are one normal template: "FINDINGS: The heart size is normal. The mediastinal and hilar
    contours are normal. The lungs are clear without focal consolidation, pleural effusion, or pneumothorax. The
    visualized osseous structures are unremarkable. IMPRESSION: No acute cardiopulmonary process." The three
    studies are normal in their references, so this is right for them; abnormal studies were not in the canary.
  - Asked for findings, it also wrote an impression and a "FINDINGS:" label; the references are findings only.
- **Verdict:** works. The full test set runs on a T4 after the quota refresh; no GPU canary this week, since
  20.39 GPU-hours were left at 09:35 UTC and sessions 1 and 2 need about 20 of them.
- **Changed:**
  - `kaggle_push.py MODEL_FROM=` (e3d2a82); the runner's batched input (dd695d6).
  - After attempt 3: `plain_text` scores only the findings section, without its label, and keeps an impression
    alone rather than an empty report. The whole text stays in `medgemma_reports.json`. Test:
    `test_medgemma_text_keeps_the_findings_section_only`.
  - Still unknown: bfloat16's speed on a T4, which has no bfloat16 units. float32 does not fit (16 GB or more for
    4B parameters, against the T4's 15 GB), so the full run starts in bfloat16 and its first studies show the speed.
- **Evidence:** `runs/baselines-medgemma/canary-attempt3/` (the reports, `status.json`, the Kaggle log); attempt 2's
  log in `runs/baselines-medgemma/canary-attempt2/`.

### X29 · 2026-12-15 · The GitHub workflow after the pushes
- **Tried:** the check owed in TODO §4: did the `check` workflow run after the pushes to GitHub?
- **Setup:** `gh run list` and `gh run view --log-failed`, 2026-12-15 10:00 UTC.
- **Result:**
  - It ran on both pushes to `main` that day (dd695d6 at 08:37 UTC, 9de3efa at 08:42 UTC) and failed both times in
    its first step: `actions/checkout@v4` answered "couldn't find remote ref 9de3efa13f9…", so no test ran.
  - Cause: the repository uses SHA-256 object IDs (`git rev-parse --show-object-format`). The checkout action
    starts a SHA-1 repository, where a 64-character commit ID is not an object ID. Reproduced locally: a SHA-1
    `git init` then `git fetch --depth 1 origin <commit>` fails with the same message, and the same fetch into
    `git init --object-format=sha256` checks the commit out.
- **Verdict:** fixed: the first run after a push checked out (X32).
- **Changed:** `.github/workflows/check.yml`: the checkout step is four git commands (init as SHA-256, add the
  remote, fetch `$GITHUB_SHA`, check it out).
- **Evidence:** runs 49499117247 and 49500037598 on GitHub; the local reproduction above.

### X30 · 2026-12-15 · Where Kaggle mounts an attached kernel's output
- **Tried:** before session 2, check the paths `kaggle_push.py` gives `RESUME` and `EXTERNAL`
  (`/kaggle/input/<slug>`). Neither had run on Kaggle: X20's resume was a local smoke run. Two hints said the layout
  had changed: the MedGemma canary found its model under `/kaggle/input/models/` (X28), and the baselines' image paths
  start `/kaggle/input/datasets/raddar/`.
- **Setup:** kernel `input-layout-probe`, a CPU session, a 15-line script that lists `/kaggle/input`, with
  `rl-acrgnet-r2gen` and `baselines-chexagent` attached through `EXTERNAL_FROM`; about a minute.
- **Result:**
  - The outputs are at `/kaggle/input/notebooks/sumitjha57/<slug>/`, with both external files found there;
    `/kaggle/input/rl-acrgnet-r2gen` does not exist. The dataset is at
    `/kaggle/input/datasets/raddar/chest-xrays-indiana-university/`.
  - So session 2 as planned would have stopped where the notebook copies `RESUME` (FileNotFoundError), and an
    `EXTERNAL` folder that is not there yields no files: the external rows would have been skipped without an error.
- **Verdict:** fixed in part: X31 found a second place, `/kaggle/input/<slug>`, used for earlier kernels.
- **Changed:**
  - `kaggle_push.py` builds both paths from `/kaggle/input/notebooks/<owner>/` (`INPUTS`).
  - `external_reports` raises when a folder is not there. It runs only with `EXTERNAL` set, so no row that session 1
    trained changes. Tests updated.
  - The notebook's "Checked facts" record the mount layout.
- **Evidence:** the probe's log (`input-layout-probe`, version 1 on Kaggle).

### X31 · 2026-12-15 · Session 2's path before it runs: two more probes and three smoke runs
- **Tried:** what can be checked now, at no GPU cost, of the next GPU steps: where session 2 finds session 1's
  output, and the code added today (the time budget as a setting; the abnormal stratum in the comparison table, X13).
- **Setup:**
  - Kernel `input-layout-probe`, versions 2 and 3, CPU sessions of about a minute: `RESUME_FROM=chexreport-v2-canary3`
    (a notebook kernel, as session 1 is), with the two script kernels and then `smallrl-probe-t4` as
    `EXTERNAL_FROM`. Version 3 lists all of `/kaggle/input`.
  - Three local smoke runs (`RUN=smoke`, the notebook's code cells run as a script, in a scratch venv with the
    notebook's pins: torch 2.15.0, transformers 4.57.6, peft 0.18.1):
    - A: a fresh run, `VARIANTS=dapo`, with one hand-made external file for the 4 synthetic test studies;
    - B: resumed from A, `VARIANTS=dapo,sum`, a second external file, `HOURS=0.00001`;
    - C: resumed from B with the default budget.
  - The gate under the same pins.
- **Result:**
  - Kaggle mounts attached kernels in two places:
    - `rl-acrgnet-r2gen` and `baselines-chexagent` (last run 05:49 and 07:23 UTC) at
      `/kaggle/input/notebooks/sumitjha57/<slug>/`;
    - `chexreport-v2-canary3` (03:10 UTC) and `smallrl-probe-t4` (2026-12-09) at `/kaggle/input/<slug>/`, with
      `v2/results.json` inside.
    - Session 1 (`chexreport-v2-full`) was pushed at 05:36 UTC, between them, so these do not say where its
      output will be. With X30's fix alone, session 2 would still have stopped if it is in the older place.
  - Session 2's two external files hold all 590 test studies of the notebook's split (string uids, none empty),
    and the split built into the notebook has the same three sets as `data/iu_r2gen_split.json`.
  - Smoke A: 46 s, no traceback. `ext_copy` was scored, and `results.json` holds the strata masks. In the
    comparison table, the most-common floor, SFT and `dapo_s0` score 0.500 on the 14-label F1, and 0.000 on the
    5-label F1 and on abnormal studies.
  - Smoke B: "time budget reached; skipping sum_s0", and the new external row was not scored. The report still ran.
  - Smoke C: trained `sum_s0` and scored the new external row; `ext_copy` was kept, not rescored. The provenance
    lists three sessions.
  - The gate: 66 passed, under those pins and under `~/.venvs/lm`.
- **Verdict:** works. Where session 1's output is mounted is still to be seen: a one-minute CPU probe before
  session 2.
- **Changed:**
  - The notebook's `mounted()` uses `/kaggle/input/<slug>` when `/kaggle/input/notebooks/<owner>/<slug>` is not
    there, for `RESUME` and for `EXTERNAL`.
  - `HOURS` (default 11.5) replaces the two hard-coded 11.5 h limits; off Kaggle, set it higher.
  - The report saves the strata masks as `strata` in `results.json`. `scripts/comparison_table.py` adds
    `CheXbert-F1-micro-5` and `CheXbert-example-F1-abnormal` beside the 14-label F1 (X13).
  - Tests: `test_mounted_tries_both_kaggle_layouts`; the comparison-table test covers the abnormal column.
  - The notebook's checked facts record both places; X30's verdict points here.
  - `scripts/kaggle_inputs_probe.py` (C40) is the probe, kept for sessions 2 and 3. Its first run (version 4 of
    the kernel) found canary3 at `/kaggle/input/chexreport-v2-canary3/v2` and `rl-acrgnet-r2gen` under
    `notebooks/` in the same session.
  - No training code changed: rows that session 2 trains match session 1's.
- **Evidence:** the probe's logs (`input-layout-probe`, versions 2–4, on Kaggle). The smoke outputs were
  scratch files and were not kept.

### X32 · 2026-12-15 · The workflow's first run past the checkout
- **Tried:** the push of 1cb0c48 to `main` (X29's fix in it) and the `check` workflow it started.
- **Setup:** run 49518011864 on GitHub; then a local venv with the workflow's exact install list.
- **Result:**
  - The SHA-256 checkout step passed (X29 confirmed), then `./gate.sh` failed: ruff passed and 2 of 66 tests failed
    with "No module named 'PIL'" (`test_load_iu_picks_views_and_keeps_the_split`,
    `test_load_annotation_reads_r2gen_json_and_csv`, which write test images). The install list had no Pillow, and
    neither test had run on GitHub before, since every earlier run stopped at the checkout.
  - With Pillow added, the gate in the replica venv passed: 66.
- **Verdict:** fixed: run 49518548529 passed (checkout, ruff, 66 tests, in 1 min 5 s).
- **Changed:** the workflow installs `pillow`.
- **Evidence:** runs 49518011864 and 49518548529 on GitHub.

### X33 · 2026-12-16 · Full run, seed 0, session 2 of 3
- **Tried:** the 12 variants session 1 did not reach (X19), and the other methods' reports as `ext_` rows (E51).
- **Setup:**
  - Kernel `chexreport-v2-full-part2`, code of 70874c9, `RUN=full`, pushed at 00:51 UTC with
    `RESUME_FROM=chexreport-v2-full EXTERNAL_FROM=rl-acrgnet-r2gen,baselines-chexagent`. The notebook's code differs
    from session 1's (8fc5332) only by additions: `EXTERNAL`, `HOURS` (11.5), `mounted()` and the saved `strata`.
  - The probe before it (C40, a CPU minute): session 1's output is at `/kaggle/input/chexreport-v2-full/v2`, the
    older place, so X30's path alone would have failed; `mounted()` finds it. v1 and CheXagent are under
    `/kaggle/input/notebooks/sumitjha57/`. `baselines-r2gen` is at `/kaggle/input/baselines-r2gen` but holds X22's
    files, without `external_r2gen.json` (X23), so it was left out; session 3 adds it.
  - GPU quota before it: 13.02 of 30 hours left. At about 90 min a variant, about 7 fit before 11.5 h.
- **Result:**
  - The session ran 10.56 h (00:52 to 11:25 UTC), stopped starting rows at its time budget and wrote its report.
    Done: 7 variants (align_sentence, ref, clipcov, random, rft, sft_more, distill), then the 4 `ext_` rows (v1
    base, v1, v1 without attention, CheXagent). 12 of 17 variants are now done; left for session 3: distill_only,
    privileged, g2, vcrl, abnormal.
  - Times: 33 to 88 min a variant from start to row (rft 55, sft_more 33). distill peaked at 8.0 GB, the rest 4.8 to 5.3.
  - CheXbert example F1 (590 test studies): rft 0.571, ref 0.561, distill 0.543, clipcov 0.540, align_sentence
    0.538, sft_more 0.490, random 0.169 (SFT 0.161, the constant normal report 0.538). random stays at SFT, as a
    control should (+0.007).
  - Same pattern as X19: 2 to 25 distinct reports for 590 studies; align_sentence's 5-label F1 is 0 (the constant
    report). On the 171 abnormal studies every row but random is below SFT (-0.01 to -0.16; rft's and ref's
    intervals include 0); the gain is again from the normal studies.
  - rft has the best 5-label F1 of the session (0.321) and the most words (29.6) and distinct reports (21) of the RL rows.
  - The `ext_` rows: CheXagent 0.572 example F1 (343 distinct reports), v1 0.337, v1 without attention 0.447
    (97% of its reports loop a 4-word phrase), v1 base 0.527 (5-label F1 0).
- **Verdict:** finished version, so session 3 can `RESUME_FROM` it. No variant escapes the normal-report
  collapse; rft comes closest on the 5 main findings.
- **Changed:** nothing in the notebook. Dated report: `docs/reports/2026-12-16-full-session2.md`.
- **Evidence:** `runs/full-part2/` (results, reports, log; weights stay on Kaggle), kernel
  `chexreport-v2-full-part2`, checked COMPLETE at 11:52 UTC on 2026-12-16.

### X34 · 2026-12-16 · Released baselines, attempt 3: R2Gen alone, R2GenCMN timed on 16 studies (CPU)
- **Tried:** R2Gen again, alone, so that a finished version holds `external_r2gen.json` for session 3; and R2GenCMN
  on the first 16 test studies (one batch), timed by the runner's new progress lines (X23).
- **Setup:** code of 5ac8e28, `GPU=0`: kernel `baselines-r2gen` version 3 with `ONLY=r2gen`, and the new kernel
  `baselines-r2gencmn` with `ONLY=r2gencmn LIMIT=16`.
- **Result:**
  - R2Gen: 590 reports in 71 min (about 116 s per batch of 16), the same 590 reports as X23 word for word.
    `external_r2gen.json` is now in a finished version (3), which is what other kernels get.
  - R2GenCMN: its one batch of 16 studies took 4,527 s (75 min), against 122 s for R2Gen's first batch: about 37
    times slower. X23's 10.4 h covered about 8 of the 37 batches, and the test set would take about 46 h on a CPU.
    The 16 reports: 5 distinct, 30.7 words on average.
- **Verdict:** R2Gen is ready for session 3. R2GenCMN was slow, not stuck; it needs a GPU session, after the quota
  reset (a 16-study canary first, to time it on the T4).
- **Changed:** nothing.
- **Evidence:** `runs/baselines-r2gen-v3/` and `runs/baselines-r2gencmn/`: logs, status and reports. Kernels
  `baselines-r2gen` version 3 and `baselines-r2gencmn` version 1.

### X35 · 2026-12-16 · Full run, seed 0, session 3: the 5 variants left, on a second Kaggle account

- **Why:** sumitjha57's GPU quota runs out until 2026-12-19. The second account (sumitjhaa, `~/.kaggle/access_token`)
  has its own quota.
- **Changed:** `kaggle_push.py` reads the account from `KAGGLE_USER` (default sumitjha57) and attaches datasets with
  `DATA_FROM=`. Pushed `KAGGLE_USER=sumitjhaa ... full chexreport-v2-full-part3
  VARIANTS=distill_only,privileged,g2,vcrl,abnormal` at 17:50 IST, with no RESUME: session 2's output is private to
  sumitjha57, and the user wanted nothing copied through this Mac. So floors, SFT and the teacher are retrained
  (~2.8 h more, ~11 h in all), and these rows sit on a retrained SFT, not session 2's.
- **Also:** `KAGGLE_USER=sumitjhaa ... script reproduce/baselines.py baselines-medgemma ONLY=medgemma` (full test set)
  pushed at 17:55 IST beside it. It failed at 18:10: this account's session had two T4s, and Keras put MedGemma's
  layers on cuda:0 and cuda:1 (`Expected all tensors to be on the same device`, RMSNormalization in the vision
  encoder; the X28 canary ran on a CPU). Fix: the runner gets `CUDA_VISIBLE_DEVICES=0`. Re-pushed 18:30 IST.
- **Result:** running.

### X36 · 2026-12-17 to 12-18 · FORA and CheXpert Plus images on the IITGN cluster: streamed, shrunk, checked

- **Why:** a second, large dataset for the paper without MIMIC-CXR (no PhysioNet credentials). My account may use
  200 GB; the originals are 1.8 TB (FORA) and 720 GB (CheXpert Plus).
- **Setup:** `scripts/hpc_dl/shrink_remote.py` reads each zip from Hugging Face (FORA) or Redivis (CheXpert Plus) in
  16 MB byte ranges, shrinks every image in memory to 1024 px (longest side), greyscale JPEG quality 90, and writes
  only that; no original touches the disk. FORA's 16-bit JPEG-LS is decoded with `imagecodecs` and its own display
  window (metadata), as its README does. CheXpert Plus: only the 59,441 images of studies with a Findings section.
  Two SLURM CPU jobs (`small`, 8 cores), self-resubmitting (`docs/hpc/PLAN.md` §5).
- **Result:**
  - FORA: all 392 zips, **302,772 images, 41 GB**; job 288975 (16 h 28 min) plus 289099 (12 min, round 1).
    One `IncompleteRead` (a cut-off download) failed one zip; the job resubmitted itself and redid it.
  - CheXpert Plus: 5 zips, **59,441 images, 11 GB**; job 288976 (5 h 40 min), 0 errors.
  - Size per image: FORA ~131 KB, CheXpert Plus ~176 KB (IU-Xray at the same settings: 113 KB).
  - Checks (pandas + PIL): 1,000 random images of each found, 150 decoded, all 1024 px greyscale; no patient in two
    official splits (FORA 0 of 193,667, CheXpert Plus 0 of 27,361). FORA: 286,561 studies, train 257,596 and val
    28,965, no test split; 95% of studies have one image. CheXpert Plus (Findings studies): 48,148 studies, train
    48,086 and valid 62, no test split. Findings median 60 words (FORA), 54 (CheXpert Plus).
- **Verdict:** both sets usable at 52 GB together; quota 87 of 200 GB.
- **Changed:** `IncompleteRead` is now retried in place (0da3c28). The RAD-DINO feature cache (442 KB a study), not
  the images, is the space risk: FORA cached whole would be ~127 GB (PLAN §5).
- **Evidence:** `docs/hpc/LOG.md` (2026-12-17, 12-18); cluster logs `~/setup_logs/dl_shrink_{fora,cxp}.log`.

### X37 · 2026-12-18 · FORA and CheXpert Plus as annotation CSVs (the loader), with report lengths

- **Why:** the notebook already reads any dataset as a CSV (`DATA=annotation`); FORA and CheXpert Plus need one
  each, and neither has a test split.
- **Setup:** `scripts/make_annotations.py`, a `small` CPU job (69 s). Rules in `docs/hpc/PLAN.md` §5: Findings
  only (as IU); the IU loader's view rule; whole-patient splits, seed 0; FORA test from its official val, the rest
  of that val held out; CheXpert Plus test = its 62 official valid studies + train patients; val >= 1,000 studies;
  rows shuffled so `MAX_STUDIES=N` is a random N. Its asserts passed (no patient in two splits, no official val
  in our train or val, 1-2 images a study, 500 random images exist).
- **Result:**

  | | FORA | CheXpert Plus |
  |---|---|---|
  | Studies: train / val / test | 256,595 / 1,001 / 2,000 (+26,965 held out) | 45,148 / 1,000 / 2,000 |
  | Patients: train / val / test | 173,142 / 723 / 1,334 | 25,595 / 565 / 1,201 |
  | Studies with two images | 15,732 | 8,930 |
  | Findings in Qwen3 tokens (+EOS): median / p95 / p99 | 92 / 125 / 206 | 84 / 211 / 309 |
  | Longer than `MAX_NEW` = 96 / longer than 160 | **26.4%** / 2.0% | **39.0%** / 12.0% |

  CheXpert Plus: in 1,699 study folders the images carry different reports (`patient_report_date_order` differs;
  often only the de-identified dates differ). A study keeps its first image's report and only the images written
  up in it: 1,801 images left out.
- **Verdict:** inputs ready for the dataset canaries (ROADMAP H2b).
- **Changed:** `MAX_NEW` = 96 (IU's reports fit) would cut a quarter of FORA's and two fifths of CheXpert Plus's
  targets mid-sentence, in training and in generation. These sets need about 160 (FORA, 2% cut) and 224-256
  (CheXpert Plus, p95 211); the canaries price it, H2c decides.
- **Also:** the first two runs stalled at `import transformers` (torch alone took 81 s on the login node) while my
  monitor swept 360k files every 10 s (section 3); the script now uses `tokenizers` only.
- **Evidence:** cluster `~/data/annotations/{fora,chexpert_plus}.{csv,json}` (the CSVs hold report text: never in
  the repo); `~/setup_logs/annotations.log`; `docs/hpc/LOG.md`.

### X38 · 2026-12-18 · Cluster canary H2: IU-Xray on an IITGN GPU

- **Why:** before any cluster run counts: does the notebook run on a V100 or P100, with this env, and how fast
  against a T4 (X13: 64 min for the canary on a T4)? `docs/hpc/ROADMAP.md` H2.
- **Setup:** `scripts/hpc_run.sbatch` (new: PLAN §4's template plus a quota guard that refuses to start with less
  than 20 GB free, and a print of GPU, driver, torch and Hugging Face reachability). Today's code (rsync, PLAN §2).
  `sbatch -J chex-canary-iu -t 06:00:00 --export=ALL,RUN=canary,OUT=runs/canary-iu,IU_DIR=$HOME/data/iu`.
- **Result:** submitted 18:54 IST as job 289249. It waited 46 h, ran 2026-12-20 17:03-17:20 on gpu04
  (V100-PCIE-32GB, driver 575.57.08; torch 2.14.1+cu126 sees it) and **failed before the first cell**:
  `Kernel didn't respond in 60 seconds`. On the slow shared disk `conda activate` took 3 min and `import torch`
  several; the kernel's own imports passed nbconvert's 60 s default. Fix: `startup_timeout=1800`. The log's blank
  Hugging Face line was my check, not the node: under the anaconda module's `LD_LIBRARY_PATH` the system curl fails
  (error 43); now tested with Python, cache only if unreachable. `openjdk` is loaded for METEOR (scored in the env).
  Resubmitted 2026-12-20 20:16 as job **290037**; SLURM's estimate 2026-12-21 11:20.
  Job 290037 ran 2026-12-21 10:32-11:48 on gpu06 (V100-PCIE-32GB) and did every row: SFT 0.77 min, teacher
  0.28 min, the 17 RL variants 1.0-1.3 min each (19.5 min in all; 2.9-3.3 min each on a T4, X13), 0.12 s a report,
  peak 4.2-7.5 GB (distill, with the 1.7B teacher, the most: a 16 GB P100 fits it). METEOR scored (Java module).
  The notebook took 1.00 h; 14 of 17 rows score the most-common floor, as on the T4 (no signal at 64 studies). It
  **failed in its last cell**: `ModuleNotFoundError: matplotlib` (the RL-curve figure). Its outputs landed in
  `smallrl/runs/canary-iu/` (a relative OUT; the kernel runs in `smallrl/`), moved to `runs/canary-iu/`. Report:
  `docs/reports/2026-12-21-cluster-canary-iu.md`. **Verdict: H2 passes** (GPU, env, speed, memory); the two faults
  led to X39.

### X39 · 2026-12-21 · Failsafe for cluster runs: checks, repairs, retry, requeue

- **Why:** two GPU jobs lost to faults a check finds in minutes (X38), each after days in the queue. The user asked
  for a failsafe at every failure point, inference and guardrails included. Every point and its guard:
  `docs/hpc/FAILSAFE.md`.
- **Setup:** `scripts/hpc_requirements.txt` (22 pins), `scripts/hpc_check.py` (`pre [--fix]`, `post`),
  `scripts/hpc_run.sbatch` (absolute OUT, check before the notebook, working GPU, watchdog, one resuming retry,
  requeue before the time limit), `scripts/hpc_setup.sh` (idempotent installer); notebook: `atomic()` writes, report
  title with the real dataset and GPU.
- **Result (2026-12-21, cluster):** every guard tested passed. `pre` caught the missing matplotlib (exit 1), `--fix`
  installed it; FORA and CheXpert Plus at `MAX_STUDIES=2000`: every image of 5,001 / 5,000 studies there, none broken;
  `post` on the canary: 18 of 18 rows, finite, looping reports flagged. Job script with test notebooks: one resuming
  retry after a `ModuleNotFoundError`; no retry after an `assert`; the watchdog stopped a hang; a second job on a busy
  `OUT` refused; the resume check refuses rows made with other settings. Real SLURM requeue (job 290696, CPU):
  requeued at the signal, restarted under the same id, stopped at `MAX_REQUEUE`. Fixed on the way: leftover watchdog
  sleeps, an unfinished run shown as COMPLETED (now exit 4). Unconfirmed: a requeued job's place in the FIFO queue
  (its submit time is reset). Tests: `docs/hpc/FAILSAFE.md`.

### X40 · 2026-12-21 · Cluster canaries H2b: FORA and CheXpert Plus, one job

- **Why:** the numbers to size the full FORA and CheXpert Plus runs with Yogesh sir (ROADMAP H2c): minutes and GB a
  study, peak memory, report length; and every variant once on each dataset before a long run. Chosen before IU seeds
  1-2 (H3) because seed 0 is now complete (all 17 variants, 3 Kaggle sessions) and still writes 2-25 distinct reports
  for 590 test studies, CheXbert example F1 0.49-0.57 against the most-common floor's 0.54 (random 0.17): worth a
  word with Yogesh sir before a day of GPU on two more seeds of it.
- **Setup:** job 290992, `RUN=canary MAX_STUDIES=2000` (train/val/test 2000/1001/2000 FORA, 2000/1000/2000 CheXpert
  Plus), `DATA=annotation`, all 17 variants, seed 0, fp16, V100 or P100, limit 36 h; `hpc_run.sbatch` with
  `DATASETS="fora chexpert_plus"` runs FORA then CheXpert Plus in one job (one wait in the queue). Out:
  `runs/canary-fora/`, `runs/canary-chexpert_plus/`. Checked before: `hpc_check.py pre --fix` (images of all
  10,001 studies there, none broken), and the two-dataset mode on the login node (W1, W2 in `docs/hpc/LOG.md`).
- **Result:** no result: 290992 failed at launch 2026-12-22 12:11:43 on gpu02 (ExitCode 0:53, no output: the script
  never started), 3 s after the node's slurmd came back from the reboot that ended the 20:08 outage (LOG 2026-12-22).
  Resubmitted with the user's go-ahead at 13:01, after a 77-s test job passed on gpu03 (LOG): job **293127**, RUNNING
  on gpu03 (V100); FORA's notebook started 13:01:53.
  FORA done 2026-12-23 00:27 IST, notebook exit 0, 11.4 h on the V100 (local copy `runs/hpc-canary-fora/`: results,
  report, curves). All 17 variants and 18 rows the config asks for. Timing: SFT ~52 min, teacher ~38 min, an RL row
  ~7.4 min of training (sft_more 10.7) but ~34 min with scoring 2000 test studies; peak 7.5 GB. Reports ~56 words
  (references' floor rows 60-68). CheXbert-F1-micro-14: most-common floor 0.362, nearest-neighbour 0.406, template
  0.403, SFT 0.388; best rows vcrl 0.455, value 0.454, sft_more 0.441, distill_only 0.433; dapo/sum/dara/clipcov/g2
  0.36-0.38, at or under SFT. Unlike IU X-Ray, 35-58 distinct reports of 2000 and 5 rows clear the floor by 0.07-0.09,
  but RadGraph-F1-partial sits at 0.52-0.55 for every row, as nearest-neighbour's 0.539 (copied-train-report rate
  ~0.6). CheXpert Plus started 00:27 in the same job; ~12 h at FORA's pace.
  CheXpert Plus done 2026-12-23 11:36 IST, notebook exit 0 after 11.1 h, but **job exit 3**: `hpc_check.py post`
  found 17 of 18 rows, `abnormal_s0` missing. Not a crash: the notebook's time budget (`CFG["HOURS"]`, sized for
  Kaggle's 12 h) skipped it ("time budget reached; skipping abnormal_s0"), as the slowest-row estimate no longer fit.
  Local copy `runs/hpc-canary-chexpert_plus/`. Timing as FORA: an RL row ~7.6 min of training (sft_more 9.6, rft 4.5);
  peak 7.5 GB; reports ~45 words (SFT 44, teacher 32; references' floor rows ~60). CheXbert-F1-micro-14: most-common
  floor 0.032 (its report is 1 word long, worth a look: unconfirmed why), nearest-neighbour 0.458, wrong-patient
  0.368, template 0.576, SFT 0.292, teacher 0.355; RL rows 0.24-0.33 (best ref 0.330, value_sentence 0.307, sft_more
  0.308; worst rft 0.242), all under the template and nearest-neighbour floors. RadGraph-F1-partial 0.16-0.17 for
  every row (floors 0.12-0.16). 129-275 distinct reports of 2000; copied-train-report rate 0 for every RL row but
  sft_more (0.17); 42-53% of reports repeat a 4-word phrase (the post check's WARNs). To finish: `abnormal_s0` alone,
  resuming this folder (~40 min on the V100), only with the user's go-ahead.
  With the user's go-ahead: job 296452 (V100, `VARIANTS=abnormal`, same folder, "same settings: the run resumes"),
  15:37-16:19, exit 0, post check 18 of 18. abnormal_s0: CheXbert-F1-micro-14 0.333 (the best RL row here, beside
  ref 0.330), micro-5 0.267, RadGraph 0.163, 8.3 min of training, 46% of reports loop. CheXpert Plus canary complete.

### X41 · 2026-12-21 · Seed 0 complete: session 3, and the comparison table

- **Why:** the last 5 variants of seed 0 (session 3), and the E51 comparison table over all 17.
- **Setup:** session 3 = `sumitjhaa/chexreport-v2-full-part3` (second account; T4, 10.2 h, finished 2026-12-16),
  fresh: session 2's output is private to the first account, so it trained its own SFT and teacher. Report:
  `docs/reports/2026-12-16-full-session3.md`. `scripts/comparison_table.py` now merges sessions: rows equal to earlier
  ones are dropped, a fresh session's rows are labelled `[folder]`, and files with other test studies or another order
  are refused (test added). Before merging: the test studies and their order, the 4 floor rows and the template row are
  identical to the last digit in sessions 2 and 3 (one scorer, one test set); the settings differ only in VARIANTS,
  EXTERNAL, GIT_COMMIT, RESUME; the notebook is the same at both commits (70874c9, 2024387).
- **Result:** `docs/reports/comparison.md` (`python scripts/comparison_table.py runs/full/v2/results.json
  runs/full-part2/v2/results.json runs/kaggle-full-part3/v2/results.json docs/reports/comparison.md`): 17 variants, 2
  SFT and 2 teacher rows, floors, 4 external rows, then the quoted rows. Every variant writes 2-25 distinct reports for
  590 test studies; CheXbert-F1-micro-14 0.50-0.59 against the most-common floor's 0.54 (random reward 0.18);
  RadGraph 0.31-0.39 for most RL variants against floors 0.26-0.28.
- **Finding: SFT does not reproduce across sessions.** Same seed (`seed_all(0)` before it), code, packages and GPU type;
  the image probe reproduces exactly (validation AUROC 0.7828 in both), but SFT's first epoch already differs (train
  NLL 1.4675 vs 1.4704), early stopping ends after 4 vs 5 epochs, and the two writers differ widely: CheXbert example
  F1 0.16 vs 0.56, 14 vs 7 distinct reports, 20 vs 14 words. Likely non-deterministic GPU arithmetic in fp16 training,
  amplified by training and early stopping (unconfirmed). So rows trained from different SFT runs are not comparable;
  the table labels session 3's. Next: TODO §2 (Yogesh sir).

### X42 · 2026-12-22 · Kaggle while the cluster's GPUs are down: seed 0's 5 variants from session 1's SFT, MedGemma scored, R2GenCMN timed

- **Why:** no GPU node of the IITGN cluster has responded since 2026-12-21 20:08 (`docs/hpc/LOG.md`); the user: run
  things on Kaggle separately. Neither account has run anything since 2026-12-16, so both have this week's quota
  (reset 2026-12-19). Seeds 1 and 2 still wait for the talk with Yogesh sir (TODO §2).
- **Setup:** pushed 00:08-00:11 IST from commit 03d9e82, T4. `KAGGLE_API_TOKEN` may name a token file, so the first
  account runs with `KAGGLE_USER=sumitjha57 KAGGLE_API_TOKEN=~/.kaggle/access_token2057` and no token in a command.
  1. `sumitjha57/chexreport-v2-full-part4`: `kaggle_push.py full chexreport-v2-full-part4
     RESUME_FROM=chexreport-v2-full-part2 VARIANTS=distill_only,privileged,g2,vcrl,abnormal`. Session 3's 5 variants
     again, from session 1's SFT and teacher (kept by RESUME), so all 17 variants of seed 0 share one SFT (X41).
     ~7.5 h (5 x ~1.5 h).
  2. `sumitjha57/baselines-r2gencmn` version 2: `kaggle_push.py script reproduce/baselines.py baselines-r2gencmn
     SPLIT_JSON=@data/iu_r2gen_split.json ONLY=r2gencmn LIMIT=16`: the 16-study timing on a T4 before the test set (X34).
  3. `sumitjhaa/chexreport-v2-full-part3-ext`: `KAGGLE_USER=sumitjhaa kaggle_push.py full chexreport-v2-full-part3-ext
     RESUME_FROM=chexreport-v2-full-part3 VARIANTS=distill_only,privileged,g2,vcrl,abnormal
     EXTERNAL_FROM=baselines-medgemma`. Every variant row is kept, so it only scores MedGemma's reports
     (`external_medgemma.json`: 590 reports, the test set) as `ext_medgemma`. On the second account because
     MedGemma's output is private to it; nothing copied through the Mac.
  Each watched by `scripts/kaggle_watch.sh` in the background.
- **Result:** R2GenCMN's timing COMPLETE at 00:14: 16 studies in 13 s on the T4 (the whole kernel ~70 s), so its test
  set takes ~8 min (`runs/baselines-r2gencmn-t4/`). Its test-set push at 00:17 was refused, "Maximum batch GPU session
  count of 2 reached": Kaggle refuses a third GPU session on an account, it does not queue it. So it goes after part4,
  and seeds-b scores it (X43). part3-ext COMPLETE at 00:18 (0.06 h): `ext_medgemma` on the 590 test studies,
  CheXbert-F1-micro-14 0.582 (0.542-0.623), CheXbert example F1 0.566, RadGraph-F1-partial 0.371 (0.361-0.381), BLEU-4
  0.084, 31.5 words, 117 distinct reports (our variants: 2-25). The tokenizer warned twice of a sequence of 605 > 512
  tokens, so a few long reports may be cut for scoring (unchecked). Report: `docs/reports/2026-12-22-medgemma-scored.md`;
  local copy `runs/kaggle-full-part3-ext/`.
  part4 COMPLETE at 07:40 IST (all rows done in 7.43 h; SFT and teacher not retrained: its `sft` row is session 1's,
  CheXbert-F1-micro-14 0.176). Test rows, CheXbert-F1-micro-14 / RadGraph-F1-partial / words: distill_only 0.536 /
  0.272 / 14.7, privileged 0.540 / 0.359 / 12.0, g2 0.569 / 0.340 / 27.3, vcrl 0.546 / 0.359 / 12.0, abnormal 0.579 /
  0.335 / 18.5. So all 17 variants of seed 0 share session 1's SFT, and `docs/reports/comparison.md` is rebuilt from
  part4 alone (it holds sessions 1 and 2) plus `ext:` part3-ext's `ext_medgemma`: no row is labelled with a session
  now. `comparison_table.py`: `ext:<file>` takes only a file's `ext_` rows (test extended; it passes, run on its own:
  the full gate needs the project's environment). Report: `docs/reports/2026-12-22-full-part4.md`; local copy
  `runs/kaggle-full-part4/`. R2GenCMN's test set (version 3, pushed 07:42) COMPLETE at 07:45: 590 reports in 140 s
  on the T4 (`external_r2gencmn.json`, the authors' code at df4aac9 and released IU X-Ray model, v2's test split;
  local copy `runs/baselines-r2gencmn-t4-test/`); seeds-b scores it as `ext_r2gencmn` (X43).

### X43 · 2026-12-22 · Seeds 1 and 2 on Kaggle, from session 1's SFT

- **Why:** the user's go-ahead (2026-12-22): start seeds 1 and 2 now on Kaggle, both from session 1's SFT, without
  waiting for the talk with Yogesh sir (TODO §2). The cluster's GPUs are down (X42), so ROADMAP H3 moves here.
- **Setup:** `sumitjha57/chexreport-v2-seeds-a`, pushed 00:16 IST from 546a554: `KAGGLE_USER=sumitjha57
  KAGGLE_API_TOKEN=~/.kaggle/access_token2057 kaggle_push.py full chexreport-v2-seeds-a
  RESUME_FROM=chexreport-v2-full-part2 SEEDS=1,2`. RESUME copies session 2's output (its rows, session 1's SFT and
  teacher) into the new output, so every session of the chain keeps that one SFT, and the seeds measure RL's spread,
  not SFT's (X41). All 17 variants a seed in the default order, seed 1 first; ~7 a session within `HOURS=11.5`, so ~5
  sessions (~54 T4-hours), each resuming from the one before (-b, -c, ...). The notebook differs from session 2's
  (70874c9) only in atomic file writes and table captions (6bd1427). Only the first account can run them: session 1's
  SFT is private to it, so its ~30 GPU-hours a week set the pace.
- **Result:** seeds-a COMPLETE 10:05 IST (9.8 h; rows done at 9.77 h): seed 1's first 7 variants (dapo to ref); the
  time budget skipped the rest. SFT not retrained: the log goes from the probe straight to dapo, and its `sft` row
  is session 1's (CheXbert-F1-micro-14 0.176); its 12 seed-0 rows equal part4's. CheXbert-F1-micro-14, seed 1 /
  seed 0: dapo 0.540/0.574, sum 0.579/0.589, dara 0.568/0.547, value 0.579/0.540, value_sentence 0.584/0.579,
  align_sentence 0.540/0.540, ref 0.543/0.578. The same variant moves up to 0.039 between seeds, as much as most
  gaps between variants. Still 1 to 17 distinct reports of 590 (align_sentence_s1: 1, dapo_s1: 2). Report
  `docs/reports/2026-12-22-seeds-a.md`; `comparison.md` rebuilt (no session labels).
  seeds-b pushed 10:09 IST from 309e3ce: `... full chexreport-v2-seeds-b RESUME_FROM=chexreport-v2-seeds-a SEEDS=1,2
  EXTERNAL_FROM=baselines-r2gencmn HOURS=9`. HOURS=9: part4 (7.5 h) and seeds-a (9.8 h) leave ~12.6 h of the first
  account's ~30 this week; at seed 0's speeds (training minutes + ~13 min scoring a row) 9 h fits 6 variants
  (clipcov to distill_only), and 10 h no more. seeds-b COMPLETE 18:55 IST (8.7 h): seed 1's next 6 variants and
  R2GenCMN's 590 test reports (`ext_r2gencmn`); the time budget skipped privileged_s1 on. SFT not retrained (no SFT
  lines in the log, `sft` row 0.176), and seeds-a's 39 rows came through unchanged. CheXbert-F1-micro-14, seed 1 /
  seed 0: clipcov 0.559/0.545, random 0.498/0.182, rft 0.578/0.583, sft_more 0.568/0.500, distill 0.551/0.547,
  distill_only 0.539/0.536. random moves 0.316 between seeds, and both seeds sit below the most-common-report floor
  (0.540); sft_more moves 0.068, the other four 0.014 at most. 8 to 41 distinct reports of 590 (sft_more_s1: 41, the
  most of any row trained here). ext_r2gencmn: CheXbert-F1-micro-14 0.543, just above that floor, and
  CheXbert-F1-micro-5 0.061, but the highest BLEU-1 (0.395), BLEU-4 (0.138) and CIDEr (0.530) of all measured rows;
  RadGraph-F1-partial 0.359, 24 distinct reports. Report `docs/reports/2026-12-22-seeds-b.md`; `comparison.md`
  rebuilt from part4, seeds-b and `ext:` part3-ext. 13 of seed 1's 17 variants done; 21 left (privileged, g2, vcrl,
  abnormal, all of seed 2).
  seeds-c pushed 18:59 IST from b65f788 (the notebook as in 309e3ce): `... full chexreport-v2-seeds-c
  RESUME_FROM=chexreport-v2-seeds-b SEEDS=1,2 HOURS=3.5`. ~3.8 h of the week's ~30 GPU-hours left; 3.5 h fits
  privileged and g2 (~2.5 h), and vcrl would not start. seeds-c COMPLETE ~21:15 IST (2.3 h): SFT not retrained
  (`sft` row 0.176), seeds-b's 46 rows unchanged. CheXbert-F1-micro-14, seed 1 / seed 0: privileged 0.540/0.540 (the
  floor; 2 and 1 distinct reports), g2 0.582/0.569 (CheXbert-F1-micro-5 0.314/0.229; 13 and 12 distinct). Report
  `docs/reports/2026-12-22-seeds-c.md`; `comparison.md` rebuilt from part4, seeds-c and `ext:` part3-ext. 15 of
  seed 1's 17 done; 19 left (vcrl, abnormal, all of seed 2). ~1.5 h of the week's GPU hours left: none pushed until
  the reset (Sat 2026-12-26 05:30).
  Second account, with the user's go-ahead (2026-12-23; X35's rule of copying nothing through the Mac lifted for
  this): seeds-c's output (`runs/kaggle-seeds-c/v2`, 2.6 GB: session 1's SFT, teacher, features, 48 rows) uploaded
  as the private dataset `sumitjhaa/chexreport-v2-seeds-c-out`. Kaggle unzips it at its top level, mounted at
  `/kaggle/input/datasets/sumitjhaa/chexreport-v2-seeds-c-out` (CPU probe `sumitjhaa/seeds-dataset-probe`, 1 min).
  Pushed 01:45 IST from 43a0ce6, both with `KAGGLE_USER=sumitjhaa ... DATA_FROM=sumitjhaa/chexreport-v2-seeds-c-out
  RESUME=/kaggle/input/datasets/sumitjhaa/chexreport-v2-seeds-c-out`, side by side: `chexreport-v2-seeds-d
  SEEDS=1,2 VARIANTS=vcrl,abnormal,dapo,sum,dara,value,value_sentence` (seed 1's last 2, seed 2's first 5) and
  `chexreport-v2-seeds-e SEEDS=2 VARIANTS=align_sentence,ref,clipcov,random,rft,sft_more,distill` (7 of seed 2).
  ~10 h each at seeds-b's ~1.45 h a variant. Left after them: seed 2's distill_only, privileged, g2, vcrl, abnormal.
  Note: in zsh an unquoted `$VAR` holding several KEY=value words stays one argument; the first push sent the
  RESUME path inside DATA_FROM and Kaggle refused it as a model source.
  seeds-d COMPLETE 11:49 IST (658 min), seeds-e 13:33 (605 min); neither retrained SFT (`sft`, `teacher_sft`, floors
  identical to seeds-c). CheXbert-F1-micro-14: seed 1 vcrl 0.540 (the floor, 2 distinct reports), abnormal 0.579;
  seed 2 vcrl 0.566, abnormal 0.571, dapo 0.576, sum 0.585, dara 0.580, value 0.590, align_sentence 0.540 (1
  distinct), ref 0.564, clipcov 0.576, random 0.211, rft 0.577, sft_more 0.553, distill 0.561. seeds-d's time budget
  skipped `value_sentence_s2`. Seed 1 complete (17 of 17); seed 2: 13 of 17, left value_sentence, distill_only,
  privileged, g2. Reports `docs/reports/2026-12-23-seeds-{d,e}.md`; `comparison.md` rebuilt from part4, seeds-d,
  seeds-e and `ext:` part3-ext.
  seeds-f pushed 13:50 IST from efbb31d on the second account (~9 of its week's GPU-hours left after -d and -e):
  `KAGGLE_USER=sumitjhaa ... full seeds-f RESUME_FROM=chexreport-v2-seeds-d SEEDS=2
  VARIANTS=value_sentence,distill_only,privileged,g2 HOURS=7.5` (kernel `sumitjhaa/seeds-f`: the short name is my
  slip, harmless). ~6 h at ~1.45 h a variant, ~2026-12-23 20:00; then seed 2 is complete.
  Three-seed summary (before seeds-f; 4 variants at 2 seeds): `python scripts/seed_summary.py
  docs/reports/seeds-summary.md runs/kaggle-full-part4/v2/results.json runs/kaggle-seeds-{d,e}/v2/results.json`.
  Per-study CheXbert example F1 over seeds, paired bootstrap: the best rows (sum, value_sentence, rft, abnormal, g2)
  beat the always-normal floor by only +0.02-0.03 (CIs exclude 0) and dapo by +0.01; align_sentence and privileged
  are the floor exactly; random -0.25. Every row still writes 1-41 distinct reports for 590 studies. The CIs resample
  studies, not seeds.
  On the 171 abnormal studies (a normal template scores 0 there; now the summary's headline column), example F1 is
  low everywhere (0.00-0.13) but sum (+0.065 [+0.042, +0.091] vs dapo), rft (+0.060) and value_sentence (+0.056)
  clear dapo: the plain reward sum beats the GDPO mix dapo uses. random scores 0.120 there by naming findings at
  random (0.21 overall), so the abnormal column is read beside the overall one, never alone.

### X44 · 2026-12-22 · A guard for jobs that SLURM fails at launch (cluster test)

- **Why:** 290992 waited 19 h and then failed in 0 s on a node that had just rebooted (X40), before `hpc_run.sbatch`
  ran, so none of its guards could act; the user asked for a stronger pipeline.
- **Setup:** `scripts/hpc_submit.sh` submits the job and a 1-core guard job on `small` (`--dependency=afternotok`,
  `--kill-on-invalid-dep=yes`). The guard resubmits a FAILED job that ran ≤ 5 s, after `RETRY_DELAY` (300 s), at most
  `LAUNCH_TRIES` (3) launches, and logs to `runs/hpc_guard.log`; a job that ran longer is left for me. The watcher now
  says why a job waits and adds the guard's lines to its END report. Unit test with stub SLURM commands
  (`test_hpc_submit_guard_resubmits_only_a_launch_failure`); then stub jobs on the cluster.
- **Result:** the first cluster test caught two faults: cn02's `/tmp` is full, so bash here-strings failed, and `sacct`
  is empty for a while after a job ends; the guard logged "ended unknown" and did nothing. Fixed: `scontrol` first,
  bash regex, no temp files. Second test passed: a failing job was resubmitted once and then stopped at the launch
  limit; the guard of a job that ended well was cancelled by SLURM. 293127 was submitted before the guard existed
  and is past its launch, so it has none.

### X45 · 2026-12-23 · Why SFT scores under the always-normal floor on IU X-Ray, and a clean-data test

- **Why:** session 1's SFT scores CheXbert-F1-micro-14 0.176 against the always-normal floor's 0.540, and every RL
  row starts from it; the three-seed summary (`docs/reports/seeds-summary.md`) puts the best RL rows only
  +0.02-0.03 above the floor.
- **Finding (checked 2026-12-23):** SFT writes one report for 348 of 590 test studies: "The heart and lungs have XXXX
  XXXX in the interval. Both lungs are clear and expanded. Heart and mediastinum normal." CheXbert (the
  cluster's copy, on the login node) labels that first sentence *cardiomegaly*, and also "... have not changed in the
  interval": a scorer trap, so 65% of SFT's reports carry cardiomegaly. IU-Xray masks words as XXXX in 43% of its
  3,337 findings (12% of 15,466 sentences, `indiana_reports.csv` on the cluster); this sentence is in 65 reports
  (2%) yet SFT picks it for 59%: the decoder's single most likely opening. The notebook never cleaned XXXX.
- **Change (5f8e45e):** `CLEAN_XXXX=1` drops sentences with XXXX from train and val reports (test references as
  published, so scores stay comparable); E19 reward term `findings` (over the 13 findings: found / (found + missed
  + 0.5 invented): a miss costs twice an invention) and the variant `findings` (dapo with
  `rewards=setdist+findings+radgraph`; validation still on REWARDS); per-variant `rewards` option. Self-checks
  added; gate 69 passed. Both off by default: earlier runs and resumes unchanged.
- **Setup:** two cluster jobs, identical but for CLEAN_XXXX, both on the P100 partition (SFT does not reproduce
  across runs, X41, so each arm trains its own): `RUN=full DATA=iu VARIANTS=dapo,sum,findings,abnormal SEEDS=0
  HOURS=20`, OUT `runs/iu-clean1` (job 296457) and `runs/iu-clean0` (296459), submitted 15:55 with `hpc_submit.sh`
  (1 day). One GPU per user (QOSMaxGRESPerUser), so they run one after the other behind 296452.
- **Result, clean arm (296457, 15:53-22:42, exit 0; `runs/hpc-iu-clean1/`):** this arm's own SFT scores
  CheXbert-F1-micro-14 0.576 / micro-5 0.332 / example F1 0.561, against the floor's 0.540 / 0.000 / 0.538 (session 1's
  SFT: 0.176). `findings` 0.578 / 0.333 / 0.560, RadGraph 0.377 (SFT 0.263), BLEU-4 0.083; `abnormal` 0.576 / 0.332 /
  0.558; `sum` 0.561 / 0.171; `dapo` 0.540 / 0.000 (collapsed to the normal template). One seed: SFT does not
  reproduce across runs (X41), so whether the clean data or this SFT's luck lifted it waits for the control arm
  (296459, started 22:42).

### X46 · 2026-12-23 · FORA at 30,000 training studies (the first run past a canary)

- **Why:** the canaries (X40) gave FORA's costs, and FORA at 2000 studies already cleared its floor by 0.07-0.09 with
  35-58 distinct reports, against IU X-Ray's +0.02-0.03 (X43): more data is the likeliest lever.
- **Change (this commit):** `MAX_EVAL` caps val and test apart from train, so the test set stays the canary's first
  2000 studies (rows comparable with X40) while train grows 15x.
- **Setup:** job 296462 (guard 296463), `RUN=full DATA=annotation ANNOTATION=~/data/annotations/fora.csv
  MAX_STUDIES=30000 MAX_EVAL=2000 SFT_EPOCHS=4 VARIANTS=dapo,sum,value_sentence,rft,abnormal,findings,sft_more
  SEEDS=0 HOURS=44`, OUT `runs/fora-30k`, limit 2 days, V100 or P100. Checked: `hpc_check.py pre --fix` passed;
  all 34,823 images of the 33,001 studies exist (the pre check samples 2000 studies). Cost from the canary (V100):
  features ~0.1 s a study, SFT 0.19 s a study an epoch (~1.6 h an epoch here), a report 0.17 s; estimate ~18 h
  (unconfirmed). Queued behind X45's two jobs (one GPU per user).
- **Result:** pending.

### X47 · 2026-12-23 · Newer methods against entropy collapse: from smoke to canary to IU to FORA

- **Why:** the user asked for the latest methods, tried small first. Our logs (seeds-d, -e): `kept` 1.0 at every
  step in every variant, so no group is ever silent and the all-equal-group fallbacks (OraPO, E29, E31) are dropped;
  entropy 1.28 -> 0.35-0.64 over 150 steps (dapo 0.42, vcrl 0.35, value 0.64), with 1-41 distinct test reports.
  Search of 2026 papers (LITERATURE Part 9): UCPO (R730) and positive-advantage collapse (R736, with NSR R177).
- **Change (7d4da3c):** variants `ucpo` (E80, M34) and `nsr` (E81, M35), both vs `sum` (the best on abnormal
  studies, X43), plus `findings` (E19, M33, X45). The scorer now loads what the chosen variants' rewards need.
- **Ladder:** (1) self-checks + gate 69 passed; (2) CPU smoke, `RUN=smoke VARIANTS=sum,ucpo,nsr` (all cells run
  with a no-jupyter runner): passed; nsr's advantage RMS 0.50 vs sum's 0.71, ucpo = sum as expected at G=2;
  (3) IU canary on a T4, `sumitjha57/chexreport-v2-canary-new` (`VARIANTS=sum,findings,ucpo,nsr HOURS=1.2`,
  from 7d4da3c): trained nothing: with `HOURS=1.2` the time rule (no row may start that would end past HOURS,
  1.5 h assumed before a row has run) skipped all four (~10 min of GPU used). Re-pushed with `HOURS=3` from ea281a1
  16:50: passed (0.51 h, exit 0; `runs/kaggle-canary-new/`): all four rows trained and scored with no error; the canary's
  test set is too small to rank them (every row ties the floor at 0.538). (4) IU full, 3 seeds, from session 1's SFT so the rows join `seeds-summary.md` (after the
  Kaggle reset 12-26); (5) the winners into FORA (X46's next run).
- **Result:** pending.

## 3. Bugs and traps caught by checks

Bugs that have a run entry are not repeated here.

| What | How found | Effect if missed | Fix |
|---|---|---|---|
| SCST with group normalisation of several reward terms | engine test | NaN: one greedy sample has no spread | SCST sums the terms |
| Full logits for 128 sequences × 410 positions × 151k words | arithmetic | about 16 GB | `logits_to_keep=T+1` |
| Log-ratios exponentiated before masking | review | overflow on padding | mask first; KL masked |
| MPS cannot pool 37 → 12 | local run | crash on the Mac | pool on the CPU there |
| Floors and seeing checks put large tensors on the GPU | review | memory | pool on the CPU; move batches to the device |
| `int(uid)` in the random reward | review | breaks string uids (MIMIC-CXR) | crc32 of the uid (a1e7c6a) |
| The download monitor ran `du -sb` on every `~/data/*/` each 10 s, so also on the new 300k-file `*_1024` folders it does not track | a converter stuck at its imports for 25 min (X37) | a day of metadata sweeps on the shared disk; slow imports for me and others | `du` only on tracked datasets (dd8a9f3) |
| `kaggle_push` inserted settings before `import os` | test | NameError on Kaggle | insert before the `RUN` line |
| Seeds as strings in the row keys | review | rows never found again on resume | `map(int, ...)` |
| SFT's seconds per report counted its checks | review | wrong cost table | timed before the checks (c4a91c3) |
| The search table printed the deferral dict | smoke | unreadable table | excluded (c4a91c3) |
| The guard's description did not match its code | review | wrong methods text | text fixed (c4a91c3) |

## 4. Literature checks that changed the plan

- **CXRMate trains a 0.2B generator with SCST** (X09): the claim narrowed to group RL under 1B.
- **FiR-rad already rewards each segment of a report:** per-sentence credit is not claimed as new.
- **CheXTR (110M parameters; a classifier and a template)** beats generators up to 85× its size on clinical metrics.
  The template row is therefore a mandatory baseline.
- **Learned critics are competitive again** (GenAC, AsyPPO, POISE, S3AC): the value head (E24) stays.
- **Attention pooling over RAD-DINO** beat a linear head on its CLS token, 0.864 against 0.816 mean AUROC (R397):
  hence the attention probe.
- **PiSSA rejected:** it changes the base weights, so turning the adapter off no longer gives the KL reference.
- **A reading list given on 2026-12-14 had wrong arXiv IDs:** cite from the cards only (LITERATURE, Warnings).
- **Mislabelled or unrelated cards:** R558, R622 and R623 (45aee4c). R269 and R292 were titled "CheXagent" but are
  a report judge (Jev) and ReEvalMed (fixed 2026-12-15); the original CheXagent (arXiv 2401.12208) has no card.
- **Novelty is unconfirmed.** No report-generation paper was found using value-guided decoding, but the search was
  narrow (§6).

## 5. Directions dropped

| Direction | When | Why | Where it is now |
|---|---|---|---|
| Decision-aware RL with conformal guarantees | 2026-12-09 | X03 | git 677186e |
| 2–4B writers, MoE adapters | 2026-12-08 | a T4 has 15 GB and no bf16; the MoE evidence was weak | – |
| SmolLM2-360M writer | 2026-12-09 | X04, X08 | facts cell |
| RadGraph-XL | 2026-12-09 | X09 | – |
| METEOR inside the bootstrap | 2026-12-14 | X10 | – |
| A multi-file engine (`smallrl.py`, the `v2/` package) | 2026-12-15 | replaced by one notebook, as asked | git a1e7c6a |
| DAPO's overlong filtering; PiSSA | 2026-12-14/15 | X14, §4 | METHODS §12 |

## 6. Open checks before writing the results

Moved on 2026-12-15 to [TODO.md](TODO.md) §4, with everything else still to do.

## 7. Working lessons (how, not results)

- **Kaggle:** always push with `--accelerator NvidiaTeslaT4`. Watch with `scripts/kaggle_watch.sh`, which survives
  DNS errors and long queues. A canary costs about 1 GPU-hour.
- **Notebook source:** the notebook is built from one source file. Edit only that, then rebuild (X12, #2).
- **Smoke runs:** use a fresh `OUT`, or stored rows are silently reused (X12, #5).
- **Checks:** test the quantity the gradient sees, not an intermediate (X11).
- **Seeds:** seed every trained component, not only the ones the results table names (X17).
- **Local-model drafts:** code and tests from the local model came back truncated or wrong. Examples: a loader that
  made one study per image row, fp32 pixels fed to an fp16 model, a test with no assertion. They were written by
  hand instead.
