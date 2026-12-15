# Objective

**Turn RL-ACRGNet into RL-ACRGNet v2: a reinforcement-learning chest X-ray report generator that uses the
2025–26 methods, is measured with clinical metrics, is compared with current work, and answers every point
the reviewers raised.** The journal rejected v1: three reviewers recommended reject, and one recommended reject
and resubmission elsewhere (reviews: [`papers/3-rl-acrgnet-reviews.md`](../papers/3-rl-acrgnet-reviews.md)).

- **How we work:** [WORKFLOW.md](WORKFLOW.md). **Status:** [PROGRESS.md](../PROGRESS.md).
  **Papers behind every item:** [LITERATURE.md](LITERATURE.md) (cards R001–R720); their maths: [METHODS.md](METHODS.md). **Terms:** [GLOSSARY.md](GLOSSARY.md) §8.

Last updated: 2026-12-15.

---

## 1. Done means

1. Every reviewer concern in §2 is answered by a table, a figure or a section of the paper.
2. v2 and v1 are compared on the same split, with clinical metrics, 95% confidence intervals and several seeds.
   The result is reported whichever way it goes.
3. The comparison table (E51) has the 2024–26 methods the reviewers named, plus the cheap rivals.
4. The run ladder (WORKFLOW §3) is complete.
5. Every **must** enhancement in §4 is done.

## 2. Why v1 was rejected, and which enhancement answers each concern

The editor gave four reasons: (a) limited novelty, (b) too few current baselines, (c) limited ablation, (d) careless
writing. In full:

| # | Concern (raised by) | Answered by |
|---|---|---|
| C1 | DenseNet + LSTM + actor–critic follows old work; no novelty (editor; reviewers 1–4) | E24 + E34 (the new core), E6, E9, E12 |
| C2 | Only text-overlap metrics, yet the paper claims clinical accuracy (reviewers 1–3) | E13, E42, E43 |
| C3 | Clinical metrics on MIMIC-CXR specifically (reviewer 1) | E2 |
| C4 | Newest baseline is from 2023. Add FiR-rad, LHR-RFL, DART, MLRG, MPO and medical LLMs/VLMs (reviewers 1, 2, 4) | E51 |
| C5 | Limited ablation; no sensitivity to the reward weights (editor; reviewer 4) | WORKFLOW §3 ladder, E45 |
| C6 | Improvement percentages contradict Table I; Eq. 8 says e7 but has e6, with an unexplained 1/6; "ROUGH-L" (editor; reviewers 1–2) | E54, E13 |
| C7 | Missing details: DenseNet variant, attention, reward weights, curriculum, beam settings, RL settings (reviewer 2) | E55 |
| C8 | No significance tests, complexity or inference time (reviewers 3–4) | E45, E48 |
| C9 | No RL dynamics: reward and advantage curves, how RL changes the wording (reviewer 4) | E22, E49 |
| C10 | One qualitative figure, no failure analysis (reviewer 4) | E50 |
| C11 | Grad-CAM six-region tags barely described (reviewer 4) | E56 |
| C12 | The introduction does not lead from task to challenge to method; modules are described in isolation (reviewer 3) | E57 |

Our own checks add two more. The authors' unpublished notebook has nine defects
([our review](../papers/3-rl-acrgnet-reviews.md#part-a-our-review-of-the-authors-notebook)), and our reproduction falls short of the
paper's scores ([papers/3-rl-acrgnet.md §11](../papers/3-rl-acrgnet.md#11-our-reproduction-on-iu-xray-kaggle-t4-2026-12-08)). Both are answered by E58: every v2 number comes
from corrected code.

## 3. v2 at a glance

```
 image(s) ─► RAD-DINO (frozen, cached) ─► writer: small LM + LoRA ─► G sampled reports
                                              │                          │
                                              ▼                          ▼
                              value head on hidden states      reward per sentence:
                              (predicts the final reward)      clinical match + grounding + guards
                                              │                          │
                                              └──► advantage = reward − baseline ◄──┘
                                                   (baseline = group mean, or the value head)

 at test time:  beam search ranked by  log-probability + λ · value head    (v1's lookahead, made sound)
```

| Part | v1 | v2 |
|---|---|---|
| Image | ImageNet DenseNet, one pooled vector | RAD-DINO patch tokens, both views |
| Writer | two LSTMs + attention | sub-1B language model with LoRA. v1's LSTM stays as a baseline row. |
| Reward | image–text embedding + BLEU/METEOR/ROUGE | clinical match + image–report agreement from a frozen CXR model; no evaluation metric inside |
| Critic | separate CNN + LSTM value network | a value head on the writer's own hidden states |
| RL | actor–critic, one reward per word, word-count curriculum | group RL or value-head baseline, one advantage per sentence |
| Decoding | beam + λ·value | value-guided beam vs best-of-N at the same compute |
| Evaluation | BLEU, NLTK METEOR, ROUGE-L | + CheXbert P/R/F1, RadGraph-F1, RadSEM, CIs, seeds, cost |

## 4. The enhancement list

Each enhancement is something to add or change in v2, with the papers behind it (arXiv IDs; find one with
`grep -n <id> LITERATURE.md`) and its status in the code.
**Priority:** **M** must (the paper fails review without it), **S** should, **C** could (only if time allows).
**Code:** *exists* (path), *new*, or *paper* (writing only). Paths are under `smallrl/` unless stated. **notebook** means `smallrl/chexreport_v2.ipynb` (C28), which holds the whole pipeline since 2026-12-15; §9 explains each technique in it.

### 4.1 Protocol and data

| ID | Enhancement | Why | Evidence | Code | P |
|---|---|---|---|---|---|
| E1 | IU-Xray on the R2Gen split (DATASETS.md); v1 re-run on it | C2, C4: one protocol for every row | 2010.16056 | exists: `data/iu_r2gen_split.json`, embedded in the notebook (`SPLIT`) | M |
| E2 | MIMIC-CXR on its official split, for the clinical metrics | C3 | DATASETS.md | loader exists: notebook `DATA=annotation`; needs PhysioNet access | M |
| E3 | Omission-aware labels: a finding the report does not mention is *unknown*, not *absent* | label F1 is biased otherwise | 2608.05341 | exists: notebook `train_probe` both ways; the one with the higher validation AUROC writes the label words, the other is `probe_ablation` (table E3/E65) | S |
| E4 | Oversample abnormal studies (IU-Xray is mostly normal) | the writer collapses to "normal" | 2206.14579, 2603.04022 | exists: notebook variant `abnormal` (`Sampler`) | S |
| E5 | Drop training studies whose report and labels disagree on a critical finding | label noise | J7 TOOL-CURE | new, small | C |

### 4.2 Image encoder

| ID | Enhancement | Why | Evidence | Code | P |
|---|---|---|---|---|---|
| E6 | RAD-DINO patch tokens, frozen and cached (replaces pooled ImageNet DenseNet) | C1; pooling loses small findings | RAD-DINO | exists: notebook `features` (fp16 memmap cache) | M |
| E7 | Frontal + lateral views together | IU-Xray has two views per study | 2411.10224, 2603.29901, 2502.20056 | exists (two views per study) | M |
| E8 | v1's LSTM writer on RAD-DINO features (separates the encoder's gain from the writer's) | C5 | — | new switch in `reproduce/rl_acrgnet.py` | S |
| E59 | Lesion-aware token selection or detector regions | only if the "seeing" checks show the encoder is the bottleneck | 2607.06909, 2612.08974 | new | C |

### 4.3 Writer

| ID | Enhancement | Why | Evidence | Code | P |
|---|---|---|---|---|---|
| E9 | Sub-1B language model + projector + LoRA (replaces the LSTMs) | C1 | study design; CXRMate-RRG24 (0.2B) | exists: notebook `Writer`, `build_writer` | M |
| E10 | Size curve: 0.36B / 0.6B / 1.7B, accuracy against GPU-hours | the cost claim | 2601.06677 | exists: `DECODER` in the CONFIG cell | S |
| E11 | DoRA instead of LoRA, one cell | cheap adapter upgrade | 2512.23165 | exists: notebook `LORA=dora` or `rslora` | C |
| E12 | Findings first: a 14-label head on RAD-DINO predicts the findings, and the writer conditions on them. The group's O-ELM head fits here. | C1; classification-first beats much larger generators | 2611.40339, 2612.04873, 2611.36668 | exists: notebook `AttnProbe`, `Writer.attach_findings`; `template` row | S |

### 4.4 Rewards

| ID | Enhancement | Why | Evidence | Code | P |
|---|---|---|---|---|---|
| E13 | **Take BLEU/METEOR/ROUGE out of the reward** (the "firewall"). Eq. 8 disappears. | C2, C6: v1 was trained on its test metric | papers/3-rl-acrgnet.md §11 (CIDEr fell 0.289 → 0.236) | exists: `REWARDS` in the CONFIG cell (no text metric in it) | M |
| E14 | Clinical rewards: CheXbert label match and RadGraph-F1 | C2 | 2512.10691, 2601.17151 | exists: notebook `Scorer` | M |
| E15 | Sentence-set distance reward (order-free, paraphrase-tolerant) | exact-match rewards can fall below SFT | 2606.00440 | exists: notebook `set_sim` | M |
| E16 | Image–report agreement reward from a frozen, pretrained CXR image–text model (heir of v1's reward network) | keeps v1's r1 idea, sound | 2512.16201, 2602.22843, 2601.05399, 2602.16019 | new | S |
| E17 | Mix the reward terms with GDPO or density-aware DARA | a rare term must not vanish | 2610.00574 | exists, fixed 2026-12-15: notebook `mix` (batch-normalised, no group-std division after it) | M |
| E18 | Severity weight per finding | critical findings matter more | 2511.10065 | new, small | C |
| E19 | Three-way evidence term: found, missed, invented | separates omissions from inventions | 2604.13598 | new, small | C |
| E20 | Guards: entity-stuffing penalty; length held fixed when comparing | stops reward gains that are only longer text | 2607.10147, 2609.34718 | stuffing exists: notebook `guard`; matched length exists: `at_length` (E47) | M |
| E21 | Random-reward control run | proves the gain comes from the reward | 2506.10947, 2612.00364 | exists: notebook `random` variant | M |
| E22 | Reward-hacking monitor: training reward vs a held-out judge vs length vs entity count, per step | C9 | 2605.12474, 2608.11669, 2512.10691 | exists: notebook per-step log (reward, terms, guard, KL, entropy, words, advantage RMS, abnormal share drawn and kept, cut-off reports) and curves; no held-out judge yet (E43) | M |
| E76 | **Label dropout**: a random quarter of the 14 labels hidden from the CheXbert reward each step | the writer should not fit the scorer's exact label set; dropout narrowed the gap between a training judge and a held-out one | 2608.11669 (R213) | exists: notebook `label_mask`, variant `labeldrop` (not in the default run) | C |

### 4.5 RL algorithm and credit assignment

| ID | Enhancement | Why | Evidence | Code | P |
|---|---|---|---|---|---|
| E23 | Critic-free group RL: GRPO, Dr. GRPO, DAPO, GSPO, CISPO, RLOO, SCST, compared (the old study, now one ablation) | C1, C5 | 2402.03300 and successors | exists: notebook `ALGOS`, `policy_loss` | M |
| E24 | **Value head**: a probe on the writer's hidden states predicts the final reward and serves as the baseline. v1's critic, made cheap. | **C1: the new core** | 2605.07579, 2510.01656, 2604.10701, 2610.35518, 2612.10857 | exists: notebook `Critic` (`value` variant) | M |
| E25 | Two to four mini value heads; where they disagree, the advantage is masked | cheap uncertainty | 2510.01656 | new | C |
| E26 | One advantage per sentence instead of per report | a wrong sentence is penalised, its right neighbours are not | 2606.09871, FiR-rad (TMI 2026), 2509.22812, 2601.03321, 2606.29238, 2601.15745 | exists: notebook `value_sentence`, `align_sentence` | S |
| E27 | Weight each token by how much it depends on the image | rewards seeing over wording | 2604.01840, 2602.11455, 2612.11646, 2601.07408 | new | C |
| E28 | Weight clinically important tokens | boilerplate dilutes the signal | 2603.04022 | new | C |
| E29 | Skip groups whose rewards are all equal (no signal); optionally refill them | wasted rollouts | DAPO, 2602.14338, 2612.14065 | skip exists: notebook `informative`, for every objective; refill not done | M |
| E30 | Shrinkage baseline beside the group mean | lower variance at small G | 2511.03710 | dropped from the notebook 2026-12-15 (the simplified version is in commit a1e7c6a) | C |
| E31 | When a whole group scores zero, a small DPO step toward the reference report | rare findings still teach | 2509.18600 | new | C |
| E32 | KL penalty toward the supervised model | stops drift | standard; 2601.10201 | exists: notebook (k1 logged in every run; k3 penalty in GRPO) | M |
| E33 | Simple rivals: rejection-sampling fine-tuning (RFT), DPO/KTO | C4, C5: RL must beat cheaper methods | 2610.25812, 2410.07025, 2612.00364 | RFT exists: notebook `train_rft` (variant `rft`); DPO/KTO new | S |
| E60 | **Entropy control (Clip-Cov)**: drop the gradient of the tokens whose log-probability and advantage co-vary most | entropy collapses early in RL, and exploration dies with it | 2505.22617 (R179) | exists: notebook `clipcov` | S |
| E61 | **On-policy distillation**: a larger writer with the same tokenizer (Qwen3-1.7B) scores every token of the student's own samples; the log-ratio is a dense reward, added to the task reward or alone | one number per report is a thin signal; distillation was 10× cheaper than RL in the Qwen3 report | 2306.13649 (R063), 2506.02208 (R714), 2505.09388 (R715) | exists: notebook `distill`, `distill_only` | S |
| E62 | The reference report as one more member of each group (LUFFY-style off-policy guidance) | on-policy RL never rewards a finding it never samples | 2504.14945 (R053) | exists: notebook `ref` | C |
| E63 | **Privileged self-distillation**: the writer, shown the reference's true labels, sizes each token's step; the reward keeps the sign | a teacher at no second model's cost; distillation alone leaks the answer and is unstable (RLSD) | 2604.03128 (RLSD, R721), 2607.05184 (R724), R716, R152 | exists: notebook `privileged_weights`, variant `privileged` | S |
| E72 | **Continued SFT at RL's budget**: SFT trained on for about one RL run's GPU time, its epoch chosen by RL's validation reward | the cheapest rival; on a 0.6B model longer SFT beat SFT + GRPO | 2509.22812 (R012), 2609.17848 (R559) | exists: notebook `train_sft_more`, variant `sft_more` | M |
| E75 | Sentence credit with GAE λ = 0.9 (PAC's value) instead of 1; λ = 1 kept as the ablation | at λ = 1 every sentence pays for those after it | 2612.10857 (R091), 2510.00194 (R105) | exists: `GAE_LAMBDA = 0.9`; variant `value_mc` (λ = 1, not in the default run) | C |
| E78 | VCRL sampler: draw the studies whose rewards varied most | a group of equal rewards teaches nothing | 2509.19803 (R723) | exists: notebook `Sampler("variance")`, variant `vcrl` | C |
| E79 | 2-GRPO: two samples per study instead of four | 97.6% of 16-sample GRPO's gain at 12.5% of the rollouts (abstract) | 2510.00977 (R722) | exists: variant `g2` | C |

### 4.6 Decoding and test time

| ID | Enhancement | Why | Evidence | Code | P |
|---|---|---|---|---|---|
| E34 | **Value-guided beam search**: log-probability + λ · value head, λ chosen on validation. The head is also trained on beam prefixes, and its calibration is plotted (v1's value net saw only short prefixes). | **C1: the new core**; v1's lookahead made sound | 2503.02368, 2508.13415 | exists: notebook `value_beam` (sentence level, k = 2, m = 4) | M |
| E35 | Best-of-N at the same compute: clinical-consensus selection, sentence-level verifier | the fair rival to E34 | 2605.30131, 2510.23217, 2611.00785 | exists: notebook `search` (value, consensus, log-prob picks; tokens per study) | S |
| E36 | Contrastive decoding: the writer against an expert-label prompt (CCD) or a weaker pass | up to +17% RadGraph-F1, no training | 2509.23379, 2604.10410, 2512.01922 | new | C |
| E37 | Section forcing: findings before impression | cheap and tested | 2507.17234 | new | C |
| E38 | A precision/recall dial at test time (reweight the value or reward heads) | clinicians choose sensitivity | 2606.21447, 2508.13415 | exists as probe-threshold shifts: notebook `dial` (no retraining); value-head reweighting not done | C |
| E66 | **Deferral**: agreement between sampled reports as confidence; the score kept at each coverage (risk–coverage) | a writer that knows when it is unsure can pass the study to a radiologist | R680 | exists: notebook `search` (agreement), `risk_coverage` | C |
| E69 | **Does the value head read the image?** Each true report valued after its own image and after another study's | a head that ignores the image cannot steer a beam toward what is seen | 2609.06419 (R028), 2611.26492 (R711) | exists: notebook `value_auc` (seeing table) | S |
| E74 | **Best-of-k ceiling**: the expected best label agreement among k = 1…8 samples, SFT against each RL row | RL can raise the first sample while shrinking what the writer can produce | 2504.13837 (R183), 2605.30131 (R227) | exists: notebook `best_of_k`, `expected_max` | S |

### 4.7 Retention and efficiency

| ID | Enhancement | Why | Evidence | Code | P |
|---|---|---|---|---|---|
| E39 | Merge adapters or average checkpoints at the end | free robustness | 2607.22039, 2511.21437 | new | C |
| E40 | Retention check: worst drop on held-out text | RL can break the language model | 2607.12048 | new | C |
| E41 | Lighter RL if the T4 runs out of memory or time: quantised rollouts, compressed cache, off-policy updates | 30 GPU-h a week | 2510.11696, 2601.10079, 2602.19362, 2612.05757 | new | C |

### 4.8 Evaluation and analysis

| ID | Enhancement | Why | Evidence | Code | P |
|---|---|---|---|---|---|
| E42 | CheXbert 14-label P/R/F1 (micro and macro, 5 and 14 labels) and RadGraph-F1 | C2, C3 | 2411.15122 | exists: notebook `evaluate` | M |
| E43 | RadSEM as the headline clinical metric, outside the reward; GREEN or CRIMSON if an off-T4 GPU allows | C2; catches negation and laterality errors | 2606.17062, 2405.03595, 2603.06183 | new (runs off the T4) | S |
| E44 | Official METEOR (pycocoevalcap), BLEU-1–4, ROUGE-L, CIDEr | comparability; v1 used a non-standard METEOR | papers/3-rl-acrgnet.md §11 | exists: notebook `nlg` | M |
| E45 | Statistics: bootstrap 95% CIs, paired tests, seed table, sensitivity sweeps (reward weights, λ, G, KL) | C5, C8 | 2612.04560 | exists: notebook `paired` (bootstrap p), `holm`, `paired_table` against SFT and against each variant's matched control (E77); seeds via `SEEDS`; sweeps not done | M |
| E46 | Floors (most common report, nearest neighbour's report) and "seeing" checks (swapped or blank images) | is the gain visual or stylistic? | 2611.29783 | exists: notebook `floor_reports`, `seeing` | M |
| E47 | Report every metric at matched length too | length inflates scores | 2609.31450 | exists: notebook `at_length` (table E47) | S |
| E48 | Cost table: parameters, GPU-hours, seconds per report | C8 | — | exists: notebook cost table (trainable parameters, G, minutes, peak GB, RL tokens, seconds per report) | M |
| E49 | RL dynamics figures: reward, advantage and value curves; how RL changes the wording compared with supervised training | C9 | 2512.10691 | exists: notebook RL curves, commonest sentences, novel-sentence rate | M |
| E50 | Error taxonomy over the test set, with failure cases | C10 | 2606.17062 | exists: notebook found / missed / invented table per finding, and the worst cases against SFT | S |
| E51 | Comparison table: v1 (published and reproduced); R2Gen, R2GenCMN, METransformer re-run on our split (released code); KiUT, LHR-RFL, FiR-rad, DART, MLRG, MPO, CXRMate-RRG24/ED, OraPO, MRG-R1 quoted as second-hand; template baseline, CheXTR, RA-RRG; MedGemma-4B and CheXagent run by us | C4 | LITERATURE.md Parts 1 and 3 | new (inference wrappers) | M |
| E52 | Subgroup rows (sex, age band) and the share of unique reports | fairness and collapse check | 2603.00777, 2603.01625 | new, small | C |
| E53 | External test (ReXrank or CheXpert Plus) | generalisation | 2411.15122 | needs an email to ReXrank | C |
| E64 | Wrong-patient floor: each test study given another test study's report | what a fluent report about the wrong patient scores; a lenient metric shows here | R646 | exists: notebook `floor_reports` (`floor_wrong_patient`) | S |
| E65 | Probe calibration: ECE and Brier before and after temperature scaling on validation | label words are only as good as the probe's probabilities | R665 | exists: notebook `probe_report` | C |
| E67 | **Strata**: every comparison with SFT split by abnormal vs normal reference, and reference seen verbatim in training vs not | IU-Xray is mostly normal and repeats normal reports; a mean can hide a loss where it matters | 2605.20469 (R351), 2603.01625 (R340) | exists: notebook `strata` (table E67) | S |
| E68 | **Seeing by route**: own image with another study's label words; another study's image with the own words | the label words could carry everything; this shows what the image tokens add | 2609.31450 (R002), 2609.31733 (R710) | exists: notebook `seeing` (`label_follow_rate`, `image_only_flip_rate`) | S |
| E70 | **Metric check**: each reward term and BLEU on references made wrong in one known way (laterality, negation, a dropped sentence, an invented finding) or only reordered | a reward blind to an error teaches the writer to make it | 2601.11488 (R354), 2606.17062 (R338) | exists: notebook `perturb`, `metric_check` | S |
| E71 | Loops and hedging: reports with a repeated 4-gram or a hedge word; cut-off samples logged during RL | distillation can collapse into repetition; RL can turn hedges into confident claims | 2612.02892 (R411), 2509.21882 (R356) | exists: notebook `has_repeat`, `HEDGE`, `truncated` | C |
| E73 | Ruler agreement: Kendall τ between the rankings of the rows under each measure | if the measures disagree, the conclusion depends on the ruler | 2612.16742 (R708), 2611.10288 (R552) | exists: notebook table E73 | C |

### 4.9 Writing and reproducibility

| ID | Enhancement | Why | Evidence | Code | P |
|---|---|---|---|---|---|
| E54 | Every number is filled from the run records by a script; nothing typed by hand | C6 | — | partly: the notebook writes every results table as LaTeX (`tables/*.tex`, booktabs) and the curves as PDF; the numbers in the text are not yet filled by script | M |
| E55 | Each run writes one JSON with all its settings; code released with the paper | C7 | — | exists: notebook `results.json` (with one provenance record per session: commit, settings, GPU, package versions), `results.csv` | M |
| E56 | Drop the Grad-CAM region tags (IU-Xray has no boxes to test them against) | C11 | — | paper | M |
| E57 | Introduction: task → three limits of v1 (a reward that is the test metric, an untrained critic, an uncalibrated lookahead) → v2 | C12 | — | paper | M |
| E58 | All v2 numbers from corrected code (`reproduce/` and the engine), never the authors' notebook | integrity | our review of the notebook (`papers/3-rl-acrgnet-reviews.md`, Part A) | exists | M |
| E77 | **Analysis plan fixed before the full run, and a matched control per variant**: primary measure, comparisons, multiplicity, checkpoint rule, seeds and exclusions committed first; each variant tested against the run it differs from in one thing | results read against a plan cannot be picked afterwards; a one-change control isolates the cause | 2612.04560 (R336), 2612.08974 (R248) | exists: notebook "Analysis plan" cell, `control()`, `paired_table` | M |

**Count:** 79 enhancements. 31 must, 21 should, 27 could.

## 5. What v2 can claim, and the control each claim needs

| Claim | Control |
|---|---|
| One value head is a better RL baseline than the group mean for a small writer (E24) | same compute; 10 seeds; random-reward control |
| The same head makes v1's lookahead work: value-guided beam beats best-of-N at equal compute (E34) | equal forward passes; value calibration plot |
| Per-sentence credit also helps a small writer (E26; prior art FiR-rad) | only the advantage shape changes |
| The gains are visual, not stylistic | swapped and blank images; image-dependence scores |
| v2 beats v1 on clinical metrics, not only n-grams | ladder rung L0 vs the final model; RadSEM, RadGraph, official METEOR |
| RL does more than train longer (E72) | continued SFT at the same GPU time, its epoch chosen by the same validation reward |
| The gains hold where they matter (E67) | abnormal studies and reports never seen in training, shown apart |
| The value head reads the image (E69) | the same true report valued after another study's image |

Round 10 found no report-generation paper doing value-guided decoding, so the first two claims are v2's novelty.
The searches were narrow: re-check before submission.

## 6. Risks

| Risk | What we do |
|---|---|
| Seed noise swamps the differences between methods (round 8) | 10 seeds for the final two variants (WORKFLOW §3) |
| RL does not help a writer under 1B parameters (round 9) | Report where it stops helping: still a result |
| The template baseline wins on CheXbert-F1 (E12) | Headline on RadGraph-F1, RadSEM and grounding instead |
| IU-Xray is small and mostly normal; CheXbert and RadGraph were built on MIMIC-era text | Floors, clinical metrics and confidence intervals on every table |
| Contamination: the LM's web pretraining may contain Open-i reports | Compare the untouched base model's perplexity on test vs train reports |
| Reward hacking: longer reports, repetition, template collapse | E20 guards and the E22 monitor |
| One seed of the 17 default variants takes about 28 GPU-hours (canary, 2026-12-14: 32 s per RL step, about 1.5 h per variant), against 30 a week | Three sessions with `RESUME_FROM`; seeds 1–2 only for the rows a claim rests on (E77); the drop order in WORKFLOW §3 |

## 7. Left out on purpose

| Method | Why not |
|---|---|
| Retrieval systems (CARE 2612.05878, RG-MVR 2611.09993) | another system to build; compared, and RA-RRG is a baseline row |
| Multi-agent or knowledge-graph refinement (MAC-RRG 2609.26124, MARL-Rad 2603.16876) | several LLM calls per report; no T4 budget |
| Diffusion writers (AnchorDiff 2605.17071, DRRG 2608.24105) | would replace RL-ACRGNet, not enhance it; cited |
| LLM-judge rewards (GREEN, CRIMSON as rewards) | a 7B judge does not fit beside the writer; used for evaluation only |
| Generative critics (GenAC) | the critic would cost more than the writer |
| Longitudinal priors | IU-Xray has none |
| Conformal guarantees, next-step recommendations, agents | the dropped decision-aware thesis |
| Newer optimisers (EAPO, SFPO, iGRPO, GPPO, TAPO, RIPO, DPPO, ACPO, GBMPO, BPO) | maths benchmarks only; cited |
| Mixture-of-experts backbones, routed LoRA experts | do not train on a T4 |
| RL over a structured vocabulary (finding, location, certainty) | a separate future paper (round 9) |

## 8. Decisions

**Made (by the user):**
- 2026-12-08: IU-Xray on Kaggle T4s now; MIMIC-CXR later, on this Mac only (DATASETS.md); target an IEEE journal.
  The decision-aware thesis (CRRGN) was dropped for the small-model RL study.
- 2026-12-14: **one paper.** The small-model RL study is not a separate paper: `smallrl/` is v2's training engine,
  and its comparison of RL objectives is ladder rung L3. The single-paper plan shares the engine, the data and
  the budget.
- 2026-12-14: the review of the authors' notebook is not sent to them.
- 2026-12-15: **one notebook.** "just make one ipynb file": the whole pipeline is `smallrl/chexreport_v2.ipynb`.
  The user then asked for only that file in `smallrl/`, so the old engine (C01–C19) was removed the same day; it
  stays in git history (commit a1e7c6a).
- 2026-12-15: **folders by kind.** Documents in `docs/`, helpers in `scripts/` (Kaggle push and watch, the tests of the
  notebook's RL maths), small data files in `data/` (the split, the BibTeX). `smallrl/` holds only the notebook.

**Open:**
1. **MIMIC-CXR access (E2).** It needs PhysioNet credentials. The v1 authors already have them, since they
   reported MIMIC results.
2. **External test (E53).** Email ReXrank (DATASETS.md)?
3. **A PRISMA 2020 systematic review** (suggested in the reviews file): a separate paper? Existing reviews it must
   improve on: LITERATURE.md, Part 3, Reviews and surveys.
4. **Publishing this file.** Decided 2026-12-15 by the user: committed, together with v1's reviews and the
   authors' notebook (`papers/`).
5. **Full-run scope.** One seed of the 17 default variants is about 28 GPU-hours, nearly a week's quota (canary,
   2026-12-14). Which rows get seeds 1 and 2, the week after?
6. **Target journal.** Which IEEE journal (for example TMI, JBHI or Access)? It sets the page and table limits.

## 9. Technique notes: what, why, how, and the W-questions

Every technique in the notebook (`smallrl/chexreport_v2.ipynb`), in one shape, so each can be recalled on its own.
**What** says what it is, with the jargon first. **Why** names the problem it solves for v2. **How** says what the
notebook does, with the function or switch to look up. **Who, when, where** gives the source and its card.
**Check** says which row or curve shows whether it worked, and what can go wrong. The maths is in METHODS.md.

### 9.0 The objective itself

- **What:** a chest X-ray report writer trained with reinforcement learning (RL), small enough for one free GPU, that
  writes the *findings* section from the frontal and lateral images. RL here means: the writer samples several
  reports per study, a reward scores them against the radiologist's report, and the writer is nudged toward the
  better ones.
- **Why:** the journal rejected v1 (RL-ACRGNet). Its reward was its own test metric (BLEU/METEOR/ROUGE), its critic
  was an untrained second network, its lookahead was uncalibrated, its encoder was an ImageNet CNN, and it reported
  no clinical metrics, intervals or costs (§2, C1–C12). v2 answers each point with a method from 2025–26 (§4).
- **How:** one notebook, top to bottom: data → frozen RAD-DINO features → findings probe → small language model with
  LoRA (supervised first) → RL variants that each change one thing → value-guided decoding → evaluation with
  clinical metrics, intervals, floors and "does it see" checks. Every technique is a switch in the CONFIG cell.
- **Who, when, where:** the authors' group (v1); v2 planned 2026-12-07 to 12-15; IU-Xray on Kaggle T4s now,
  MIMIC-CXR later on approved hardware only (DATASETS.md, §8).
- **Check:** the main table. v2 is worth a paper only if its RL rows beat SFT on the clinical metrics (paired
  bootstrap), beat the floors and the classifier + template row, and the random-reward row does not.

### 9.1 Data protocol · E1, E2 · `DATA`, `ANNOTATION`, `IMAGE_ROOT`

- **What:** IU-Xray on the R2Gen split: 2,069 / 296 / 590 studies (train / validation / test), findings section only.
  A second loader reads any R2Gen-style `annotation.json` or a CSV (uid, split, report, images).
- **Why:** the R2Gen split is the one published IU-Xray numbers use, so our rows compare with theirs (C2, C4). The
  generic loader lets the same notebook run on MIMIC-CXR later.
- **How:** `load_iu` decodes the embedded split and pairs each study's frontal and lateral image; a study with one
  image repeats it. `load_annotation` checks that the first image paths exist before anything runs.
- **Who, when, where:** R2Gen, Chen et al., EMNLP 2020 (R254, 2010.16056).
- **Check:** the split sizes printed at the start. Risk: IU-Xray is small and mostly normal, so differences between
  variants can be noise: read the intervals.

### 9.2 Frozen RAD-DINO patch tokens, both views · E6, E7 · `POOL`

- **What:** RAD-DINO is a vision transformer (DINOv2, ViT-B/14) trained only on chest X-rays. Its *patch tokens* are
  one vector per 14×14-pixel square; we average them down to a 12×12 grid per view, so a study is 288 vectors.
  *Frozen* means its weights never change; *cached* means each image is encoded once and stored on disk.
- **Why:** v1 used one pooled vector from an ImageNet CNN (C1). One vector loses small findings: patch tokens found a
  nodule at AUC 0.964 where the CLS vector reached 0.836 (R399; also R376).
- **How:** `features` encodes in batches of 16 with parallel image decoding, writes an fp16 memory-mapped `.npy`
  (about 100 GB for MIMIC at P = 12, never held in memory), and renames it only when complete.
- **Who, when, where:** Pérez-García et al., Microsoft, 2024 (R393, 2401.10815).
- **Check:** the "seeing" rows (§9.18). Risk: 12×12 may still blur tiny findings (E59 if the checks say so).

### 9.3 Findings first: the label probe and the template baseline · E12 · `FINDINGS`

- **What:** an *attention probe*: 14 learned queries, one per CheXbert finding, attend over both views' patch tokens
  and predict whether the reference report mentions that finding. Its yes/no answers are written as words before
  the report ("Labels: cardiomegaly: no; edema: yes; … Findings:").
- **Why:** small writers drift to "normal" text and miss rare findings; classification-first systems beat much larger
  generators (R250 and the E12 papers). Words in the prompt make the writer's job "say these findings well".
- **How:** `AttnProbe` trained with class-weighted binary cross-entropy and early stopping; one threshold per label,
  chosen on validation for F1 (0.5 when a label has no validation positives). `template_reports` turns the same
  predictions into the commonest training report with that label set: the *classifier + template* row.
- **Who, when, where:** attention pooling over RAD-DINO beat a linear head on CLS, 0.864 against 0.816 mean AUROC
  (R397); the probe's AUROC is printed as `probe`.
- **Check:** if the template row matches the writer, the writer adds nothing beyond the probe. Risk: a wrong "yes" is
  copied into the report; the per-label table shows where.

### 9.4 The writer: a small language model with LoRA · E9, E11 · `DECODER`, `LORA_R`, `LORA`

- **What:** Qwen3-0.6B-Base, a 0.6-billion-parameter language model. A two-layer projector maps the 288 image vectors
  into its word-vector space. *LoRA* (low-rank adaptation) trains small extra matrices beside each linear layer
  instead of the whole model; *rsLoRA* and *DoRA* are its scaled and magnitude-direction variants.
- **Why:** v1's two LSTMs were dated (C1). A sub-1B model plus LoRA fits a 15 GB T4 with room for RL.
- **How:** `build_writer`. A T4 has no bf16, so the model runs in fp16 with a gradient scaler and the trainable
  weights stay fp32. Image vectors are RMS-scaled to word-vector size and the view embeddings start at zero: the
  default start made image vectors 8–33× too large and fp16 overflowed (probe of 2026-12-09).
- **Who, when, where:** Qwen Team, 2025 (R715); LoRA variants E11 (2512.23165).
- **Check:** `sft_train` (validation NLL per epoch, peak GB). Risk: a bigger decoder may be better but slower (E10).

### 9.5 Supervised fine-tuning (SFT) · `SFT_EPOCHS`, `PATIENCE`

- **What:** *teacher forcing*: the writer reads the true report token by token and is trained to predict each next
  token (cross-entropy, or NLL, negative log-likelihood).
- **Why:** RL from a random writer never samples a sensible report, so it gets no signal. SFT gives RL its start,
  and its frozen copy is the reference that the KL term measures drift from (§9.15).
- **How:** `train_sft`, early stopping on validation NLL, the best epoch restored. RL then merges the SFT adapter
  into the model and adds a fresh LoRA, so switching the adapter off gives the SFT model back exactly.
- **Check:** the `sft` row; every RL row is compared with it by paired bootstrap.

### 9.6 Clinical rewards and the firewall · E13, E14, E15 · `REWARDS`

- **What:** three scores of a sampled report against the reference: **CheXbert example-F1** (a BERT labeller reads 14
  findings from each report, uncertain counted as present; F1 between the two label sets), **RadGraph partial F1**
  (overlap of extracted entities and relations, such as "effusion — located_at — right"), and **set similarity**
  (each sentence's best cosine match on the other side, averaged both ways, with MiniLM sentence vectors; order-free
  and tolerant of paraphrase). The *firewall*: no BLEU, METEOR, ROUGE or CIDEr inside the reward.
- **Why:** v1 trained on its test metric, which makes the test meaningless (C2, C6). Clinical terms reward the right
  findings; set similarity rewards fluent paraphrase without word-matching.
- **How:** `reward_terms`; reference labels and graphs are cached by study id. RadGraph uses the base model so it fits
  on the T4 beside the writer.
- **Who, when, where:** CheXbert and RadGraph (E14 papers 2512.10691, 2601.17151); set similarity from SDR (R214).
- **Check:** BLEU and friends become honest held-out numbers. Risk: each scorer can be gamed (§9.7).

### 9.7 The stuffing guard · E20 · `GUARD`

- **What:** a penalty, never above 0 and never below −1, for a report much longer than its reference (over 1.6× the
  words) or one that repeats sentences.
- **Why:** listing many findings raises RadGraph-F1 without being right (REVA-PO, R003), and RL writers can fall into
  repetition loops (R019).
- **How:** `guard`, added as its own reward term, so GDPO and DARA weigh it like the others.
- **Check:** the `words` curve and `mean_words` column. Risk: it also penalises honest long reports of complex
  studies; 1.6× leaves room.

### 9.8 Mixing the reward terms: GDPO and DARA · E17 · `mix` in `VARIANTS`

- **What:** *GDPO* turns each reward term into a z-score inside its group (the G samples of one study) before adding
  them, so a term with a large spread cannot drown the others. *DARA* also weights each term by how rarely it
  varies: w = min(5, √(π_max / π_k)), π_k the share of groups in which term k varies at all.
- **Why:** a rare clinical term (a finding that seldom differs between samples) would otherwise vanish in the sum.
- **How:** `mix` z-scores per group, weights, adds, then normalises once over the whole batch. The advantage step
  then must *not* divide by each group's spread again: that division cancelled DARA's weights (the bug fixed on
  2026-12-15, METHODS §5.5; R704 shows the same effect). `self_checks` proves DARA now keeps a rare term.
- **Who, when, where:** GDPO, Liu et al. (NVIDIA), 2026 (R222, 2601.05242); DARA, Oct 2026 (R078, 2610.00574).
- **Check:** `dapo` (GDPO) vs `dara` vs `sum` rows. Risk: on a small, mostly normal dataset, rare terms are also noisy.

### 9.9 Group RL objectives · E23 · `algo` in `VARIANTS`

- **What:** *group-relative* RL. For each study the writer samples G reports; each report's *advantage* is its reward
  minus the group's mean (optionally divided by the group's spread). Reports better than their siblings become more
  likely. The variants differ in the baseline and the loss: GRPO (clipped ratio, KL penalty), Dr. GRPO (no spread or
  length division), **DAPO** (asymmetric clip 0.2/0.28, "clip-higher", and a loss averaged over tokens: the
  default), GSPO (one ratio per report), CISPO (clipped importance weight, every token keeps a gradient), RLOO
  (leave-one-out baseline), SCST (the greedy report as baseline).
- **Why:** no critic network to train; the siblings are the baseline (C1, C5).
- **How:** `ALGOS` holds one row of flags per objective; `advantages` and `policy_loss` are shared. Each step: B = 8
  studies × G = 4 samples, two minibatch updates, gradient clipping at 1.
- **Who, when, where:** GRPO (R090, 2402.03300), Dr. GRPO (R190), DAPO (R191, 2503.14476), GSPO (R073), CISPO (R175),
  RLOO (R197), SCST (R199).
- **Check:** the `dapo` row against `sft`. Risk: G = 4 is a small group, so the mean is a noisy baseline; this is why
  the value head (§9.10) exists.

### 9.10 The value head, trained with PAC's soft targets · E24 · `value`

- **What:** a *value head* is a small network that predicts, from the writer's own hidden state, the reward the
  report will get. Used as the *baseline*, the advantage becomes reward − predicted reward. *PAC* (Proximal
  Actor-Critic) trains it with binary cross-entropy toward a soft target, (β·v_old + r)/(1 + β) with β = 3: each
  update moves only a quarter of the way to the new reward, so a noisy reward cannot throw the critic around.
- **Why:** v1's critic was a separate CNN + LSTM that was never shown to predict anything (C1). A head on the writer's
  own states costs almost nothing, and it is what makes per-sentence credit (§9.11) and value-guided search
  (§9.17) possible.
- **How:** `Critic` reads layer 19/36 of the depth (POISE's choice), detached so it never changes the writer, and
  predicts each clinical term. It trains on the states at every sentence start and at the end, from this batch and
  the three before. Its first 10 steps use the group baseline (warm-up). Advantages are normalised over the batch
  (REINFORCE++). Calibration (error and correlation of the prediction) is logged *before* each fit.
- **Who, when, where:** PAC, Shan et al., Dec 2026 (R091, 2612.10857); POISE, Choi et al., NeurIPS 2026 (R081);
  REINFORCE++, Hu et al., 2025 (R195).
- **Check:** `value` against `sum` (same reward, group-mean baseline): the only change is the baseline. `v_corr_end`
  must rise above 0, or the head is not learning.

### 9.11 One advantage per sentence · E26 · `value_sentence`, `align_sentence`

- **What:** *credit assignment*: deciding which part of a report earned the reward. Instead of one advantage for the
  whole report, each sentence gets its own. Two ways: **value**: GAE (generalised advantage estimation) over
  sentence starts; with λ = 1 sentence k gets r − V(start of k), the outcome minus what the head expected before
  that sentence. **align**: each sentence's best cosine match to any reference sentence, z-scored in its group, mixed
  half-and-half with the report's advantage.
- **Why:** with one advantage per report, a wrong sentence is never singled out and its correct neighbours are
  punished with it.
- **How:** `boundaries` finds sentence starts from tokens that end in ".", "!" or "?"; `Critic.advantages` and
  `align_credit` fill a per-token advantage.
- **Who, when, where:** SD-GRPO, Kim et al., Jun 2026 (R080; blend α = 0.5, METHODS §4.1); FiR-rad and the E26 list.
- **Check:** `value_sentence` vs `value`, and `align_sentence` vs `dapo`. Risk: "2.5 cm" also splits a sentence.

### 9.12 The reference report inside the group · E62 · `ref`

- **What:** *off-policy guidance*: the radiologist's report is added to each group as one more member, with its own
  (high) reward, next to the writer's own samples.
- **Why:** on-policy RL only improves what the writer already samples. A finding it never writes is never rewarded.
- **How:** `add_references` appends the tokenised reference; logs exclude it from the policy's own statistics.
- **Who, when, where:** LUFFY, Yan et al., Apr 2025 (R053, 2504.14945). We use the plain version, without LUFFY's
  policy shaping of the off-policy tokens.
- **Check:** `ref` vs `dapo`. Risk: it can pull the writer back toward SFT-like copying (watch
  `copied_train_report_rate` and the KL curve).

### 9.13 Entropy control: Clip-Cov · E60 · `clipcov`

- **What:** *entropy* measures how spread the writer's next-token choices are. In RL it typically collapses early: the
  writer becomes certain and stops exploring. The *covariance* between a token's log-probability and its advantage
  drives that collapse. Clip-Cov stops the gradient of the tokens where that covariance is highest.
- **Why:** with a few hundred steps on a small dataset, early collapse would freeze the writer before it learns.
- **How:** `policy_loss(..., clip_cov=0.02)` detaches the top 2% of tokens by covariance in each micro-batch. The paper
  detaches a random small share inside a covariance band; at our ~1k tokens per batch that share would be zero
  tokens, hence the top-share shortcut.
- **Who, when, where:** Cui et al., May 2025 (R179, 2505.22617). DAPO's clip-higher is the other control.
- **Check:** the entropy curve of `clipcov` against `dapo`. Risk: too much detaching slows learning.

### 9.14 On-policy distillation · E61 · `distill`, `distill_only`, `TEACHER`

- **What:** *distillation* trains a small student to imitate a larger teacher. *On-policy* means on the student's own
  samples: the teacher scores every token the student wrote, and the per-token log-ratio
  log p_teacher − log p_student (a reverse-KL estimate) is a dense reward: one number per token instead of one per
  report.
- **Why:** RL's single number per report is a thin signal for a small model; the Qwen3 report quotes on-policy
  distillation beating RL at about a tenth of the GPU-hours (R715, via R063).
- **How:** `get_teacher` trains Qwen3-1.7B-Base with the same SFT (it must share the student's tokenizer: asserted).
  In `train_rl` the clipped (±3), batch-normalised log-ratio is added to the task advantage with weight 0.5
  (`distill`, the KDRL recipe) or used alone (`distill_only`, plain on-policy distillation).
- **Who, when, where:** GKD, Agarwal et al., 2023, and the Thinking Machines post, Oct 2025 (R063); KDRL, Xu et al.,
  Jun 2025 (R714); Qwen3, May 2025 (R715). Newer: HDPO (R716), weak-to-strong OPD (R717), OPRD (R718).
- **Check:** the `teacher_sft` row first: if the teacher is no better than the student, distillation cannot help, and
  HDPO's self-distillation (the writer shown the reference teaches the writer shown only the image) is the next
  step. Risk: the teaching signal may fade late in a report (R719).

### 9.15 KL to the SFT model · E32

- **What:** *KL divergence* measures how far the RL writer's token probabilities have moved from the SFT writer's.
- **Why:** a large drift usually means reward hacking or broken language.
- **How:** every run logs the mean log-ratio of its sampled tokens (the k1 estimate); GRPO also pays a k3 penalty
  (β = 0.04). The SFT model is the same network with the adapter switched off, so it costs no extra memory.
- **Check:** the KL curve. A sudden rise with a flat validation score is the hacking signature.

### 9.16 The random-reward control and selection on validation · E21

- **What:** the `random` run replaces the reward with noise (reproducible per step and study). Every run keeps the RL
  checkpoint with the best validation reward; the test set is used once, at the end.
- **Why:** if noise "improves" the writer too, the gain came from the RL procedure (for example, shorter output),
  not from the reward (Spurious Rewards, R216). Selecting on validation keeps the test honest.
- **Check:** `random` must not beat `sft` on the clinical columns.

### 9.17 Test-time compute: value-guided search and best-of-n · E34, E35 · `SEARCH_N`

- **What:** spend more computation at test time instead of training. **Best-of-n** samples n = 8 reports and picks
  one: by the value head, by *consensus* (the sample most similar to the others), or by mean log-probability.
  **Value-guided beam search** grows the report a sentence at a time: each of k = 2 kept prefixes gets m = 4 sampled
  next sentences, and the value head keeps the best k.
- **Why:** v1 had a lookahead with an uncalibrated value net (C1); this is that idea made measurable, against the
  fair rival (best-of-n at a similar token count).
- **How:** `search` and `value_beam`, run after each value-head variant on the first `SEARCH_N` test studies; tokens
  per study are reported.
- **Who, when, where:** EGD (R234), MAVIS (R232), CCS consensus selection (R227).
- **Check:** the search table: beam vs best-of-n vs greedy at the printed token cost. Risk: a poorly calibrated head
  picks confidently wrong reports.

### 9.18 Evaluation and analysis · E42–E50

- **What:** text metrics (BLEU-1–4, METEOR, ROUGE-L, CIDEr; reported, never rewarded); CheXbert precision, recall and
  F1, micro and macro, over 14 and 5 labels, and per label; RadGraph-F1; set similarity; 95% bootstrap intervals;
  paired bootstrap of every row against SFT; floors (the commonest training report; the nearest training study's
  report); "seeing" checks (another study's image, a blank image); RL curves; the commonest sentences, the share of
  sentences never seen in training; the cases where RL lost most against SFT.
- **Why:** the reviewers asked for clinical metrics, intervals, RL dynamics and how RL changes the wording (C2, C3,
  C5, C8, C9, C10). Floors and seeing checks show whether gains are visual or only stylistic.
- **How:** `evaluate`, `floor_reports`, `seeing`, `paired`, and the last two cells (tables, `rl_curves.png`).
- **Who, when, where:** ReXrank's metric set (R343); the official pycocoevalcap METEOR.
- **Check:** `visual_benefit_nll` must be positive and `blank_distinct` small, or the writer is not reading the image.

### 9.19 Privileged self-distillation · E63 · `privileged`, `PRIV_BETA`, `PRIV_CLIP`

- **What:** the writer is run a second time with the reference's *true* labels as its label words, a *privileged*
  teacher because it sees the answer. Per token, the log-ratio between the privileged and the normal writer says how
  much the answer supports that token. Each token's step is weighted by exp(sign(A) · β · gap), clipped to [1/2, 2]
  and rescaled to mean 1 over the report.
- **Why:** distilling from a teacher that sees the answer leaks it, and alone it trains unstably (RLSD); RL alone
  gives one number per report. Here the reward sets each report's direction and the teacher only the size of each
  token's share, so the teacher can never push toward a worse report.
- **How:** `privileged_weights` inside `train_rl`; `Writer.prefix(labels=...)` builds the privileged prompt; no
  second model is loaded.
- **Who, when, where:** RLSD (Yang et al., 2604.03128, April 2026, R721); HDPO (R716); OPSD (R152). Privileged OPSD
  hurt long reasoning traces (Kaur et al., 2607.05184, R724); our reports are about 40 words.
- **Check:** `privileged` against `dapo` (paired, E77). `privileged_gap` in the log should shrink as the writer learns
  the labels; a rising share of cut-off samples (E71) is the sign of collapse.

### 9.20 The omission-aware probe and its calibration · E3, E65 · `train_probe`, `probe_report`

- **What:** a finding the report never mentions is *unknown*, not *absent*: the probe's loss skips unmentioned
  findings (`Scorer.ref_mentions`; No Finding always counts). E65 measures the probe's calibration: expected
  calibration error (ECE) and Brier score, before and after one temperature fitted on validation.
- **Why:** reading silence as "absent" teaches the probe to say "no" to findings the radiologist did not write about.
  The label words (E12) are only as good as the probe's probabilities.
- **How:** `train_probe` runs both ways and the writer gets the one with the higher validation AUROC (a tie keeps
  omission); the other is `probe_ablation`;
  `probe_report` gives test AUROC, micro-F1, ECE and Brier, raw and temperature-scaled.
- **Who, when, where:** 2608.05341 and R674 (omission); temperature scaling (Guo et al., 2017); R665.
- **Check:** the E3/E65 table: AUROC and ECE of the probe used against the ablation.
- **Found:** canary 2 (2026-12-15, 64 studies per split): validation AUROC 0.547 with omission against 0.718
  without, test 0.563 against 0.625, ECE 0.50 against 0.19. On so little data the mask leaves few labels, so the
  choice was handed to validation before the full run (amendment in the notebook's analysis plan).

### 9.21 Which studies a step sees · E4, E78, E79 · `abnormal`, `vcrl`, `g2`

- **What:** three ways to spend rollouts. `abnormal` draws a study with any of the 12 pathologies `ABNORMAL_W` (2×)
  as often (E4). `vcrl` draws studies in proportion to how much their last group's rewards varied, studies not yet
  seen first (VCRL, E78). `g2` samples two reports per study instead of four (2-GRPO, E79).
- **Why:** IU-Xray is mostly normal, so uniform draws teach "normal"; a group of equal rewards gives no gradient
  (E29); 2-GRPO kept 97.6% of 16-sample GRPO's gain with 12.5% of the rollouts (abstract).
- **How:** `Sampler` (`draw`, `update`) in `train_rl`; `G` in a variant's options.
- **Who, when, where:** 2206.14579 and 2603.04022 (E4); VCRL (Jiang et al., 2509.19803, September 2025, R723);
  2-GRPO (Wu et al., 2510.00977, October 2025, R722).
- **Check:** each against `dapo` (paired). The per-step `abnormal_drawn` and `abnormal_kept` show which studies the
  gradient actually came from (R705); `g2` also in the cost table.

### 9.22 Continued SFT, the rival that only trains longer · E72 · `sft_more`, `SFT_MORE_EPOCHS`

- **What:** the SFT model trained on the reference reports for about one RL run's GPU time (4 more epochs), its epoch
  chosen by the same validation clinical reward that picks RL's checkpoint.
- **Why:** an RL row can beat SFT only because it trained longer, or because its checkpoint was chosen on the
  clinical reward while SFT's was chosen on NLL. On a 0.6B model, longer SFT beat SFT + GRPO (R012, R559). This row
  removes both explanations.
- **How:** `train_sft_more` calls `train_sft(select=...)` with `val_score`; the epoch with the best validation reward
  is kept. It trains a fresh LoRA on the merged SFT model, as RL does.
- **Who, when, where:** EditGRPO's comparison (R012, 2509.22812); Qwen3-0.6B: SFT 85.6, GRPO 79.2, SFT→GRPO 81.1
  (R559, 2609.17848, Table 2).
- **Check:** each RL row against `sft_more` in the paired tables. If `sft_more` wins, the paper says so (E77).

### 9.23 Sentence credit with bootstrapping · E75 · `GAE_LAMBDA`, `value_mc`

- **What:** generalised advantage estimation (GAE) over sentences. Sentence k's advantage is Σ_j λ^(j−k) δ_j, where
  δ_j is the change in the value head's estimate across sentence j (the reward enters at the end). λ = 1 is plain
  Monte Carlo, r − V(start of k); λ < 1 leans on the head's estimate at the next sentence.
- **Why:** at λ = 1 every sentence is credited with everything after it, so a right sentence before a wrong one still
  pays. PAC, whose value targets v2 uses, runs λ = 0.9.
- **How:** `sentence_gae(vals, r, lam)`; the default became 0.9 on 2026-12-15; `value_mc` keeps λ = 1 as the
  ablation (not in the default run).
- **Who, when, where:** PAC (2612.10857, R091); GRPO-λ (2510.00194, R105, abstract: 30–40% better).
- **Check:** `value_sentence` against `value_mc`. A poorly calibrated head (`v_mae_*` in the log) makes λ < 1 worse,
  not better.

### 9.24 Label dropout · E76 · `labeldrop`, `LABEL_DROP`

- **What:** each step hides a random quarter of the 14 CheXbert labels from the reward, the same labels for every
  report of that step; at least one label stays.
- **Why:** the writer could learn the scorer's exact label set rather than the findings. Hiding labels at random keeps
  it from fitting any one subset; elsewhere this narrowed the gap between a training judge and a held-out one (R213).
- **How:** `label_mask(step, LABEL_DROP)` inside `reward_terms`; validation and test always count all 14 labels.
- **Who, when, where:** 2608.11669 (R213, abstract only); R658 on hacking rates at equal accuracy.
- **Check:** `labeldrop` against `dapo` on test CheXbert-F1 and on RadGraph-F1, which the dropout does not touch.
  Not in the default run: its real effect needs a held-out judge (E43).

### 9.25 Does it look, and by which route? · E68, E69

- **What:** two checks beside E46. By route (E68): the study's own image with another study's label words
  (`label_follow_rate`: of the labels where the words differ, the share the report follows), and another study's
  image with the study's own words (`image_only_flip_rate`). The value head (E69): each true report valued after its
  own image and after another study's; `value_auc` is the share valued higher with its own image.
- **Why:** with label words in the prompt (E12), the writer could ignore the image tokens and still score well. A
  value head that ignores the image cannot steer a beam toward what is seen (E34).
- **How:** `seeing` (both route rates) and `value_auc`; both appear in the seeing table.
- **Who, when, where:** R002 (2609.31450: LoRA SFT raised accuracy while visual-benefit events fell); R710
  (2609.31733: mismatched retrieval); R028 (2609.06419: counterfactual AUC); R711 (2611.26492: image–report quads).
- **Check:** `label_follow_rate` near 1 with `image_only_flip_rate` near 0 means the probe decides everything: the
  claim is then about the probe, not the writer's eyes. `value_auc` must be above 0.5.

### 9.26 Where a mean hides things · E67, E71

- **What:** every comparison with SFT split four ways: abnormal or normal reference, reference seen verbatim in
  training or not (E67). Per row, the share of reports with a repeated 4-gram and with a hedge word; during RL, the
  share of samples cut off at `MAX_NEW` (E71).
- **Why:** IU-Xray is mostly normal and repeats normal reports, so a mean can rise while abnormal studies get worse;
  "normal radiographs paradoxically attract the most severe hallucinations" (R351). Repetition loops are how
  distillation collapses (R411); RL can turn hedges into confident claims (R356).
- **How:** `strata` and the E67 table; `has_repeat` and `HEDGE` in `evaluate`; `truncated` in the RL log.
- **Who, when, where:** 2605.20469 (R351), 2603.01625 (R340); 2612.02892 (R411); 2509.21882 (R356).
- **Check:** a gain that holds on the abnormal and unseen strata; loop rates no higher than SFT's.

### 9.27 Is the ruler right? · E64, E70, E73

- **What:** three checks of the measures themselves. The wrong-patient floor (E64): each test study given another
  test study's report. The metric check (E70): each reward term and BLEU on references made wrong in one known way
  (left and right swapped, negations removed, a sentence dropped, a pneumothorax invented) or only reordered. Ruler
  agreement (E73): Kendall τ between the rankings of the rows under each measure.
- **Why:** a reward that cannot see an error teaches the writer to make it; lexical metrics "swing up to 49% under
  rephrasing" (R354); if two measures rank the rows differently, the conclusion depends on the ruler.
- **How:** `floor_reports`, `perturb`, `metric_check`, `tau`; tables E70 and E73.
- **Who, when, where:** R646 (wrong patient); 2601.11488 (R354); 2606.17062 (R338: τb 0.957 over five corruption
  levels); 2612.16742 (R708); 2611.10288 (R552).
- **Check:** the CheXbert terms should miss laterality (their labels have no side); the paper says so and leans on
  RadGraph there.

### 9.28 Ceilings and deferral · E74, E66

- **What:** best-of-k (E74): k reports sampled per study and scored by label agreement; the expected best of 1, 2, 4
  and 8, computed exactly from the sorted scores (`expected_max`). Deferral (E66): how much a study's samples agree
  is its confidence; the risk–coverage curve shows the score kept when the least sure studies go to a radiologist.
- **Why:** RL can raise the first sample while shrinking what the writer can produce; base models beat RL models at
  large k (R183, contested). A writer that knows when it is unsure is safer to deploy.
- **How:** `best_of_k` and `expected_max`; `search` (agreement) and `risk_coverage`.
- **Who, when, where:** 2504.13837 (R183); 2605.30131 (R227); R680 (deferral).
- **Check:** an RL row above SFT at k = 1 but below it at k = 8 has narrowed the writer; a risk–coverage curve that
  falls as coverage grows.

### 9.29 The analysis plan, matched controls and provenance · E77, E45, E54, E55

- **What:** the notebook states its primary measure, comparisons, multiplicity rule, checkpoint rule, seeds and
  exclusions in a cell committed before the full run (a pre-registered analysis plan). Each variant names its
  matched control (`vs`, read by `control()`); the paired bootstrap runs against SFT and against that control,
  Holm-adjusted within each measure. Each session appends a provenance record to `results.json` (commit, settings,
  GPU, package versions), and every results table is also written as LaTeX.
- **Why:** unreported variance and choosing results after the fact were the reviewers' worries (C5, C8); a
  one-change control isolates a cause; a record per session makes each number traceable (C6, C7).
- **How:** the "Analysis plan" cell; `control()`, `paired_table`, `holm`; `versions` and `R["provenance"]`; `show`
  and `tables/*.tex`; `scripts/kaggle_push.py` sets `GIT_COMMIT`.
- **Who, when, where:** R336 (2612.04560: one method's runs "differed by up to 52 percentage points"); R248
  (2612.08974: paired bootstrap of the differences).
- **Check:** the commit that adds the plan predates the full run; every "beats" in the paper cites a row of the
  paired tables.
