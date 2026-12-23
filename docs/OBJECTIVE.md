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
| E30 | Shrinkage baseline beside the group mean | lower variance at small G | 2511.03710 | dropped from the notebook 2026-12-15 (the simplified version is in commit 8b87097) | C |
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
| E51 | Comparison table: v1 (published and reproduced); R2Gen, R2GenCMN, METransformer re-run on our split (released code); KiUT, LHR-RFL, FiR-rad, DART, MLRG, MPO, CXRMate-RRG24/ED, OraPO, MRG-R1 quoted as second-hand; template baseline, CheXTR, RA-RRG; MedGemma-4B and CheXagent run by us | C4 | LITERATURE.md Parts 1 and 3 | partly: notebook `EXTERNAL` scores other methods' reports; v1 reproduced on the R2Gen split (`reproduce/rl_acrgnet.py`, `SPLIT_JSON`); R2Gen and R2GenCMN from the authors' released models and CheXagent-2-3b zero-shot (`reproduce/baselines.py`). METransformer released no code: quoted. Quoted rows checked against each paper's table (`data/quoted_iu_xray.json`, `scripts/comparison_table.py`). MedGemma: Kaggle's copy (`keras/medgemma`) needs no licence step (X26); its runner is in `reproduce/baselines.py`, canary pending (X28) | M |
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
  stays in git history (commit 8b87097).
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

## 9. Technique notes

Moved on 2026-12-15 to [METHOD_LOG.md](METHOD_LOG.md): every method with what, why, how, who, when, where and its
check, now numbered M0–M30, with the status of each and the methods that failed or were dropped.
