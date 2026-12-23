# Method log: what, why, how, and the W-questions

Every method v2 uses, tried, dropped or rejected, in one shape so each can be recalled on its own. Notes M0–M29
moved here from OBJECTIVE §9 on 2026-12-15; this file adds each method's status and the methods that failed.

- **What** says what it is, with the jargon first. **Why** names the problem it solves for v2. **How** says what the
  notebook does, with the function or switch to look up. **Who, when, where** gives the source and its card.
  **Check** says which row or curve shows whether it worked, and what can go wrong.
- **Failed, dropped or rejected methods** (§3) add **What happened** and **Lesson**.
- **Pictures:** each method opens with one, each failure with a text sketch. `scripts/method_figures.py` (C39) draws
  them into `figures/m<nn>-<name>.svg`; edit a picture there and re-run it. Numbers come from this log, an X entry
  or the notebook's defaults; made-up numbers that only show the mechanism say "example numbers".
- **Elsewhere:** the maths in METHODS.md; each run, in date order, in EXPERIMENTS.md (X01, X02, ...); each run's
  full numbers in `docs/reports/`.
- **After a run:** update §1; if a method failed, add it to §3.

## 1. Status of every method (2026-12-15)

No method's effect on report quality is known yet. No run so far had a learning signal: at canary size (64
studies, 4 RL steps) every trained row writes normal reports (X13, X15, X16). "Runs" means it ran end to end on a
T4; "works" means a check confirmed what it should do.

| Note | Method | Switch or variant | Status | Evidence |
|---|---|---|---|---|
| M0 | The objective | – | open: does RL beat SFT? | X13, X15, X16 |
| M1 | Data protocol (R2Gen split) | `DATA` | works: the embedded split matches the data file | `test_embedded_split_matches_the_data_file` |
| M2 | RAD-DINO patch tokens, both views | `POOL` | runs | X13 |
| M3 | Findings probe and the template row | `FINDINGS` | runs; at 64 studies the template is below every floor | X16 |
| M4 | Qwen3-0.6B-Base with LoRA, fp16 | `DECODER` | works: peak activation 6,444, far below fp16's limit | X08, X13 |
| M5 | Supervised fine-tuning | `SFT_EPOCHS` | runs; after one canary epoch 84% of reports loop | X16 |
| M6 | Clinical rewards | `REWARDS` | runs; blind spots measured (no term catches a laterality swap) | X06, X16 |
| M7 | Stuffing guard | `GUARD` | works: the guard's engine check passed on a T4 | X10 |
| M8 | GDPO and DARA mixing | `mix` | DARA fixed (it had been GDPO); both run | X11, X13 |
| M9 | Group RL objectives | `algo` | works: advantages match the reference code for 7 objectives | X10, X13 |
| M10 | Value head with PAC's soft targets | `value` | runs (4.77 GB) | X13, X15 |
| M11 | One advantage per sentence | `value_sentence`, `align_sentence` | runs | X13, X16 |
| M12 | Reference report in the group | `ref` | runs | X13 |
| M13 | Clip-Cov entropy control | `clipcov` | runs | X13 |
| M14 | On-policy distillation | `distill`, `distill_only` | runs (8.04 GB with the 1.7B teacher) | X13, X16 |
| M15 | KL to the SFT model | every RL row | runs | X13 |
| M16 | Random-reward control; selection on validation | `random` | runs | X13 |
| M17 | Value-guided search and best-of-n | `SEARCH_N` | runs | X13, X15, X16 |
| M18 | Evaluation and analysis | – | runs; the 14-label F1 counts No Finding | X13, X16 |
| M19 | Privileged self-distillation | `privileged` | runs (gap −0.007 to −0.010 per step) | X15 |
| M20 | Omission-aware probe | `train_probe` | **failed** at 64 studies, twice; validation now chooses | X15, X16, X17 |
| M21 | Abnormal and VCRL samplers; 2-GRPO | `abnormal`, `vcrl`, `g2` | runs; `g2` used 3,101 rollout tokens to `dapo`'s 6,671 | X15 |
| M22 | Continued SFT | `sft_more` | runs; loops fall from 84% to 3% | X16 |
| M23 | Sentence GAE at λ 0.9; λ 1 | `GAE_LAMBDA`, `value_mc` | runs | X16 |
| M24 | Label dropout | `labeldrop` | runs | X16 |
| M25 | Seeing by route; the value head's image AUC | – | runs; no signal at canary size | X16 |
| M26 | Strata, loops and hedges | – | works: finds the loops | X16 |
| M27 | Wrong-patient floor, metric check, Kendall τ | – | works: the blind-spot table | X15, X16 |
| M28 | Best-of-k ceiling; deferral | – | runs | X15, X16 |
| M29 | Analysis plan, matched controls, provenance | – | provenance recorded on a T4; plan amended once | X15, X16 |
| M30 | Run reports | `run_report` | works: smoke run and three canaries | X18 |
| M31 | Other methods' reports, scored by the notebook (E51) | `EXTERNAL` | works in smoke runs and on Kaggle for v1 (X21) and CheXagent on the full test set (X27); MedGemma's canary passed (X28), its full run waits for the quota; R2Gen and R2GenCMN pending (X23) | X20–X28 |
| – | Reproductions of papers 1 and 2 | `reproduce/` | code only, never run | X02 |
| – | RL-ACRGNet reproduction | `reproduce/rl_acrgnet.py` | works: direction holds, size does not | X01 |

## 2. The methods

### M0 · The objective itself

![The pipeline: a study's two views (M1), frozen RAD-DINO (M2), the probe's label words (M3), the Qwen3-0.6B writer with LoRA (M4), SFT (M5), group RL (M6 to M24) and evaluation (M17 to M31). Below, one RL step: 8 studies, 4 sampled reports each, a reward each, advantages, a LoRA update with KL to SFT, then the next batch.](../figures/m00-objective.svg)

- **What:** a chest X-ray report writer trained with reinforcement learning (RL), small enough for one free GPU, that
  writes the *findings* section from the frontal and lateral images. RL here means: the writer samples several
  reports per study, a reward scores them against the radiologist's report, and the writer is nudged toward the
  better ones.
- **Why:** the journal rejected v1 (RL-ACRGNet). Its reward was its own test metric (BLEU/METEOR/ROUGE), its critic
  was an untrained second network, its lookahead was uncalibrated, its encoder was an ImageNet CNN, and it reported
  no clinical metrics, intervals or costs (OBJECTIVE §2, C1–C12). v2 answers each point with a method from 2025–26 (OBJECTIVE §4).
- **How:** one notebook, top to bottom: data → frozen RAD-DINO features → findings probe → small language model with
  LoRA (supervised first) → RL variants that each change one thing → value-guided decoding → evaluation with
  clinical metrics, intervals, floors and "does it see" checks. Every technique is a switch in the CONFIG cell.
- **Who, when, where:** the authors' group (v1); v2 planned 2026-12-07 to 12-15; IU-Xray on Kaggle T4s now,
  MIMIC-CXR later on approved hardware only (DATASETS.md, OBJECTIVE §8).
- **Check:** the main table. v2 is worth a paper only if its RL rows beat SFT on the clinical metrics (paired
  bootstrap), beat the floors and the classifier + template row, and the random-reward row does not.

### M1 · Data protocol · E1, E2 · `DATA`, `ANNOTATION`, `IMAGE_ROOT`

<img src="../figures/m01-data.svg" align="right" width="340" alt="The split as a bar: 2,069 training, 296 validation and 590 test studies. One study is a frontal and a lateral image with the findings section only.">

- **What:** IU-Xray on the R2Gen split: 2,069 / 296 / 590 studies (train / validation / test), findings section only.
  A second loader reads any R2Gen-style `annotation.json` or a CSV (uid, split, report, images).
- **Why:** the R2Gen split is the one published IU-Xray numbers use, so our rows compare with theirs (C2, C4). The
  generic loader lets the same notebook run on MIMIC-CXR later.
- **How:** `load_iu` decodes the embedded split and pairs each study's frontal and lateral image; a study with one
  image repeats it. `load_annotation` checks that the first image paths exist before anything runs.
- **Who, when, where:** R2Gen, Chen et al., EMNLP 2020 (R254, 2010.16056).
- **Check:** the split sizes printed at the start. Risk: IU-Xray is small and mostly normal, so differences between
  variants can be noise: read the intervals.

<br clear="right">

### M2 · Frozen RAD-DINO patch tokens, both views · E6, E7 · `POOL`

<img src="../figures/m02-rad-dino.svg" align="right" width="340" alt="An X-ray cut into 14 by 14 pixel patches goes through frozen RAD-DINO and is averaged to a 12 by 12 grid per view: 288 vectors per study. Nodule AUC: patch tokens 0.964, one CLS vector 0.836.">

- **What:** RAD-DINO is a vision transformer (DINOv2, ViT-B/14) trained only on chest X-rays. Its *patch tokens* are
  one vector per 14×14-pixel square; we average them down to a 12×12 grid per view, so a study is 288 vectors.
  *Frozen* means its weights never change; *cached* means each image is encoded once and stored on disk.
- **Why:** v1 used one pooled vector from an ImageNet CNN (C1). One vector loses small findings: patch tokens found a
  nodule at AUC 0.964 where the CLS vector reached 0.836 (R399; also R376).
- **How:** `features` encodes in batches of 16 with parallel image decoding, writes an fp16 memory-mapped `.npy`
  (about 100 GB for MIMIC at P = 12, never held in memory), and renames it only when complete.
- **Who, when, where:** Pérez-García et al., Microsoft, 2024 (R393, 2401.10815).
- **Check:** the "seeing" rows (M18). Risk: 12×12 may still blur tiny findings (E59 if the checks say so).

<br clear="right">

### M3 · Findings first: the label probe and the template baseline · E12 · `FINDINGS`

<img src="../figures/m03-probe.svg" align="right" width="340" alt="Fourteen queries attend over the 288 patch tokens. Thresholds chosen on validation turn their outputs into label words (&#x27;Labels: cardiomegaly: no; edema: yes; ...&#x27;), which lead the writer&#x27;s prompt and also pick the template row&#x27;s report.">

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

<br clear="right">

### M4 · The writer: a small language model with LoRA · E9, E11 · `DECODER`, `LORA_R`, `LORA`

<img src="../figures/m04-writer-lora.svg" align="right" width="340" alt="Image vectors pass a two-layer projector and join the prompt words in frozen Qwen3-0.6B-Base. Inside each linear layer the frozen weight W and a small trained LoRA path B times A are added: h = Wx + BAx.">

- **What:** Qwen3-0.6B-Base, a 0.6-billion-parameter language model. A two-layer projector maps the 288 image vectors
  into its word-vector space. *LoRA* (low-rank adaptation) trains small extra matrices beside each linear layer
  instead of the whole model; *rsLoRA* and *DoRA* are its scaled and magnitude-direction variants.
- **Why:** v1's two LSTMs were dated (C1). A sub-1B model plus LoRA fits a 15 GB T4 with room for RL.
- **How:** `build_writer`. A T4 has no bf16, so the model runs in fp16 with a gradient scaler and the trainable
  weights stay fp32. Image vectors are RMS-scaled to word-vector size and the view embeddings start at zero: the
  default start made image vectors 8–33× too large and fp16 overflowed (probe of 2026-12-09).
- **Who, when, where:** Qwen Team, 2025 (R715); LoRA variants E11 (2512.23165).
- **Check:** `sft_train` (validation NLL per epoch, peak GB). Risk: a bigger decoder may be better but slower (E10).

<br clear="right">

### M5 · Supervised fine-tuning (SFT) · `SFT_EPOCHS`, `PATIENCE`

<img src="../figures/m05-sft.svg" align="right" width="340" alt="Teacher forcing: the writer reads the true words &#x27;The heart is normal .&#x27; and is trained to predict each next word, &#x27;heart is normal . (end)&#x27;.">

- **What:** *teacher forcing*: the writer reads the true report token by token and is trained to predict each next
  token (cross-entropy, or NLL, negative log-likelihood).
- **Why:** RL from a random writer never samples a sensible report, so it gets no signal. SFT gives RL its start,
  and its frozen copy is the reference that the KL term measures drift from (M15).
- **How:** `train_sft`, early stopping on validation NLL, the best epoch restored. RL then merges the SFT adapter
  into the model and adds a fresh LoRA, so switching the adapter off gives the SFT model back exactly.
- **Check:** the `sft` row; every RL row is compared with it by paired bootstrap.

<br clear="right">

### M6 · Clinical rewards and the firewall · E13, E14, E15 · `REWARDS`

<img src="../figures/m06-rewards.svg" align="right" width="340" alt="A sampled report and the reference go to three scorers, CheXbert example-F1, RadGraph partial F1 and set similarity, which make the reward terms. A firewall keeps BLEU, METEOR, ROUGE-L and CIDEr out of the reward: they are test measures only.">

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
- **Check:** BLEU and friends become honest held-out numbers. Risk: each scorer can be gamed (M7).

<br clear="right">

### M7 · The stuffing guard · E20 · `GUARD`

<img src="../figures/m07-guard.svg" align="right" width="340" alt="The guard&#x27;s penalty is 0 until a report has 1.6 times its reference&#x27;s words, then falls in a straight line to -1 at 2.6 times. Repeated sentences cost 0.5 times their share. The total is never below -1.">

- **What:** a penalty, never above 0 and never below −1, for a report much longer than its reference (over 1.6× the
  words) or one that repeats sentences.
- **Why:** listing many findings raises RadGraph-F1 without being right (REVA-PO, R003), and RL writers can fall into
  repetition loops (R019).
- **How:** `guard`, added as its own reward term, so GDPO and DARA weigh it like the others.
- **Check:** the `words` curve and `mean_words` column. Risk: it also penalises honest long reports of complex
  studies; 1.6× leaves room.

<br clear="right">

### M8 · Mixing the reward terms: GDPO and DARA · E17 · `mix` in `VARIANTS`

<img src="../figures/m08-mix.svg" align="right" width="340" alt="A common term and a rare term are each z-scored within the group of 4 samples. GDPO weights both by 1; DARA weights the rare one by 3, min(5, square root of 0.9 / 0.1). The terms are added and normalised once over the batch. Example numbers.">

- **What:** *GDPO* turns each reward term into a z-score inside its group (the G samples of one study) before adding
  them, so a term with a large spread cannot drown the others. *DARA* also weights each term by how rarely it
  varies: w = min(5, √(π_max / π_k)), π_k the share of groups in which term k varies at all.
- **Why:** a rare clinical term (a finding that seldom differs between samples) would otherwise vanish in the sum.
- **How:** `mix` z-scores per group, weights, adds, then normalises once over the whole batch. The advantage step
  then must *not* divide by each group's spread again: that division cancelled DARA's weights (the bug fixed on
  2026-12-15, METHODS §5.5; R704 shows the same effect). `self_checks` proves DARA now keeps a rare term.
- **Who, when, where:** GDPO, Liu et al. (NVIDIA), 2026 (R222, 2601.05242); DARA, Oct 2026 (R078, 2610.00574).
- **Check:** `dapo` (GDPO) vs `dara` vs `sum` rows. Risk: on a small, mostly normal dataset, rare terms are also noisy.

<br clear="right">

### M9 · Group RL objectives · E23 · `algo` in `VARIANTS`

<img src="../figures/m09-group-rl.svg" align="right" width="340" alt="One study, four sampled reports with rewards 0.2, 0.6, 0.4 and 0.8. The group mean 0.5 is the baseline, so the advantages are -0.3, +0.1, -0.1 and +0.3. Example numbers.">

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
  the value head (M10) exists.

<br clear="right">

### M10 · The value head, trained with PAC's soft targets · E24 · `value`

<img src="../figures/m10-value-head.svg" align="right" width="340" alt="A value head reads layer 19 of the writer&#x27;s 36 layers, detached, and predicts the reward, V = 0.6; the advantage is the reward minus V. With beta = 3, an old estimate of 0.4 and a reward of 0.8 give a target of 0.5, a quarter of the way.">

- **What:** a *value head* is a small network that predicts, from the writer's own hidden state, the reward the
  report will get. Used as the *baseline*, the advantage becomes reward − predicted reward. *PAC* (Proximal
  Actor-Critic) trains it with binary cross-entropy toward a soft target, (β·v_old + r)/(1 + β) with β = 3: each
  update moves only a quarter of the way to the new reward, so a noisy reward cannot throw the critic around.
- **Why:** v1's critic was a separate CNN + LSTM that was never shown to predict anything (C1). A head on the writer's
  own states costs almost nothing, and it is what makes per-sentence credit (M11) and value-guided search
  (M17) possible.
- **How:** `Critic` reads layer 19/36 of the depth (POISE's choice), detached so it never changes the writer, and
  predicts each clinical term. It trains on the states at every sentence start and at the end, from this batch and
  the three before. Its first 10 steps use the group baseline (warm-up). Advantages are normalised over the batch
  (REINFORCE++). Calibration (error and correlation of the prediction) is logged *before* each fit.
- **Who, when, where:** PAC, Shan et al., Dec 2026 (R091, 2612.10857); POISE, Choi et al., NeurIPS 2026 (R081);
  REINFORCE++, Hu et al., 2025 (R195).
- **Check:** `value` against `sum` (same reward, group-mean baseline): the only change is the baseline. `v_corr_end`
  must rise above 0, or the head is not learning.

<br clear="right">

### M11 · One advantage per sentence · E26 · `value_sentence`, `align_sentence`

<img src="../figures/m11-sentence-credit.svg" align="right" width="340" alt="Three sentences with value estimates 0.5, 0.8 and 0.3 before each, and a final reward of 0.4, get advantages -0.1, -0.4 and +0.1: the wrong sentence, &#x27;Large right effusion.&#x27;, is singled out. Example numbers.">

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

<br clear="right">

### M12 · The reference report inside the group · E62 · `ref`

<img src="../figures/m12-reference-in-group.svg" align="right" width="340" alt="A group of four sampled reports with rewards 0.3, 0.4, 0.2 and 0.5, plus the radiologist&#x27;s report at 0.9. Against the mean 0.46 the reference has the largest positive advantage. Example numbers.">

- **What:** *off-policy guidance*: the radiologist's report is added to each group as one more member, with its own
  (high) reward, next to the writer's own samples.
- **Why:** on-policy RL only improves what the writer already samples. A finding it never writes is never rewarded.
- **How:** `add_references` appends the tokenised reference; logs exclude it from the policy's own statistics.
- **Who, when, where:** LUFFY, Yan et al., Apr 2025 (R053, 2504.14945). We use the plain version, without LUFFY's
  policy shaping of the off-policy tokens.
- **Check:** `ref` vs `dapo`. Risk: it can pull the writer back toward SFT-like copying (watch
  `copied_train_report_rate` and the KL curve).

<br clear="right">

### M13 · Entropy control: Clip-Cov · E60 · `clipcov`

<img src="../figures/m13-clip-cov.svg" align="right" width="340" alt="Left: tokens by log-probability and advantage; the 2 percent with the highest covariance are detached. Right: entropy over RL steps falls fast without control and stays higher with Clip-Cov. Schematic.">

- **What:** *entropy* measures how spread the writer's next-token choices are. In RL it typically collapses early: the
  writer becomes certain and stops exploring. The *covariance* between a token's log-probability and its advantage
  drives that collapse. Clip-Cov stops the gradient of the tokens where that covariance is highest.
- **Why:** with a few hundred steps on a small dataset, early collapse would freeze the writer before it learns.
- **How:** `policy_loss(..., clip_cov=0.02)` detaches the top 2% of tokens by covariance in each micro-batch. The paper
  detaches a random small share inside a covariance band; at our ~1k tokens per batch that share would be zero
  tokens, hence the top-share shortcut.
- **Who, when, where:** Cui et al., May 2025 (R179, 2505.22617). DAPO's clip-higher is the other control.
- **Check:** the entropy curve of `clipcov` against `dapo`. Risk: too much detaching slows learning.

<br clear="right">

### M14 · On-policy distillation · E61 · `distill`, `distill_only`, `TEACHER`

<img src="../figures/m14-distill.svg" align="right" width="340" alt="The 0.6B student writes &#x27;The heart is large .&#x27; and the 1.7B teacher scores each token. The per-token log-ratio is small except for a large negative value at &#x27;large&#x27;, where the teacher disagrees. Example numbers.">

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

<br clear="right">

### M15 · KL to the SFT model · E32

<img src="../figures/m15-kl.svg" align="right" width="340" alt="Next-word probabilities of the SFT model (adapter off) and the RL model (adapter on), one network. A KL curve over RL steps with a sudden rise: the hacking signature.">

- **What:** *KL divergence* measures how far the RL writer's token probabilities have moved from the SFT writer's.
- **Why:** a large drift usually means reward hacking or broken language.
- **How:** every run logs the mean log-ratio of its sampled tokens (the k1 estimate); GRPO also pays a k3 penalty
  (β = 0.04). The SFT model is the same network with the adapter switched off, so it costs no extra memory.
- **Check:** the KL curve. A sudden rise with a flat validation score is the hacking signature.

<br clear="right">

### M16 · The random-reward control and selection on validation · E21

<img src="../figures/m16-random-control.svg" align="right" width="340" alt="A real reward and a noise reward each train an RL row; the random row must not beat SFT. Validation every 30 steps keeps the best checkpoint; the test set is used once, at the end.">

- **What:** the `random` run replaces the reward with noise (reproducible per step and study). Every run keeps the RL
  checkpoint with the best validation reward; the test set is used once, at the end.
- **Why:** if noise "improves" the writer too, the gain came from the RL procedure (for example, shorter output),
  not from the reward (Spurious Rewards, R216). Selecting on validation keeps the test honest.
- **Check:** `random` must not beat `sft` on the clinical columns.

<br clear="right">

### M17 · Test-time compute: value-guided search and best-of-n · E34, E35 · `SEARCH_N`

![Left: best-of-n samples 8 reports and picks one by the value head, by consensus or by mean log-probability. Right: a value-guided beam keeps 2 prefixes, gives each 4 sampled next sentences and keeps the best 2 by value.](../figures/m17-search.svg)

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

### M18 · Evaluation and analysis · E42–E50

<img src="../figures/m18-evaluation.svg" align="right" width="340" alt="Eight tiles: text metrics (never rewarded), clinical scores, 95 percent intervals, paired bootstrap against SFT, floors, seeing checks, RL curves and wording.">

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

<br clear="right">

### M19 · Privileged self-distillation · E63 · `privileged`, `PRIV_BETA`, `PRIV_CLIP`

<img src="../figures/m19-privileged.svg" align="right" width="340" alt="The writer runs with the probe&#x27;s labels and again with the true labels; the per-token gap is +0.9 at &#x27;enlarged&#x27;. There, the step weight rises for a good report and falls for a bad one, clipped to between a half and 2, with mean 1. Example numbers.">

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

<br clear="right">

### M20 · The omission-aware probe and its calibration · E3, E65 · `train_probe`, `probe_report`

<img src="../figures/m20-omission.svg" align="right" width="340" alt="For the reference &#x27;The heart is enlarged. No effusion.&#x27;, findings it never mentions are 0 for the plain probe but skipped by the omission-aware probe. On canary 2 the validation AUROC was 0.718 plain against 0.547 with omission.">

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

<br clear="right">

### M21 · Which studies a step sees · E4, E78, E79 · `abnormal`, `vcrl`, `g2`

<img src="../figures/m21-sampling.svg" align="right" width="340" alt="Rows of studies as dots: uniform drawing; abnormal studies twice as likely; VCRL by reward spread, unseen studies first; and g2&#x27;s two samples per study instead of four.">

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

<br clear="right">

### M22 · Continued SFT, the rival that only trains longer · E72 · `sft_more`, `SFT_MORE_EPOCHS`

<img src="../figures/m22-sft-more.svg" align="right" width="340" alt="From SFT, one branch runs RL for one run&#x27;s GPU time and keeps the checkpoint with the best validation clinical reward; the other trains SFT for 4 more epochs and keeps its best epoch by the same reward.">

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

<br clear="right">

### M23 · Sentence credit with bootstrapping · E75 · `GAE_LAMBDA`, `value_mc`

<img src="../figures/m23-gae.svg" align="right" width="340" alt="Value estimates 0.5, 0.8 and 0.3 at three sentence starts and a reward of 0.4 give changes of +0.3, -0.5 and +0.1. The advantages are -0.10, -0.40 and +0.10 at lambda 1, and -0.07, -0.41 and +0.10 at lambda 0.9. Example numbers.">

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

<br clear="right">

### M24 · Label dropout · E76 · `labeldrop`, `LABEL_DROP`

<img src="../figures/m24-label-dropout.svg" align="right" width="340" alt="Three RL steps each hide a different random quarter of the 14 CheXbert labels from the reward; validation and test count all 14.">

- **What:** each step hides a random quarter of the 14 CheXbert labels from the reward, the same labels for every
  report of that step; at least one label stays.
- **Why:** the writer could learn the scorer's exact label set rather than the findings. Hiding labels at random keeps
  it from fitting any one subset; elsewhere this narrowed the gap between a training judge and a held-out one (R213).
- **How:** `label_mask(step, LABEL_DROP)` inside `reward_terms`; validation and test always count all 14 labels.
- **Who, when, where:** 2608.11669 (R213, abstract only); R658 on hacking rates at equal accuracy.
- **Check:** `labeldrop` against `dapo` on test CheXbert-F1 and on RadGraph-F1, which the dropout does not touch.
  Not in the default run: its real effect needs a held-out judge (E43).

<br clear="right">

### M25 · Does it look, and by which route? · E68, E69

<img src="../figures/m25-route.svg" align="right" width="340" alt="Two swaps: the study&#x27;s own image with another study&#x27;s label words (label_follow_rate), and another study&#x27;s image with its own words (image_only_flip_rate). Also the value head&#x27;s AUC for a true report with its own image against another&#x27;s.">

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

<br clear="right">

### M26 · Where a mean hides things · E67, E71

<img src="../figures/m26-strata.svg" align="right" width="340" alt="Strata in a 2 by 2 grid, normal or abnormal and reference seen in training or not: the mean rises by 0.03 while the abnormal strata fall. Below, per-row rates of loops, hedges and cut-off samples. Example numbers.">

- **What:** every comparison with SFT split four ways: abnormal or normal reference, reference seen verbatim in
  training or not (E67). Per row, the share of reports with a repeated 4-gram and with a hedge word; during RL, the
  share of samples cut off at `MAX_NEW` (E71).
- **Why:** IU-Xray is mostly normal and repeats normal reports, so a mean can rise while abnormal studies get worse;
  "normal radiographs paradoxically attract the most severe hallucinations" (R351). Repetition loops are how
  distillation collapses (R411); RL can turn hedges into confident claims (R356).
- **How:** `strata` and the E67 table; `has_repeat` and `HEDGE` in `evaluate`; `truncated` in the RL log.
- **Who, when, where:** 2605.20469 (R351), 2603.01625 (R340); 2612.02892 (R411); 2509.21882 (R356).
- **Check:** a gain that holds on the abnormal and unseen strata; loop rates no higher than SFT's.

<br clear="right">

### M27 · Is the ruler right? · E64, E70, E73

<img src="../figures/m27-ruler.svg" align="right" width="340" alt="Scores of references with one planted error against the unchanged reference (X16). No term notices a left-right swap; only CheXbert notices removed negations (0.315) and an added pneumothorax (0.284); reversing the sentences moves only BLEU-4 below 0.9 (0.818).">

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

<br clear="right">

### M28 · Ceilings and deferral · E74, E66

<img src="../figures/m28-ceilings.svg" align="right" width="340" alt="Left: the expected best score over k samples, with RL above SFT at k = 1 and below it at k = 8. Right: a risk-coverage curve whose score falls as more studies are answered. Schematic.">

- **What:** best-of-k (E74): k reports sampled per study and scored by label agreement; the expected best of 1, 2, 4
  and 8, computed exactly from the sorted scores (`expected_max`). Deferral (E66): how much a study's samples agree
  is its confidence; the risk–coverage curve shows the score kept when the least sure studies go to a radiologist.
- **Why:** RL can raise the first sample while shrinking what the writer can produce; base models beat RL models at
  large k (R183, contested). A writer that knows when it is unsure is safer to deploy.
- **How:** `best_of_k` and `expected_max`; `search` (agreement) and `risk_coverage`.
- **Who, when, where:** 2504.13837 (R183); 2605.30131 (R227); R680 (deferral).
- **Check:** an RL row above SFT at k = 1 but below it at k = 8 has narrowed the writer; a risk–coverage curve that
  falls as coverage grows.

<br clear="right">

### M29 · The analysis plan, matched controls and provenance · E77, E45, E54, E55

<img src="../figures/m29-plan.svg" align="right" width="340" alt="A timeline: the analysis plan committed, the full run, paired bootstrap against SFT and the matched control (Holm-adjusted), provenance per session, every table also in LaTeX.">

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

<br clear="right">

### M30 · Run reports · E54, E55 · `run_report`, `observations`, `scripts/run_report.py`

<img src="../figures/m30-run-reports.svg" align="right" width="340" alt="results.json and the Kaggle log go into run_report, which writes report_&lt;run&gt;_&lt;UTC&gt;.md: when and where, settings, every row, rule-based observations and every results table.">

- **What:** a dated Markdown report for each run, built from the run record. It holds when and where the run
  happened (UTC start and finish, commit, GPU, package versions), its settings, every row's scores, cost and finish
  time, observations found by fixed rules, and every results table.
- **Why:** a run should leave a readable record that does not depend on anyone's memory of the session. The paper's
  numbers are then traceable to one file per run.
- **How:** `run_report(R, tables, meta)` and `observations(R)` live in the notebook's library part. The results cell
  writes `report_<run>_<UTC time>.md` beside `results.json`; a copy goes to `docs/reports/`.
  `scripts/run_report.py` calls the same function for a past run, and reads the Kaggle log for each row's finish
  time.
- **Observations are rules, not judgement:**
  - rows at the most-common floor, and rows whose 5-label F1 is 0;
  - loops and hedging in 20% or more of a row's reports;
  - the probe used, and reward terms that a planted error leaves at 0.9 or more;
  - for reordered sentences, which keep the meaning, terms that drop below 0.9 instead;
  - the slowest row, peak memory, and rows not done.
- **Who, when, where:** added 2026-12-15 at the user's request; the reporting items of E54 and E55.
- **Check:** `test_run_report_states_when_what_and_the_rule_based_observations`; the smoke run of 2026-12-15 (its
  report holds all 14 results tables); the reports of canaries 1–3 in `docs/reports/` (X18).

<br clear="right">

### M31 · Other methods' reports, scored by the notebook · E51 · `EXTERNAL`, `external_reports`, `SPLIT_JSON`

<img src="../figures/m31-external.svg" align="right" width="340" alt="v1, R2Gen and R2GenCMN, CheXagent-2-3b and MedGemma 1.5 4B write reports by study id to external JSON files; the notebook scores them as ext_ rows with the same scorers on the same 590 studies, and comparison_table.py puts these measured rows above the quoted ones.">

- **What:** rows for methods run outside the notebook: v1 reproduced now, the released baselines and zero-shot
  models later. Each writes its test reports to `external*.json` (`{"about", "rows": {name: {uid: report}}}`), and
  the notebook scores them as rows `ext_<name>`.
- **Why:** a comparison is fair only if every row is scored by the same code on the same test studies, with the same
  CheXbert and RadGraph, bootstrap and paired tests (OBJECTIVE §1, criteria 2 and 3).
- **How:**
  - `reproduce/rl_acrgnet.py` with `SPLIT_JSON` uses v2's R2Gen split and the findings section, with the views picked
    as `load_iu` picks them, and writes `external.json`.
  - `kaggle_push.py script reproduce/rl_acrgnet.py <slug> SPLIT_JSON=@data/iu_r2gen_split.json` pushes it.
  - `reproduce/baselines.py` runs R2Gen and R2GenCMN on the same studies: the authors' code at pinned commits, their
    released IU X-Ray models (read with torch's safe loader only) and their test flags (beam 3). Their own scoring is
    skipped (its METEOR needs Java). Their beam search calls `.cuda()`, which returns the tensor itself without a GPU,
    so they run on a CPU session. It writes `external_r2gen.json` and `external_r2gencmn.json`. METransformer
    released no code, so it is quoted.
  - The same script runs CheXagent-2-3b zero-shot (`ONLY=chexagent`, a GPU): the authors' findings prompt with the
    study's indication, both views, greedy decoding, float32. v2 does not read the indication, so this favours the
    baseline. `LIMIT=n` is a CPU canary; a run that misses a test study writes no external file.
  - And MedGemma 1.5 4B zero-shot (`ONLY=medgemma`): Kaggle's KerasHub copy, attached with `MODEL_FROM=`, the same
    images and indication, bfloat16 on a GPU. Asked for findings, it also writes an impression; only its findings
    section is scored, without the label (`plain_text`), and the whole text is kept.
  - `scripts/comparison_table.py` puts a run's measured rows above the rows quoted from papers
    (`data/quoted_iu_xray.json`). Quoted rows are split by setting: R2Gen's 7:1:2 split (METransformer, KiUT,
    DART), or not, and not comparable (v1 as published, MPO, MRG-R1, RA-RRG). Each number was found in the table the
    file names (2026-12-15). Beside CheXbert's 14-label F1 it shows the 5-label F1 and the example F1 on abnormal
    studies, from the masks the notebook saves as `strata`: a constant normal report gets 0.54 on 14 labels (X13).
  - A later session of the notebook attaches that output with `EXTERNAL_FROM=<slug>`. The driver scores it after
    the variants, within the time budget. A file that misses a test study is an error, and so is a
    folder that is not there (X30). Kaggle mounts an attached kernel at `/kaggle/input/notebooks/<owner>/<slug>`
    or at `/kaggle/input/<slug>`; `mounted()` takes the one that is there (X31).
- **Who, when, where:** added 2026-12-15 for E51 and Done-means criterion 2; IU-Xray on Kaggle T4s.
- **Check:** `test_load_iu_picks_views_and_keeps_the_split` (v1, the baselines and v2 read the same studies, text
  and images); `test_baselines_checkpoint_is_the_download_or_the_pth_inside_its_zip`;
  `test_external_reports_come_in_test_order_and_must_cover_the_test_set`;
  `test_comparison_table_keeps_measured_and_quoted_rows_apart`; `test_quoted_rows_name_their_source_and_setting`;
  `test_medgemma_text_keeps_the_findings_section_only`; `test_mounted_tries_both_kaggle_layouts`; the smoke runs
  of X20 and X31; the Kaggle runs X22–X28 and the probes of X30 and X31.

<br clear="right">

### M32 · Masked IU sentences dropped from training · X45 · `CLEAN_XXXX`, `clean_xxxx`

- **What:** sentences with IU-Xray's de-identification mask "XXXX" removed from train and val reports; test
  references left as published.
- **Why:** 43% of IU reports carry XXXX; "The heart and lungs have XXXX XXXX in the interval." reads to CheXbert as
  cardiomegaly, and SFT wrote it for 59% of test studies (X45).
- **How:** one switch, off by default; a report that would be empty is kept whole.

### M33 · Found, missed, invented reward · E19 · `found_missed_invented`, variant `findings`

- **What:** over the 13 findings, found / (found + missed + 0.5 invented); 1 when neither side names one.
- **Why:** example F1 weighs a miss and an invention the same, so silence on an abnormal study costs little next
  to the risk of inventing; here a miss costs twice.
- **How:** the reward term `findings`; variant `findings` is dapo with `rewards=setdist+findings+radgraph`.

### M34 · Positive advantage to rarer good samples · E80 · `ucpo_advantages`, variant `ucpo` (R730)

- **What:** in each group, the samples above the group mean share the same total advantage, split by
  softmax(-beta x mean token log-prob): the least likely good sample gets the most.
- **Why:** entropy collapse (X47); UCPO shows GRPO lets one good answer take all the mass.
- **How:** after the advantages, before credit and distillation; `UCPO_BETA` 1.0; vs `sum`. Acts only when 2+
  samples of a group are above its mean (none in the smoke run, G=2).

### M35 · Learn mostly from the worse samples · E81 · variant `nsr` (R177, R736)

- **What:** positive advantages multiplied by 0.1 (W-REINFORCE), negatives kept.
- **Why:** positive-advantage tokens drive entropy collapse (R736); NSR alone keeps pass@k (R177).
- **How:** option `pos_scale`; vs `sum`.

## 3. Failed, dropped or rejected

### F1 · An n-gram reward (BLEU, METEOR, ROUGE-L) · v1 · dropped

```text
reward = BLEU, METEOR, ROUGE  --->  the writer learns the test metric
test   = BLEU, METEOR, ROUGE        one ruler for both: nothing is held out

BLEU-4   0.129  --RL-->  0.172      (the paper: 0.276)
CIDEr    0.289  --RL-->  0.236
```

- **What:** rewarding the writer with the same word-overlap scores it is judged on.
- **Why it was tried:** RL-ACRGNet (v1) did it, and reported large gains.
- **How:** our re-implementation, `reproduce/rl_acrgnet.py`.
- **Who, when, where:** RL-ACRGNet (2606.02035); reproduced on a Kaggle T4, 2026-12-08 (X01).
- **What happened:**
  - BLEU-4 rose from 0.129 to 0.172, against the paper's 0.276.
  - CIDEr fell from 0.289 to 0.236.
  - No clinical metric was reported. Because the reward is the test metric, the gain is not a held-out result.
- **Lesson:** v2 rewards clinical agreement (M6). BLEU, METEOR, ROUGE and CIDEr are held-out measures only.

### F2 · Decision-aware RL with conformal guarantees (CRRGN) · dropped 2026-12-09

```text
3,851 IU-Xray reports
  with a next-step sentence       at most 372   (about 1 in 10; an upper bound)
  over 8 action classes           about 46 a class at best: too few
```

- **What:** reward a report for leading to the radiologist's next step (8 action classes), with a conformal bound
  on how often each action is missed.
- **Why it was tried:** a report is written to be acted on: the ward team decides the next step from it (the
  draft's introduction).
- **How:** `research/crrgn/crrgn_core.py`, with 25 tests, in git at 677186e: the decision loss and reward, GDPO and
  GRPO advantages, and conformal thresholds, action sets and miss rates.
- **Who, when, where:** the project's first thesis, drafted and dropped on 2026-12-09 (X03). The draft paper is in
  `research/paper/` at the same commit.
- **What happened:** at most 372 of 3,851 IU-Xray reports contain a next-step sentence (X03), too few for 8 classes.
  The count is an upper bound, and its script was not kept. MIMIC-CXR, which would have more, may not go to Kaggle.
- **Lesson:** check that the data can carry the label before building the method.

### F3 · SmolLM2-360M as the writer · failed 2026-12-08 and 12-09

```text
largest activation after the image prefix
SmolLM2-360M   83,047  |##########################################|  overflow: NaN
fp16 limit     65,504  |#################################|
Qwen3-0.6B      6,444  |###|                                         fits
```

- **What:** the smallest candidate writer, to show RL working under 1B parameters.
- **Why it was tried:** small enough for a T4, with a tokenizer shared with a larger teacher.
- **How:** the M0 spike (`m0_spike.py`), then the T4 probe (`fp16_probe.py`); both in git at 8b87097.
- **Who, when, where:** SmolLM2 (Hugging Face); Kaggle T4s, 2026-12-08 and 2026-12-09.
- **What happened:** NaN while sampling on a T4 (X04). After the image prefix its activations reached 83,047 in
  layers 30–31, above fp16's 65,504 (X08).
- **Lesson:** measure activation headroom with the image prefix, on the target GPU. The writer is Qwen3-0.6B-Base
  (peak 6,444).

### F4 · RadGraph-XL as the reward scorer · failed 2026-12-09

```text
one T4: 15 GB
[ writer + LoRA ][ CheXbert ][ RadGraph-XL ............... ]   full before step 1, twice
[ writer + LoRA ][ CheXbert ][ RadGraph base ]                 fits: the default since 708409d
```

- **What:** the larger of the `radgraph` package's two models.
- **Why it was tried:** not recorded; it is the larger model.
- **How:** the reward scorer's model choice. It is now `Scorer`, with `model_type="radgraph"` (the base model).
- **Who, when, where:** the v1 study package on a Kaggle T4, attempts 1 and 2, 2026-12-09 (X09).
- **What happened:** the GPU filled before the first step, twice: RadGraph-XL did not fit beside the writer and
  CheXbert in 15 GB.
- **Lesson:** fit every scorer beside the writer on the target GPU first. Since 708409d the base model is the default
  and the canary runs in fp16 with a batch of two.

### F5 · METEOR inside the bootstrap · failed 2026-12-09 to 12-14

```text
for each of 1,000 resamples:
    BLEU-4                          fast
    METEOR  -> a new Java process   slow, 1,000 times
the canary: nearly all of its 476 minutes went here;  now only BLEU runs inside the loop
```

- **What:** a bootstrap interval for BLEU-4 that called the full NLG scorer, METEOR included, on every resample.
- **Why it was tried:** v1 reported no intervals (M0); every number was to carry one.
- **How:** the evaluation's bootstrap, 1,000 resamples.
- **Who, when, where:** the v1 canary `smallrl-v2-canary-dapo` on a T4, 2026-12-09 to 2026-12-14 (X10).
- **What happened:** nearly all of the canary's 476 minutes went to evaluation: the bootstrap re-ran METEOR's Java
  process for each of the 1,000 resamples.
- **Lesson:** never run a heavy scorer inside the bootstrap loop. Since 8b87097 the bootstrap computes BLEU only.

### F6 · DARA as first coded · failed without an error, found 2026-12-14

```text
a group where only the rare term varies (DARA weight w, say 3):
    mixed       = w * z_rare
    / its std   = (w * z_rare) / w  =  z_rare        the weight is gone: DARA == GDPO
fix: normalise the mix once over the batch; no division by the group's spread after it
```

- **What:** DARA's density-aware weights for mixing reward terms.
- **Why it was tried:** to keep a rarely active reward term from being drowned by the frequent ones.
- **How:** the reward mix, followed by the group-normalised advantage step.
- **Who, when, where:** DARA (R078, 2610.00574); found while writing METHODS §5.5, 2026-12-14.
- **What happened:** dividing by the group's standard deviation after the mix cancelled the weights, so DARA equalled
  GDPO. The engine's check had tested the mix, not the advantages (X11).
- **Lesson:** test the quantity the gradient sees. The mix is now normalised over the batch (8b87097).

### F7 · Image embeddings started at N(0, 1) · failed (fp16 overflow)

```text
size of the vectors entering the writer
word vectors             |#|
image, N(0,1) start      |########=========================|   8 to 33 times larger: fp16 overflow
fix: view embeddings start at 0, image tokens scaled to word-vector size
```

- **What:** the default start for the learned view embeddings.
- **Why it was tried:** it is PyTorch's default for a new embedding table.
- **How:** the writer's `view` embedding, added to the projected image tokens.
- **Who, when, where:** the fp16 probe on a T4, 2026-12-09 (X08).
- **What happened:** image vectors came out 8–33× larger than word vectors, which overflowed fp16 (X08; the
  notebook's "Checked facts").
- **Lesson:** view embeddings start at zero, and image tokens are scaled to word-vector size (M2, M4).

### F8 · The omission-aware probe as the default (E3) · failed at canary size and on the full split

```text
validation AUROC          canary 2   canary 3   full run
plain probe                 0.718      0.706      0.783     <- better, three times
omission-aware probe        0.547      0.560      0.708
now: both are trained, and validation picks
```

- **What:** see M20. An unmentioned finding is treated as unknown, not absent.
- **Why it was tried:** reading silence as "absent" teaches the probe to deny findings nobody wrote about.
- **How:** `train_probe(omission=True)`, which masks unmentioned findings out of the loss.
- **Who, when, where:** 2608.05341 (E3) and R674 (2611.38834); canaries 2 and 3 on a T4, 2026-12-15.
- **What happened:** worse than the plain probe on two canaries: validation AUROC 0.547 and 0.560, against 0.718 and
  0.706 (X15, X16). Worse again on the full training split: 0.708 against 0.783, and on test 0.713 against 0.791
  (X19).
- **Lesson:** both probes are trained, and validation chooses (an analysis-plan amendment dated before the full
  run).

### F9 · An unseeded probe · reproducibility failure, found 2026-12-15

```text
same data -> probe (no seed) -> label words A -> SFT and RL rows A
same data -> probe (no seed) -> label words B -> SFT and RL rows B      A != B
fix: seed_all(0) before each probe fit
```

- **What:** the findings probe trained without a fixed seed.
- **Why:** an oversight: SFT, the teacher and every variant were seeded, the probe was not.
- **How:** `train_probe`'s initialisation and batch order drew from whatever random state came before.
- **Who, when, where:** found by comparing canaries 2 and 3, 2026-12-15.
- **What happened:** two runs on identical data gave different probes, hence different label words, SFT and RL rows
  (X17).
- **Lesson:** seed every trained component (`seed_all(0)` before each probe fit).

### F10 · DAPO's overlong filtering · rejected 2026-12-15

```text
a sample cut off at MAX_NEW: usually a repetition loop
  DAPO's filter   drop it from the loss  -> the loop is never penalised   (rejected)
  v2              keep it: the guard penalises it, the log counts it (truncated)
```

- **What:** DAPO leaves cut-off samples out of the loss.
- **How it would enter:** a mask in `policy_loss`; `dapo` keeps cut-off samples, and the log counts them
  (`truncated`).
- **Who, when, where:** DAPO (R191, 2503.14476); weighed in the literature check, 2026-12-15.
- **Why rejected:** here a cut-off report is usually a repetition loop, which the guard must still penalise.
  Masking it would hide the failure (X14; METHODS §12).

### F11 · PiSSA initialisation of LoRA · rejected 2026-12-14

```text
LoRA    W unchanged          + B.A    adapter off -> the SFT model: the KL reference (M15)
PiSSA   W minus its top part   + B.A    adapter off -> not the SFT model: no reference
```

- **What:** start LoRA from the weights' principal singular vectors, and subtract them from the base.
- **Why it was considered:** its paper reports it beating LoRA on 12 models under identical setups (R520).
- **Who, when, where:** PiSSA (R520, 2404.02948); weighed 2026-12-14 (EXPERIMENTS §4).
- **Why rejected:** it changes the base weights, so turning the adapter off would no longer give the KL reference
  (M15). Its card also notes a collapse under RL with verifiable rewards (arXiv 2610.09122).

### F12 · 2–4B writers and MoE adapters · dropped 2026-12-08

```text
one T4: 15 GB, no bf16
  0.6B writer + LoRA, RL and the scorers     the study's setting: sub-1B, free hardware
  2-4B writer + MoE adapters                 dropped 2026-12-08
```

- **What:** a 2–4B writer, with mixture-of-experts (MoE) adapters.
- **Why it was considered:** not recorded beyond the dropped-directions table (EXPERIMENTS §5).
- **Who, when, where:** dropped on 2026-12-08, when the study moved to free Kaggle T4s.
- **Why dropped:** a T4 has 15 GB and no bf16, and the evidence for MoE adapters was weak.
- **Lesson:** the study asks what a sub-1B writer can do with group RL on free hardware. X09: "the 2025–26 group-RL
  family is untested under 1B".

## 4. Considered and deferred

| Method | Why not now | What would unblock it |
|---|---|---|
| RaTEScore or RadEval as a further held-out judge (beside E43's RadSEM) | a new dependency | agreement to add the package |
| Planted-marker reward audit | needs a phrase from the full run's SFT reports | the full run |
| Blending SFT and RL weights | needs exact merging of LoRA deltas | a merge utility, with a test |
| A matched-norm noise control | needs an exact replay of the LoRA initialisation | the replay |
| A second (DINOv2) image cache; retrieved context; TRACE refill; OPRD | 4 of X14's "14 smaller items"; no reason recorded | – |

The other 10 smaller items of X14 were not recorded by name.

