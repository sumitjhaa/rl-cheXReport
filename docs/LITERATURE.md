# Literature: every paper read, as short cards

Every paper this project has read, as short cards: 720 papers in seven parts. It replaces the paper PDFs and
the thirteen rounds of searching (2026-12-07 to 2026-12-14). Read a card, not the paper. Open the paper only when
a number in it matters.

| Part | Papers |
|---|---|
| [Part 1. RL for report generation](#part-1-rl-for-report-generation) | 85 |
| [Part 2. RL methods: algorithms, rewards and decoding](#part-2-rl-methods-algorithms-rewards-and-decoding) | 185 |
| [Part 3. Report generators, evaluation and reviews](#part-3-report-generators-evaluation-and-reviews) | 121 |
| [Part 4. Models and training: encoders, small LMs, efficiency](#part-4-models-and-training-encoders-small-lms-efficiency) | 213 |
| [Part 5. Other (not used by v2)](#part-5-other-not-used-by-v2) | 99 |
| [Part 6. Added 2026-12-14](#part-6-added-2026-12-14-ten-papers-found-after-round-17) | 10 |
| [Part 7. Added 2026-12-15](#part-7-added-2026-12-15-on-policy-distillation-for-e61) | 7 |

BibTeX for the paper: [refs.bib](../data/refs.bib) (177 entries, including the three source papers). The methodology and maths of the methods v2 uses: [METHODS.md](METHODS.md).

## A. Quick index: the newest work, one line each

**Why this section comes first.** It lets a session read the newest work for about 1,500 tokens instead of
opening 39 cards. Each line gives the arXiv ID, the date and the one thing the paper does. The card holds the
numbers, the caveat and the use.

**Rules for this section.** One line per paper, no numbers copied from the paper, and no claim stronger than the
abstract supports. This section is a pointer: cite the card.

**How the newest rounds were found (2026-12-14).** arXiv API, sorted by submit date, twelve queries:
`report generation` + reinforcement, `GRPO`, `chest X-ray` + report, `reinforcement learning` + LLM + reward,
`medical` + `vision-language`, `convolutional` + `efficient`, `reward hacking`, `LoRA`, `state space` + medical,
`report generation`, `radiology report` + evaluation, `diffusion` + report generation, `credit assignment` +
reinforcement, `KV cache`, `Mamba` + chest X-ray, `multi-agent` + medical. Each entry was checked against its
arXiv abstract. **Abstract only:** no paper was read in full, so every number is the authors' and unchecked here.

Tags: `RRG` report generation · `RL` RL and post-training · `MED` medical models and data · `EFF` efficiency,
CNNs, adapters · `EVAL` measurement.

### A1. The short list for v2: ten papers, ten lines

| Paper | Tag | One line | Card |
|---|---|---|---|
| H2-DETR | EFF | hybrid ViT keeps high-resolution convolutions for small objects, matches CNN detectors | R667 |
| CS-LoRA | EFF | groups channels by gradient signature into shared rank slots: cheaper LoRA | R669 |
| CoRoll | EFF | batches rollouts from several policy versions, so long rollouts stop idling the GPU | R657 |
| TRACE | RL | when every rollout fails GRPO gives zero gradient; let the model draft, then finish | R653 |
| Imperfect verifiers | RL | a biased verifier teaches a shortcut that survives later clean training | R658 |
| BDRL | RL | train for expected success under a budget mix, not for pass@1 | R654 |
| MEDA | MED | edit activations, not weights, to cut medical VLM hallucination | R652 |
| CheXLoc | MED | entity-weighted tokens give local alignment with no boxes | R664 |
| RadRipple | RRG/EVAL | a radiologist's correction rarely reaches the recommendations | R647 |
| CT report scoring | RRG/EVAL | score location and size too, and add a wrong-patient floor | R646 |

### Report generation and medical (RRG, MED, EVAL)

- **R646** `2612.18892` **CT report generation needs location, size and better baselines** (12-11) — 3D CT benchmark
  that scores findings, location and size; a wrong-patient report sets the floor, a modular baseline sets the bar;
  11 open-weight models on CT-RATE (n=1,564) and an external German cohort (n=2,953).
- **R647** `2612.17921` **RadRipple** (12-11) — 836 held-out radiologist corrections through report, three follow-up
  documents and a final report: corrections reach findings and impression, not recommendations. LLM-judge scores
  overestimate propagation fourfold without per-layer validation. Code.
- **R648** `2612.10040` **MAGFIND-CXR** (12-06) — one model, four grounded tasks (phrase grounding, grounded and
  anatomy-grounded reporting, finding-conditioned reporting); 579,501 reports, 79 label classes, both views.
  As a tool it raises a text-only LLM agent from 47.6 to 57.8.
- **R649** `2612.08414` **RAGOR-CT** (12-04) — organ-wise retrieval router trained with group-relative advantages,
  generator trained with cross-entropy plus clinical and language rewards; CT-RATE, RAD-ChestCT, Merlin.
- **R650** `2610.13059` **CliQ-RRG** (10-09) — disease-aware image-text alignment, prior-guided attention over
  current and prior scans, then GraphRAG; writes question-answer style reports. Beats prior work on two CXR
  benchmarks by its own table. Code.
- **R665** `2611.29955` **When should we trust medical image models** (11-23) — ResNet-50 and DenseNet-121 trained on
  CheXpert and tested on MIMIC-CXR in five settings, with ECE, Brier and confidence on wrong answers, 95% bootstrap
  intervals, and temperature scaling. Classification, not reports.
- **R671** `2612.05878` **CARE** (12-03) — end-to-end retrieval training drifts when the query encoder keeps
  updating, which shows up as factual errors and repeated template sentences; align the retriever to the clinical target.
- **R672** `2612.04873` **Qure-VL** (12-03) — Qwen3.5-2B reporter for long-tail findings, with an explicit knob for
  missed against unsupported abnormalities; 10.62M training conversations, over 100 finding concepts. Closest size
  match to our writer.
- **R673** `2612.08488` **Citable CT** (12-05) — each sentence cites the anatomical region and the measurement behind
  it, so a reader can trace it to the image.
- **R674** `2611.38834` **Present, absent, or unmentioned** (11-28) — 3D CT with a third state for unmentioned
  findings; binary labels cause false negations of present findings. The evidence for E3.
- **R679** `2612.18376` **OCHRE** (12-11) — builds on GREEN with radiologist-calibrated weights that separate normal
  from abnormal findings, and reports dataset-level precision, recall and F1.
- **R680** `2611.35773` **Consultation weakens deferral** (11-26) — agreement between samples is used as a "defer to
  a clinician" signal; multi-agent consultation raises agreement and makes it a worse signal.
- **R681** `2611.25898` **Verifiable logic in medical LLMs** (11-19) — review: a fluent answer can come from invalid
  reasoning, and static metrics cannot see it.

### Medical models and data (MED)

- **R652** `2612.16740` **MEDA** (12-10) — activation editing for hallucination: steer on query-decisive imaging
  manifestations, induce a principle-driven diagnosis path. No retraining.
- **R664** `2611.35399` **CheXLoc** (11-26) — learns importance weights per clinical entity type, maps them to report
  tokens, and uses them to weight local patch alignment; 240,197 radiographs, no boxes needed.
- **R661** `2612.18862` **LesionCompass** (12-11) — prompts that differ only in the stated location. Most dedicated
  3D models ignore the location; a frontier LLM agent does not.
- **R660** `2612.18021` **SWOGS** (12-11) — sample-wise gradients at a pretrained anchor give compact task
  specialists; 44 medical VQA datasets; +6.94% over Neural Thickets on Qwen2-VL-2B, 11.3× faster search.
- **R666** `2612.08132` **LEAD-CXR** (11-30) — distils a frozen ECG teacher into a CXR encoder using recordings
  within 30 days; +5.6 AUROC at best over eight task groups.
- **R663** `2612.07894` **CEPA** (12-04) — fills a missing modality at representation level, not input level, with
  context-conditional alignment; MIMIC data.
- **R651** `2612.18150` **HiPPO** (12-11) — on-policy distillation that pours several heterogeneous medical
  foundation models into one compact vision-only student, with group-relative feedback over codebook choices.
- **R683** `2612.18988` **Looking without seeing** (12-11) — cutting image access *during* generation changes 34% of
  VQA answers, but the changes that alter correctness nearly balance (46% help, 54% hurt); cutting access *at the
  prompt* makes 73% of them harmful. Grounding is decided at the prompt.
- **R684** `2612.07933` **Ontology CT foundation** (12-04) — a compositional clinical ontology turns varied report
  wording into consistent pretraining targets.
- **R682** `2608.19813` **Energy-Mamba** (08-20) — a potential-energy term stops a Mamba state from drifting away
  from local image features.

### Added 2026-12-14: ten papers found after round 17 (R704–R713)

- **R704** `2612.09851` **One Order, One Vote** (12-06) — GRPO's per-instance reward standardisation gives every sample
  one vote, whatever its size; exact in an execution model, costs 5.0% over the optimum.
- **R705** `2612.09666` **Gradient eligibility is not learning utility** (12-06) — only mixed groups give a signal, so
  dynamic sampling creates a hidden curriculum; a probe length predicts which prompts persist.
- **R706** `2612.11064` **Beyond Chance** (12-07) — a measure of within-task forgetting in RLVR; no forgetting in the
  first 90% of the gain, most after the plateau; a KL hold cuts forgetting and further learning alike.
- **R707** `2612.11961` **Debugging reward misalignment** (12-07) — a debugger that proposes pairs where the reward
  and the designer disagree; 38 practitioners, no tool used for 63% of tasks.
- **R708** `2612.16742` **When the gain is in the ruler** (12-10) — four measurement failures; a 340-step GRPO run
  gives t = +2.91 over 200 steps and +0.15 over the whole run.
- **R709** `2611.37140` **The resolution blind spot** (11-27) — a judge score rises while six r=8 adapters lose 2.43 to
  3.75 points on 1,359 objective questions.
- **R710** `2609.31733` **When retrieval hurts** (09-22) — CheXbert F1 0.201 → 0.402 with relevant retrieval, 0.043
  with mismatched retrieval; hallucination rate 0.00 → 0.98.
- **R711** `2611.26492` **Rad-Linter** (11-19) — a 1.5B LoRA model checks report against image evidence: 98.5% pair
  accuracy, 80.5% for the rule baseline.
- **R712** `2605.22635` **Double Dilemma** (05-21) — linear scalarisation of a multi-task RRG loss fails by drift and
  diffusion terms; CAME-Grad fixes it.
- **R713** `2610.12444` **ZIP-SR** (10-08) — 4-bit AdamW state quantisation designed in preconditioner space.

### Added 2026-12-15: on-policy distillation for E61 (R714–R720)

- **R714** `2506.02208` **KDRL** (2025-06-02) — one policy-gradient update with a verifier reward and a teacher's
  token-level KL on the student's own rollouts; the template of the notebook's `distill` variant.
- **R715** `2505.09388` **Qwen3 report** (2025-05-14) — the small Qwen3 models are distilled from large ones: off-policy
  on teacher outputs, then on-policy logit matching.
- **R716** `2603.23871` **HDPO** (2026-03-25) — privileged self-distillation: the model given the answer teaches itself
  given only the problem, on prompts where every rollout fails.
- **R717** `2607.26246` **Weak-to-strong OPD** (2026-07) — a proxy teacher from the logit difference of two small
  models; reverse KL on the student's rollouts.
- **R718** `2609.08798` **OPRD** (2026-09) — amplifies the reward's policy gradient along a weak teacher's policy shift
  instead of imitating the teacher.
- **R719** `2605.13643` **Prefix Teach, Suffix Fade** (2026-05) — strong-to-weak OPD whose teaching signal fades late in
  the rollout (from the title; findings unread).
- **R720** `2602.15260` **OPD from prefixes** (2026-02) — distilling on rollout prefixes only matches full OPD at a
  fraction of the training compute.

### Added 2026-12-15: the papers behind E63, E78 and E79 (R721–R729)

- **R721** `2604.03128` **RLSD** (2026-04-03) — self-distillation sets each token's step size, the verifiable reward
  its direction; the template of the notebook's `privileged` variant (E63).
- **R722** `2510.00977` **2-GRPO** (2025-10-01) — GRPO with two rollouts per group keeps 97.6% of 16-rollout GRPO's
  performance with 12.5% of the rollouts (`g2`, E79).
- **R723** `2509.19803` **VCRL** (2025-09-24) — a curriculum that draws the samples whose group rewards vary most
  (`vcrl`, E78).
- **R724** `2607.05184` **Rethinking OPSD for thinking models** (2026-07-06) — privileged-context self-distillation
  costs thinking models up to 17% on long traces: E63's main caveat.
- **R725** `2608.25936` **One Symptom, Three Levers** (2026-08-26) — a review: OPSD's collapse is governed by token
  weighting, the kind of privileged information, and the teacher's dynamics.
- **R726–R729** — titles from search results only: PreSO, self-practice for agents, a first-principles derivation of
  GRPO, LLM metrics of clinical significance.

### Reinforcement learning for LLMs (RL)

- **R653** `2612.14890` **TRACE** (12-09) — the model drafts, then completes, on selected trajectories, so a prompt
  with all-failed rollouts still trains. +12.8 points on FrozenLake over GRPO, +7.5–12.5 on BFCL v4.
- **R654** `2612.18022` **BDRL** (12-11) — optimises expected success under a distribution of sampling budgets;
  pass@k and MaxRL fall out as special cases. Small budgets help pass@1, large ones pass@128.
- **R658** `2612.10167` **What do imperfect verifiers teach?** (12-07) — a verifier that rewards a marker token
  drives some models to 100% hacking and others to 0% at equal accuracy; a later clean fine-tune hides the
  shortcut but does not remove the susceptibility.
- **R655** `2612.16560` **CaIR** (12-10) — a second LLM clusters rollouts into pattern groups; rare groups get an
  intrinsic bonus, which buys exploration. Costs one extra model call per step.
- **R656** `2612.17319` **Why thinking collapses in on-policy self-distillation** (12-10) — the longer and more
  answer-relevant the privileged context, the shorter the student reasons; it collapses when the context is the
  model's own rollout.
- **R659** `2612.18356` **ProPO** (12-11) — optimises the prompt-optimisation trajectory, not only the final
  prompt, with composite rubric rewards. Touches prompts, not weights.
- **R675** `2612.09598` **ESC** (12-06) — verify milestones and pay each when it is reached, so a failed rollout
  still trains the steps it got right. Same shape as our sentence-level advantage.
- **R676** `2612.10086` **Self-training at scale** (12-06) — most rollout compute yields zero or misleading gradient;
  the framework moves compute from rollout to learning signal.

### Efficiency, CNNs and adapters (EFF)

- **R667** `2612.14489` **H2-DETR** (12-09) — hierarchical hybrid ViT: high-resolution convolutions for fine detail,
  global attention only at coarse scales, distilled from a plain ViT teacher. Closes the small-object gap.
- **R668** `2612.16246` **DGCA-UNet** (12-10) — lightweight U-Net with decoder-guided coupled attention on the skip
  connections, for thin structures. Fewer parameters than transformer and diffusion rivals.
- **R669** `2612.16596` **CS-LoRA** (12-10) — groups input channels with similar update patterns into shared rank
  slots and keeps only the strong output interactions: structured, cheaper LoRA.
- **R670** `2612.14232` **DiGAConv** (12-09) — a diffusion model supplies guidance that modulates convolution
  kernels, raising kernel rank where the fusion task needs it; pansharpening.
- **R662** `2612.08165` **Can an LLM write a classifier's weights?** (12-03) — GPT-6.2 and GPT-6 wrote every weight
  of a small CNN for pediatric pneumonia: test AUROC 0.847 and 0.859, above the same CNN trained on 782 images.
- **R657** `2612.16393` **CoRoll** (12-10) — keeps each trajectory on its own policy version while batching across
  versions, so new-version requests fill idle slots instead of rebuilding the KV cache.
- **R677** `2612.18394` **TailKeep** (12-11) — compresses visual tokens in the KV cache once, before the question is
  known, using value energy across layers and heads. Training-free.
- **R678** `2612.18073` **PivotDraft** (12-11) — a second draft round inside one verification budget, without a
  duplicate prefix cache.

### Quantization and precision: the same budget, two routes (EFF)

- **R685** `2305.14314` **QLoRA** (05-23) — frozen 4-bit NF4 weights, 16-bit adapters, backprop through the
  quantised model: 65B on one 48 GB GPU, same quality as 16-bit fine-tuning. Slower per step.
- **R690** `2612.03585` **Layer-streamed QLoRA** (12-02) — keeps one layer resident and streams the rest: lower
  peak memory at the same precision. Its own question is whether the result still matches QLoRA.
- **R691** `2611.22334` **BQ-LoRA** (11-17) — one binary bit per adapter parameter, 13–16× less adapter storage;
  the bit may act as a regulariser, so read the accuracy table.
- **R686** `2210.17323` **GPTQ** (10-31) — one-shot 3–4-bit weight quantisation with second-order error
  correction. Inference only; needs a calibration set.
- **R687** `2306.00978` **AWQ** (06-01) — protects the few weights that carry large activations by scaling
  channels; hardware friendly, weight-only.
- **R688** `2211.10438` **SmoothQuant** (11-18) — moves the difficulty from activations to weights, which makes
  8-bit weights and activations accurate with no retraining.
- **R689** `2208.07339` **LLM.int8()** (08-15) — keeps the rare outliers in 16-bit, half the memory, no
  calibration, no retraining. The first rung of the ladder.
- **R702** `2612.10972` **CoSR** (12-07) — FP8-resident online actor-critic; deterministic writeback suppressed
  updates, and this fixes it. Read before training the E24 critic in FP8.
- **R703** `2612.02058` **Refresh or reweight** (12-01) — every RL update is off-policy twice: older weights and a
  lower precision. Each existing correction fixes one failure and exposes another.
- **R693** `2612.13790` **BiTonic** (12-08) — 4-bit NVFP4 KV cache run through FP8 tensor cores, so the cache
  saving becomes speed rather than dequantisation cost.
- **R694** `2612.14202` **Allotrope** (12-09) — mixed-precision KV cache policies unified so the memory saving
  turns into a serving gain.
- **R697** `2612.18060` **Downshift** (12-11) — changes KV precision at run time, so a burst degrades precision
  instead of failing the request.
- **R692** `2612.15379` **FR-FP4** (12-09) — a 4-bit float format that survives a hardware fault. Says nothing
  about clinical accuracy.
- **R695** `2612.16476` **FastRound** (12-10) — rounding search for ViT quantisation costs 52–282 minutes per
  model; this replaces it. Only matters if the encoder is quantised.
- **R696** `2612.03270` **Where compression hurts** (12-02) — per-layer precision chosen by pushing the
  quantisation direction through the logit Jacobian.
- **R698** `2612.17862` **4-bit and VLM safety** (12-11) — separates damage to the visual representation from
  damage to refusal behaviour; safety is usually measured on 16-bit models that nobody ships.
- **R699** `2612.18591` **Bias in quantized MLLMs** (12-09) — W4A16 mainly moves abstention behaviour, i.e. what
  the model calls unknown. That is our "unmentioned" state.
- **R700** `2611.41603` **W2A4 VLA** (11-30) — 2-bit weights break closed-loop control: 36.50% mean success
  against 97.33% in BF16 on LIBERO.
- **R701** `2611.23205` **QLoRA on a laptop** (11-17) — LoRA and QLoRA on an integrated GPU, 66 checked examples.
  An existence proof, not an accuracy claim.

## B. What is still missing in this library (checked 2026-12-14; Parts 7 and 8 counted by hand on 2026-12-15)

Measured with a script over this file, so the numbers are exact for that date.

| Part | Cards | With a number | With a Watch | With Technical | With Setup |
|---|---|---|---|---|---|
| 1. RL for report generation | 85 | 77 | 85 | 22 | 46 |
| 2. RL methods | 185 | 161 | 145 | 24 | 53 |
| 3. Generators and evaluation | 121 | 101 | 84 | 19 | 77 |
| 4. Models and training | 213 | 182 | 198 | 36 | 105 |
| 5. Other | 99 | 82 | 93 | 19 | 28 |
| 6. New on 2026-12-14 | 10 | 10 | 10 | 0 | 0 |
| 7. New on 2026-12-15 | 7 | 3 | 7 | 0 | 0 |
| 8. New on 2026-12-15 (E63, E78, E79) | 9 | 2 | 9 | 0 | 0 |
| **All** | **729** | **618** | **631** | **120** | **309** |


- **Every card has a What line, and none is a one-line note.** On 2026-12-14 there were 220 one-line cards.
  Round 15 rebuilt them from the arXiv abstract; rounds 16 and 17 added a number, a caveat and a setup or
  technical line in the paper's own words.
- **Cards v2 leans on that must be read in full before submission** (five agents read every card, 2026-12-15):
  R065 (E24; held the wrong paper until 2026-12-14), R063 (E61; a blog post), R195 and R080 (E24, E26; unchecked),
  R091 (E24; one task family), R216 (E21; Qwen-specific), R179 (E60; v2 detaches the top 2%, not a random in-band
  draw), R096 (E29; binary rewards only), R214 (E15), R671 (E16; retrieval, not reward), R003 (E20), R006 (E4, E28;
  says an NLG term is still needed), and the abstract-only R001, R005, R009, R010.
- **Gaps the same read found:** no wide novelty search yet for value-guided decoding in report generation (E24, E34;
  §5 of OBJECTIVE calls the searches narrow); the ReXrank leaderboard and recent IU-Xray tables not re-read for the
  comparison rows (E51); only 21 card numbers checked against the papers' tables.
- **618 cards carry a number, 631 carry a Watch line.** On 2026-12-14 the full text of 106 arXiv papers was
  opened for the cards that had no number: 37 gave a usable result sentence. Of those, 21 were then checked
  against the paper's table markup and now say `*(table checked, 2026-12-14)*`; the other 16 say the number was
  not found in a table, so it comes from the body text or a figure.
- **The 100 cards without a number each say why:** their abstract and text state no score, or no abstract or full
  text could be found. Nothing was invented to fill them. R200 gives a model size, not a score.
- **Part 6 holds ten papers added on 2026-12-14 (R704–R713).** They came from a fresh arXiv search after round 17:
  GRPO reward normalisation, hidden curricula in vision-language RL, within-run forgetting, reward debugging,
  measurement sensitivity, proxy metrics that hide forgetting, retrieval-induced hallucination, a report checker,
  multi-task gradient balance, and 4-bit optimizer state.
- **120 cards carry a Technical line and 309 a Setup line:** the sentence that says what the method does, and the
  sentence that names the datasets, models or sizes. Both are quoted or trimmed from the abstract.
- **19 cards had only an arXiv ID as their name**, and now carry the paper's title. One card (R493) had a broken
  venue field, now removed.
- **Provenance is on every card.** A line that says `Round 15`, `16` or `17` means the content came from the
  abstract, not the paper. Where an earlier round read the paper, that older line is kept instead.
- **No card carries a fragment any more.** On 2026-12-14 the last 14 short or empty What lines were rewritten
  from their abstracts: R174, R184, R216, R228, R229, R231, R233, R236, R239, R243, R349, R356, R413, R452.
- **Two cards were never papers.** R624 and R625 carry IDs from the bad reading list (1805.08680 is about a grey
  model, 1904.10201 about paramodular forms). They now say so.
- **Links: 23 cards that had none now carry one.** They were found by title on arXiv, Crossref, the CVF,
  NeurIPS, ICLR and ACM pages on 2026-12-14, and each match was checked against the paper title: R068, R073,
  R074, R075, R200, R203, R207, R209, R211, R212, R226, R246, R335, R363, R364, R398, R543, R637, R640, R641,
  R642, R644, R645.
- **16 cards still have no link, and each says why.** 14 carry a `No link` note: seven are round-1 notes, not
  one paper (R397, R399, R401, R542, R544, R632, R633); two are model releases (R538, R540); five are papers
  whose public page could not be found (R245, R328, R329, R546, R628). R624 and R625 are known bad IDs, so they
  have no paper to link.
- **Ledger.** 7 cards named the wrong paper (R009, R025, R037, R046, R048, R061, R065); 9 were fragments or empty
  (R134, R199, R270–R273, R286, R287, R357, R358, R394); 30 links added; 2 bad IDs marked; 414 cards had their
  provenance lines merged into one. All on 2026-12-14.

## C. What these rounds did not find

- No new paper beats UniRG-CXR or CARE-X on ReXrank (checked 2026-12-14: the leaderboard was not re-read, only
  arXiv titles and abstracts).
- Nothing new on value-head baselines for report writing, the centre of E24. The newest actor-critic work (PAC,
  R091) is still search agents.
- No paper reports a reward that survives an audit of the kind R025 and R658 ask for, on reports.

---

## How to read a card

```
- `R123` · **[Short name](https://arxiv.org/abs/0000.00000)** · First author et al., 1 Jan 2026 · arXiv 0000.00000 (Jan 2026) · **in v2: E24**
  - *Full title of the paper*                                    <- from the arXiv API, not from memory
  - **What:** what the paper does, in one or two sentences      <- the claim, not the setting
  - **Result:** its headline numbers, as the paper reports them  <- or a **Cost:** line instead
  - **Note:** an earlier note that adds judgement          <- optional
  - **Watch:** the caveat: small test set, maths only, abstract only
  - **Setup:** the datasets, models and sizes it runs on    <- quoted from the abstract; optional
  - **Technical:** the sentence that says what the method does <- quoted from the abstract; optional
  - **Use:** where it touches v2, if it does               <- optional; a card without it is background
  - *Round N: where this card came from, and on what date*
```

`*(paper text, 2026-12-14; number not found in a table)*` after a Result means the sentence was read in the paper's full text that day, but
not checked against its table. `*(abstract, 2026-12-14)*` means the abstract only.

## Warnings

- **A reading list we were given on 2026-12-14 is unreliable.** Several of its arXiv IDs point to unrelated papers
  (checked 2026-12-14): 1711.08195 is a different report-generation paper (Jing, Xie and Xing, ACL 2018);
  1904.10201, 1805.08680, 2101.03692 and 2008.06761 are not about report generation; R2Gen is 2010.16056;
  DeepMRMP was not found. Cite from the cards, not from that list.
- The PDFs were removed on 2026-12-14: many arXiv licences do not allow redistribution, and the repository is
  public. Each card links to its paper.

- **No one cites RL-ACRGNet.** arXiv abstract searches for "actor-critic" or "embedding reward" with report
  generation or radiology (2023 on) found only RL-ACRGNet itself, a 2024 review and two 2023 models; the search
  result was recorded on the R061 and R065 cards until 2026-12-14, and those cards now hold their real papers.
  Checked 2026-12-14. This fact belongs here, not on a card.
- **Cards were wrong on 2026-12-14, not only thin.** R009, R025, R037, R046, R048, R061 and R065 named a different
  paper from the one their ID points to. All seven now carry the title, authors and date from the arXiv API. Run
  `grep -c "Round 12" LITERATURE.md` to see how many cards were checked that day.

- **Six links need a browser.** `doi.org/10.1136/bmj.n71` (BMJ), `doi.org/10.1148/radiol.242167` (Radiology),
  `orca.cardiff.ac.uk/159751`, `doi.org/10.1145/3773966.3777952` (ACM), `doi.org/10.1049/sfw2/5529107` (Wiley)
  and `doi.org/10.1098/rsta.2026.0061` (Royal Society) return 403 to an automated check, because the publisher
  site blocks scripts. Every other link added on 2026-12-14 was opened once and answered 200 or 202.
  They open in a browser; the DOI is still the right citation. **Every arXiv link was checked on 2026-12-14 and all return 200.**

Search terms and the upkeep routine: [WORKFLOW.md](WORKFLOW.md) §7.

---

## Part 1. RL for report generation

Papers that train a radiology report writer with reinforcement learning or preference optimisation: the direct rivals and the source of most v2 reward and credit ideas. **75 papers.**

- `R001` · **[Beyond Language Optimization](https://arxiv.org/abs/2611.29783)** · Zuo et al., 22 Nov 2026 · arXiv 2611.29783 (Nov 2026) · **in v2: E46**
  - **What:** Shows that GRPO improves clinical accuracy of text but yields limited improvement in the visual representation for abnormality recognition, i.e. the reward fixes the wording more than the seeing.
  - **Result:** Accurate chest X-ray radiology report generation (RRG) requires recognizing clinically relevant abnormalities and accurately describing them.
  - **Cost:** a teacher plus an adapter; the verification loop costs ablation passes, not GPU-days.
  - **Watch:** abstract-only; "limited improvement in visual representations" is measured how, on which split, is the number the paper turns on.
  - **Setup:** Although Group Relative Policy Optimization (GRPO) improves the clinical accuracy of generated reports, our analyses suggest limited improvements in visual representations for abnormality recognition.
  - **Technical:** To address this limitation, we propose a selective regional visual distillation framework that enhances visual representations of challenging abnormalities while preserving existing visual capabilities.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R002` · **[From Reward Signal to Visual Utility: A Controlled Audit of Medical …](https://arxiv.org/abs/2609.31450)** · Jingxin, 25 Sep 2026 · arXiv 2609.31450 (Sep 2026) · **in v2: E47**
  - **What:** A controlled study on Qwen2.5-VL-3B / PMC-VQA: SFT with LoRA restricted to the language model, SFT with broader multimodal adaptation, answer-only GRPO, and a counterfactual evidence objective — all evaluated on 2,000 clean-test questions plus paired and sample-level analyses.
  - **Result:** On 2,000 clean-test questions, language model LoRA SFT changes correct-image accuracy by +1.10 percentage points (95% paired bootstrap CI:-0.85 to +3.05), while visual-benefit events decrease by 2.40 points and image sensitivity decreases by 5.60 points.
  - **Cost:** one 3B model, one VQA benchmark — i.e. reproducible in a week.
  - **Watch:** single model, single VQA benchmark, VQA not free-text generation; the numbers are a caution, not a law.
  - **Setup:** We examine how changes in accuracy and training objectives relate to image-conditioned decisions in a controlled Qwen2.5-VL-3B study on PMC-VQA.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R003` · **[REVA-PO](https://arxiv.org/abs/2607.10147)** · Guo et al., ECCV 2026 (per arXiv comment), 2026 · arXiv 2607.10147 (Jul 2026) · **in v2: E20**
  - *Stabilizing Reinforcement Learning for Chest X-ray Report Generation*
  - **What:** A three-stage pipeline: warm-up, SFT guided by disease tokens from a frozen classifier, then GRPO-style RL. It adds two fixes for long RL runs.
  - **Result:** IU-Xray (7B) → BLEU-4 0.199, METEOR 0.216, ROUGE-L 0.406 (Table 1). MIMIC-CXR (7B) → BLEU-4 0.143, METEOR 0.170, ROUGE-L 0.293 (Table 1); CheXpert P/R/F1 0.569/0.455/0.506, RadGraph-F1 0.246 (Table 2).
  - **Watch:** Its final RL reward is BLEU-4 alone, which Appendix A.3 justifies as a surrogate. It plausibly works only because the classifier-guided SFT already injects disease labels (my inference), so it does …
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R004` · **[Precision-recall control at inference](https://arxiv.org/abs/2606.21447)** · 2026 · arXiv 2606.21447 (Jun 2026) · **in v2: E38**
  - *Precision Recall Controllable Radiology Report Generation via Hybrid …*
  - **What:** A continuous control parameter that adjusts the precision/recall balance at inference time, without retraining or changing the decoding strategy; the clinical reward supervises presence and absence of findings.
  - **Result:** To address this challenge, we propose a reinforcement learning framework for precision recall controllable RRG, where a control parameter explicitly adjusts the trade-off between clinical precision and recall during inference.
  - **Watch:** P/R control is not a guarantee; the realised error still needs calibration.
  - **Setup:** As consequence, generated reports may be fluent but not well aligned with different clinical needs.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R005` · **[ESC-RL](https://arxiv.org/abs/2604.13598)** · Zhou et al., 15 Apr 2026 · arXiv 2604.13598 (Apr 2026) · **in v2: E19**
  - *Enhancing Reinforcement Learning for Radiology Report Generation with …*
  - **What:** Two components. GEAR (Group-wise Evidence-aware Alignment Reward) gives group-wise feedback that reinforces grounding for true positives, recovers missed findings for false negatives, and suppresses unsupported content for false positives.
  - **Cost:** unchanged inference cost — both components are training-time.
  - **Watch:** abstract-only; SPL's LLM-synthesised preferences have no published contamination or reward-hacking audit.
  - **Setup:** Second, a Self-correcting Preference Learning (SPL) strategy automatically constructs a reliable, disease-aware preference dataset from multiple noisy observations and leverages an LLM to synthesize refined reports without human supervision.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R006` · **[DiTPO/DEER](https://arxiv.org/abs/2603.04022)** · Lu et al., preprint, 2026 · arXiv 2603.04022 (Mar 2026) · **in v2: E4, E28**
  - *Rethinking the Efficiency and Effectiveness of Reinforcement Learning for Radiology Report Generation*
  - **What:** Two ideas, tested on Qwen2.5-VL-3B. First, diagnostic-diversity sampling chooses the RL training subset, based on the finding that data quality matters more than quantity.
  - **Result:** MIMIC-CXR, P/R/F1 · BLEU-4 · METEOR · ROUGE-L · GREEN · RadGraph-F1 (Table 1): GRPO baseline with 100% of RL data 0.503/0.576/0.507 · 0.074 · 0.131 · 0.249 · 0.261 · 0.246; DiTPO with 100% 0.519/0.576/0.516 · 0.125 · 0.164 · 0.285 · 0.311 · 0.289;
  - **Watch:** A clinical-F1-only reward wrecks fluency (BLEU-4 0.046, below SFT's 0.094), so an NLG term is still needed. Preprint with no code.
  - **Setup:** Second, we observe that the majority of tokens in radiology reports are template-like and diagnostically uninformative, whereas the low frequency of clinically critical tokens heightens the risk of being overlooked during optimization.
  - **Technical:** To this end, we propose a diagnostic diversity-based data sampling strategy that enables comparable performance with fewer samples.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R007` · **[UniRG-CXR](https://arxiv.org/abs/2601.17151)** · Liu et al., preprint, 2026 · arXiv 2601.17151 (Jan 2026) · **in v2: E14**
  - *Scaling medical imaging report generation with multimodal reinforcement learning*
  - **What:** SFT on public CXR data, then GRPO on Qwen3-VL-8B in two steps. Step 1 optimises a composite reward of BERTScore, SembScore and RadGraph-F1, weighted with the RadCliQ coefficients 0.370/0.253/0.377.
  - **Result:** MIMIC findings + impression → 1/RadCliQ = 0.625 base, 0.962 SFT, 0.950 RL only, 1.110 SFT + RL; RadGraph-F1 = 0.236 SFT, 0.198 RL only, 0.267 SFT + RL (Appendix Table 2). MIMIC test → 1/RadCliQ = 1.23 for UniRG-CXR vs 0.77 for a Dr.
  - **Watch:** 8B is the top of our size range, and 16 rollouts × batch 256 will not fit one 24 GB GPU without large cuts. Ablations are reported only as relative drops in one metric.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R008` · **[Self-consistent RL](https://arxiv.org/abs/2601.03321)** · 2026 · arXiv 2601.03321 (Jan 2026) · **in v2: E26**
  - *Aligning Findings with Diagnosis*
  - **What:** Five-term composite reward; the core term is a "Self-Check" Clinical F1 Score between the CheXbert labels of the generated narrative and of the generated conclusion, enforcing internal consistency.
  - **Result:** HERO separately optimizes reasoning, diagnosis, and rationale faithfulness through complementary segment-, token-, and completion-level optimization with a heterogeneous reward formulation covering diagnostic accuracy, reasoning quality, and think-answer consistency.
  - **Watch:** the weighting across the five terms is ad hoc; no conformal calibration of the consistency claim.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R009` · **[Grounded RRG](https://arxiv.org/abs/2512.16201)** · Sarosij Bose et al., 18 Dec 2025 · arXiv 2512.16201 (Dec 2025) · **in v2: E16**
  - *Visual Alignment of Medical Vision-Language Models for Grounded Radiology Report Generation*
  - **What:** Uses image-report similarity directly as the training signal for a medical VLM, to cut the cross-modal misalignment that makes the model hallucinate. It avoids large labelled corpora, task-specific preference data and retrieval.
  - **Result:** To address these limitations, we propose VALOR: Visual Alignment of Medical Vision-Language Models for GrOunded Radiology Report Generation, which tackles visual hallucinations through two complementary reasoning stages: (1) Clinically Informed Textual Reasoning guides the model with verifiable natural language and clinical…
  - **Watch:** Abstract only. Its similarity term is the same family as v1's embedding reward, so it is the closest thing to a like-for-like comparison, but the direction of the reward is not audited.
  - **Setup:** Despite recent progress in Large Medical Vision-Language Models (Med-VLMs), generating radiology reports that are both visually grounded and clinically accurate remains a significant challenge.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R010` · **[Enhancing Radiology Report Generation and Visual Grounding using …](https://arxiv.org/abs/2512.10691)** · Gundersen et al., 11 Dec 2025 · arXiv 2512.10691 (Dec 2025) · **in v2: E14, E22, E49**
  - **What:** Large-scale CXR SFT to build an updated RadVLM on Qwen3-VL, a cold-start SFT stage to install basic thinking, then GRPO with clinically grounded task-specific rewards for report generation *and* visual grounding, with matched experiments on domain-specific vs general-domain backbones, with and without thinking.
  - **Result:** In contrast, reinforcement learning (RL) can incorporate task-specific feedback, and its combination with explicit intermediate reasoning ("thinking") has demonstrated substantial gains on verifiable math and coding tasks.
  - **Cost:** Qwen3-VL class; matched arms, so the ablation cost is doubled.
  - **Watch:** abstract-only; "unified evaluation pipeline" is its own, so its SOTA cannot be placed in a ReXrank row.
  - **Setup:** To investigate the effects of RL and thinking in a CXR VLM, we perform large-scale SFT on CXR data to build an updated RadVLM based on Qwen3-VL, followed by a cold-start SFT stage that equips the model with basic thinking ability.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R011` · **[RadHiera](https://arxiv.org/abs/2511.10065)** · arXiv 2511.10065 (Nov 2025) · **in v2: E18**
  - **What:** Base reward = linguistic quality + medical factuality; then a severity-aware Impression reward weighting errors on critical conditions (e.g. pneumothorax) above lexical deviations; then cross-section consistency via expert-model label sets with subset constraints and hallucination penalties.
  - **Result:** improves diagnostic accuracy and inter-section consistency on three public CXR benchmarks; transfers to ultrasound. (Size/cost: a frozen classifier for labels; no extra parameters in the writer.)
  - **Watch:** severity weights are hand-set and unaudited; "critical" differs by guideline.
  - **Setup:** However, most existing methods generate reports as flat text and do not explicitly model the semantic dependency between the Findings and Impression sections, which can lead to inconsistencies between clinical observations and diagnostic conclusions.
  - **Technical:** Specifically, we begin with a base reward that combines linguistic quality and medical factuality to provide supervision on the whole report.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R012` · **[EditGRPO](https://arxiv.org/abs/2509.22812)** · Zhang et al., AACL 2025 (arXiv comment "AACL 2025"; · arXiv 2509.22812 (Sep 2025) · **in v2: E26**
  - *Reinforcement Learning with Post-Rollout Edits for Clinically Accurate Chest X-Ray Report Generation*
  - **What:** A mixed-policy GRPO for report generation. Within each prompt's group it interleaves the model's own rollouts with "minimally edited counterparts", in which sentences that conflict with the reference report are deleted or replaced (sentence-level, similarity-matched), then recomputes their log-probabilities and …
  - **Result:** Qwen2.5-VL-3B, MIMIC-CXR → "Avg." column over seven clinical metrics (four CheXbert F1s, RadGraph F1, RaTE, GREEN): SFT (epoch 3) 0.4401; GRPO without SFT 0.1735; SFT (ep2) + GRPO 0.4228; SFT (ep2) + Dr. GRPO 0.4528; SFT (ep2) + EditGRPO 0.4716;
  - **Watch:** It was run on four A100s with no measure of forgetting; on one 24 GB GPU the group size, image resolution and step count must shrink (untested).
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R013` · **[OraPO](https://arxiv.org/abs/2509.18600)** · Chen et al., CVPR 2026, 2026 · arXiv 2509.18600 (Sep 2025) · **in v2: E31**
  - *Oracle-educated Reinforcement Learning for Data-efficient and Factual Radiology Report Generation*
  - **What:** Trains a small VLM in one stage with RL only (GRPO), with no SFT stage. The FactS reward extracts atomic clinical facts from the generated report and checks entailment against ground-truth labels, which gives dense, sentence-level rewards.
  - **Result:** CheXpert Plus → macro P/R/F1 over 14 CheXpert labels = 0.237/0.832/0.341 with 1K training studies, vs MambaXray-L 0.377/0.319/0.335 with 1.27M (Table 1). MIMIC-CXR → 0.242/0.891/0.357 with 1K, vs MambaXray-L 0.371/0.321/0.340 (Table 3).
  - **Watch:** Precision is low and recall very high (0.24 vs 0.83–0.89), which suggests the policy over-reports findings (my inference). Evaluation is label F1 only.
  - **Setup:** Radiology report generation (RRG) aims to automatically produce clinically faithful reports from chest X-ray images.
  - **Technical:** In this paper, we propose Oracle-educated GRPO (OraPO) with a FactScore-based reward (FactS) to tackle the RRG task under constrained budgets.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R014` · **[CheXalign](https://arxiv.org/abs/2410.07025)** · Hein et al., ACL 2025 (long), 2025 · arXiv 2410.07025 (Oct 2024) · **in v2: E33**
  - *Preference fine-tuning in chest X-ray interpretation models without human feedback*
  - **What:** Builds preference pairs without radiologists. It samples several reports per training image, scores each against the reference with a judge metric (GREEN or BERTScore), and keeps the highest and lowest as chosen and rejected.
  - **Result:** MIMIC-CXR, GREEN judge → GREEN = 0.249 (CheXagent SFT) → 0.325 with DPO (+30.6%) and 0.328 with KTO (+31.9%); LC-GREEN 0.218 → 0.293 with KTO (Table 3). CheXagent-2 → GREEN 0.326 → 0.387 with DPO (+18.9%) (Table 3).
  - **Watch:** The judge (GREEN) is also the headline metric, which flatters the gains. Length exploitation is large (2.51×) unless it is controlled.
  - **Setup:** Radiologists play a crucial role in translating medical images into actionable reports.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R015` · **[KERM](https://arxiv.org/abs/2601.15745)** · Zhao, Xia and Li · arXiv 2601.15745 (Jan 2026) · **in v2: E26**
  - *Hallucination Mitigating for Medical Report Generation*
  - **What:** retrieves medical facts (MedCLIP, top 5 of a 100k-fact corpus) for LLaVA-1.5-7B and trains with cross-entropy plus REINFORCE on R = 0.6·disease-level F1 + 0.4·GPT-3.5 sentence similarity. Maths: METHODS §4.1.
  - **Result:** MIMIC-CXR clinical-efficacy F1 0.415 against 0.371 for the best prior method, recall 0.436; but precision 0.394 against 0.458, and BLEU-4 0.109 against 0.115.
  - **Watch:** its REINFORCE has no baseline; GPT-3.5 sits inside the reward.
  - **Setup:** In the realm of medical report generation (MRG), the integration of natural language processing has emerged as a vital tool to alleviate the workload of radiologists.
  - **Technical:** In this work, we introduce a framework, {K}nowledge-{E}nhanced with Fine-Grained {R}einforced Rewards {M}edical Report Generation (KERM), to tackle the issue.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R016` · **[RadXAI](https://arxiv.org/abs/2612.14150)** · Shahira K C et al. · arXiv 2612.14150 (Dec 2026)
  - *RadXAI: Evidence-Grounded and Verifiable Reasoning for Medical VLMs Using Radiology Data*
  - **What:** LLaVA-1.5-7B with retrieval of similar studies (CheXzero embeddings, FAISS top 3); GRPO (G = 3, R = correctness − λ·retrieved) learns when to retrieve.
  - **Result:** CheXpert Plus finding precision 0.549 → 0.844; hallucination rate 45.1% → 15.6% (abstract).
  - **Watch:** RL decides only whether to retrieve, and that rate collapsed to zero (from a summary); report metrics were mixed.
  - **Setup:** In this work, we use Visual RAG (VRAG) on the CheXpert Plus corpus with LLaVA 1.5-7B as the backbone, and measure hallucination directly through a controlled probing protocol.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R017` · **[ARIVE](https://arxiv.org/abs/2611.14018)** · Huang et al. · arXiv 2611.14018 (Nov 2026)
  - *Interleaving anatomical inspection and diagnostic reasoning for explainable radiology report generation*
  - **What:** 159K chain-of-thought trajectories over 29 Chest ImaGenome regions; SFT, then GRPO with four rewards (boxes, CheXbert on the reasoning, CheXbert on the report, RadGraph); the model requests regions at inference.
  - **Result:** MIMIC-CXR CheXbert macro-F1 (14) 0.437, RadGraph-F1 0.271, GREEN 0.360, each just above the best comparator; BLEU-4 lower (0.139 against 0.175).
  - **Watch:** about 4.85B parameters; the RL details come from a summary.
  - **Setup:** Automated radiology report generation can draft clinically plausible reports, yet the pathway from visual evidence to reported findings remains opaque, leaving the diagnostic basis of these reports unexplained and the generated reports difficult to review or revise.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R018` · **[G-CARL](https://arxiv.org/abs/2608.20331)** · Shiao Xie et al., 20 Aug 2026 · arXiv 2608.20331 (Aug 2026)
  - *G-CARL: Grounded Checklist-Aligned Reward Learning for Patient-Oriented Medical Report Interpretation*
  - **What:** Defines the patient-oriented medical report interpretation task (explain a report in accessible language from a query and the dialogue history), then learns its reward as retrieval-grounded checks of atomic claims.
  - **Result:** Extensive experiments demonstrate that G-CARL consistently outperforms existing post-training baselines in overall quality, claim-level precision, and checklist recall.
  - **Watch:** Abstract only. The audience is patients, not radiologists, so its checklist is the wrong yardstick for our findings section.
  - **Setup:** Personalized interpretation of medical reports has emerged as an increasingly important need among patients.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R019` · **[FT-GRPO](https://arxiv.org/abs/2612.06666)** · Isabella Shapland et al., 4 Dec 2026 · arXiv 2612.06666 (Dec 2026)
  - *Break the Loop with Good Attention: Visual-Attention-Based Probes in GRPO Rewards to Mitigate Repetition Collapse*
  - **What:** A GRPO-trained VLM on a hard or shifted input repeats itself until the budget runs out, and the authors show this happens as attention moves from the image to the generated text. Layer-head attention predicts correctness, but it is imperfect, so the probe is used only to break task-reward ties, in an order-preserving way.
  - **Result:** +3.4 in-domain and +2.4 out-of-domain on Qwen3-VL-8B-Thinking.
  - **Watch:** Stops a decoding failure; it does not add clinical accuracy. Direct shaping of the reward with this probe favours confident misreads, which is why the tie-only rule exists.
  - **Setup:** On Qwen3-VL-8B-Thinking, FT-GRPO improves in-domain accuracy by $3.4$ points and the seven-benchmark OOD mean by $2.4$ points, while reducing $4$-gram repetition and truncation by roughly one third.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R020` · **[Not as Specialized as You Think](https://arxiv.org/abs/2611.38139)** · Alejandra Perez et al., 27 Nov 2026 · arXiv 2611.38139 (Nov 2026)
  - *Not as Specialized as You Think: Auditing In-Domain Retention after VLM Post-Training*
  - **What:** A leave-one-task-out audit of in-domain retention: better scores on the adapted tasks do not show that a domain-specialised VLM keeps its general ability inside that domain.
  - **Watch:** The measurement is the point. Our Table needs the same held-out task, or a v2 gain may be a loss somewhere else.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*
- `R021` · **[Sage-Med](https://arxiv.org/abs/2611.34575)** · Sage-Med Team et al., preprint (101-page technical report), 2026 · arXiv 2611.34575 (Nov 2026)
  - *Scaling Medical Multimodal Intelligence*
  - **What:** A 35B-A3B medical MLLM initialised from Intern-S2-Preview, trained with staged SFT and then "Adaptive RL" (GRPO). Closed-form tasks use task verifiers.
  - **Result:** Report generation (Section 3, Table 7): CheXpert Plus RaTEScore 53.20%, best of 13 models (Intern-S2-Preview-35B-A3B 53.10%); MIMIC-CXR RaTEScore 54.63%, ahead of 11 of 12 comparators; MIMIC-CXR ROUGE-L 33.37% vs 31.90% for Intern-S2-Preview.
  - **Watch:** I found no ablation that isolates the RL stage's effect on CXR. On CheXpert Plus, the RaTEScore gain over its own base model is 0.1 points. The reference replay is an SFT–RL hybrid;
  - **Setup:** To investigate how medical multimodal intelligence scales in practice, we introduce Sage-Med-Preview, a 35B-parameter medical multimodal model with 3B activated parameters, built by combining stage-specific curation over 322.7 million candidate records with a progressive training curriculum spanning medical pretraining, staged…
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R022` · **[KMed-31B](https://arxiv.org/abs/2611.28719)** · KMed Team, 21 Nov 2026 · arXiv 2611.28719 (Nov 2026)
  - *KMed-31B Technical Report*
  - **What:** A 31B medical LLM post-trained from an open-weight model for on-premises use. It splits medical tasks into four groups by whether a reference answer exists and whether a rubric is needed, and trains each group with its own feedback, because improving one task lowers another.
  - **Result:** Applied to another base model, Qwen3.8-27B, the same training recipe also raises both HealthBench scores.
  - **Watch:** Title and authors were wrong on this card until 2026-12-14 (it carried another paper's summary). Text and rubric tasks only, no CXR report training.
  - **Setup:** Relative to its base model, KMed-31B raises HealthBench Hard from 22.95 to 41.87 and HealthBench Professional from 37.92 to 50.20 in non-thinking mode, and from 23.80 to 51.48 and from 41.97 to 59.18 in thinking mode, while its scores on four multiple-choice medical benchmarks are maintained or slightly improved.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R023` · **[MedCBR](https://arxiv.org/abs/2610.39835)** · Hongyu Bai et al., 29 Oct 2026 · arXiv 2610.39835 (Oct 2026)
  - *Aligning Medical Vision Language Models at the Capability Boundary with Entropy Adaptive Rubric Grounding*
  - **What:** Two-stage alignment. Stage 1 puts weight on boundary cases, where uniform SFT is dominated by easy cases and critical ones saturate early. Stage 2 replaces answer-only rewards with entropy-adaptive rubric grounding, because a correct final answer can hide a wrong anatomical link.
  - **Result:** Experiments on six medical benchmarks show consistent improvements over strong general, specialized, and reinforcement learning baselines, reaching 61.2% average accuracy with the largest gains on challenging differential diagnosis tasks.
  - **Watch:** Title was wrong on this card until 2026-12-14. Medical VQA, so the rubric grades an answer, not a paragraph.
  - **Setup:** Sparse rewards based only on final-answer correctness cannot assess anatomical grounding or clinical logic, inviting reward hacking through answer shortcuts.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R024` · **[Framework inclusion](https://arxiv.org/abs/2610.28027)** · Pan et al. · arXiv 2610.28027 (Oct 2026)
  - *From RL Papers to Framework Code: Inclusion and Review in Seven Open-Source Training Frameworks*
  - **What:** Traces seven frameworks (verl, TRL, OpenRLHF, NeMo-RL, ROLL, slime, AReaL) through their commit histories and links them to 6,939 arXiv papers from January 2025 to June 2026. It measures which RL methods actually became config options, and which ones the reports of 13 large open-weight models say they used.
  - **Result:** We trace seven open-source frameworks for RL post-training through their commit histories and link them to 6,939 screened arXiv papers from January 2025 to June 2026.
  - **Watch:** Single-author preprint. Inclusion measures adoption, not quality, and favours papers at 30B scale and above.
  - **Setup:** Compared with papers from the same quarters, included papers more often trained policies of 30B parameters or more, at 41 against 10 percent, and more often changed a coefficient, clip, mask or weight in the existing loss, at 29 against 9 percent.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R025` · **[Recursive reward](https://arxiv.org/abs/2610.21040)** · Wei Dai et al., 15 Oct 2026 · arXiv 2610.21040 (Oct 2026)
  - *Recursive Reward Improvement via Adversarial Meta-Prompt Evolution*
  - **What:** A proposer writes tasks and rubrics, a solver learns from them, and the rubric evolves with the solver. Open-ended expert tasks, clinical report generation named among them, have no answer key, so the proposer must write the rubric as well as the task.
  - **Result:** On HealthBench Professional, RRI improves the adjusted score over the Generation Only self-improvement baseline by 10.9 points at 9B and 12.4 at 27B, and by 10.3 points without any external model. We show that the 27B model trained on the HealthBench Professional description improves by 6.6 points on PRBench Hard and…
  - **Watch:** Was carded as "RRI" with a different claim until 2026-12-14. The risk stands: an LLM-written rubric rewards naming the expected topics, not the substance.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R026` · **[Unmentioned findings](https://arxiv.org/abs/2610.05425)** · Ali Vosoughi et al., 4 Oct 2026 · arXiv 2610.05425 (Oct 2026) · **in v2: E3**
  - *Unmentioned Checklist Findings Change How Reinforcement Learning Appears to Improve Chest Radiograph Report Checking*
  - **What:** Trains a VLM to fill a 12-finding checklist from a chest radiograph without seeing the sentence under test, then has a separate model judge the sentence from that checklist. Unmentioned findings are the confounder.
  - **Result:** On held-out patients, a rule-based check and an independent medical checker, neither used in training, measured discrimination gains (Youden index) of 12.6% and 11.8%.
  - **Watch:** The gain depends on how an unmentioned finding is coded. That is E3, and this paper is its evidence.
  - **Setup:** Automated checks of radiology reports may rely on AI-generated checklists that leave findings unmentioned.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R027` · **[Fathom-Vaidya](https://arxiv.org/abs/2609.24480)** · Kalash Shah et al., 21 Sep 2026 · arXiv 2609.24480 (Sep 2026)
  - *Fathom-Vaidya: Advancing Medical Reasoning with Rubric-Based Rewards*
  - **What:** Separates diagnostic reasoning (converge on a diagnosis) from clinical healthcare reasoning (communicate, plan, adapt when no single answer exists), and trains with rubric-based rewards that survive the second kind.
  - **Result:** We then shift to clinical reasoning by generating 5.3k synthetic multi-turn scenarios, each paired with multi-dimensional rubrics to comprehensively assess the response. This approach yields over 10% improvement on MedXpertQA, and our 30B model achieves 50.1% accuracy on HealthBench-Hard, surpassing proprietary…
  - **Watch:** Title was wrong on this card until 2026-12-14. Benchmarks are HealthBench and MedXpertQA; no report metric.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R028` · **[DualRead](https://arxiv.org/abs/2609.06419)** · Xie et al., 6 Sep 2026 · arXiv 2609.06419 (Sep 2026)
  - *Separating Capability from Confidence*
  - **What:** Shows that jointly optimising answer and verbalized confidence with GRPO can interfere with answer learning and drive confidence to near-binary values, and that verbalized confidence says nothing about *visual* support.
  - **Result:** To further assess whether confidence reflects visual grounding, we introduce {Counterfactual Confidence Grounding AUC} (CCG-AUC).
  - **Cost:** a frozen actor plus a small read-out; the reward stays untouched.
  - **Watch:** abstract-only; VQA, not free-text reports, so the counterfactual substitution has a clean correct/incorrect flip that a report does not.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R029` · **[ConRub-Med](https://arxiv.org/abs/2608.10996)** · Taojie Zhu et al., 11 Aug 2026 · arXiv 2608.10996 (Aug 2026)
  - *ConRub-Med: Reinforcement Learning with Consensus Rubrics for Open-Ended Medical Question Answering*
  - **What:** Physician-written rubrics give clinical grounding but cost too much per question, so model-written rubrics are used instead; the work is on keeping the useful distinctions when rubric feedback moves from construction to policy optimisation.
  - **Result:** Using the resulting rubric dataset of 5,166 prompts, it scores 38.98 (mean 1.04 SD) on HealthBench-Hard, compared with InfiMed-ORBIT's 33.60 with 8,000 samples and 37.30 with 28,000.
  - **Watch:** Title was wrong on this card until 2026-12-14. Open-ended medical QA, not reports; the reward is still an LLM judge with a rubric.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R030` · **[DPO-Clin](https://arxiv.org/abs/2608.08494)** · Qiang Hu et al., 9 Aug 2026 · arXiv 2608.08494 (Aug 2026)
  - *Linguistically-Aligned and Visually-Grounded Preference Optimization for Clinically-Augmented Medical Report Generation*
  - **What:** Argues that the usual pair (a generated report against the ground truth) entangles the clinical findings with style and length, then builds pairs aligned on language and grounded in the image. An alternative to CheXalign's judge-scored pairs.
  - **Result:** Second, to achieve fine-grained cross-modal alignment, we develop M2DPO, a retrieval-augmented multi-modal DPO variant that enforces textual preference inversion triggered by visual context switches.
  - **Watch:** Third version of the paper. Pair construction is the whole method, so check its pairs before trusting its gain.
  - **Setup:** While Direct Preference Optimization (DPO) has emerged as a promising post-training paradigm to enhance the performance of Supervised Fine-Tuned (SFT) MRG models, existing DPO-based MRG methods typically adopt a naive preference construction that directly pairs model-generated reports with ground truth reports.
  - **Technical:** To address these challenges, we propose DPO-Clin, a novel post-training framework that focuses preference optimization on clinical findings and cross-modal alignment.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R031` · **[CuRe](https://arxiv.org/abs/2607.05150)** · Gao et al., preprint, 2026 · arXiv 2607.05150 (Jul 2026)
  - *Claim-Level Rubric Rewards for Video Caption Reinforcement Learning*
  - **What:** A reward for dense visual description, the task closest to report writing in this set. An LLM decomposer splits both the rollout and the reference caption into typed atomic claims.
  - **Result:** Ablation on DREAM-1K, precision / recall / F1; every RL row starts from the same SFT checkpoint and uses the same GRPO setup (Table 4). SFT only 31.37 / 38.75 / 34.67. Holistic whole-caption reward 36.53 / 38.35 / 37.42.
  - **Watch:** Video domain with a large policy. The reference captions were themselves generated by a proprietary model. The results come from one run, with no compute figures.
  - **Technical:** In this paper, we introduce Claim-Level Rubric Rewards (CuRe), a structured reward framework designed to address the reward-design bottleneck in reinforcement learning for dense video captioning.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R032` · **[CXRMate-2](https://arxiv.org/abs/2604.18967)** · Nicolson et al., preprint, 2026 · arXiv 2604.18967 (Apr 2026)
  - *Structured Multimodal Temporal Embeddings and Tractable Reinforcement Learning for Clinically Acceptable Chest X-ray Radiology Report Generation*
  - **What:** The successor to CXRMate, whose 2023 version introduced an SCST reward based on CXR-BERT semantic similarity. A query-based adapter compresses high-resolution features from a frozen RAD-DINO encoder.
  - **Result:** RL ablation, RaTEScore/GREEN/BERTScore/BLEU-4 (Table 6): SFT 58.3/41.1/41.0/16.8; SCST + LoRA 58.7/41.5/42.0/17.4; GRPO + LoRA with the same reward 58.8/41.7/42.2/17.4; GRPO + LoRA with RaTEScore added 59.3/42.3/42.5/17.8;
  - **Watch:** The model conditions on the prior study and its report, so its NLG scores are not comparable with single-image models. ARN is not defined in the parts I read.
  - **Setup:** This enables group relative policy optimisation (GRPO), where a proposed reward function is used to improve semantic alignment with radiologist reports.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R033` · **[CAPO](https://arxiv.org/abs/2604.12632)** · Ziqi Wang et al., 14 Apr 2026 · arXiv 2604.12632 (Apr 2026) · **in v2: E42**
  - *Calibration-Aware Policy Optimization for Reasoning LLMs*
  - **What:** Proves that GRPO's degradation in relative calibration comes from uncertainty-agnostic advantage estimation, which misaligns the gradient with calibration, then corrects the advantage estimate so accuracy and calibration move together.
  - **Result:** Experiments on multiple mathematical reasoning benchmarks show that CAPO-1.5B significantly improves calibration by up to 15% while achieving accuracy comparable to or better than GRPO, and further boosts accuracy on downstream inference-time scaling tasks by up to 5%.
  - **Watch:** Maths reasoning models. Its claim is about relative calibration (AUC), not the absolute confidence a report would quote.
  - **Setup:** We first prove that this degradation in GRPO-style algorithms stems from their uncertainty-agnostic advantage estimation, which inevitably misaligns optimization gradients with calibration.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R034` · **[CheXOne](https://arxiv.org/abs/2604.00493)** · Yabin Zhang et al., 1 Apr 2026 · arXiv 2604.00493 (Apr 2026)
  - *A Reasoning-Enabled Vision-Language Foundation Model for Chest X-ray Interpretation*
  - **What:** Qwen2.5-VL-3B-Instruct trained first with instruction tuning (CheXinstruct-v2, CheXReason), then with GRPO, after filtering out low-variance samples using 8 stochastic runs per candidate. It covers VQA, report generation and grounding, with a reasoning mode and an instruct mode (README).
  - **Result:** ReXrank, MIMIC-CXR findings block (rexrank.ai): 1/RadCliQ-v1 = 1.023, BLEU-2 = 0.215, RadGraph = 0.234, RaTEScore = 0.519, GREEN = 0.314, CRIMSON = 0.080. IU-Xray: 1/RadCliQ-v1 = 1.515. ReXGradient: 1.056. ReXVQA overall accuracy = 0.8803.
  - **Watch:** The README does not state the reward. Its low CRIMSON score (0.080) despite a good 1/RadCliQ-v1 suggests the gains are partly specific to that metric.
  - **Technical:** The model is trained on 14.7 million instruction and reasoning samples curated from 30 public datasets spanning 36 CXR interpretation tasks, using a two-stage framework that combines instruction tuning with reinforcement learning to improve reasoning quality.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R035` · **[ConRad](https://arxiv.org/abs/2603.29492)** · Bani-Harouni et al., v1 31 Mar 2026 · arXiv 2603.29492 (Mar 2026)
  - *Calibrated Confidence Expression for Radiology Report Generation*
  - **What:** Fine-tunes medical LVLMs with GRPO so they emit calibrated verbalized confidence alongside the report, at two granularities: one score per report, and one per sentence/claim. The reward is the logarithmic scoring rule, which penalises miscalibration and "guarantees optimal calibration under reward maximisation".
  - **Cost:** no inference overhead beyond a few extra tokens.
  - **Watch:** abstract-only; "guarantees optimal calibration" holds under reward maximisation, which is exactly the assumption a finite-sample RL run does not satisfy.
  - **Setup:** To address this gap, we introduce ConRad (Confidence Calibration for Radiology Reports), a reinforcement learning framework for fine-tuning medical LVLMs to produce calibrated verbalized confidence estimates alongside radiology reports.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R036` · **[MRG-R1](https://arxiv.org/abs/2512.16145)** · Wang et al., v1 18 Dec 2025 · arXiv 2512.16145 (Dec 2025)
  - **What:** Argues that token-level likelihood training rewards surface-form agreement and leaves clinical correctness unspecified, then introduces semantic-driven RL (SRL) with a clinical, report-level reward that reinforces semantic agreement on clinically relevant findings.
  - **Result:** Our evaluations show that the proposed framework improves the accuracy and coverage of clinically relevant findings in generated reports, and that MRG-R1 achieves state-of-the-art clinical efficacy on the IU X-Ray and MIMIC-CXR benchmark datasets.
  - **Cost:** not in the abstract.
  - **Watch:** abstract-only; "clinically aligned" is defined by its own reward, and two systems with different clinical rewards cannot be compared on the same table without a held-out metric for both.
  - **Setup:** Medical report generation aims to automatically produce radiology-style reports from medical images, supporting efficient and accurate clinical decision-making.However, existing approaches predominately rely on token-level likelihood training, which favors local lexical matching and leaves clinical correctness under-specified…
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R037` · **[DR Tulu](https://arxiv.org/abs/2511.19399)** · Rulin Shao et al., 24 Nov 2025 · arXiv 2511.19399 (Nov 2025)
  - *DR Tulu: Reinforcement Learning with Evolving Rubrics for Deep Research*
  - **What:** Reinforcement learning with evolving rubrics: rubrics are built and kept up to date as the policy changes, so long-form, attributed answers can be trained without a short checkable answer.
  - **Result:** Using RLER, we develop Deep Research Tulu (DR Tulu-8B), the first fully open model that is directly trained for open-ended, long-form deep research. Across four long-form deep research benchmarks in science, healthcare, and general domains, DR Tulu substantially outperforms existing open deep research agents (by 15.6%…
  - **Watch:** Was carded under the wrong title until 2026-12-14. A2 measured a DR-Tulu-style LLM-judge reward on CXR and it underperformed, so this is a warning, not a recipe.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R038` · **[Hulu-Med](https://arxiv.org/abs/2510.08668)** · Songtao Jiang et al., 9 Oct 2025 · arXiv 2510.08668 (Oct 2025)
  - *Hulu-Med: A Transparent Generalist Model towards Holistic Medical Vision-Language Understanding*
  - **What:** One 7B-class model for medical text, 2D and 3D images, and video, trained on 16.7 million samples of public or synthetic data across 12 anatomical systems and 14 modalities.
  - **Result:** Hulu-Med employs a medical-aware token-reduction strategy that prunes redundant visual tokens, achieving up to a 55% reduction for 3D and video inputs, improving cross-modal efficiency, and enabling training at 7B-32B parameter scales in approximately 4,000-40,000 GPU hours.
  - **Watch:** Title was wrong on this card until 2026-12-14. Generalist, so no RL report recipe; the value is as a frozen feature or baseline.
  - **Setup:** Real-world clinical decision-making requires integrating heterogeneous data, including medical text, 2D images, 3D volumes, and videos, while existing AI systems fail to unify all these signals, limiting their utility.
  - **Technical:** Hulu-Med is trained on a curated corpus of 16.7 million samples, comprising exclusively public or synthetic data, spanning 12 major anatomical systems and 14 medical imaging modalities.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R039` · **[RDPO](https://arxiv.org/abs/2509.21351)** · arXiv 2509.21351 (Sep 2025)
  - **What:** random contrastive pairs, no reward model
  - **Result:** Experiments on supplementing three state-of-the-art models with our Random DPO show that our method improves clinical performance metrics by up to 5%, without requiring any additional training data.
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R040` · **[Rubric Anchors](https://arxiv.org/abs/2508.12790)** · Zenan Huang et al., 18 Aug 2025 · arXiv 2508.12790 (Aug 2025)
  - *Reinforcement Learning with Rubric Anchors*
  - **What:** Extends RLVR past checkable answers by using rubrics as structured, model-interpretable criteria, so open-ended tasks can be rewarded without a per-task verifier.
  - **Result:** We construct, to our knowledge, the largest rubric reward system to date, with over 10,000 rubrics from humans, LLMs, or a hybrid human-LLM collaboration. Implementing rubric-based RL is challenging; we tackle these issues with a clear framework and present an open-sourced Qwen-30B-A3B model with notable gains: 1)…
  - **Watch:** A2 reports that a DR-Tulu-style LLM-judge reward underperformed on CXR, so the recipe is not proven on reports. Title and authors were filled on 2026-12-14.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R041` · **[CHORD](https://arxiv.org/abs/2508.11408)** · Wenhao Zhang et al., 15 Aug 2025 · arXiv 2508.11408 (Aug 2025)
  - *On-Policy RL Meets Off-Policy Experts: Harmonizing Supervised Fine-Tuning and Reinforcement Learning via Dynamic Weighting*
  - **What:** Treats SFT and RL as off-policy and on-policy views of one objective, then adds the SFT term back as a dynamically weighted auxiliary loss inside on-policy RL, with a global schedule and per-token weights.
  - **Watch:** Not kept: tested on report distillation in I3 (0.913 vs 0.931 for AdaOPD).
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*
- `R042` · **[MedVLThinker](https://arxiv.org/abs/2508.02669)** · Xiaoke Huang et al., 4 Aug 2025 · arXiv 2508.02669 (Aug 2025)
  - *MedVLThinker: Simple Baselines for Multimodal Medical Reasoning*
  - **What:** An open recipe for medical reasoning models: curated text-only and image-text data filtered by reasoning difficulty, then SFT and RL on top. The models were released so results can be reproduced.
  - **Result:** Across extensive experiments on the Qwen2.5-VL model family (3B, 7B) and six medical QA benchmarks, we find that RLVR consistently and significantly outperforms SFT.
  - **Watch:** Title was wrong on this card until 2026-12-14. Reasoning VQA; no CXR report reward.
  - **Technical:** Our fully open recipe consists of: (1) systematic data curation for both text-only and image-text medical data, filtered according to varying levels of reasoning difficulty, and (2) two training paradigms: Supervised Fine-Tuning (SFT) on distilled reasoning traces and Reinforcement Learning with Verifiable Rewards (RLVR) based…
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R043` · **[RLPR](https://arxiv.org/abs/2506.18254)** · Tianyu Yu et al., 23 Jun 2025 · arXiv 2506.18254 (Jun 2025)
  - *RLPR: Extrapolating RLVR to General Domains without Verifiers*
  - **What:** Takes the model's own probability of generating the correct free-form answer as the reward, so a domain needs no verifier and no reward model.
  - **Result:** Notably, RLPR outperforms concurrent VeriFree by 7.6 points on TheoremQA and 7.5 points on Minerva, and even surpasses strong verifier-model-dependent approaches General-Reasoner by 1.6 average points across seven benchmarks.
  - **Watch:** Needs a reference answer at reward time and a reason-then-answer output shape. Our writer emits the report directly, so the reference probability would score the report as one long answer.
  - **Setup:** Comprehensive experiments in four general-domain benchmarks and three mathematical benchmarks show that RLPR consistently improves reasoning capabilities in both areas for Gemma, Llama, and Qwen based models.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R044` · **[DRO](https://arxiv.org/abs/2506.13351)** · Yifei Xu et al., 16 Jun 2025 · arXiv 2506.13351 (Jun 2025)
  - *Direct Reasoning Optimization: Token-Level Reasoning Reflectivity Meets Rubric Gates for Unverifiable Tasks*
  - **What:** A constrained RL framework for unverifiable tasks with a reference answer: a token-level dense Reasoning Reflection Reward on the reference answer under the chain-of-thought prefix, weighted toward tokens with high cross-rollout variance, plus rubric gating at the group level.
  - **Result:** Compared to the ROUGE-rewarded baseline, R3 yields a win rate improvement of 16.0% (GPT judge) and 20.7% (Claude judge). *(paper text, 2026-12-14; number not found in a table)*
  - **Watch:** Was filed as an RLPR card; it is a different method. Needs a reference answer per prompt, which a report has, but rewards the reasoning prefix we do not emit.
  - **Technical:** Empirically, across four datasets spanning scientific writing, medicine, legal contracts, and finance, our framework outperforms strong baselines, achieves faster, more sample-efficient learning, and respects feasibility constraints.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R045` · **[Lingshu](https://arxiv.org/abs/2506.07044)** · Xu et al., IEEE TPAMI (accepted, per the arXiv comment), 2025 (v5 2026-09-21) · arXiv 2506.07044 (Jun 2025)
  - *A Generalist Foundation Model for Unified Multimodal Medical Understanding and Reasoning*
  - **What:** An open medical MLLM (renamed Lingshu-Med in v5) trained by multi-stage SFT on curated medical multimodal and text data. The data include synthesised long-form medical captions, and the MIMIC-CXR "Findings" sections are used as image captions (Table VII).
  - **Result:** MIMIC-CXR report generation, ROUGE-L / CIDEr / RaTE / SembScore / RadCliQ column, all ×100 (Table III; I did not check the RadCliQ transform): Lingshu-Med-7B 30.8 / 109.4 / 52.1 / 30.0 / 69.2; Lingshu-Med-32B 28.8 / 96.4 / 50.8 / 30.1 / 67.1;
  - **Watch:** It reports no RadGraph F1, GREEN or CheXbert F1, so comparison needs re-scoring. The RL experiment covered only VQA, not reports.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R046` · **[QoQ-Med](https://arxiv.org/abs/2506.00711)** · Wei Dai et al., 31 May 2025 · arXiv 2506.00711 (May 2025)
  - *QoQ-Med: Building Multimodal Clinical Foundation Models with Domain-Aware GRPO Training*
  - **What:** QoQ-Med-7B/32B, an open clinical generalist over medical images, time-series signals and reports, trained with Domain-aware Relative Policy Optimisation, which hierarchically rescales rewards by domain rarity and difficulty.
  - **Result:** To bridge this gap, we introduce QoQ-Med-7B/32B, the first open generalist clinical foundation model that jointly reasons across medical images, time-series signals, and text reports. Trained on 2.61 million instruction tuning pairs spanning 9 clinical domains, we show that DRPO training boosts diagnostic performance…
  - **Watch:** Its domain weighting is the interesting part. Diagnosis QA, not report generation, so no CXR report row.
  - **Technical:** QoQ-Med is trained with Domain-aware Relative Policy Optimization (DRPO), a novel reinforcement-learning objective that hierarchically scales normalized rewards according to domain rarity and modality difficulty, mitigating performance imbalance caused by skewed clinical data distributions.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R047` · **[RLPR](https://arxiv.org/abs/2505.21493)** · Xiangxin Zhou et al., 27 May 2025 · arXiv 2505.21493 (May 2025)
  - *Reinforcing General Reasoning without Verifiers*
  - **What:** General-purpose reinforcement that needs no rule-based verifier, for domains such as chemistry, healthcare and law, and no second LLM as judge either.
  - **Result:** Starting from base models, applying RL with VeriFree yields substantial gains in average accuracy—ranging from 12% to 40%—demonstrating that VeriFree effectively fine-tunes LLMs to improve general reasoning performance. *(paper text, 2026-12-14; number not found in a table)*
  - **Watch:** Needs the intrinsic probability of the correct free-form answer, so it needs a reference answer at reward time. Our writer emits the report directly, with no reason-then-answer split.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R048` · **[NOVER](https://arxiv.org/abs/2505.16022)** · Wei Liu et al., 21 May 2025 · arXiv 2505.16022 (May 2025)
  - *NOVER: Incentive Training for Language Models via Verifier-Free Reinforcement Learning*
  - **What:** Computes the reward only from the model's own probability of the final answer, so incentive training no longer needs an external verifier or a reward model.
  - **Result:** NOVER enables incentive training across a wide range of text-to-text tasks and outperforms the model of the same size distilled from large reasoning models such as DeepSeek R1 671B by 7.7 percent.
  - **Watch:** Was carded as an RLPR paper until 2026-12-14. It scores the answer span, so it inherits the reason-then-answer shape we do not produce.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R049` · **[OISA](https://arxiv.org/abs/2505.11983)** · Ting Xiao et al., 17 May 2025 · arXiv 2505.11983 (May 2025)
  - *Online Iterative Self-Alignment for Radiology Report Generation*
  - **What:** Post-training alignment for report generation, where high-quality annotated data is limited: the model aligns to preferences it builds online, over several rounds, rather than to a fixed human preference set.
  - **Watch:** From the same group as the A8 preference work, and heavier than it: several alignment rounds per run.
  - **Setup:** Existing RRG models mainly rely on supervised fine-tuning (SFT) based on different model architectures using data pairs of radiological images and corresponding radiologist-annotated reports.
  - **Technical:** Experimental results demonstrate that our method surpasses previous approaches, achieving state-of-the-art performance across multiple evaluation metrics.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*
- `R050` · **[ChestX-Reasoner](https://arxiv.org/abs/2504.20930)** · Ziqing Fan et al., 29 Apr 2025 · arXiv 2504.20930 (Apr 2025)
  - *ChestX-Reasoner: Advancing Radiology Foundation Models with Reasoning through Step-by-Step Verification*
  - **What:** Mines process supervision directly from clinical reports, so the model learns the step-by-step order a radiologist follows, then trains with SFT and RL.
  - **Result:** ChestX-Reasoner outperforms existing medical and general-domain MLLMs in both diagnostic accuracy and reasoning ability, achieving 16%, 5.9%, and 18% improvements in reasoning ability compared to the best medical MLLM, the best general MLLM, and its base model, respectively, as well as 3.3%, 24%, and 27% improvements in outcome…
  - **Watch:** Diagnosis VQA with checkable answers. Its process labels come from reports, which is the same source our writer learns from, so a leak is possible.
  - **Setup:** In this work, we present ChestX-Reasoner, a radiology diagnosis MLLM designed to leverage process supervision mined directly from clinical reports, reflecting the step-by-step reasoning followed by radiologists.
  - **Technical:** Our two-stage training framework combines supervised fine-tuning and reinforcement learning guided by process rewards to better align model reasoning with clinical standards.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R051` · **[BoxMed-RL](https://arxiv.org/abs/2504.18453)** · Jing et al., v1 25 Apr 2025 · arXiv 2504.18453 (Apr 2025)
  - *Reason Like a Radiologist*
  - **What:** Two phases on a large VLM. (1) Pretraining: medical concept learning with CoT supervision to internalise the radiologist's workflow, then spatially verifiable RL that aligns findings with bounding boxes.
  - **Result:** Extensive experiments on public datasets demonstrate that BoxMed-RL achieves an average 7% improvement in both METEOR and ROUGE-L metrics compared to state-of-the-art methods.
  - **Cost:** a large VLM plus an adapter; the box annotations are the hidden cost.
  - **Watch:** abstract-only; the box annotation source and its inter-annotator agreement are the thing to check before adopting the reward.
  - **Setup:** This paper introduces BoxMed-RL, a groundbreaking unified training framework for generating spatially verifiable and explainable radiology reports.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R052` · **[TTRL](https://arxiv.org/abs/2504.16084)** · Yuxin Zuo et al., 22 Apr 2025 · arXiv 2504.16084 (Apr 2025)
  - *TTRL: Test-Time Reinforcement Learning*
  - **What:** Trains without labels by taking a majority vote over test-time samples as the reward, an observation the authors take from test-time scaling.
  - **Result:** Qwen-2.5-Math-7B, AIME 2024 pass@1 up by about 211%.
  - **Watch:** Not kept: a free-text report has no majority vote. Useful only as evidence that a noisy consensus can stand in for a reward.
  - **Setup:** Notably, TTRL boosts the pass@1 performance of Qwen-2.5-Math-7B by approximately 211% on the AIME 2024 with only unlabeled test data.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R053` · **[LUFFY](https://arxiv.org/abs/2504.14945)** · Jianhao Yan et al., 21 Apr 2025 · arXiv 2504.14945 (Apr 2025) · **in v2: E62**
  - *Learning to Reason under Off-Policy Guidance*
  - **What:** Pure on-policy RLVR can only learn what the model can already produce. LUFFY mixes off-policy expert trajectories with the model's own rollouts, under regularised importance sampling, so the model can learn beyond its initial ability.
  - **Result:** Qwen2.5-Math-1.5B averages 38.0, against 31.9 for SFT and 30.0 for on-policy RL (Table 3).
  - **Watch:** Needs an expert set at the writer's tokenizer and shape. This is a cheaper alternative to a second SFT stage, so it competes with E20.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R054` · **[Med-R1](https://arxiv.org/abs/2503.13939)** · Yuxiang Lai et al., 18 Mar 2025 · arXiv 2503.13939 (Mar 2025)
  - *Med-R1: Reinforcement Learning for Generalizable Medical Reasoning in Vision-Language Models*
  - **What:** GRPO on Qwen2-VL-2B, aimed at generalisation across medical tasks rather than at one benchmark, because medical data and expert notes are scarce.
  - **Result:** +29.94% average accuracy over eight modalities; the variant without thinking generalises better.
  - **Watch:** VQA, not reports. The "no thinking generalises better" result is the one that bears on our writer, which does not think.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R055` · **[MedVLM-R1](https://arxiv.org/abs/2502.19634)** · Jiazhen Pan et al., 26 Feb 2025 · arXiv 2502.19634 (Feb 2025)
  - *MedVLM-R1: Incentivizing Medical Reasoning Capability of Vision-Language Models (VLMs) via Reinforcement Learning*
  - **What:** Makes a medical VLM write its reasoning in natural language before the answer, for transparency and regulatory review, using GRPO on 600 VQA samples.
  - **Result:** Accuracy 55.11% → 78.22%.
  - **Watch:** VQA with checkable answers. The 600-sample budget is the part worth copying: it shows a small RL set can move a 2B model.
  - **Technical:** Instead of relying on supervised fine-tuning (SFT), which often suffers from overfitting to training distributions and fails to foster genuine reasoning, MedVLM-R1 employs a reinforcement learning framework that incentivizes the model to discover human-interpretable reasoning paths without using any reasoning references.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R056` · **[Kimi k1.5](https://arxiv.org/abs/2501.12599)** · Kimi Team, v1 Jan 2025 · arXiv 2501.12599 (Jan 2025)
  - **What:** A multimodal LLM trained with RL on long chain-of-thought, with curriculum over context length, length penalties, and a critic-free objective; reports that RL without a value network scales, and that "reflection" patterns emerge.
  - **Result:** reported to match or exceed GPT-4o/Claude-3.5 on several reasoning benchmarks (see its tables); the paper's own framing is a training-practice report, not an ablation-per-claim study. (Size/cost: large-scale; not a 24 GB recipe.)
  - **Watch:** pre-training-scale claims; its RL details are a practice report and were partly superseded by R16 (DeepSeek-V3.2) inside this log.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R057` · **[MPO](https://arxiv.org/abs/2412.08901)** · Xiao et al., AAAI 2025 (per arXiv comment), 2025 · arXiv 2412.08901 (Dec 2024)
  - *Radiology Report Generation via Multi-objective Preference Optimization*
  - **What:** Conditions an R2Gen-style generator (ImageNet ResNet-101 + a Transformer trained from scratch) on a preference vector, which is fused with the visual features through attention and a residual connection.
  - **Result:** MIMIC-CXR, rewards BLEU-1 and clinical F1 (Table 2): weights (1,0) → BLEU-4 0.139, F1 0.316; weights (0,1) → BLEU-4 0.125, F1 0.353. Best reported (Tables 3–4): IU-Xray BLEU-4 0.209, METEOR 0.224, ROUGE-L 0.415;
  - **Watch:** The headline BLEU-4 (0.139) and F1 (0.353) come from opposite preference vectors (Table 2), so no single setting achieves both.
  - **Setup:** When inference,our model can generate reports aligned with specific preferences without further fine-tuning.
  - **Technical:** To address this problem,we propose a new RRG method via Multi-objective Preference Optimization (MPO) to align the pre-trained RRG model with multiple human preferences, which can be formulated by multi-dimensional reward functions and optimized by multi-objective reinforcement learning (RL).
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R058` · **[CXRMate-RRG24](https://arxiv.org/abs/2408.03500)** · Aaron Nicolson et al., 7 Aug 2024 · arXiv 2408.03500 (Aug 2024)
  - *e-Health CSIRO at RRG24: Entropy-Augmented Self-Critical Sequence Training for Radiology Report Generation*
  - **What:** A 0.2B vision encoder–decoder trained with Entropy-Augmented Self-Critical Sequence Training (EAST): SCST plus an entropy regulariser, with RadGraph as the reward. It writes findings and impression, with special tokens for missing sections (card).
  - **Result:** ReXrank, MIMIC-CXR findings block (rexrank.ai): 1/RadCliQ-v1 = 0.887, BLEU-2 = 0.198, BERTScore = 0.38, SembScore = 0.424, RadGraph = 0.22, RaTEScore = 0.521, GREEN = 0.338, CRIMSON = 0.153.
  - **Watch:** Only the leaderboard numbers were seen; I did not open the BioNLP paper or its RRG24 results. The card lists the RRG24 test sets under "datasets used to train", which is probably a tagging error (my …
  - **Setup:** The Shared Task on Large-Scale Radiology Report Generation (RRG24) aims to expedite the development of assistive systems for interpreting and reporting on chest X-ray (CXR) images.
  - **Technical:** The core novelty of our approach lies in the addition of entropy regularisation to self-critical sequence training, to maintain a higher entropy in the token distribution.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R059` · **[CXRMate-ED](https://arxiv.org/abs/2406.13181)** · Nicolson et al., ACL 2025 · arXiv 2406.13181 (Jun 2024)
  - **What:** A 0.2B report generator trained with SFT, then SCST with a CXR-BERT + BERTScore + ARN reward, with longitudinal priors.
  - **Result:** GREEN 0.327, RadGraph 0.223 (one protocol); GREEN 0.518 (PSB-2026 protocol).
  - **Watch:** Two GREEN values from two protocols, so never quote one without the other's name. The same group's RRG24 entry is R058, and R032 is the 3B successor.
  - **Use:** The strongest published row at 0.2B: the number a small model must beat.
  - **Setup:** Traditionally, CXR report generation relies solely on CXR images and limited radiology data, overlooking valuable information from patient health records, particularly from emergency departments.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R060` · **[Banerjee et al.](https://arxiv.org/abs/2406.06496)** · Oishi Banerjee et al., 10 Jun 2024 · arXiv 2406.06496 (Jun 2024)
  - *Direct Preference Optimization for Suppressing Hallucinated Prior Exams in Radiology Report Generation*
  - **What:** Targeted DPO that suppresses one named unwanted behaviour, hallucinated prior examinations, in a pretrained report VLM: Llama2-Chat-7B with LoRA on 19,806 training studies, with an expert check on 33 studies.
  - **Result:** Across our experiments, we find that DPO fine-tuning achieves a 3.2-4.8x reduction in lines hallucinating prior exams while maintaining model performance on clinical accuracy metrics.
  - **Watch:** One behaviour at a time. Useful only if prior-exam hallucination shows up in our failure analysis (E50), where it would also be a cheap fix.
  - **Technical:** Drawing on recent work on direct preference optimization (DPO), we propose a simple method for modifying the behavior of pretrained VLMs performing radiology report generation by suppressing unwanted types of generations.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R061` · **[IVG-Net](https://arxiv.org/abs/2402.03754)** · Fudan Zheng et al., 6 Feb 2024 · arXiv 2402.03754 (Feb 2024)
  - *Intensive Vision-guided Network for Radiology Report Generation*
  - **What:** Argues that most CXR encoders lose multi-view reasoning and model only one view of the image (space or channel). The network keeps an intensive, view-aware feature path into the report decoder.
  - **Result:** We aim to address these two issues by proposing a model that better simulates clinicians' perspectives and generates more accurate reports.
  - **Watch:** Wrong paper on this card until 2026-12-14: it carried a note about citations of RL-ACRGNet. It is a report generator, so it belongs in the baseline table.
  - **Setup:** First, when extracting image features, most of them neglect multi-view reasoning in vision and model single-view structure of medical images, such as space-view or channel-view.
  - **Technical:** Given the above limitation in feature extraction, we propose a Globally-intensive Attention (GIA) module in the medical image encoder to simulate and integrate multi-view vision perception.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R062` · **[CXRMate](https://arxiv.org/abs/2307.09758)** · Aaron Nicolson et al., 19 Jul 2023 · arXiv 2307.09758 (Jul 2023)
  - *Longitudinal Data and a Semantic Similarity Reward for Chest X-Ray Report Generation*
  - **What:** Builds the generator around the radiologist's workflow: the patient's prior study and its report are inputs, and the RL reward is a CXR-BERT semantic similarity between the generated and reference report.
  - **Result:** Results from our study demonstrate that the proposed model generates reports that are more aligned with radiologists' reports than state-of-the-art models, such as those utilising large language models, reinforcement learning, and multi-task learning.
  - **Watch:** Superseded by A4, which tests the same reward family under both SCST and GRPO. Prior-study conditioning means its score is not comparable with a single-image row.
  - **Setup:** In contrast, existing models typically lack this flexibility, often requiring prior studies for the model to function optimally.
  - **Technical:** Our proposed CXR report generator integrates elements of the radiologist workflow and introduces a novel reward for reinforcement learning.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R063` · **[On-policy-distillation](https://arxiv.org/abs/2306.13649)** · Lu et al. (Thinking Machines), blog, 2025 (27 Oct 2025). · arXiv 2306.13649 (Jun 2023) · **in v2: E61**
  - *On-Policy Distillation*
  - **What:** The student samples its own outputs and the teacher scores every token, with a per-token reverse-KL loss and a discount of 0. This gives on-policy data, as in RL, with dense supervision, as in SFT.
  - **Result:** AIME'24, figures from the Qwen3 report quoted in the post: RL reaches 67.6% using 17,920 GPU-hours, on-policy distillation 74.4% using 1,800 GPU-hours.
  - **Watch:** A blog post. The method needs a teacher with the same tokenizer and an extra teacher forward pass per token. Results are text reasoning, not radiology.
  - **Setup:** Unlike supervised KD approaches, GKD also offers the flexibility to employ alternative loss functions between the student and teacher, which can be useful when the student lacks the expressivity to mimic the teacher's distribution.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R064` · **[RadGraph reward](https://arxiv.org/abs/2210.12186)** · Delbrouck et al., Findings of EMNLP 2022, 2022 · arXiv 2210.12186 (Oct 2022)
  - *Improving the Factual Correctness of Radiology Report Generation with Semantic Rewards*
  - **What:** Pre-2023, kept because it is the direct origin of the entity/relation reward we would use. It runs the released RadGraph model (PubMedBERT) on the generated and reference reports and rewards their overlap in entities (RG_E) or in entities and relations (RG_ER, plus a third variant).
  - **Result:** MIMIC-CXR (Table 1): NLL training → BLEU-4 10.5, ROUGE-L 25.3, F1-CheXbert 44.8, RG_ER 20.2; SCST with the RG_ER reward → BLEU-4 11.4, ROUGE-L 26.5, F1-CheXbert 62.2, RG_ER 34.7; prior best RL (Miura et al., fact_ENTNLI reward) F1-CheXbert 56.7.
  - **Watch:** 2022 work against old baselines. RadGraph is also an evaluation metric, so report an independent clinical metric (GREEN or RaTEScore) as well.
  - **Setup:** Recent studies have shown the systems can be substantially improved by using new methods encouraging 1) the generation of domain entities consistent with the reference and 2) describing these entities in inferentially consistent ways.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R065` · **[Ren et al.](https://arxiv.org/abs/1704.03899)** · Zhou Ren et al., 12 Apr 2017 · arXiv 1704.03899 (Apr 2017) · **in v2: E24**
  - *Deep Reinforcement Learning-based Image Captioning with Embedding Reward*
  - **What:** A mixed policy and value network for captioning. A third network trained with a captioning objective supplies an embedding reward for the whole sentence, and the policy is trained to maximise it.
  - **Result:** Reported gains over the cross-entropy baseline of its day (its own tables).
  - **Watch:** Wrong paper on this card until 2026-12-14: it carried a note about citations. This is the origin of v1's embedding reward and one of v1's two inspirations, so it must be read, not summarised.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R066` · **[CARE-X](https://proceedings.mlr.press/v340/porya26a.html)** · Porya et al., ML4H 2026 (PMLR 340:1537–1580), 2026
  - *Towards Clinically Useful Radiology VLMs with Auxiliary Supervision, Reward-Aligned Learning, and Tool-Augmented Measurement*
  - **What:** A chest X-ray VLM whose language model is co-trained with auxiliary heads: a focal-loss classification head and a composite-loss grounding head. RL then uses DAPO with task-specific rewards for reports, VQA and grounding (PMLR).
  - **Result:** ReXrank, MIMIC-CXR findings block (rexrank.ai): CRIMSON = 0.225, 1/RadCliQ-v1 = 1.213, BLEU-2 = 0.267, RadGraph = 0.283, RaTEScore = 0.607, GREEN = 0.388 (the best GREEN on MIMIC findings). ReXGradient: 1/RadCliQ-v1 = 1.635, CRIMSON = 0.438.
  - **Watch:** No weights or code, and the report rewards are not named publicly. The blog claims the highest CRIMSON on every dataset, but the December 2026 site shows XONE (0.299) and Deepwise-RG (0.260) above …
- `R067` · **[CheXOne-R1](https://rexrank.ai)** · ReXrank entry, 2026
  - **What:** GRPO-tuned 3B chest X-ray reporter.
  - **Result:** 1/RadCliQ-v1 1.023 (best open at ≤3B), RadGraph 0.234, GREEN 0.314, RaTEScore 0.519, CRIMSON 0.080, BLEU-2 0.215. (Size/cost: ≈3B; open weights.)
  - **Watch:** CRIMSON 0.080 shows a model can rank well on a composite and badly on clinical errors.
- `R068` · **[CURV](https://proceedings.neurips.cc/paper_files/paper/2025/hash/86a99b74adac7c77998902371f53850d-Abstract-Conference.html)** · NeurIPS 2025.
  - *coherent uncertainty-aware reasoning for X-ray reports*
  - **What:** Uncertainty modelling + a structured reasoning module + a coherence-driven RL strategy, so the report expresses diagnostic confidence.
  - **Watch:** coherence-driven RL is not formal risk control.
  - *No abstract found for this card (arXiv and Crossref checked 2026-12-14), so no number was added.*
- `R069` · **[CXRMate-RRG24 / CXRMate-2](https://rexrank.ai)** · ReXrank entry and round-1 notes A4/B5
  - **What:** Small encoder–decoder (0.2B) with SCST and a RadGraph reward; CXRMate-2 is a 3B decoder on frozen RAD-DINO that conditions on the prior study.
  - **Result:** RRG24 1/RadCliQ-v1 0.887, RadGraph 0.22, GREEN 0.338, RaTEScore 0.521, BLEU-2 0.198. CXRMate-2: BLEU-4 0.245, ROUGE-L 0.421, RadGraph-XL 40.3, CheXbert 48.3, GREEN 46.6, RaTEScore 67.6. (Size/cost: 0.2B and 3B.)
  - **Watch:** CXRMate-2 uses priors, so its numbers belong in a separate column.
- `R070` · **[Expert Systems with Applications](https://www.sciencedirect.com/science/article/pii/S0957417425042484)** · Mar 2026, S0957417425042484
  - **What:** Section-aware pretraining (Findings → Impression), then PPO with the CheXbert F1 of the Impression as the reward, controlled decoding that completes Findings first, and a ViT multi-view encoder. Inference uses next-token forcing plus report-level re-ranking.
  - **Watch:** an Impression-only CheXbert reward is exactly the over-reporting risk OraPO showed (precision 0.24 vs recall 0.83); report precision and recall separately.
  - *No abstract found for this card (arXiv and Crossref checked 2026-12-14), so no number was added.*
- `R071` · **[FiR-rad](https://pubmed.ncbi.nlm.nih.gov/41701595/)** · Mei et al., IEEE TMI 2026
  - **What:** Fine-grained reinforcement with structured reasoning for chest X-ray report generation. Per this repo's earlier note, segment-level GRPO rewards tied to disease-specific findings (PMID 41701595).
  - **Watch:** Suggested to us as a baseline. The method summary was not re-checked: no web page was found on 2026-12-14.
  - *No abstract found for this card (arXiv and Crossref checked 2026-12-14), so no number was added.*
- `R072` · **[GRAIL](https://aclanthology.org/2026.findings-emnlp.536/)** · Findings of EMNLP 2026, `2026.findings-emnlp.536`.
  - *grounded visual alignment for medical VLMs*
  - **What:** Uses a frozen expert's anatomical/label priors to rank candidate reports by image consistency, combined with textual and clinical rewards. LoRA r=16, α=32 on the decoder's self-attention and MLP.
  - **Result:** Covered-label F1 55.8 → 57.2; uncovered-label F1 42.1 → 42.4, i.e. no degradation outside the expert's label space (−0.3 drop). (Size/cost: LoRA on a medical VLM; 80 GB A100; batch 8, 3 epochs.)
  - **Watch:** the expert's label space is CheXpert's top-5, which is narrower than our 14.
- `R073` · **[GSPO and SAPO](https://arxiv.org/abs/2507.18071)** · round-1 note C6; Qwen's SAPO note for Qwen3-VL.
  - **What:** GSPO — one sequence-level probability ratio per report, claimed to stabilise MoE RL. SAPO — a soft gate instead of a hard clip.
  - **Watch:** if we use it, report the divergence check, not just the final score.
  - *The abstract states no number (checked 2026-12-14).*
- `R074` · **[LHR-RFL](https://doi.org/10.1109/TMI.2024.3507073)** · Yi et al., IEEE TMI 44(3):1494–1504, 2025
  - **What:** Linear hybrid-reward reinforced focal learning for automatic radiology report generation.
  - **Watch:** Suggested to us as a baseline. Only the citation was checked.
  - *No abstract found for this card (arXiv and Crossref checked 2026-12-14), so no number was added.*
- `R075` · **[Phrase-grounded APO](https://openaccess.thecvf.com/content/CVPR2026/html/Mahmood_Phrase-grounded_APO_for_Improving_Chest_X-ray_Report_Generation_CVPR_2026_paper.html)** · CVPR 2026.
  - **What:** Phrase-grounded automatic preference optimisation for chest X-ray report generation, evaluated across several generators (RGRG, XrayGPT, GPT4-inhouse, R2GenGPT, CV2DisGPT2) and datasets (MIMIC-CXR, CheXpert, VinDr, Chest ImaGenome Gold).
  - **Result:** Improvements of 8–42% across evaluation measures on the main datasets and 13.5–78.29% (mean 39.98%) on Chest ImaGenome Gold. (Size/cost: applies to any generator; the APO stage is model-agnostic.)
  - **Watch:** gains are metric-specific and the baselines are weaker than 2026 leaders.


New in round 12 (2026-12-14). One line per paper: section A at the top of this file.

- `R646` · **[CT scoring](https://arxiv.org/abs/2612.18892)** · 11 Dec 2026 · arXiv 2612.18892 (Dec 2026) · **in v2: E13, E51**
  - *No More Half Measures: CT Report Generation Needs Location, Size, and Better Baselines*
  - **What:** Scores findings, location and size together, and adds two reference points that most benchmarks lack: a wrong-patient report as a floor, and a modular no-end-to-end-training baseline as a bar.
  - **Result:** We release our evaluation code and generated CT-RATE reports.
  - **Watch:** CT, not CXR. The lesson for our table is the floor and the bar, not the scores.
  - **Setup:** We evaluate eleven open-weight models on CT-RATE (n = 1,564) and ten on an external hospital cohort with German reports (n = 2,953), using language-model judges and deterministic location and size checks.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R647` · **[RadRipple](https://arxiv.org/abs/2612.17921)** · 11 Dec 2026 · arXiv 2612.17921 (Dec 2026) · **in v2: E50**
  - *Dependency-Aware Propagation of Radiologist Corrections in Chest X-Ray Report Generation*
  - **What:** Defines correction propagation and measures it: each correction is followed through the revised report, three follow-up documents and a final report, scored against radiologist-reviewed rules.
  - **Result:** 836 held-out corrections, five correction types, three open-weight VLMs: corrections reach findings and impression but not the recommendations. Image verification raises selective acceptance to at most 0.10. Without per-layer validation the LLM judge overestimated propagation to recommendations fourfold. Code.
  - **Watch:** A benchmark, not a training method. It is the failure-analysis frame E50 needs.
  - **Setup:** Vision-language models (VLMs) increasingly draft chest radiograph reports that radiologists then correct.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R648` · **[MAGFIND-CXR](https://arxiv.org/abs/2612.10040)** · 6 Dec 2026 · arXiv 2612.10040 (Dec 2026)
  - *MAGFIND-CXR: A Multi-Task VLM for Multi-View Grounding of Findings and Anatomy in Chest X-rays*
  - **What:** One model trained on four grounded tasks at once: phrase grounding, grounded report generation, anatomy-grounded report generation (extended to lateral views), and finding-conditioned report generation, which must describe the evidence for a named finding before saying whether it is present.
  - **Result:** Data from 579,501 reports over four datasets, LLM-extracted finding and anatomy descriptions, anatomy boxes on both views, labels for 79 classes; best macro phrase-grounding IoU across 14 datasets. Used as a tool, it lifts a text-only LLM agent from 47.6 to 57.8 average score.
  - **Watch:** Grounding needs boxes at training time, which we do not have. The tool use needs no training, so that part is testable.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R649` · **[RAGOR-CT](https://arxiv.org/abs/2612.08414)** · 4 Dec 2026 · arXiv 2612.08414 (Dec 2026)
  - *RAGOR-CT: Learning Where and How to Retrieve Organ-Specific Evidence via Reinforcement Learning for 3D CT Radiology Report Generation*
  - **What:** Four stages: global and organ features as visual tokens, a draft report, organ-level queries, then retrieval whose router is trained with clinical rewards under group-relative advantages. The generator uses cross-entropy plus clinical and language rewards with decoupled group-relative normalisation.
  - **Result:** Experiments on CT-RATE, RAD-ChestCT and Merlin demonstrate its effectiveness in chest and abdominal CT report generation.
  - **Watch:** Its claim is that retrieval relevance is not usefulness; that is the part to borrow if v2 retrieves at all.
  - **Setup:** Generating clinically accurate reports from 3D computed tomography (CT) requires capturing patient-specific findings across multiple anatomical regions.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R650` · **[CliQ-RRG](https://arxiv.org/abs/2610.13059)** · 9 Oct 2026 · arXiv 2610.13059 (Oct 2026)
  - *CliQ-RRG: Clinical-Knowledge Guided Disease-aware Visual-Textual Alignment for QA-Style Radiology Report Generation*
  - **What:** Two stages: disease-aware image-text alignment with a prior-guided attention module over current and prior scans, then GraphRAG retrieval; output is question-answer pairs with a diagnostic summary.
  - **Result:** Experiments on two public chest X-ray benchmarks demonstrate that CliQ-RRG consistently outperforms prior methods across both lexical and clinical metrics, generating accurate and clinically coherent QA-style radiology reports.
  - **Watch:** QA-style output is not comparable with a findings paragraph on BLEU-class metrics.
  - **Setup:** Radiology reports are essential for diagnostic reasoning and patient care, yet their manual preparation is time-consuming and cognitively demanding.
  - **Technical:** In Stage 1, CliQ-RRG employs a Disease-aware Visual-Textual Alignment module that aligns image and text representations using predicted disease embeddings, reinforced by a Prior-Guided Attention Module (PrAM) to capture multi-view dependencies across current and prior scans.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R651` · **[HiPPO](https://arxiv.org/abs/2612.18150)** · 11 Dec 2026 · arXiv 2612.18150 (Dec 2026)
  - *Cross-modal Heterogeneous Privileged Policy Optimization for Medical Image Understanding*
  - **What:** On-policy distillation that pours several heterogeneous medical foundation models (self-supervised vision, dense supervision, vision-language) into one compact vision-only student: it samples codebook selections as candidates and scores each in each teacher's own space, then reinforces with group-relative feedback.
  - **Result:** We further establish MedBridge-Bench, spanning case-level disease diagnosis and voxel-level lesion recognition over more than 18{,}000 volumetric CT, MRI, and PET/CT studies.
  - **Watch:** Distillation into a vision-only model; no report metric in the abstract. Relevant to E6 if we ever move the encoder.

New in round 13 (2026-12-14); one-line index at the top of this file.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R671` · **[CARE](https://arxiv.org/abs/2612.05878)** · Jintao Zhu et al., 3 Dec 2026 · arXiv 2612.05878 (Dec 2026) · **in v2: E16**
  - *CARE: Clinically Aligned Retrieval Evidence for Consistent Radiology Report Generation*
  - **What:** Argues that end-to-end retrieval training breaks when the query encoder keeps updating: retrieved evidence and the generator drift apart, which shows up as factual errors and repeated template sentences. CARE aligns the retrieval side with the clinical target so the evidence stays consistent.
  - **Result:** Evaluated under this training-free domain adaptation setting, CARE demonstrates robust generalization, nearly doubling the clinical entity extraction performance of the LLaVA-Med baseline (RG-F1 improving from 7.0 to 13.0). *(table checked, 2026-12-14)*
  - **Watch:** Retrieval, not reward. If v2 does not retrieve, this is a comparator only.
  - **Use:** The failure it names (representation drift between retriever and writer) is the same drift a value head sees when the policy moves.
  - **Setup:** Despite recent progress in medical vision-language models, generated reports often contain factual inconsistencies and repetitive templated findings, indicating weak grounding to image evidence.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R672` · **[Qure-VL](https://arxiv.org/abs/2612.04873)** · Sahil et al., 3 Dec 2026 · arXiv 2612.04873 (Dec 2026) · **in v2: E4, E51**
  - *Qure-VL: Long-Tail Automated Radiology Report Generation*
  - **What:** A compact reporting model on Qwen3.5-2B, aimed at long-tail findings and at explicit control over missed against unsupported abnormalities. Three-stage curriculum over 10.62M training conversations, with full-ontology JSON, long-form reasoning, hierarchical knowledge graphs, spatial grounding and report synthesis.
  - **Result:** Classification-first reporting achieved CheXbert micro-F1 0.539 (95% CI: 0.536-0.543), exceeding five open medical VLMs and four closed-source models under the evaluated protocols, with a report returned for every film.
  - **Cost:** 2B parameters; 10.62M conversations is far beyond our budget.
  - **Watch:** Claims on more than 100 finding concepts, which is wider than our 14. Its numbers are its own.
  - **Use:** The closest size match to v2's writer, and the only one that states a control knob for missed versus unsupported findings (E4).
  - **Setup:** We present Qure-VL, a compact vision-language model built on Qwen3.5-2B, for reporting across more than 100 finding concepts with explicit finding-level decision control.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R673` · **[Citable CT](https://arxiv.org/abs/2612.08488)** · Xinyuan Zheng et al., 5 Dec 2026 · arXiv 2612.08488 (Dec 2026) · **in v2: E50**
  - *Grounding 3D CT Report Generation with Citable Evidence*
  - **What:** Segments anatomy, then writes a reasoning trace that cites the region and the measurement behind each finding, so a reader can trace the sentence back to the image.
  - **Result:** Current 3D CT report generators generally pass dense visual features to a language decoder, which can implicitly describe the image but cannot cite or trace back the supporting evidence from corresponding regions. On CT-RATE, with two frozen 3D encoders, it raises clinical macro-F1 from 0.060 to 0.479 and from 0.022…
  - **Watch:** Needs a segmentation model and CT volumes. The idea transfers to CXR as region citation, the cost does not.
  - **Use:** E50 (failure analysis): a report that cannot cite evidence is the failure this fixes.
  - **Setup:** Radiology reports, unlike general purpose texts, are strictly grounded in image evidence: each finding ties a named anatomical structure to a measured observation in the image.
  - **Technical:** Our approach generates reasoning traces by segmenting anatomy, detecting anomalies with an annotation-free diffusion model, and measuring each candidate region.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R674` · **[Unmentioned as a state](https://arxiv.org/abs/2611.38834)** · Dongchen Li et al., 28 Nov 2026 · arXiv 2611.38834 (Nov 2026) · **in v2: E3**
  - *Positive, Negative, or Unmentioned: Constrained 3D CT Report Generation via Masked Diffusion*
  - **What:** Treats each observation as one of three states, present, absent, or unmentioned, and learns when to state an absence, because a radiologist states one only when it answers the question. Binary constraints have no unmentioned state, which causes false negations of present findings.
  - **Result:** Given the same constraints as a text prompt, an autoregressive model scores significantly lower than ConDiff on GREEN and RaTEScore.
  - **Watch:** 3D CT with masked diffusion. Our labels are binary, which is exactly the bias this names.
  - **Use:** The clearest statement of why E3 (omission-aware labels) is needed, and a design for the third state.

---
  - **Setup:** CT reports state each observation as present or absent, or leave it unmentioned.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

## Part 2. RL methods: algorithms, rewards and decoding

General methods that v2's training and decoding draw on, mostly tested outside medicine. **172 papers.**

### Policy optimisation, critics and credit assignment

- `R076` · **[S3AC](https://arxiv.org/abs/2610.35518)** · Shen et al., 2026-10-26 · arXiv 2610.35518 (Oct 2026) · **in v2: E24**
  - **What:** a recipe for training the critic (token-level advantages, prompt baselines) plus difficulty-aware prompt sampling that skips wasted prompts before generation. Tested from 1.5B to 397B.
  - **Result:** We introduce S3AC (Stabilized, Selective, and Scalable Actor-Critic) for LLM reasoning, built around a practical critic-training recipe. S3AC improves group-rollout performance across dense and mixture-of-experts models from 1.5B to 397B parameters, outperforming a modern GRPO variant (GRPO-X).
  - **Setup:** At 35B, it sustains single-rollout training while tested critic-free baselines deteriorate after initial gains.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R077` · **[RL or Data?](https://arxiv.org/abs/2610.25812)** · arXiv 2610.25812 (Oct 2026) · **in v2: E33**
  - **What:** Pre-registered 6-arm comparison, GRPO vs RFT with a 27-run hyperparameter sweep, Qwen3-4B-Base, LoRA
  - **Result:** GRPO outperforms RFT at every prompt set: by 10.9 points on held-out test problems with curated prompts, and, in post hoc comparisons with matched rollout budgets, by 8.4 and 9.2 points on the easy and mixed prompts.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R078` · **[DARA](https://arxiv.org/abs/2610.00574)** · arXiv 2610.00574 (Oct 2026) · **in v2: E17**
  - **What:** Density-aware aggregation: inverse-sqrt correction for how often each objective is active, after per-reward normalisation.
  - **Result:** Up to 26% fewer steps for format compliance, 65% fewer for length, vs GDPO.
  - **Setup:** DARA computes its weights from each rollout batch, adapting to changes in reward activity throughout training without modifying the underlying policy optimization objective.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R079` · **[QGLAS](https://arxiv.org/abs/2609.34718)** · arXiv 2609.34718 (Sep 2026) · **in v2: E20**
  - **What:** Length control that isolates the length signal, restricts where it acts, and scales it to local quality.
  - **Result:** At approximately 30% compression, QGLAS retains 98.4--102.0% of the macro-average quality gains achieved by quality-only RL over the base model, compared with 68.3--75.5% for these baselines at comparable compression.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R080` · **[SD-GRPO](https://arxiv.org/abs/2606.09871)** · Kim et al., 2026-06-02 · arXiv 2606.09871 (Jun 2026) · **in v2: E26**
  - **What:** per-segment verifiable rewards, z-normalised across the group, give a vector of advantages instead of one scalar. Tested on long-form vision-language tasks.
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** However, their coarse-grained holistic credit assignment from a single scalar advantage underfits vision-language (VL) tasks, where outputs are often long-form responses grounded in semantically rich images.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*
- `R081` · **[POISE](https://arxiv.org/abs/2605.07579)** · Choi et al., 2026-05-08, NeurIPS 2026 · arXiv 2605.07579 (May 2026) · **in v2: E24**
  - **What:** a small probe on the policy's own hidden states predicts the baseline. Predicting across rollouts keeps the gradient unbiased.
  - **Result:** On Qwen3-4B and OLMo3-7B-Instruct-DPO across a six-domain verifiable-reward corpus, POISE outperforms other RLVR baselines while achieving more stable training.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R082` · **[GenAC](https://arxiv.org/abs/2604.10701)** · Shan et al., 2026-04-12 · arXiv 2604.10701 (Apr 2026) · **in v2: E24**
  - **What:** the critic reasons step by step before it outputs a value, and in-context conditioning keeps it calibrated to the current actor. No number in the abstract.
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*
- `R083` · **[PGPO](https://arxiv.org/abs/2604.01840)** · Ye et al., 2026-04-02 · arXiv 2604.01840 (Apr 2026) · **in v2: E27**
  - **What:** reweights each token's advantage by how much it depends on the image (the KL between outputs with and without the image). +18.7% on average across seven benchmarks on Qwen2.5-VL.
  - **Result:** Extensive experiments based on the Qwen2.5-VL series across seven challenging multimodal reasoning benchmarks demonstrate that PGPO boosts models by 18.7% on average. Code will be released on https://github.com/Yzk1114/PGPO.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R084` · **[OAPL](https://arxiv.org/abs/2602.19362)** · Ritter et al., 2026-02-22 · arXiv 2602.19362 (Feb 2026) · **in v2: E41**
  - **What:** off-policy RL with a lagged inference policy and no importance sampling. Matches DeepCoder with 3× fewer generations.
  - **Result:** We show that OAPL outperforms GRPO with importance sampling on competition math benchmarks, and can match the performance of a publicly available coding model, DeepCoder, on LiveCodeBench, while using 3x fewer generations during training. OAPL allows for efficient, effective post-training even with lags of more than…
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R085` · **[AERO](https://arxiv.org/abs/2602.14338)** · arXiv 2602.14338 (Feb 2026) · **in v2: E29**
  - **What:** Adaptive rollout reallocation with Bayesian estimation to avoid group-gradient dead zones.
  - **Result:** ~2× fewer FLOPs, ~1.9× faster, better Pass@8.
  - **Setup:** Across three model configurations (Qwen2.5-Math-1.5B, Qwen2.5-7B, and Qwen2.5-7B-Instruct), AERO improves compute efficiency without sacrificing performance.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R086` · **[AT-RL](https://arxiv.org/abs/2602.11455)** · arXiv 2602.11455 (Feb 2026) · **in v2: E27**
  - **What:** attention-graph connectivity between modalities rescales sequence advantages.
  - **Result:** We explore multimodal RLVR through the lens of cross-modal attention connectivity and find that only a small fraction of tokens (approximately 15%) exhibit strong visual-textual coupling. Evaluated across the series (3B-32B), AT-RL introduces only 1.2% overhead yet enables the 32B model to surpass the 72B-Instruct…
  - **Setup:** These high-connectivity tokens act as anchors that ground reasoning in the image, while the majority follow linguistic patterns.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R087` · **[Plasticity vs Rigidity](https://arxiv.org/abs/2601.06677)** · arXiv 2601.06677 (Jan 2026) · **in v2: E10**
  - **What:** Micro-budget (24 h, one A40) study of adapter rank vs base-model specialisation.
  - **Result:** High rank (r=256) makes generalists improve; specialised Qwen3-0.6B collapses.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R088` · **[Shrinkage baselines](https://arxiv.org/abs/2511.03710)** · arXiv 2511.03710 (Nov 2025) · **in v2: E30**
  - **What:** Stein-type shrinkage estimator mixes the per-prompt mean with the cross-prompt mean as the RLVR baseline.
  - **Setup:** Our baseline is a drop-in replacement for standard per-prompt mean baselines and requires no additional hyperparameters or computation.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
  - *No number in the abstract (checked 2026-12-14).*
- `R089` · **[AsyPPO](https://arxiv.org/abs/2510.01656)** · Liu et al., 2025-10-02 · arXiv 2510.01656 (Oct 2025) · **in v2: E24, E25**
  - **What:** several mini-critics, each trained on its own shard of prompts. Where they disagree, advantages are masked.
  - **Result:** Most recent RL for LLMs (RL4LLM) methods avoid explicit critics, replacing them with average advantage baselines. After training on open-source data with only 5,000 samples, AsyPPO consistently improves learning stability and performance across multiple benchmarks over strong baselines, such as GRPO, achieving…
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R090` · **[GRPO](https://arxiv.org/abs/2402.03300)** · Shao et al., preprint, 2024 · arXiv 2402.03300 (Feb 2024) · **in v2: E23**
  - *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*
  - **What:** Introduces Group Relative Policy Optimization, a PPO variant that "foregoes the critic model, instead estimating the baseline from group scores". It samples a group of outputs per prompt and uses the group's reward statistics as the baseline.
  - **Result:** DeepSeekMath-Instruct 7B before → after GRPO: GSM8K 82.9% → 88.2%, MATH 46.8% → 51.7%, using only a subset of the instruction-tuning data (Sec. 1, contributions).
  - **Watch:** The 2024 loss has length and difficulty biases (C3), and its KL term needs a frozen reference copy. Use the corrected 2025 forms (C2, C3), not the original.
  - **Setup:** In this paper, we introduce DeepSeekMath 7B, which continues pre-training DeepSeek-Coder-Base-v1.5 7B with 120B math-related tokens sourced from Common Crawl, together with natural language and code data.
  - **Technical:** Second, we introduce Group Relative Policy Optimization (GRPO), a variant of Proximal Policy Optimization (PPO), that enhances mathematical reasoning abilities while concurrently optimizing the memory usage of PPO.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R091` · **[PAC](https://arxiv.org/abs/2612.10857)** · Shan et al. · arXiv 2612.10857 (Dec 2026) · **in v2: E24**
  - *Proximal Actor-Critic*
  - **What:** trains an LLM critic with binary cross-entropy on a [0, 1] reward, anchored to its previous predictions (soft target (β·v_old + R)/(1 + β), β = 3), with GAE at λ = 0.9. Maths: METHODS §3.3.
  - **Result:** in-distribution accuracy 97.2% against GRPO's 93.9%; 2.1–3.7× fewer rollouts and 1.5–2.4× fewer H100-hours to reach GRPO's level (multi-turn search, Qwen3).
  - **Watch:** one task family (search agents); large models.
  - **Setup:** Changing only a few lines of code at zero overhead over PPO, PAC scales critics reliably from 0.6B to 32B, tracks the evolving policy online, and unlocks aggressive bootstrapping.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R092` · **[GRPO's policy-gradient foundations](https://arxiv.org/abs/2606.29238)** · Mishra · ICML 2026 FoGen workshop · arXiv 2606.29238 (Jun 2026) · **in v2: E26**
  - *On the Policy Gradient Foundations of Group Relative Policy Optimization: Credit Assignment, Gradient Sparsity, and Rank Collapse*
  - **What:** derives GRPO from the policy-gradient theorem: with an outcome-only reward every token of a sample shares one advantage; the advantages sum to zero with covariance −σ²/G; a group's gradient has low effective rank. Maths: METHODS §4.
  - **Result:** We prove this induces gradient sparsity that intensifies over training, and show by SVD analysis of GRPO gradients on Nemotron-4B/GSM8K that the gradient matrix has effective rank 2 regardless of group size (R = 2, 4 or 8).
  - **Watch:** theory first; one model, one dataset.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R093` · **[ARG](https://arxiv.org/abs/2612.11646)** · Zhang et al. · arXiv 2612.11646 (Dec 2026) · **in v2: E27**
  - *Outcome-Gated Reread Credit: Zero-Hyperparameter Token-Level Credit Assignment for Grounded RLVR*
  - **What:** in failed but well-formed samples, scales each token's negative advantage by a frozen tagger's probability that the token is unsupported (w = 1 + p − p̄), so the correct facts of a failed answer are penalised less. Maths: METHODS §4.4.
  - **Result:** Qwen2.5-1.5B, 12 paired seeds: all-fact accuracy 75.29% against 67.88% for Dr. GRPO, commission errors 18.83% against 27.42%; 1.39% overhead.
  - **Watch:** not significant on Qwen2.5-3B, worse on Llama-3.2-3B (from a summary); needs a trained tagger.
  - **Setup:** ARG leaves successful rollouts ($A_i > 0$), homogeneous groups ($A_i = 0$), and parse failures uniform, invoking a frozen single-pass reread span tagger (zero generated tokens, zero new trainable parameters) solely on syntactically valid mixed-group failures ($A_i < 0$).
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R094` · **[OAR](https://arxiv.org/abs/2601.07408)** · Li et al. · arXiv 2601.07408 (Jan 2026) · **in v2: E27**
  - *Outcome-Grounded Advantage Reshaping for Fine-Grained Credit Assignment in Mathematical Reasoning*
  - **What:** reweights GRPO's advantage per token by the token's influence on the final answer, by masking (OAR-P) or by an embedding gradient (OAR-G), through PGPO's gate (τ 0.4, β 2). Maths: METHODS §4.3.
  - **Result:** Qwen2.5-Math-7B average 59.5 (OAR-P) and 59.2 (OAR-G) against GRPO's 57.3; 4.2× and 1.4× the cost per token.
  - **Watch:** maths only; a report has no single final answer.
  - **Setup:** We instantiate OAR via two complementary strategies: (1) OAR-P, which estimates outcome sensitivity through counterfactual token perturbations, serving as a high-fidelity attribution signal; (2) OAR-G, which uses an input-gradient sensitivity proxy to approximate the influence signal with a single backward pass.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R095` · **[FRPO](https://arxiv.org/abs/2601.10201)** · Yao et al. · arXiv 2601.10201 (Jan 2026) · **in v2: E32**
  - *Future-KL Regularized GRPO: Process-Level Credit Assignment from f-Divergence Regularization*
  - **What:** moves the KL penalty from the loss into the advantage, as the summed KL of the current and all later tokens (A − β Σ_(j≥t) δ_j). Maths: METHODS §2.9.
  - **Result:** Qwen3-30B-A3B pass@16 on AIME25 45.23 against 27.45 for GRPO without KL; higher entropy and less drift (from a summary).
  - **Watch:** large models and maths only.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R096` · **[Reward-dependent sampling](https://arxiv.org/abs/2612.14065)** · Zhang · arXiv 2612.14065 (Dec 2026) · **in v2: E29**
  - *Which Way Does the Bias Go? The Implied Objectives of Reward-Dependent Sampling in RLVR*
  - **What:** uses Wald's identity to find the objective each sampling rule climbs: sampling until both outcomes appear climbs logit(p) − p, DAPO's refill keeps the relative weights, GRPO without ÷std climbs (G − 1)p. Maths: METHODS §6.1.
  - **Result:** GSM8K sampled accuracy 0.726 against GRPO's 0.672; MATH500 pass@1 0.463 against 0.382 under a sample cap (Qwen2.5-Math-1.5B with LoRA; from a summary).
  - **Watch:** binary rewards; v2's are continuous.
  - **Setup:** Experiments with Qwen2.5-Math-1.5B on GSM8K and MATH levels 3--5 validate the predicted sampling and gradient allocation.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R097` · **[Base vs RL contributions](https://arxiv.org/abs/2612.00364)** · Sikora · arXiv 2612.00364 (Nov 2026) · **in v2: E33, E21**
  - *Separating Base-Model and RL Contributions to Math Reasoning Gains*
  - **What:** controls for GRPO's gain: weight noise of matched size, the base model's alternative tokens, RFT, and an entropy gate that lets GRPO change only the base model's most uncertain positions.
  - **Result:** the 20% entropy gate keeps 67–85% of GRPO's GSM8K gain (random positions: 25–38%); RFT gains at most a third as much as GRPO (Qwen2.5-1.5B, Gemma-3-1B, Llama-3.2-1B).
  - **Watch:** GSM8K only.
  - **Setup:** To separate what comes from RL, we train small models (Qwen, Gemma and Llama) with GRPO on GSM8K and Countdown and compare GRPO with three non-RL baselines: random weight changes of GRPO's size, the base model's own best other tokens, and fine-tuning on the base model's correct answers (RFT).
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R098` · **[Carat](https://arxiv.org/abs/2612.05757)** · Nguyen et al. · arXiv 2612.05757 (Dec 2026) · **in v2: E41**
  - *Carat: Contrast-Aware Token-Normalized Rollout Allocation for Efficient Group-Relative Policy Optimization*
  - **What:** spends rollouts in waves on the prompts with the most expected contrast per generated token (C = k(n − k)/n, a Beta posterior on each success rate). Maths: METHODS §6.2.
  - **Result:** +5.0 to +6.1 points over GRPO across four backbones and six maths benchmarks; 2.4–3.0× faster to GRPO's accuracy.
  - **Watch:** pass/fail rewards; continuous rewards need the group variance instead.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R099` · **[LOCAL](https://arxiv.org/abs/2612.04462)** · Huo et al. · arXiv 2612.04462 (Dec 2026)
  - *Local: Local-Curvature Advantage Logit Regression for Scalable Policy Optimization*
  - **What:** fits the policy's logits to a mirror-descent target (old logits plus η times the advantage), with the per-state offset solved in closed form.
  - **Result:** strong on Atari and Procgen; on language models only comparable to PPO and GRPO (Llama-3.2-3B MATH500 60.68 against 58.77, from a summary).
  - **Watch:** no clear gain for language models.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R100` · **[GRPO-VPS](https://arxiv.org/abs/2604.20659)** · Wang et al. · arXiv 2604.20659 (Apr 2026)
  - *GRPO-VPS: Enhancing Group Relative Policy Optimization with Verifiable Process Supervision for Effective Reasoning*
  - **What:** adds to each segment's advantage the change in the policy's probability of the reference answer (α = 1.2); segments are cut at high-entropy tokens. Maths: METHODS §4.5.
  - **Result:** Pass@1 43.6 against GRPO's 41.0 on Qwen2.5-Math-1.5B, with 11% fewer tokens; AIME24 lower (15.0 against 18.3).
  - **Watch:** needs a short reference answer, so it does not suit reports.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R101` · **[CSPO](https://arxiv.org/abs/2610.25092)** · arXiv 2610.25092 (Oct 2026)
  - *Conformal Prediction-Enabled Sequence-level Policy Optimization for Reasoning Language Models*
  - **What:** sets sequence-level clipping bounds adaptively from recent training statistics, with conformal prediction.
  - **Result:** Experiments with the Qwen3-1.7B series show improvements over GSPO on difficult mathematical reasoning benchmarks and ALFWorld, with clipping endpoints that adapt during training.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R102` · **[Distribution-Guided Policy Optimization](https://arxiv.org/abs/2605.03327)** · arXiv 2605.03327 (May 2026)
  - **What:** fine-grained credit assignment guided by the output distribution.
  - **Result:** Across in-domain, held-out, and out-of-domain benchmarks, TIDE outperforms strong critic-free baselines: on the Qwen2.5-32B backbone it reaches 60.0% and 46.0% Avg@32 accuracy on AIME 2024 and AIME 2025, respectively, above competitive baselines such as DAPO.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R103` · **[Execution-grounded credit](https://arxiv.org/abs/2603.16158)** · arXiv 2603.16158 (Mar 2026)
  - *Execution-Grounded Credit Assignment for GRPO in Code Generation*
  - **What:** concentrates GRPO's advantage on the first semantically divergent span; no critic, auxiliary loss or learned verifier.
  - **Result:** EGCA is a drop-in modification requiring no critic, auxiliary loss, or learned verifier, yielding 82.1% pass@1 on HumanEval (+3.1 over GRPO) and 68.9% on MBPP (+1.5) with 18% wall-clock overhead.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R104` · **[GRPO in classical RL](https://arxiv.org/abs/2511.03527)** · arXiv 2511.03527 (Nov 2025)
  - *Learning Without Critics? Revisiting GRPO in Classical Reinforcement Learning Environments*
  - **What:** finds that group-normalised episode scores can only centre the return distribution, so critic-free methods struggle to assign credit within a trajectory.
  - **Result:** Through controlled ablations isolating baselines, discounting, and group sampling, we reveal three key findings: (1) learned critics remain essential for long-horizon tasks: all critic-free baselines underperform PPO except in short-horizon environments like CartPole where episodic returns can be effective; (2) GRPO benefits…
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R105` · **[GRPO-λ](https://arxiv.org/abs/2510.00194)** · arXiv 2510.00194 (Oct 2025)
  - *GRPO-λ: Credit Assignment improves LLM Reasoning*
  - **What:** eligibility traces for token-level credit inside critic-free GRPO; reports 30–40% more improvement than GRPO on maths benchmarks.
  - **Result:** We compare GRPO-$λ$ against GRPO by training models from 1.5B to 7B parameters on $4$ different math reasoning datasets. The training plots demonstrate 30-40% improved performance during RL training on both LLaMA-3.1 and Qwen-2.5 architectures.
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R106` · **[Critical batch size](https://arxiv.org/abs/2612.07110)** · Rachit Bansal et al., 4 Dec 2026 · arXiv 2612.07110 (Dec 2026)
  - *Critical Batch Size for LLM Policy Optimization*
  - **What:** Policy optimization has become the dominant post-training technique for large language models, but it is computationally expensive. In pretraining, the critical batch size (CBS) characterizes the limit of efficient batch scaling: below this scale, increasing the batch size yields approximately proportional reductions in the training steps needed to reach a…
  - **Note:** for on-policy GRPO, adding prompts sustains near-linear step savings "to substantially larger batch sizes" than adding generations per prompt. Used in the Takeaways.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R107` · **[RFPO](https://arxiv.org/abs/2611.38446)** · Xiaohu Xie et al., 28 Nov 2026 · arXiv 2611.38446 (Nov 2026)
  - *Ratio-Free Policy Optimization: A Bias-Variance View of On-Policy Fine-Tuning*
  - **What:** Practical LLM reinforcement learning is never strictly on-policy: each batch of rollouts is reused for many optimizer steps, and rollouts come from a separate inference engine. We show that GRPO degrades under both drifts, and collapses on coding, and explain why.
  - **Result:** On Qwen3-4B trained on POLARIS (math) and DeepCoder (coding), as optimizer steps per batch grow from 1 to 8 to 32, GRPO degrades from 0.879 to 0.861 to 0.824 on MATH-500 and collapses on LiveCodeBench-v6 (0.67 to 0.38 to 0.24), while RFPO stays at 0.873-0.875 and 0.67, matching strict on-policy GRPO. Under…
  - **Note:** GRPO "degrades" when batches are reused or rollouts come from a separate engine, and "collapses on coding". It replaces the ratio with reward-weighted maximum likelihood plus z-score advantages, negative samples and a per-token trust region.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R108` · **[TARS](https://arxiv.org/abs/2611.37281)** · Beomchan Park et al., 27 Nov 2026 · arXiv 2611.37281 (Nov 2026)
  - *TARS: Extending Reinforcement Learning Gains to the Long Tail under Limited Data for Domain-Specific Visual Recognition*
  - **What:** Visual recognition in domain-specific applications, such as biodiversity research and agriculture, often suffers from limited and imbalanced training data. Large Vision-Language Models (LVLMs) offer a promising starting point with rich visual and semantic knowledge acquired through web-scale pretraining, but naive supervised fine-tuning (SFT) on such data…
  - **Result:** With SFT using CE and focal loss, it lowers Few F1 from 23.8 to 23.5 and from 31.1 to 25.7, respectively, while changing overall F1 by less than one percentage point. *(table checked, 2026-12-14)*
  - **Note:** GRPO's gains do not reach tail classes; it rescales advantages for under-represented classes. Relevant to rare findings; passed to the medical-RL researcher.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R109` · **["Beyond Sharpening"](https://arxiv.org/abs/2611.37158)** · Zhengyuan Fan et al., 27 Nov 2026 · arXiv 2611.37158 (Nov 2026)
  - *Beyond Sharpening: Proper Scoring Policy Optimization for Online LLM Reasoning*
  - **What:** Online reinforcement learning methods such as GRPO have become the main way to improve the reasoning of large language models, yet it is still debated whether their gains come mainly from sharpening, that is, from making the model's existing answer distribution more concentrated. The answer decides how these methods can be improved.
  - **Result:** From this viewpoint the objective splits into a pass@1 term and a Brier term.
  - **Note:** argues that GRPO's sharpening comes from its own pass@1 objective.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R110` · **[MSPO](https://arxiv.org/abs/2611.32687)** · HuiSeong Cho et al., 24 Nov 2026 · arXiv 2611.32687 (Nov 2026)
  - *Are We Rewarding the Wrong Module? Module-Specific Policy Optimization for Multimodal Reinforcement Learning*
  - **What:** Reinforcement learning with verifiable rewards (RLVR) based on Group Relative Policy Optimization (GRPO) has been widely adopted to enhance the multimodal reasoning of multimodal large language models (MLLMs). However, existing methods share a common limitation of Module-Level Credit Entanglement, in which the vision encoder, projector, and LLM modules are…
  - **Result:** From these responses, MSPO computes the Confidence-aware Perception Reward (CaPR), using a perception sign obtained by thresholding checklist accuracy to determine reward direction and posterior confidence from a Beta distribution over latent perception accuracy to scale reward magnitude.
  - **Note:** trains the vision encoder on its own perception-based advantage instead of the outcome advantage. Relevant only if we unfreeze the encoder.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - **Technical:** To address this limitation, we propose Module-Specific Policy Optimization (MSPO), a framework that separates perceptual and outcome-based learning signals across model modules.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R111` · **["What Broke & Why"](https://arxiv.org/abs/2611.10844)** · Luv Verma et al., 7 Nov 2026 · arXiv 2611.10844 (Nov 2026)
  - *What Broke &amp; Why: Practical Lessons from Reinforcement Learning Post-Training*
  - **What:** Reinforcement learning with verifiable rewards (RLVR) has become an important way to improve how language models reason, solve problems, and use tools. But getting it to work in practice is not always straightforward.
  - **Note:** a practitioner reference on GRPO failures, MoE and rollout engines. Not a study.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R112` · **[C-GRPO](https://arxiv.org/abs/2611.05591)** · Arya Fayyazi et al., 3 Nov 2026 · arXiv 2611.05591 (Nov 2026)
  - *C-GRPO: Conformal Group Relative Policy Optimization*
  - **What:** Reasoning-oriented language model training increasingly relies on multiple on-policy rollouts, but standard Group Relative Policy Optimization (GRPO) uses a fixed group size, wasting compute on easy prompts and under-exploring hard ones. Existing adaptive-budget methods alleviate this inefficiency, yet their stopping rules are heuristic and do not provide a…
  - **Result:** Across six benchmarks spanning mathematics, graduate-level science, and code generation, CGRPO reduces mean training rollouts by 49-70% relative to fixed-budget GRPO while retaining strong fixed-budget accuracy, achieves the strongest pass@1 among evaluated static and dynamic baselines on different datasets, and…
  - **Note:** conformal stopping rules for adaptive rollout budgets, with a finite-sample coverage guarantee. For the conformal-prediction researcher.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Technical:** We propose CGRPO, which replaces the fixed rollout budget of standard GPRO with calibrated conformal thresholds over task-specific nonconformity scores, combining Adaptive Prediction Set (APS)-style calibration for closed-form reasoning, a first-success score for execution-based code, automatic miscoverage selection, and…
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R113` · **[L2RR](https://arxiv.org/abs/2611.00586)** · arXiv 2611.00586 (Nov 2026)
  - **What:** Learns the prompt-sampling distribution from limited feedback to cut rollout cost.
  - **Result:** Qwen2.5-Math-1.5B: 47.7 → 50.3 with rollouts cut 7.6M → 3.0M.
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** Empirical studies on six math reasoning benchmarks and three model scales show that L2RR improves target-domain performance and increases rollout efficiency.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R114` · **[P2T](https://arxiv.org/abs/2610.18704)** · Wu et al., CVPR 2026 · arXiv 2610.18704 (Oct 2026)
  - **What:** attributes a process reward to individual tokens with one gradient pass and no reward-model training. +11.5% on AIME24 (Qwen2.5-Math-7B).
  - **Result:** Our P2T outperforms the outcome reward by +4.9% on MathVista for Qwen2.5-VL-7B-Instruct, and +11.5% on AIME24 for Qwen2.5-Math-7B. The code will be released via https://github.com/stonewst/P2T.
  - **Technical:** In this paper, we propose an extremely efficient, training-free method to extract token-level reward signals directly from an existing deep reward model.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R115` · **[TAPO](https://arxiv.org/abs/2610.13020)** · arXiv 2610.13020 (Oct 2026)
  - **What:** Trajectory-aware ratio plus length-aware dynamic clipping
  - **Result:** Extensive experiments demonstrate that TAPO significantly surpasses existing LLM RL algorithms across eight competition-level benchmarks, achieving up to 48% and 12% improvement over GRPO on mathematical reasoning and algorithmic coding, with substantially enhanced training stability.
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R116` · **[GPPO](https://arxiv.org/abs/2610.13015)** · arXiv 2610.13015 (Oct 2026)
  - **What:** Trust region as a general f-divergence (KL, χ², TV, Hellinger); DAPO and DPPO are special cases
  - **Result:** The best-performing GPPO instantiation surpasses standard GRPO by up to 50% and 14% on math and coding, delivering SOTA performance.
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R117` · **[KLPO](https://arxiv.org/abs/2610.08963)** · Yifan Zhang et al., 6 Oct 2026 · arXiv 2610.08963 (Oct 2026)
  - *On KL-Regularized Policy Optimization*
  - **What:** Asynchronous reinforcement learning (RL) for large language model (LLM) agents trains one policy on trajectories generated by another: rollouts come from stale checkpoints, and the inference engine's probabilities differ from the trainer's even at identical parameters. Standard remedies either clip importance ratios, which biases the update, or, as in GRPO…
  - **Note:** anchors the KL term at the sampler and needs no importance weights. Built for asynchronous agents, so not kept.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Technical:** We propose KL-Regularized Policy Optimization (KLPO), a framework that anchors the KL regularizer at the sampler.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R118` · **[Sampling-SFT](https://arxiv.org/abs/2610.02140)** · arXiv 2610.02140 (Oct 2026)
  - **What:** MCMC resampling of expert traces, then plain SFT
  - **Result:** We find the accuracy on Chemistry drops to 57.33%, which is significantly worse than the other baselines ( 61.8% for vanilla SFT). *(paper text, 2026-12-14; number not found in a table)*
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R119` · **[StepRS-GRPO](https://arxiv.org/abs/2610.00661)** · arXiv 2610.00661 (Oct 2026)
  - *2610.00661*
  - **What:** For diffusion LLMs, varies the risk coefficient of the group-advantage transformation across denoising states; for binary rewards this is a prompt- and state-dependent rescaling of centred advantages.
  - **Result:** Across multiple dLLM backbones and mathematical reasoning benchmarks, StepRS-GRPO improves both pass@1 accuracy and pass@k coverage over centered GRPO, while increasing answer diversity.
  - **Watch:** diffusion LMs only.
  - **Setup:** In our ablation studies, mass-matched controls support the contributions of state allocation and schedule direction, and the gains persist after matching the root mean square (RMS) of the advantages to that of centered GRPO.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R120` · **[CorrGRPO](https://arxiv.org/abs/2609.36820)** · arXiv 2609.36820 (Sep 2026)
  - **What:** Decorrelates per-reward advantages before aggregation.
  - **Result:** 63.38 → 67.61 all-exact on RLLA-4K; +2.7 avg points.
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** We compare CorrGRPO with GRPO and other variants on code generation, tool calling, and agent security, using models ranging from 0.5B to 8B parameters.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R121` · **[ACPO](https://arxiv.org/abs/2609.36816)** · arXiv 2609.36816 (Sep 2026)
  - **What:** Clips ratio × advantage instead of the ratio; equivalent to gradient clipping, with a proof
  - **Result:** Experiments on widely used mathematical reasoning benchmarks show that ACPO consistently outperforms PPO and GRPO in both accuracy and training efficiency, delivering 4-6 percentage points gains on standard math benchmarks, with Qwen3-8B+PPO.
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R122` · **[To Think or Not to Think: Allocating Reasoning Where It Helps](https://arxiv.org/abs/2609.29664)** · arXiv 2609.29664 (Sep 2026)
  - **What:** when to spend reasoning tokens and when not. Background for keeping the writer's thinking off.
  - **Result:** Experiments across multiple reasoning benchmarks show that our method improves Pass@1 by up to 4% while reducing reasoning length by 37%, for higher token efficiency.
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** Motivated by these findings, we propose {CARE}---{C}ontrastive {A}ccuracy {R}eward {E}stimation---which compares the beneficial length adjustment per question from online sampled responses and applies adaptive length rewards within Group Relative Policy Optimization, with no extra…
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R123` · **[DSec](https://arxiv.org/abs/2609.22978)** · Jialiang Huang et al., 19 Sep 2026 · arXiv 2609.22978 (Sep 2026)
  - *DeepSeek Elastic Compute (DSec): A Sandbox Infrastructure for Effective Agentic Training at Scale*
  - **What:** Large-scale agentic training and evaluation with large language models (LLMs) rely on isolated, stateful execution environments in which models inspect repositories, invoke tools, execute commands, and interact with task-specific services. These workloads create sandboxes in large bursts, span heterogeneous functionality and isolation requirements, retain…
  - **Result:** A single production-scale unit of DSec spans around 160 nodes, serving about 3 million sandboxes per day; in production, it supports over 380,000 concurrent sandboxes and sustains over 5,000 sandbox creations per second.
  - **Note:** 19 Sep 2026). Sandbox infrastructure for agentic RL; I read the metadata only.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R124` · **[DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969)** · DeepSeek-AI et al. · arXiv 2609.19969 (Sep 2026)
  - *DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression*
  - **What:** A multimodal MoE with a 552B backbone. A Causal Encoder-Decoder design activates 16B parameters per token in decoding and 8B in prefill.
  - **Result:** Further, through a dedicated deployment optimization known as SWA Bounded Replay, DeepSeek-V4.1-Flash reduces its persistent KV cache footprint (always on SSD or in host memory) to roughly 1/8 of that of DeepSeek-V4-Flash.
  - **Watch:** These are descriptions of infrastructure; I captured no ablations. A 9× token cut on chest X-rays is untested.
  - **Setup:** To address this challenge, we introduce DeepSeek-V4.1-Flash, a multimodal Mixture-of-Experts (MoE) model with 552B backbone parameters and support for contexts of up to one million tokens.
  - **Technical:** To push the limits of KV cache compression, DeepSeek-V4.1-Flash combines cross-layer KV cache reuse in Compressed Sparse Attention 2 (CSA2) with FP4 KV caching.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R125` · **[TIAO](https://arxiv.org/abs/2609.16748)** · Qixiu Li et al., 15 Sep 2026 · arXiv 2609.16748 (Sep 2026)
  - *TIAO: Token Importance-Aware Policy Optimization for Text Summarization*
  - **What:** Text summarization requires models to condense content while preserving key qualities such as consistency and coherence. Large language models (LLMs) have shown strong performance on this task and can be further improved through reinforcement learning (RL).
  - **Result:** Experiments on the real world dataset show that our TIAO achieves highly competitive results, and that a 7B foundation model enhanced by TIAO performs comparably to GPT-4 and GPT-5-nano.
  - **Note:** weights advantages by token importance for summarization, the closest text-generation analogue to reports. Not kept: early work on one dataset.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R126` · **[BPO](https://arxiv.org/abs/2609.15987)** · arXiv 2609.15987 (Sep 2026)
  - **What:** Bellman-form critic-free, trajectory-level: 50.5 avg vs CISPO 47.4
  - **Result:** On Qwen3-30B-A3B-Base, BPO achieves a peak average accuracy of 50.5% across AIME 2024–2026, outperforming GRPO-ClipHigher, GSPO, CISPO, and DPPO by 3.1 – 11.0 percentage points. *(paper text, 2026-12-14; number not found in a table)*
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R127` · **[SA-MRPO](https://arxiv.org/abs/2608.16072)** · arXiv 2608.16072 (Aug 2026)
  - **What:** Standardise each reward, then discount saturated objectives by batch-level headroom.
  - **Result:** On adaptive reasoning it improves accuracy on all five benchmarks, by $3.8%$ on average and up to $9.2 %$ on AMC23, and on coding benchmarks it improves pass rate by up to $2.3%$, while in all settings maintaining the easier objectives near their already satisfied levels.
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** Additional experiments characterize the accompanying reward tradeoffs and sensitivity to corrupted rewards.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R128` · **[u-OPSD](https://arxiv.org/abs/2608.06296)** · arXiv 2608.06296 (Aug 2026)
  - **What:** Majority vote as privileged context, distil on disagreements only
  - **Result:** On five mathematical reasoning benchmarks, i.e., AIME24, AIME25, HMMT25, MATH500, and AMC23, U-OPSD improves over the base model by 8.5% and 10.7% on Qwen3 non-thinking mode at 4B and 8B scales, and outperforms OPSD by 3.2% and 2.3% on average, respectively. In thinking mode, U-OPSD stays on par with OPSD, ahead by…
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R129` · **[Pass@k inversion](https://arxiv.org/abs/2607.20543)** · Todd Zhou et al., 12 Jul 2026 · arXiv 2607.20543 (Jul 2026)
  - *When RLVR Shrinks the Reasoning Boundary: Diagnosing Pass@k Inversion*
  - **What:** Reinforcement learning with verifiable rewards (RLVR) can improve one-sample accuracy while making a model worse under repeated sampling. We study this pass@k inversion: after training, the policy may solve fewer distinct problems than its base model at large $k$.
  - **Result:** Across three training seeds on Omni-MATH-Test, with MATH500 as a secondary high-coverage validation benchmark, PBA improves both {1} and high-budget coverage over matched GRPO. A 3000-prompt regime-controlled diagnostic study is consistent across seeds with the expected signature: ordinary GRPO loses…
  - **Note:** ordinary GRPO loses rare correct trajectories on boundary prompts; Per-Problem Base Anchoring keeps them. Single author.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R130` · **[Canon](https://arxiv.org/abs/2607.13643)** · arXiv 2607.13643 (Jul 2026)
  - **What:** Consensus-anchored self-distillation, no labels
  - **Result:** Experiments on mathematical and scientific reasoning benchmarks show that CANON improves pass@1 by up to 12 points, outperforming label-free reinforcement learning by 6 points at a seventh of its compute and approaching a teacher conditioned on gold solutions; trained on pooled unlabeled data, it transfers to held-out…
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R131` · **[RIPO](https://arxiv.org/abs/2607.10169)** · arXiv 2607.10169 (Jul 2026)
  - **What:** Isometric update on the policy manifold instead of Euclidean clipping
  - **Result:** Extensive experiments demonstrate that RIPO significantly surpasses existing LLM RL algorithms across seven competition-level benchmarks (up to 60% improvement over GRPO on AIME24).
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R132` · **[DSpark](https://arxiv.org/abs/2607.05147)** · Xin Cheng et al., 6 Jul 2026 · arXiv 2607.05147 (Jul 2026)
  - *DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation*
  - **What:** Speculative decoding accelerates Large Language Model (LLM) inference by decoupling draft generation from target verification. While recent parallel drafters efficiently propose long token sequences in a single forward pass, they suffer from rapid acceptance decay due to a lack of inter-token dependencies.
  - **Result:** Compared to the established production baseline (MTP-1), DSpark accelerates per-user generation speeds by 60 to 85 percent at matched throughput levels.
  - **Note:** 6 Jul 2026; DeepSpec, MIT; Qwen3-4B drafter). Semi-autoregressive speculative drafting with confidence-scheduled verification; per-user generation 60–85% faster than MTP-1 at matched throughput in V4 serving (abstract).
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** More importantly, by preventing severe throughput degradation under strict interactivity constraints, it enables performance tiers that were previously unattainable, shifting the Pareto frontier of our serving system.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R133` · **[EAPO](https://arxiv.org/abs/2606.30420)** · Lu et al., 2026-06-29 · arXiv 2606.30420 (Jun 2026)
  - **What:** injects actions from an earlier RL-trained policy at critical rollout points. Gains over RLVR baselines with Qwen-2.5-Math-7B and Qwen-3-8B.
  - **Result:** Experiments on using Qwen-2.5-math 7b and Qwen-3-8B on five different benchmarks demonstrate that EAPO consistently improves reasoning performance over state-of-the-art RLVR methods.
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R134` · **[RL survey](https://arxiv.org/abs/2606.21943)** · Zhao Yang et al., 20 Jun 2026 · arXiv 2606.21943 (Jun 2026)
  - *Modularized Reinforcement Learning on LLMs: From MDP Creation to Exploration and Learning*
  - **What:** A survey that breaks any LLM RL pipeline into three stages (how the MDP is made, how exploration works, how learning is done) and uses that split to explain why PPO and GRPO dominate and what else exists.
  - **Watch:** Was carded as a paper about data scarcity, with the title wrong and the What line empty. It is a survey: use it as an index, not as evidence.
  - **Use:** Pick the exploration term for E26 from its table instead of from memory.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*
- `R135` · **[DeepSeek-V4](https://arxiv.org/abs/2606.19348)** · DeepSeek-AI et al. · arXiv 2606.19348 (Jun 2026)
  - *DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence*
  - **What:** The architecture mixes Compressed Sparse Attention with Heavily Compressed Attention, uses mHC residuals and the Muon optimiser, and supports a 1M-token context (abstract). In post-training:
  - **Result:** V4-Pro → 1.6T total / 49B active; V4-Flash → 284B / 13B; pre-training → >32T tokens; at 1M context, V4-Pro needs 27% of the single-token FLOPs and 10% of the KV cache of V3.2 (abstract). I captured no ablation numbers for OPD or the GRM.
  - **Watch:** OPD is close to an SFT/distillation objective, which other researchers cover; it is listed here only as DeepSeek's merge step.
  - **Setup:** We present a preview version of DeepSeek-V4 series, including two strong Mixture-of-Experts (MoE) language models -- DeepSeek-V4-Pro with 1.6T parameters (49B activated) and DeepSeek-V4-Flash with 284B parameters (13B activated) -- both supporting a context length of one million tokens.
  - **Technical:** DeepSeek-V4 series incorporate several key upgrades in architecture and optimization: (1) a hybrid attention architecture that combines Compressed Sparse Attention (CSA) and Heavily Compressed Attention (HCA) to improve long-context efficiency; (2) Manifold-Constrained Hyper-Connections (mHC) that enhance conventional residual…
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R136` · **[Overtraining lens](https://arxiv.org/abs/2606.15455)** · Suqin Yuan et al., 13 Jun 2026 · arXiv 2606.15455 (Jun 2026)
  - *Understanding Diversity Collapse in RLVR via the Lens of Overtraining*
  - **What:** Reinforcement learning with verifiable rewards (RLVR) has become a key approach for enhancing the reasoning abilities of large language models. However, RLVR often suffers from {diversity collapse}: Pass@$1$ improves while high-$k$ Pass@$k$ degrades, which is viewed as a narrowing of the model's reasoning boundary.
  - **Result:** We formalize this diversity collapse through the lens of {overtraining}: once a problem's contribution to the reference metric has effectively saturated, further updates no longer expand what the model can solve but still concentrate probability mass on the trajectories favored by on-policy sampling.
  - **Note:** restricting updates to problems with zero observed successes lifts Pass@256 above the base model; proposes Bayesian Boundary Gating.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R137` · **[OWPO](https://arxiv.org/abs/2605.22156)** · Yang et al., PMLR v306, 2026. · arXiv 2605.22156 (May 2026)
  - *One-Way Policy Optimization for Self-Evolving LLMs*
  - **What:** Decouples optimisation direction (set by the verifier) from magnitude (set by the reference policy): accelerates alignment where the policy lags the reference, locks gains where it leads. Iterative reference updates create a "ratchet effect".
  - **Watch:** brand-new, text-only, no replication yet.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*
- `R138` · **[RDPO](https://arxiv.org/abs/2605.13641)** · arXiv 2605.13641 (May 2026)
  - **What:** Magnitude-aware quantile normalisation plus Mahalanobis whitening per reward subspace, for binary/fractional/continuous rewards.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*
- `R139` · **[Verifiable Process Rewards for Agentic Reasoning](https://arxiv.org/abs/2605.10325)** · Huining Yuan et al., 11 May 2026 · arXiv 2605.10325 (May 2026)
  - *Verifiable Process Rewards for Agentic Reasoning*
  - **What:** Reinforcement learning from verifiable rewards (RLVR) has improved the reasoning capabilities of large language models (LLMs), yet existing approaches predominantly rely on sparse outcome-level feedback, posing a substantial credit-assignment challenge in long-horizon agentic tasks. In this work, we study structured agentic reasoning problems that admit…
  - **Result:** Empirically, VPR-trained Qwen3-4B outperforms outcome-reward GRPO and VinePPO across all three training environments. To further assess its applicability to more general agentic tool-use settings, we apply VPR-style action-level supervision to $τ^2$-bench using an expert LLM as a reference policy and observe improved…
  - **Note:** `SC-GRPO` (2606.18810), `SMOPD` (2608.03092), `Self-Credit` (2610.28388),
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Technical:** We propose Verifiable Process Rewards (VPR), a training framework that repurposes such task oracles as action-level process verifiers, providing dense rewards for intermediate actions and enabling fine-grained credit assignment.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R140` · **[Perceval](https://arxiv.org/abs/2604.24583)** · arXiv 2604.24583 (Apr 2026)
  - **What:** a perception-centred process reward model with token-level error grounding.
  - **Result:** For test-time scaling, it also demonstrates consistent performance gains over other strategies, such as major voting.
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R141` · **[Replay study](https://arxiv.org/abs/2604.08706)** · arXiv 2604.08706 (Apr 2026)
  - **What:** Systematic study of replay buffers: staleness–variance vs diversity vs generation cost.
  - **Result:** A good buffer saves up to 40% of the compute to a given accuracy.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R142` · **[RL over a controlled vocabulary](https://arxiv.org/abs/2603.11938)** · Chantal Pellegrini et al., 12 Mar 2026 · arXiv 2603.11938 (Mar 2026)
  - *Prototype-Based Knowledge Guidance for Fine-Grained Structured Radiology Reporting*
  - **What:** Structured radiology reporting promises faster, more consistent communication than free text, but automation remains difficult as models must make many fine-grained, discrete decisions about rare findings and attributes from limited structured supervision. In contrast, free-text reports are produced at scale in routine care and implicitly encode…
  - **Note:** Rad-ReStruct F1 34.4). RadHiera (2511.10065) constrains label *sets* but still writes free text.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Technical:** Using this knowledge base, ProtoSR is trained to retrieve prototypes relevant for the current image-question pair and augment the model predictions through a prototype-conditioned residual, providing a data-driven second opinion that selectively corrects predictions.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R143` · **[GR³](https://arxiv.org/abs/2603.10535)** · arXiv 2603.10535 (Mar 2026)
  - **What:** Multiplicative group-relative reward rescaling with advantage-aware calibration against length inflation.
  - **Result:** 7B: 39.4 → 46.9 while tokens fall 14,032 → 8,582.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R144` · **[VCPO](https://arxiv.org/abs/2602.17616)** · arXiv 2602.17616 (Feb 2026)
  - **What:** Variance-controlled policy optimisation: LR scales with effective sample size, plus a closed-form minimum-variance baseline for off-policy data.
  - **Result:** Stable at 128 off-policy steps; matches synchronous accuracy 2.5× faster.
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R145` · **[LACONIC](https://arxiv.org/abs/2602.14468)** · arXiv 2602.14468 (Feb 2026)
  - **What:** Length-aware constrained RL: a length cost whose scale is a dual variable adapted online, with a guarantee.
  - **Result:** 50.28 vs 51.06 pass@1 at −52% length; −71% on another model.
  - **Setup:** To balance brevity and task performance, the cost scale is adaptively adjusted throughout training.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R146` · **[iGRPO](https://arxiv.org/abs/2602.09000)** · arXiv 2602.09000 (Feb 2026)
  - **What:** GRPO with the model's own drafts as self-feedback. Maths benchmarks only.
  - **Result:** Moreover, applying iGRPO to OpenReasoning-Nemotron-7B trained on AceReason-Math achieves new state-of-the-art results of 85.62% and 79.64% on AIME24 and AIME25, respectively.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R147` · **[DPPO](https://arxiv.org/abs/2602.04879)** · arXiv 2602.04879 (Feb 2026)
  - **What:** Total-variation trust ball with a sequence-level divergence estimate; SOTA AlpacaEval 2.0
  - **Result:** Specifically, DPPO optimizes rewards at a significantly faster speed than the GRPO-ClipHigher baseline and achieves better converged performance, providing empirical validation for the motivations discussed in Section 4.2. *(paper text, 2026-12-14; number not found in a table)*
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R148` · **[GBMPO](https://arxiv.org/abs/2602.04380)** · arXiv 2602.04380 (Feb 2026)
  - **What:** Bregman mirror maps instead of KL: GSM8K 86.7 vs 81.2 for Dr. GRPO, with 36% shorter responses
  - **Result:** We introduce Group-Based Mirror Policy Optimization (GBMPO), a framework that extends group-based policy optimization to flexible Bregman divergences, including hand-designed alternatives (L2 in probability space) and learned neural mirror maps. On GSM8K mathematical reasoning, hand-designed ProbL2-GRPO achieves 86.7%…
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R149` · **[TinyLoRA](https://arxiv.org/abs/2602.04118)** · arXiv 2602.04118 (Feb 2026)
  - **What:** LoRA below rank 1, down to a single trained parameter, for GRPO.
  - **Result:** Qwen2.5-7B GSM8K 76 → 95 training 10k params.
  - **Setup:** Within our new parameterization, we are able to train the 8B parameter size of Qwen2.5 to 91% accuracy on GSM8K with only 13 trained parameters in bf16 (26 total bytes).
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R150` · **[SDPO](https://arxiv.org/abs/2601.20802)** · Hübotter et al., PMLR v306, 2026 ("Reinforcement Learning via Self-Distillation"). · arXiv 2601.20802 (Jan 2026)
  - *Reinforcement Learning via Self-Distillation*
  - **What:** Treats the current model conditioned on tokenised feedback as a self-teacher and distils its feedback-informed next-token predictions back into the policy, converting feedback into a dense signal with no external teacher or reward model.
  - **Result:** Improves sample efficiency and final accuracy over strong RLVR baselines on scientific reasoning, tool use and LiveCodeBench v6. (Size/cost: one extra conditioned forward pass per rollout.)
  - **Watch:** needs feedback text; the mechanism overlaps with R12 and S4 — pick one.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R151` · **[DeepSeek-OCR 2](https://arxiv.org/abs/2601.20552)** · Haoran Wei et al., 28 Jan 2026 · arXiv 2601.20552 (Jan 2026)
  - *DeepSeek-OCR 2: Visual Causal Flow*
  - **What:** We present DeepSeek-OCR 2 to investigate the feasibility of a novel encoder-DeepEncoder V2-capable of dynamically reordering visual tokens upon image semantics. Conventional vision-language models (VLMs) invariably process visual tokens in a rigid raster-scan order (top-left to bottom-right) with fixed positional encoding when fed into LLMs.
  - **Result:** Inspired by this cognitive mechanism, DeepEncoder V2 is designed to endow the encoder with causal reasoning capabilities, enabling it to intelligently reorder visual tokens prior to LLM-based content interpretation. This work explores a novel paradigm: whether 2D image understanding can be effectively achieved through…
  - **Note:** 28 Jan 2026; code, Apache-2.0). The new encoder swaps CLIP for Qwen2-0.5B with causal queries that reorder visual tokens.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** Particularly for images with complex layouts, human vision exhibits causally-informed sequential processing.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R152` · **[OPSD](https://arxiv.org/abs/2601.18734)** · arXiv 2601.18734 (Jan 2026)
  - **What:** Per-token KL to the same model conditioned on a verified trace
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*
- `R153` · **[Engram](https://arxiv.org/abs/2601.07372)** · Xin Cheng et al., 12 Jan 2026 · arXiv 2601.07372 (Jan 2026)
  - *Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models*
  - **What:** While Mixture-of-Experts (MoE) scales capacity via conditional computation, Transformers lack a native primitive for knowledge lookup, forcing them to inefficiently simulate retrieval through computation. To address this, we introduce conditional memory as a complementary sparsity axis, instantiated via Engram, a module that modernizes classic $N$-gram…
  - **Result:** Guided by this law, we scale Engram to 27B parameters, achieving superior performance over a strictly iso-parameter and iso-FLOPs MoE baseline. Most notably, while the memory module is expected to aid knowledge retrieval (e.g., MMLU +3.4; CMMLU +4.0), we observe even larger gains in general reasoning (e.g., BBH +5.0…
  - **Note:** v2 12 Jul 2026; code, Apache-2.0). A hashed N-gram lookup memory with context-aware gating.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R154` · **[mHC](https://arxiv.org/abs/2512.24880)** · Zhenda Xie et al., 31 Dec 2025 · arXiv 2512.24880 (Dec 2025)
  - *mHC: Manifold-Constrained Hyper-Connections*
  - **What:** Recently, studies exemplified by Hyper-Connections (HC) have extended the ubiquitous residual connection paradigm established over the past decade by expanding the residual stream width and diversifying connectivity patterns. While yielding substantial performance gains, this diversification fundamentally compromises the identity mapping property intrinsic…
  - **Note:** 31 Dec 2025). Sinkhorn-Knopp projects the residual mixing matrices onto doubly stochastic matrices; 6.7% extra time at n = 4; ahead of the baseline on most of 8 benchmarks at 27B (Table 4 caption); used in V4/V4.1.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 15: rebuilt from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R155` · **[GRPO stabilisers](https://arxiv.org/abs/2512.02556)** · DeepSeek-AI et al. · arXiv 2512.02556 (Dec 2025)
  - *DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*
  - **What:** Four GRPO fixes: an unbiased KL estimate, clip-higher, Keep Routing (a MoE expert keeps the routing it had in the sampling pass) and Keep Sampling Mask (a masked token stays masked in the loss). All four target the long-sequence and MoE case rather than the algorithm's bias.
  - **Result:** post-training budget → >10% of the pre-training cost (§1) · agentic task synthesis → >1,800 environments, 85,000 prompts (§1) · §3.1 gives no ablation numbers for the four fixes.
  - **Watch:** The evidence is descriptive and comes from a 685B MoE at very long lengths. On a dense 4B with one on-policy update per batch, the masking and Keep Routing may have no effect.
  - **Technical:** The key technical breakthroughs of DeepSeek-V3.2 are as follows: (1) DeepSeek Sparse Attention (DSA): We introduce DSA, an efficient attention mechanism that substantially reduces computational complexity while preserving model performance in long-context scenarios. (2) Scalable Reinforcement Learning Framework: By implementing…
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R156` · **[Variance-aware baselines](https://arxiv.org/abs/2511.23310)** · arXiv 2511.23310 (Nov 2025)
  - **What:** Theory of baseline choice under a KL term, plus an SNR-driven adaptive learning rate.
  - **Result:** The learning-rate rule can also be naturally integrated with existing policy optimization methods to yield further gains, while combining it with the variance-optimal baseline gives the full Optimal Baseline and Learning-Rate Policy Optimization (OBLR-PO) method and achieves the strongest overall performance.
  - **Setup:** Experiments on Qwen3-4B-Base show that each component independently improves policy-optimization performance.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R157` · **[Self-verification](https://arxiv.org/abs/2511.22570)** · Shao et al., technical report (arXiv), 2025 · arXiv 2511.22570 (Nov 2025)
  - *DeepSeekMath-V2: Towards Self-Verifiable Mathematical Reasoning*
  - **What:** A verifier is trained with GRPO to list the issues in a proof and then score it 1, 0.5 or 0 against rubrics, matching expert scores (§2.1.1). A verifier can earn full reward with the right score while inventing issues.
  - **Result:** verifier analyses on the validation split → meta-verifier quality score = 0.85 → 0.96, with unchanged score accuracy (§2.1.2) · Putnam 2024 → 118/120 (abstract) · IMO 2025 → P1–P5 solved, 83.3% of points; CMO 2024 → 73.8% (§3.3.3, high-compute search table).
  - **Watch:** Their models are 685B and trained on expert-labelled proofs. Ours would be ≤4B and trained on automatic labels, so the verifier is weaker and easier to game (see J3, R1 Suppl. B.5).
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R158` · **[Qwen's later SAPO](https://arxiv.org/abs/2511.20347)** · Chang Gao et al., 25 Nov 2025 · arXiv 2511.20347 (Nov 2025)
  - *Soft Adaptive Policy Optimization*
  - **What:** Reinforcement learning (RL) plays an increasingly important role in enhancing the reasoning capabilities of large language models (LLMs), yet stable and performant policy optimization remains challenging. Token-level importance ratios often exhibit high variance-a phenomenon exacerbated in Mixture-of-Experts models-leading to unstable updates.
  - **Result:** Empirical results on mathematical reasoning benchmarks indicate that SAPO exhibits improved training stability and higher Pass@1 performance under comparable training budgets. Moreover, we employ SAPO to train the Qwen3-VL model series, demonstrating that SAPO yields consistent performance gains across diverse tasks…
  - **Note:** replaces GSPO's hard clip with a soft gate.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R159` · **[CuMa](https://arxiv.org/abs/2511.04902)** · arXiv 2511.04902 (Nov 2025)
  - **What:** Label-free RL for weak small models: difficulty-binned curriculum + majority-vote masking.
  - **Result:** Qwen2.5-0.5B Math500 23.4 → 32.8; TTRL collapses to 0.0 at 0.5B.
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** In this work, we systematically investigate the performance of label-free RL methods across different model sizes and reasoning strengths, from 0.5B to 7B parameters.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R160` · **[FP16 vs BF16](https://arxiv.org/abs/2510.26788)** · Penghui Qi et al., 30 Oct 2025 · arXiv 2510.26788 (Oct 2025)
  - *Defeating the Training-Inference Mismatch via FP16*
  - **What:** Reinforcement learning (RL) fine-tuning of large language models (LLMs) often suffers from instability due to the numerical mismatch between the training and inference policies. While prior work has attempted to mitigate this issue through algorithmic corrections or engineering alignments, we show that its root cause lies in the floating point precision…
  - **Result:** The widely adopted BF16, despite its large dynamic range, introduces large rounding errors that breaks the consistency between training and inference.
  - **Note:** BF16 rounding breaks the consistency between training and inference, and switching to FP16 removes the mismatch. Cheap to try, but a single study.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R161` · **[Ring-1T](https://arxiv.org/abs/2510.18855)** ·  Ling Team et al., 21 Oct 2025 · arXiv 2510.18855 (Oct 2025)
  - *Every Step Evolves: Scaling Reinforcement Learning for Trillion-Scale Thinking Model*
  - **What:** We present Ring-1T, the first open-source, state-of-the-art thinking model with a trillion-scale parameter. It features 1 trillion total parameters and activates approximately 50 billion per token.
  - **Result:** To address these, we pioneer three interconnected innovations: (1) IcePop stabilizes RL training via token-level discrepancy masking and clipping, resolving instability from training-inference mismatches; (2) C3PO++ improves resource utilization for long rollouts under a token budget by dynamically partitioning them…
  - **Note:** the source of masked importance sampling (MIS), which is in 6 frameworks (C9). Not kept: trillion-parameter scale.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 15: rebuilt from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R162` · **[Visual-token compression](https://arxiv.org/abs/2510.18234)** · Wei et al., technical report (arXiv), 2025 · arXiv 2510.18234 (Oct 2025)
  - *DeepSeek-OCR: Contexts Optical Compression*
  - **What:** It measures how many text tokens can be decoded from a given number of vision tokens. The encoder, DeepEncoder (≈380M), chains SAM-base (80M, window attention) → a 16× convolutional compressor → CLIP-large (300M, global attention), so a high-resolution page yields few tokens.
  - **Result:** Experiments show that when the number of text tokens is within 10 times that of vision tokens (i.e., a compression ratio &lt; 10x), the model can achieve decoding (OCR) precision of 97%.
  - **Watch:** Reading printed text is not the same as spotting subtle findings; small nodules, lines and tubes may be lost under heavy compression.
  - **Setup:** In production, DeepSeek-OCR can generate training data for LLMs/VLMs at a scale of 200k+ pages per day (a single A100-40G).
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R163` · **[ScaleRL](https://arxiv.org/abs/2510.13786)** · Khatri et al., ICLR 2026 · arXiv 2510.13786 (Oct 2025)
  - *The Art of Scaling Reinforcement Learning Compute for LLMs*
  - **What:** A study of more than 400,000 GPU-hours that fits sigmoidal compute–performance curves to RL runs. It ablates loss type, logit precision, loss aggregation, advantage normalisation, filtering, curriculum and the asynchronous off-policy setup, and finds that most of these choices change compute efficiency rather than the …
  - **Result:** Combining these insights, we propose a best-practice recipe, ScaleRL, and demonstrate its effectiveness by successfully scaling and predicting validation performance on a single RL run scaled up to 100,000 GPU-hours.
  - **Watch:** The rewards are verifiable math and code, at 8B and above. The conclusions about the ceiling may not carry over to a 1–4B report generator trained on dense similarity rewards.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R164` · **[R3](https://arxiv.org/abs/2510.11370)** · Wenhan Ma et al., 13 Oct 2025 · arXiv 2510.11370 (Oct 2025)
  - *Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers*
  - **What:** Reinforcement learning (RL) has emerged as a crucial approach for enhancing the capabilities of large language models. However, in Mixture-of-Experts (MoE) models, the routing mechanism often introduces instability, even leading to catastrophic RL training collapse.
  - **Result:** However, combining R3 with TIS does not yield clear gains and may even degrade performance; for instance, in the single mini-step on SFT model, TIS+R3 scores 1.69 points lower than R3 alone. *(paper text, 2026-12-14; number not found in a table)*
  - **Note:** R3 (ICML 2026) reports beating GSPO on MoE stability.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - *Round 15: rebuilt from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R165` · **[SFPO](https://arxiv.org/abs/2510.04072)** · arXiv 2510.04072 (Oct 2025)
  - **What:** GRPO with a reposition-before-update step. Maths benchmarks only.
  - **Result:** Specifically, it outperforms GRPO by up to 2.80 points in average on math reasoning benchmarks. It also achieves up to 4.93{} fewer rollouts and an up to 4.19{} reduction in wall-clock time to match GRPO's best accuracy.
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R166` · **["Group-Relative REINFORCE Is Secretly an Off-Policy Algorithm"](https://arxiv.org/abs/2509.24203)** · Chaorui Yao et al., 29 Sep 2025 · arXiv 2509.24203 (Sep 2025)
  - *Group-Relative REINFORCE Is Secretly an Off-Policy Algorithm: Demystifying Some Myths About GRPO and Its Friends*
  - **What:** Off-policy reinforcement learning (RL) for large language models (LLMs) is attracting growing interest, driven by practical constraints in real-world applications, the complexity of LLM-RL infrastructure, and the need for further innovations of RL methodologies. While classic REINFORCE and its modern variants like Group Relative Policy Optimization (GRPO)…
  - **Note:** derives a native off-policy reading of group-relative REINFORCE, with two principles: regularise the updates and shape the data distribution. Theory; relevant if we reuse old samples.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** Our findings lead to actionable insights that are validated with extensive empirical studies, and open up new opportunities for principled algorithm design in off-policy RL for LLMs.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R167` · **[Clip Your Sequences Fairly: Enforcing Length Fairness for…](https://arxiv.org/abs/2509.09177)** · Hanyi Mao et al., 11 Sep 2025 · arXiv 2509.09177 (Sep 2025)
  - *Clip Your Sequences Fairly: Enforcing Length Fairness for Sequence-Level RL*
  - **What:** We propose FSPO (Fair Sequence Policy Optimization), a sequence-level reinforcement learning method for LLMs that enforces length-fair clipping on the importance-sampling (IS) weight. We study RL methods with sequence-level IS and identify a mismatch when PPO/GRPO-style clipping is transplanted to sequences: a fixed clip range systematically reweights short…
  - **Result:** Empirically, FSPO flattens clip rates across length bins, stabilizes training, and outperforms baselines across model sizes and evaluation datasets, with the largest gains on the Qwen3-8B-Base model.
  - **Note:** `VPR` (2605.10325), `SC-GRPO` (2606.18810), `SMOPD` (2608.03092), `Self-Credit` (2610.28388),
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 15: rebuilt from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R168` · **[Towards High Data Efficiency in Reinforcement Learning with Verifiable Reward](https://arxiv.org/abs/2509.01321)** · Xinyu Tang et al., 1 Sep 2025 · arXiv 2509.01321 (Sep 2025)
  - *Towards High Data Efficiency in Reinforcement Learning with Verifiable Reward*
  - **What:** Recent advances in large reasoning models have leveraged reinforcement learning with verifiable rewards (RLVR) to improve reasoning capabilities. However, scaling these methods typically requires extensive rollout computation and large datasets, leading to high training costs and low data efficiency.
  - **Result:** Notably, using only 20% of the training data, our approach achieves a 1.85 times speed-up on AIME24 and a 1.66 times speed-up on AIME25 compared to GRPO trained on the full dataset.
  - **Note:** Towards High Data Efficiency in Reinforcement Learning with Verifiable Reward
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - **Technical:** To mitigate this issue, we propose DEPO, a Data-Efficient Policy Optimization pipeline that combines optimized strategies for both offline and online data selection.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R169` · **[ReST-RL](https://arxiv.org/abs/2508.19576)** · arXiv 2508.19576 (Aug 2025)
  - **What:** ReST-EM / expert iteration as a baseline for GRPO and DAPO
  - **Result:** Then, we further introduce a decoding optimization method, VM-MCTS, which trains a Value Model (VM) from self-collected Monte-Carlo Tree Search (MCTS) targets and deploys it through an adapted MCTS algorithm to provide precise process signals and verification scores, further enhancing reasoning accuracy.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R170` · **["Tricks or Traps?"](https://arxiv.org/abs/2508.08221)** · Zihe Liu et al., 11 Aug 2025 · arXiv 2508.08221 (Aug 2025)
  - *Part I: Tricks or Traps? A Deep Dive into RL for LLM Reasoning*
  - **What:** Reinforcement learning for LLM reasoning has rapidly emerged as a prominent research area, marked by a significant surge in related studies on both algorithmic innovations and practical applications. Despite this progress, several critical challenges remain, including the absence of standardized guidelines for employing RL techniques and a fragmented…
  - **Result:** The results demonstrate that our simple combination consistently improves performance, surpassing strategies like GRPO and DAPO.
  - **Note:** "a minimalist combination of two techniques" with the vanilla PPO loss beats GRPO and DAPO. Which two techniques was n/c.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R171` · **[GMPO](https://arxiv.org/abs/2507.20673)** · Yuzhong Zhao et al., 28 Jul 2025 · arXiv 2507.20673 (Jul 2025)
  - *Geometric-Mean Policy Optimization*
  - **What:** Group Relative Policy Optimization (GRPO) has significantly enhanced the reasoning capability of large language models by optimizing the arithmetic mean of token-level rewards. Unfortunately, GRPO is observed to suffer from unstable policy updates when facing tokens with outlier importance-weighted rewards, which manifest as extreme importance sampling…
  - **Result:** Experiments on multiple mathematical reasoning benchmarks show that GMPO-7B improves the average Pass@1 of GRPO by up to 4.1%, outperforming many state-of-the-art approaches.
  - **Note:** No | n/c | token clip; the geometric mean keeps ratios in "a more stable range" | token (geometric mean) | policy (+ reference) | instability from outlier ratios; custom code
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Technical:** In this study, we propose Geometric-Mean Policy Optimization (GMPO), with the aim to improve the stability of GRPO through suppressing token reward outliers.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R172` · **[GSPO](https://arxiv.org/abs/2507.18071)** · Zheng et al. (Qwen), preprint, 2025 · arXiv 2507.18071 (Jul 2025)
  - *Group Sequence Policy Optimization*
  - **What:** Replaces GRPO's per-token importance ratios with one sequence-likelihood ratio per response, and does "sequence-level clipping, rewarding, and optimization" (abstract). The ratio is length-normalised "to reduce the variance" (Sec. 4).
  - **Result:** The fraction of clipped tokens differs by "two orders of magnitude" between GSPO and GRPO (GSPO clips more), yet GSPO trains more efficiently (Sec. 5, Fig. 2). Results are curves only. The abstract credits GSPO for the gains in Qwen3.
  - **Watch:** The MoE claim is contested:
  - **Setup:** These merits of GSPO have contributed to the remarkable improvements in the latest Qwen3 models.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R173` · **["The Invisible Leash"](https://arxiv.org/abs/2507.14843)** · Fang Wu et al., 20 Jul 2025 · arXiv 2507.14843 (Jul 2025)
  - *The Invisible Leash: Why RLVR May or May Not Escape Its Origin*
  - **What:** Recent advances highlight Reinforcement Learning with Verifiable Rewards (RLVR) as a promising approach to enhancing LLM capabilities. However, it remains unclear whether the current practice of RLVR truly expands models' reasoning boundary or mainly amplifies high-reward outputs that base models already know.
  - **Result:** These losses occur alongside gains in {pass@1}.
  - **Note:** in their framework, which tracks which questions keep a verified solution, "the shrinkage of observed support outweighs its expansion".
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - **Technical:** We introduce empirical support dynamics, a framework that quantifies how RLVR preserves, expands, and shrinks access to verified solutions.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R174` · **[MGPO ablation](https://arxiv.org/abs/2507.05920)** · arXiv 2507.05920 (Jul 2025)
  - **What:** Compares SFT with GRPO on vision-centric VLM tasks, and tests how much of the gain needs grounding: MGPO runs multi-turn grounding-based policy optimisation, so the model learns to pick the key image regions before it answers.
  - **Result:** Extensive experiments demonstrate that, when trained on standard visual-question-short answering data without grounding annotations, MGPO effectively elicits stronger grounding capabilities compared to GRPO, leading to 5.4% improvement on in-distribution MME-Realworld and 5.2% improvement on the challenging…
  - **Technical:** Compared to supervised fine-tuning (SFT), which requires costly additional grounding annotations, our approach highlights that LMMs can emerge robust grounding abilities during the RL training process, leveraging only a binary reward function derived from the correctness of the final answer.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R175` · **[CISPO](https://arxiv.org/abs/2506.13585)** ·  MiniMax et al., 16 Jun 2025 · arXiv 2506.13585 (Jun 2025)
  - *MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention*
  - **What:** We introduce MiniMax-M1, the world's first open-weight, large-scale hybrid-attention reasoning model. MiniMax-M1 is powered by a hybrid Mixture-of-Experts (MoE) architecture combined with a lightning attention mechanism.
  - **Result:** The model is developed based on our previous MiniMax-Text-01 model, which contains a total of 456 billion parameters with 45.9 billion parameters activated per token. The M1 model natively supports a context length of 1 million tokens, 8x the context size of DeepSeek R1.
  - **Note:** "There is no KL penalty term in CISPO" | clips the IS weights; every token keeps its gradient | token | policy only | robust default; ScaleRL's choice
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** We release two versions of MiniMax-M1 models with 40K and 80K thinking budgets respectively, where the 40K model represents an intermediate phase of the 80K training.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R176` · **["Beyond the 80/20 Rule"](https://arxiv.org/abs/2506.01939)** · Shenzhi Wang et al., 2 Jun 2025 · arXiv 2506.01939 (Jun 2025)
  - *Beyond the 80/20 Rule: High-Entropy Minority Tokens Drive Effective Reinforcement Learning for LLM Reasoning*
  - **What:** Reinforcement Learning with Verifiable Rewards (RLVR) has emerged as a powerful approach to enhancing the reasoning capabilities of Large Language Models (LLMs), while its mechanisms are not yet well understood. In this work, we undertake a pioneering exploration of RLVR through the novel perspective of token entropy patterns, comprehensively analyzing how…
  - **Result:** We ultimately improve RLVR by restricting policy gradient updates to forking tokens and uncover a finding even beyond the 80/20 rule: utilizing only 20% of the tokens while maintaining performance comparable to full-gradient updates on the Qwen3-8B base model and significantly surpassing full-gradient updates on the…
  - **Note:** updating only the 20% of tokens with the highest entropy matches full updates on Qwen3-8B and beats them on Qwen3-32B (+11.04 AIME'25, +7.71 AIME'24). Not kept: the gain grows with model size, so little is expected at our scale.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R177` · **[NSR](https://arxiv.org/abs/2506.01347)** · Xinyu Zhu et al., 2 Jun 2025 · arXiv 2506.01347 (Jun 2025)
  - *The Surprising Effectiveness of Negative Reinforcement in LLM Reasoning*
  - **What:** Reinforcement learning with verifiable rewards (RLVR) is a promising approach for training language models (LMs) on reasoning tasks that elicit emergent long chains of thought (CoTs). Unlike supervised learning, it updates the model using both correct and incorrect samples via policy gradients.
  - **Result:** We train Qwen2.5-Math-7B, Qwen3-4B and Llama-3.1-8B-Instruct on a mathematical reasoning dataset and uncover a surprising result: training with only negative samples -- without reinforcing correct responses -- can be highly effective: it consistently improves performance over the base model across the entire Pass@$k$…
  - **Note:** training only on negative samples improves the whole pass@k spectrum up to k = 256, while positive-only training improves pass@1 but hurts high k.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R178` · **[ProRL](https://arxiv.org/abs/2505.24864)** · Mingjie Liu et al., 30 May 2025 · arXiv 2505.24864 (May 2025)
  - *ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models*
  - **What:** Recent advances in reasoning-centric language models have highlighted reinforcement learning (RL) as a promising method for aligning models with verifiable rewards. However, it remains contentious whether RL truly expands a model's reasoning capabilities or merely amplifies high-reward outputs already latent in the base model's distribution, and whether…
  - **Result:** We release model weights to support further research: https://huggingface.co/nvidia/Nemotron-Research-Reasoning-Qwen-1.5B
  - **Note:** prolonged RL with KL control and reference resets "consistently outperform[s] base models across a wide range of pass@k". The main counterpoint to C7.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R179` · **[Entropy Mechanism](https://arxiv.org/abs/2505.22617)** · Ganqu Cui et al., 28 May 2025 · arXiv 2505.22617 (May 2025)
  - *The Entropy Mechanism of Reinforcement Learning for Reasoning Language Models*
  - **What:** This paper aims to overcome a major obstacle in scaling RL for reasoning with LLMs, namely the collapse of policy entropy. Such phenomenon is consistently observed across vast RL runs without entropy intervention, where the policy entropy dropped sharply at the early training stage, this diminished exploratory ability is always accompanied with the…
  - **Note:** fits R = −a·e^H + b, i.e. performance is bought by spending entropy; proposes Clip-Cov and KL-Cov. **In v2 since 2026-12-15: E60** (the notebook's `clipcov` variant detaches the top 2% of tokens by covariance; the paper detaches a random draw inside a covariance band, a share far too small for our ~1k-token batches).
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R180` · **[DeepSeek-Prover-V2](https://arxiv.org/abs/2504.21801)** · Z. Z. Ren et al., 30 Apr 2025 · arXiv 2504.21801 (Apr 2025)
  - *DeepSeek-Prover-V2: Advancing Formal Mathematical Reasoning via Reinforcement Learning for Subgoal Decomposition*
  - **What:** We introduce DeepSeek-Prover-V2, an open-source large language model designed for formal theorem proving in Lean 4, with initialization data collected through a recursive theorem proving pipeline powered by DeepSeek-V3. The cold-start training procedure begins by prompting DeepSeek-V3 to decompose complex problems into a series of subgoals.
  - **Result:** The proofs of resolved subgoals are synthesized into a chain-of-thought process, combined with DeepSeek-V3's step-by-step reasoning, to create an initial cold start for reinforcement learning. The resulting model, DeepSeek-Prover-V2-671B, achieves state-of-the-art performance in neural theorem proving, reaching 88.9%…
  - **Note:** . Subgoal-decomposition cold start plus RL for Lean 4; MiniF2F-test 88.9%, PutnamBench 49/658 (abstract).
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 15: rebuilt from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R181` · **[S-GRPO / T-SPMO](https://arxiv.org/abs/2504.20834)** · arXiv 2504.20834 (Apr 2025)
  - **What:** Critic-free RL on a small, informative subset of output tokens, for LoRA-only memory budgets.
  - **Result:** Qwen2-1.5B SVAMP 46 → >70; full-token GRPO under LoRA failed to beat base.
  - **Setup:** Applied to Qwen2-1.5B, our methods raise accuracy on the SVAMP benchmark from 46% to over 70% and show strong performance on multi-digit multiplication.
  - **Technical:** We propose reinforcement learning (RL) strategies tailored for reasoning in large language models (LLMs) under strict memory and compute limits, with a particular focus on compatibility with LoRA fine-tuning.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R182` · **[1-shot RLVR](https://arxiv.org/abs/2504.20571)** · Yiping Wang et al., 29 Apr 2025 · arXiv 2504.20571 (Apr 2025)
  - *Reinforcement Learning for Reasoning in Large Language Models with One Training Example*
  - **What:** We show that reinforcement learning with verifiable reward using one training example (1-shot RLVR) is effective in incentivizing the math reasoning capabilities of large language models (LLMs). Applying RLVR to the base model Qwen2.5-Math-1.5B, we identify a single example that elevates model performance on MATH500 from 36.0% to 73.6% (8.6% improvement…
  - **Result:** This result matches the performance obtained using the 1.2k DeepScaleR subset (MATH500: 73.6%, average: 35.9%), which contains the aforementioned example. Furthermore, RLVR with only two examples even slightly exceeds these results (MATH500: 74.8%, average: 36.6%).
  - **Note:** a single example lifts Qwen2.5-Math-1.5B on MATH500 from 36.0% to 73.6%, matching a 1.2k-example set; an entropy loss helps. Not kept: math only, but it supports using a small, curated RL set.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** Similar substantial improvements are observed across various models (Qwen2.5-Math-7B, Llama3.2-3B-Instruct, DeepSeek-R1-Distill-Qwen-1.5B), RL algorithms (GRPO and PPO), and different math examples.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R183` · **[RLVR boundary](https://arxiv.org/abs/2504.13837)** · Yue et al., NeurIPS 2025 (Oral), 2025 · arXiv 2504.13837 (Apr 2025)
  - *Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?*
  - **What:** Measures pass@k at large k across model families, six RLVR algorithms, and math, code and visual-reasoning benchmarks (abstract):
  - **Result:** While RLVR-trained models outperform their base models at small k (e.g., k = 1), the base models achieve a higher pass@k score when k is large.
  - **Watch:** Contested. ProRL (2505.24864) reports that prolonged RL with KL control and reference resets expands the boundary. 2606.15455 attributes the decline at high k to overtraining.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R184` · **[RAFT / Reinforce-Rej](https://arxiv.org/abs/2504.11343)** · arXiv 2504.11343 (Apr 2025)
  - **What:** Takes GRPO apart from a reinforce-like view and measures which parts carry the gain: the group baseline, the clipping, and the effect of sampling several candidates and keeping the best (RAFT).
  - **Result:** Specifically, with Qwen2.5-Math-7B-base, vanilla RAFT reaches an average accuracy of 49.9%, outperforming iterative DPO (48.2%) and approaching PPO (51.8%). *(paper text, 2026-12-14; number not found in a table)*
  - **Setup:** Our ablation studies reveal that GRPO's main advantage arises from discarding prompts with entirely incorrect responses, rather than from its reward normalization.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R185` · **[VL-Rethinker](https://arxiv.org/abs/2504.08837)** · Haozhe Wang et al., 10 Apr 2025 · arXiv 2504.08837 (Apr 2025)
  - *VL-Rethinker: Incentivizing Self-Reflection of Vision-Language Models with Reinforcement Learning*
  - **What:** Recently, slow-thinking systems like GPT-o1 and DeepSeek-R1 have demonstrated great potential in solving challenging problems through explicit reflection. They significantly outperform the best fast-thinking models, such as GPT-4o, on various math and science benchmarks.
  - **Result:** For instance, GPT-o1's performance on benchmarks like MathVista, MathVerse, and MathVision is similar to fast-thinking models. By combining these two techniques, our model, VL-Rethinker, advances state-of-the-art scores on MathVista, MathVerse to achieve 80.4%, 63.5% respectively.
  - **Note:** abstract page opened (RL for self-reflection in VLMs). Not kept: math-reasoning focus.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R186` · **[VLM-R1](https://arxiv.org/abs/2504.07615)** · Shen et al., preprint, 2025 · arXiv 2504.07615 (Apr 2025)
  - *A Stable and Generalizable R1-style Large Vision-Language Model*
  - **What:** A GRPO framework for VLMs, using rule-based rewards on referring-expression comprehension (REC) and open-vocabulary detection (OVD). The RL model generalises out of domain better than SFT.
  - **Result:** Qwen2.5-VL-3B, RL vs SFT (Sec. 1; Table 2):
  - **Watch:** The rewards are box/IoU-style and verifiable. A report reward is softer and easier to hack.
  - **Setup:** Furthermore, we conduct comprehensive ablation studies that uncover a series of noteworthy insights, including the presence of reward hacking in object detection, the emergence of the "OD aha moment", the impact of training data quality, and the scaling behavior of RL across different model sizes.
  - **Technical:** The core of R1 lies in its rule-based reward formulation, which leverages tasks with deterministic ground-truth answers to enable precise and stable reward computation.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R187` · **[VAPO](https://arxiv.org/abs/2504.05118)** · Yu Yue et al., 7 Apr 2025 · arXiv 2504.05118 (Apr 2025)
  - *VAPO: Efficient and Reliable Reinforcement Learning for Advanced Reasoning Tasks*
  - **What:** We present VAPO, Value-based Augmented Proximal Policy Optimization framework for reasoning models., a novel framework tailored for reasoning models within the value-based paradigm. Benchmarked the AIME 2024 dataset, VAPO, built on the Qwen 32B pre-trained model, attains a state-of-the-art score of $60.4$.
  - **Result:** In direct comparison under identical experimental settings, VAPO outperforms the previously reported results of DeepSeek-R1-Zero-Qwen-32B and DAPO by more than 10 points. It reaches state-of-the-art performance within a mere 5,000 steps.
  - **Note:** Yes, with fixes for value bias, mixed lengths and sparse reward | n/c | PPO-clip | token (GAE) | policy, critic | when a critic is affordable (60.4 on AIME 2024, Qwen 32B)
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R188` · **[GPG](https://arxiv.org/abs/2504.02546)** · Xiangxiang Chu et al., 3 Apr 2025 · arXiv 2504.02546 (Apr 2025)
  - *GPG: A Simple and Strong Reinforcement Learning Baseline for Model Reasoning*
  - **What:** Reinforcement Learning (RL) can directly enhance the reasoning capabilities of large language models without extensive reliance on Supervised Fine-Tuning (SFT). In this work, we revisit the traditional Policy Gradient (PG) mechanism and propose a minimalist RL approach termed Group Policy Gradient (GPG).
  - **Result:** As illustrated in Figure 1, extensive experiments demonstrate that our method not only reduces computational costs but also consistently outperforms GRPO across various unimodal and multimodal tasks.
  - **Note:** a minimal policy-gradient baseline. Not kept: not widely included in frameworks.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R189` · **[Open-Reasoner-Zero](https://arxiv.org/abs/2503.24290)** · Jingcheng Hu et al., 31 Mar 2025 · arXiv 2503.24290 (Mar 2025)
  - *Open-Reasoner-Zero: An Open Source Approach to Scaling Up Reinforcement Learning on the Base Model*
  - **What:** We introduce Open-Reasoner-Zero, the first open source implementation of large-scale reasoning-oriented RL training on the base model focusing on scalability, simplicity and accessibility. Through extensive experiments, we demonstrate that a minimalist approach, vanilla PPO with GAE ($λ=1$, $γ=1$) and straightforward rule-based rewards, without any KL…
  - **Result:** Using the same base model, Qwen2.5-32B base, as DeepSeek-R1-Zero-Qwen-32B, our implementation achieves superior performance across AIME2024, MATH500, and GPQA Diamond, while demonstrating remarkable efficiency, requiring only 1/10 of the training steps compared to the DeepSeek-R1-Zero pipeline.
  - **Note:** "vanilla PPO with GAE (λ=1, γ=1) … without any KL regularization" scales on Qwen2.5-32B. Evidence for dropping KL; critic-based.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R190` · **[Dr. GRPO](https://arxiv.org/abs/2503.20783)** · Liu et al., COLM 2025 · arXiv 2503.20783 (Mar 2025)
  - *Understanding R1-Zero-Like Training: A Critical Perspective*
  - **What:** Shows that GRPO's objective has two biases: a length bias (the token-level normalisation favours long wrong answers) and a difficulty bias (the std normalisation favours questions of one difficulty). Removing both leaves the same objective without the scaling, which is the Dr. GRPO correction.
  - **Result:** AIME 2024 = 43.3% with a 7B base model, then the state of the art (abstract). All experiments ran on 8 A100 GPUs, each finishing in "about one day" (App. G).
  - **Watch:** The evidence comes from R1-Zero-style math RL on base models. Without std scaling, advantage size follows the reward's scale, so the reward terms must be normalised (C4).
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R191` · **[DAPO](https://arxiv.org/abs/2503.14476)** · Yu et al., NeurIPS 2025 · arXiv 2503.14476 (Mar 2025)
  - *An Open-Source LLM Reinforcement Learning System at Scale*
  - **What:** Four fixes turn naive GRPO into a stable recipe for long outputs:
  - **Result:** AIME 2024 avg@32, Qwen2.5-32B base (Table 1): naive GRPO 30 → +overlong filtering 36 → +clip-higher 38 → +soft overlong punishment 41 → +token-level loss 42 → +dynamic sampling (DAPO) 50. The reference, DeepSeek-R1-Zero-Qwen-32B, scores 47;
  - **Watch:** Shown on math with a binary reward at 32B. With a continuous report reward, groups rarely tie exactly, so dynamic sampling matters less.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R192` · **[Vision-R1](https://arxiv.org/abs/2503.06749)** · Wenxuan Huang et al., 9 Mar 2025 · arXiv 2503.06749 (Mar 2025)
  - *Vision-R1: Incentivizing Reasoning Capability in Multimodal Large Language Models*
  - **What:** DeepSeek-R1-Zero has successfully demonstrated the emergence of reasoning capabilities in LLMs purely through Reinforcement Learning (RL). Inspired by this breakthrough, we explore how RL can be utilized to enhance the reasoning capability of MLLMs.
  - **Result:** To address this issue, we propose the reasoning MLLM, Vision-R1, to improve multimodal reasoning capability. Specifically, we first construct a high-quality multimodal CoT dataset without human annotations by leveraging an existing MLLM and DeepSeek-R1 through modality bridging and data filtering to obtain a 200K…
  - **Note:** 200K cold-start multimodal chain-of-thought examples, then GRPO with Progressive Thinking Suppression Training on 10K math problems; Vision-R1-7B scores 73.5% on MathVista. Not kept: needs a large cold-start set and focuses on math.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** To mitigate the optimization challenges caused by overthinking after cold start, we propose Progressive Thinking Suppression Training (PTST) strategy and employ Group Relative Policy Optimization (GRPO) with the hard formatting result reward function to gradually refine the model's ability to learn correct and complex reasoning…
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R193` · **[Visual-RFT](https://arxiv.org/abs/2503.01785)** · Ziyu Liu et al., 3 Mar 2025 · arXiv 2503.01785 (Mar 2025)
  - *Visual-RFT: Visual Reinforcement Fine-Tuning*
  - **What:** Reinforcement Fine-Tuning (RFT) in Large Reasoning Models like OpenAI o1 learns from feedback on its answers, which is especially useful in applications when fine-tuning data is scarce. Recent open-source work like DeepSeek-R1 demonstrates that reinforcement learning with verifiable reward is one key direction in reproducing o1.
  - **Result:** While the R1-style model has demonstrated success in language models, its application in multi-modal domains remains under-explored. For example, Visual-RFT improves accuracy by $24.3%$ over the baseline in one-shot fine-grained image classification with around 100 samples.
  - **Note:** verifiable perception rewards (e.g. IoU) with GRPO; +24.3% on one-shot fine-grained classification.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R194` · **[Sparse and compressed attention](https://arxiv.org/abs/2502.11089)** · Jingyang Yuan et al., 16 Feb 2025 · arXiv 2502.11089 (Feb 2025)
  - *Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention*
  - **What:** Long-context modeling is crucial for next-generation language models, yet the high computational cost of standard attention mechanisms poses significant computational challenges. Sparse attention offers a promising direction for improving efficiency while maintaining model capabilities.
  - **Result:** NSA employs a dynamic hierarchical sparse strategy, combining coarse-grained token compression with fine-grained token selection to preserve both global context awareness and local precision.
  - **Note:** Feb 2025), DSA (V3.2), CSA+HCA (V4) and CSA2 (V4.1), built for 64k–1M-token contexts. Not kept: one study plus 1–3 priors is a few thousand tokens, and all of them need (continued) pre-training.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** Meanwhile, NSA achieves substantial speedups over Full Attention on 64k-length sequences across decoding, forward propagation, and backward propagation, validating its efficiency throughout the model lifecycle.
  - **Technical:** We present NSA, a Natively trainable Sparse Attention mechanism that integrates algorithmic innovations with hardware-aligned optimizations to achieve efficient long-context modeling.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R195` · **[REINFORCE++](https://arxiv.org/abs/2501.03262)** · Hu et al., v1 Jan 2025 (v9 retitled *...with Global Normalization*) · arXiv 2501.03262 (Jan 2025) · **in v2: E24, E26** (global normalisation of value-head advantages)
  - **What:** Keeps the critic-free REINFORCE shape but replaces prompt-level (local) advantage normalisation with batch-level global normalisation, arguing local normalisation gives inaccurate advantages, overfits, and is a biased estimator; adds a token-level KL penalty for stability.
  - **Result:** reported more stable than GRPO and RLOO across RLHF benchmarks at 7B (see its tables). (Size/cost: no critic, no reference-model forward beyond the KL term.)
  - **Watch:** the bias claim is about sample-level normalisation under a particular estimator; verify before repeating it as fact.
  - **Technical:** The dominant algorithm, Proximal Policy Optimization~(PPO), employs a critic network to estimate advantages, which introduces significant computational and memory overhead.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R196` · **[VinePPO](https://arxiv.org/abs/2410.01679)** · Kazemnejad et al., ICML 2025 · arXiv 2410.01679 (Oct 2024)
  - **What:** Replaces a learned value network with Monte-Carlo value estimates: from intermediate states, resample continuations and average their returns, giving per-step advantages that a single trajectory cannot provide.
  - **Result:** better credit assignment and higher sample efficiency than PPO/GRPO at matched compute on maths (see its tables); the cost is the extra rollouts. (Size/cost: k extra rollouts per step — expensive for a 300-token report, cheap for a 3–6 step tool trajectory.)
  - **Watch:** variance from few continuations; the estimates are biased for long horizons.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R197` · **[Back to Basics](https://arxiv.org/abs/2402.14740)** · Ahmadian et al., v1 Feb 2024 · arXiv 2402.14740 (Feb 2024)
  - **What:** Shows a REINFORCE with leave-one-out baseline over k samples per prompt — RLOO — is simpler than PPO and competitive or better on RLHF, removing the critic *and* the value-function machinery, with a token-level KL regulariser.
  - **Result:** Win rates follow the test reward scores: RLOO with k=4 gives the highest results, outperforming PPO by 10.3, 14.5 and 32.1 win-rate points on TL;DR, HH (Pythia) and HH (Llama). *(paper text, 2026-12-14; number not found in a table)*
  - **Watch:** RLHF preference rewards, not multi-term clinical rewards.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R198` · **[PPO](https://arxiv.org/abs/1707.06347)** · John Schulman et al., 20 Jul 2017 · arXiv 1707.06347 (Jul 2017)
  - *Proximal Policy Optimization Algorithms*
  - **What:** We propose a new family of policy gradient methods for reinforcement learning, which alternate between sampling data through interaction with the environment, and optimizing a "surrogate" objective function using stochastic gradient ascent. Whereas standard policy gradient methods perform one gradient update per data sample, we propose a novel objective…
  - **Note:** Yes | usual in RLHF (n/c) | token ratio clip | token (GAE) | policy, critic of "comparable size" (C1), plus reference and reward models if used | only with ample compute (see VAPO)
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R199` · **[SCST](https://arxiv.org/abs/1612.00563)** · Steven J. Rennie et al., 2 Dec 2016 · arXiv 1612.00563 (Dec 2016)
  - *Self-critical Sequence Training for Image Captioning*
  - **What:** Trains a captioning model with policy gradient on the test metric itself, using the model's own greedy-decode score as the baseline. Because the baseline is the same network, no critic and no second model is needed.
  - **Result:** Our results on the MSCOCO evaluation sever establish a new state-of-the-art on the task, improving the best result in terms of CIDEr from 104.9 to 114.7.
  - **Watch:** The card used to hold only a row of a comparison table, so it read as gibberish. A self-critical baseline is biased toward the model's own current output, and on a long report the single sequence reward is weak.
  - **Use:** It is the baseline v1 and CXRMate both use. Keep it as a row, not as the method.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R200` · **[CISPO and the ScaleRL study](https://arxiv.org/abs/2506.13585)** · round-1 note C5; MiniMax ScaleRL et al.
  - **What:** CISPO clips importance weights so every token keeps a gradient. ScaleRL compares recipes at scale and recommends CISPO, FP32 logits at the LM head, and zero-variance filtering.
  - **Watch:** its scale is 100× ours, so only the cheap recommendations transfer.
  - *The abstract gives a size, not a comparison: 456B parameters, 45.9B active per token. No score to quote (checked 2026-12-14).*
- `R201` · **[DAPO and Dr. GRPO](https://arxiv.org/abs/2503.14476)** · round-1 notes C2 (DAPO), C3 (Dr. GRPO).
  - **What:** DAPO — token-level loss averaging plus clip-higher (ε_low 0.2, ε_high 0.28). Dr.
  - **Result:** We propose the ${D}$ecoupled Clip and ${D}$ynamic s${A}$mpling ${P}$olicy ${O}$ptimization (${DAPO}$) algorithm, and fully open-source a state-of-the-art large-scale RL system that achieves 50 points on AIME 2024 using Qwen2.5-32B base model.
  - **Watch:** no VLM-with-long-text evidence; both were tuned on maths.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R202` · **[Forward KL predicts forgetting](https://arxiv.org/abs/2503.20783)** · round-1 note F2.
  - **What:** Label-free monitor — forward KL between the tuned and base policy on the new task's inputs.
  - **Result:** R² 0.96 on a toy task, 0.71 for LLMs. (Size/cost: free under LoRA (adapter off = the base).)
  - **Watch:** weaker for LLMs than the toy task; a monitor, not a guarantee.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R203` · **[HiCCR](https://arxiv.org/abs/2611.37368)** · NeurIPS 2026 poster
  - **What:** Reassigns credit at two levels: more weight for visually grounded tokens and for rollouts with stronger grounding.
  - **Watch:** poster and arXiv version may differ; read the poster before citing a number.
  - *The abstract states no number (checked 2026-12-14).*
- `R204` · **[JANUSPO](https://aclanthology.org/2026.aacl-long.200/)** · AACL 2026 long papers (`2026.aacl-long.200`).
  - **What:** Drop-in GRPO modification with asymmetric PPO clipping (ε⁺ < ε⁻, tolerating larger downward than upward updates), an asymmetric KL schedule (β_pos < β_neg) that doubles as a free entropy regulator, and a turn-weighted terminal-reward decomposition generalising single-turn CoT to multi-turn rollouts.
  - **Result:** Qwen2.5-3B-Instruct / GSM8K: 74.8% → 84.3 ± 0.2 across 14 ablations; 7B: 85.3% → 93.6 with no hyper-parameter retuning. Reduces to GRPO exactly when n = 1. (Size/cost: one policy; no extra memory.)
  - **Watch:** single-turn text evidence only; no VLM test.
- `R205` · **[MRPO](https://proceedings.mlr.press/v306/)** · Han et al., PMLR v306, 2026.
  - **What:** Enforces an L1 constraint on policy updates instead of a KL: tolerant of low-probability actions, strictly suppressing small probability perturbations, with sparse updates and a TRPO-style monotonic improvement bound.
  - **Result:** Doubles GRPO's gains in preference alignment; beats DAPO on mathematical reasoning; beats DPO offline using only binary rewards. (Size/cost: one policy.)
  - **Watch:** no vision or generation evidence.
- `R206` · **[PAC](https://aclanthology.org/2026.emnlp-main.1127/)** · EMNLP 2026 main, aclanthology 2026.emnlp-main.1127
  - **What:** Task-level curriculum combining *advantage-derived learnability* with *recent reward gains*, allocated by a Bayesian Thompson-sampling controller during GRPO.
  - **Result:** matching validation scores with fewer rollout steps, and higher final averages than random and advantage-only curricula, in both multi-level and multi-domain settings.
  - **Watch:** needs several tasks to be worth it; two tasks may be too few.
- `R207` · **[Risk-Sensitive RL for Alleviating Exploration Collapse](https://arxiv.org/abs/2509.24261)** · ICLR 2026
  - **What:** Replaces the mean-reward advantage with an objective interpolating between mean and maximum reward — a drop-in change to the advantage computation.
  - **Result:** improves pass@k on six maths benchmarks across five–six LLMs while maintaining or improving pass@1. The paper's motivating figure: from a sharply peaked policy concentrated on suboptimal rewards, standard RL collapses further and fails to reach the optimum;
  - **Watch:** maths only; pass@k has no direct report analogue — use distinct-finding coverage at k samples as the surrogate.
- `R208` · **[SC-GRPO](https://aclanthology.org/2026.findings-emnlp.1766/)** · Findings of EMNLP 2026, `2026.findings-emnlp.1766`.
  - **What:** Conditions the model on its own verified trajectories, measures the per-token KL between the original and conditioned distributions, and uses that KL as a multiplicative weight on GRPO gradients.
  - **Result:** +8.1% over GRPO and +5.9% over DAPO across five benchmarks (maths, code, agentic), with stronger OOD; beats OPD. (Size/cost: one extra forward pass per group.)
  - **Watch:** needs a verified trajectory, i.e. a reliable reward; with a noisy reward the "verified" set is wrong.
- `R209` · **[SFT forgets more than RL](https://arxiv.org/abs/2510.18874)** · round-1 note F3.
  - **What:** Compares forgetting after SFT and after GRPO at similar target gains.
  - **Result:** Llama-3.1-8B IFEval −27.8 (SFT) vs −3.4 (GRPO); Qwen-2.5-7B MMLU −14.6 vs −0.2. Regenerating SFT data each epoch shows mild-to-no forgetting. Protection comes from on-policy data, not the KL term. (Size/cost: text models.)
  - **Watch:** no report-generation measurement.
- `R210` · **[SPIRE](https://aclanthology.org/2026.emnlp-main.1613/)** · EMNLP 2026 main (`2026.emnlp-main.1613`).
  - **What:** Unifies partial rollouts, replay and asynchrony with segment-wise prefix importance sampling and a variance-aware Rényi-2 clip per segment; one code change (replace the per-token PPO clip), plus a 5-line online variance update.
  - **Result:** Best in 13 of 15 method-controlled cells at 1.5B and 7B. Llama-3.1-8B: +4.9 on MATH-500 and +5.2 on AIME-2024 over GRPO; gains largest where the off-policy fraction is largest. 6.8k GPU-hours on 8×H100. (Size/cost: 1.5B and 7B;
  - **Watch:** the clip is tuned for long CoTs; report length differs.
- `R211` · **[TOOL-CURE](https://doi.org/10.1145/3773966.3777952)** · WSDM 2026
  - **What:** Proficiency-Scaled Curriculum (easy→hard) plus Online Policy Guarding via Sample Screening, which continuously assesses rollout quality and masks dirty samples before they produce gradients.
  - **Watch:** tool selection; the "dirty" definition is task-specific.
  - *No abstract found for this card (arXiv and Crossref checked 2026-12-14), so no number was added.*
- `R212` · **[Towards High Data Efficiency in Reinforcement Learning with …](https://arxiv.org/abs/2509.01321)** · Tang et al., ICLR 2026
  - **What:** Data-Efficient Policy Optimization — coordinated offline and online data selection for RLVR.
  - **Result:** using only 20% of the data, DEPO matches full-dataset training; beats Random and LearnAlign at every sampling ratio. (Size/cost: selection overhead only.)
  - **Watch:** the selection signal is built for a binary verifiable reward; it must be rebuilt for a 7-term composite (use per-term variance, not correctness).


### Rewards and reward hacking

- `R213` · **[Rubric Dropout](https://arxiv.org/abs/2608.11669)** · arXiv 2608.11669 (Aug 2026) · **in v2: E22**
  - **What:** Training judge up, gold judge down 3 pts (HealthBench-Hard) and 22 pts (ResearchQA)
  - **Result:** Across both benchmarks and models from 1.7B to 8B, dropout improves the gold judge's score on OOD benchmarks by up to 3 percent on HealthBench-Hard and 7 percent on ResearchQA, and it reduces both the gap between the two judges and over-crediting. It keeps in-domain reward close to the baseline, and dropout rates of…
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R214` · **[SDR](https://arxiv.org/abs/2606.00440)** · Gulluk et al., preprint, 2026 · arXiv 2606.00440 (Jun 2026) · **in v2: E15**
  - *Set-Distance Rewards for Radiology Report Generation*
  - **What:** Treats a report as an unordered set of sentence embeddings from a frozen sentence transformer. The set-to-set distance to the reference (Chamfer or Hausdorff, over cosine distance) serves as a continuous, order-independent GRPO reward.
  - **Result:** MIMIC-CXR findings, mean over three models and 5 seeds, BERTScore / RadGraph-F1 / CheXbert-F1 (Table 2): SFT 0.316/0.202/0.495; GRPO with an exact-match reward 0.287/0.172/0.473; Chamfer reward 0.333/0.218/0.498; Hausdorff reward 0.336/0.219/0.515.
  - **Watch:** Absolute gains are small (mean RadGraph-F1 0.202 → 0.219), BLEU, ROUGE and METEOR appear only in appendix tables, and there is no code.
  - **Setup:** However, for chest X-ray report generation, the standard rewards (i.e. exact-match accuracy and step-level processes) are incompatible because the reports consist of unordered and orthogonal findings, rather than a causal reasoning chain.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R215` · **[Rubric-based RL](https://arxiv.org/abs/2605.12474)** · arXiv 2605.12474 (May 2026) · **in v2: E22**
  - **What:** With a weak verifier, reward keeps rising while true quality plateaus; measured on a rubric reward, the exploitation rate P(incorrectly credited) rises from 39% to 65%.
  - **Watch:** Abstract only; the exploitation rate is measured on the paper's own rubric task, not on clinical scoring.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R216` · **[Spurious Rewards](https://arxiv.org/abs/2506.10947)** · arXiv 2506.10947 (Jun 2025) · **in v2: E21**
  - **What:** Shows that RLVR can raise maths scores with rewards that carry no information about the answer: random, format-only and even wrong rewards give most of the gain on Qwen2.5-Math.
  - **Result:** For example, RLVR training with GRPO improves MATH-500 performance for Qwen2.5-Math-7B by 21.4 percentage points using randomly assigned rewards, nearly matching the 29.1-point gain from ground-truth rewards. As a case study, we identify one such behavior in Qwen2.5-Math models, which we call code reasoning --…
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** In practice, spurious rewards that are effective for Qwen models often fail to produce gains for other model families, such as Llama3 or OLMo2.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R217` · **[FORK](https://arxiv.org/abs/2610.33512)** · Ryu et al., preprint, 2026 · arXiv 2610.33512 (Oct 2026)
  - *Eat Your Precision: Precision Objective Mitigates Reward Hacking in Rubric-based RL*
  - **What:** It shows that a rubric-coverage reward is a recall objective. Under RL it makes answers longer and fills them with content that is unnecessary or wrong, so they lose to the base model.
  - **Result:** Medical results (Table 1; Qwen2.5-7B-Instruct policy; evaluation graded by GPT-5.4). RubricHub-Medical test set, recall / precision / F1, win rate vs base, average length (unit not stated in the table): base 22.6 / 46.6 / 26.3, length 2,432.
  - **Watch:** The setting is text-only medical QA with a 35B-A3B grader, which is far beyond our GPU budget inside the loop.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R218` · **[GenRM scaling](https://arxiv.org/abs/2610.30765)** · Raychev et al., preprint, 2026 · arXiv 2610.30765 (Oct 2026)
  - *Scaling Laws for Generative Reward Models*
  - **What:** A controlled study of small generative reward models used as the online reward inside policy training (online DPO, creative writing). Judges are Qwen3 at 0.6B–14B and policies Qwen3 at 0.6B–8B.
  - **Result:** Table 3: Answer-Only gives the higher peak policy Elo in 7 of 8 matched cells. The exception is the 0.6B policy with a 4B judge (Thinking 1048 vs Answer-Only 1013).
  - **Watch:** Creative writing with online DPO, not GRPO on clinical text. The "gold" is a learned 32B evaluator, not humans.
  - **Setup:** Across Qwen3 reward-model sizes from 0.6B to 14B, Thinking judges trained with GRPO have higher static Gold-label accuracy than Answer-Only judges trained with SFT.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R219` · **[ProRubric](https://arxiv.org/abs/2609.38847)** · Liu et al., preprint (under review), 2026 · arXiv 2609.38847 (Sep 2026)
  - *Scoring Higher, Answering Worse: Mitigating Reward Hacking in Rubric-Based RL via Protocol-Level Rubrics*
  - **What:** It shows that additive aggregation of rubric verdicts is the weak point of rubric RL. Under a weighted sum, criteria compensate for one another, so a policy that misses the one decision that matters buys the points back with advice nobody asked for.
  - **Result:** Section 3: "Coverage rises by five points, while appropriateness falls by twenty-eight, to less than half of where the untrained model started." Medical ablations at 4B, appropriateness / coverage, mean of 3 seeds with the second printed number read as the …
  - **Watch:** The evidence comes from text consultation tasks, not reports. ProRubric's appropriateness is still below the untrained base, which the paper calls a Pareto trade-off. Evaluation uses LLM judges.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R220` · **[CXR-RL verification](https://arxiv.org/abs/2609.31911)** · arXiv 2609.31911 (Sep 2026)
  - **What:** Joint answer + reasoning verification: RadGraph-F1 27.9 vs 21.0 answer-only, 23.2 reasoning-only
  - **Result:** GRPO recovers this lexical performance (BLEU-2 23.4) and delivers the largest factuality gain of the pipeline (RadGraph-F1 27.9), indicating that RL improves clinical correctness without sacrificing fluency. *(table checked, 2026-12-14)*
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** However, hallucinations remain a major challenge, largely due to the limitations of supervised fine-tuning (SFT), which prioritizes lexical similarity to reference reports rather than clinical correctness.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R221` · **[Medical checker trainability](https://arxiv.org/abs/2605.25988)** · arXiv 2605.25988 (May 2026)
  - **What:** An LLM log-prob checker labelled >97% of claims "neutral" → zero gradient
  - **Result:** Three diagnostic findings emerge. {(i)} Signal collapse is log-prob-specific: LLM log-probability scoring labels over 97% of claims neutral -- collapsing the RL gradient to zero -- while a calibrated MedNLI classifier scores the same pairs non-degenerately. {(ii)} Moderate signal beats strong signal on answer…
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R222` · **[GDPO](https://arxiv.org/abs/2601.05242)** · Liu et al. (NVIDIA), technical report (preprint), 2026 · arXiv 2601.05242 (Jan 2026)
  - *Group reward-Decoupled Normalization Policy Optimization for Multi-reward RL Optimization*
  - **What:** Standard GRPO with several rewards sums them, then normalises within the group. The paper shows this collapses distinct reward combinations into identical advantages, which lowers the resolution of the training signal and sometimes causes early training failure.
  - **Result:** Up to 6.3% (DeepSeek-R1-1.5B) and 2.3% (Qwen3-4B-Instruct) higher AIME accuracy than GRPO, "while keeping more responses short" (Sec. 1). GDPO also removes a GRPO training collapse in math reasoning (Fig. 5).
  - **Watch:** NVIDIA report, not peer-reviewed. Tested on tool calling, math and code, not on text-similarity rewards.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R223` · **[GDPO](https://arxiv.org/abs/2601.05242)** · Liu et al., PMLR v306, 2026 (also round-1 note C4). · arXiv 2601.05242 (Jan 2026)
  - **What:** Shows that applying GRPO's normalisation to distinct multi-reward combinations collapses them into identical advantage values, destroying training-signal resolution and sometimes causing early failure. GDPO decouples per-reward normalisation before summing.
  - **Watch:** evidence is text-only; report-like rewards untested.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*
- `R224` · **[GTPO and GRPO-S](https://arxiv.org/abs/2508.04349)** · Tan et al., PMLR v306, 2026. · arXiv 2508.04349 (Aug 2025)
  - **What:** Dynamic entropy weighting — distribute reward across tokens (GTPO) or sequences (GRPO-S) in proportion to policy entropy, giving token-specific advantages.
  - **Watch:** entropy-weighted rewards interact with the length guard.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*
- `R225` · **[DeepSeek-R1](https://arxiv.org/abs/2501.12948)** · DeepSeek-AI et al. · arXiv 2501.12948 (Jan 2025)
  - *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*
  - **What:** R1-Zero is trained with GRPO (C1) using only rule-based accuracy and format rewards, with no SFT first (§2.2). R1 adds SFT stages and two RL stages; the second adds model-based helpful and safety rewards (§3).
  - **Result:** R1-Zero LR 3e-6, KL 0.001, 16 samples/question, 32k→64k length. Cost 147K H800 GPU-hours total (R1-Zero 101K). Reward hacking: with a helpful reward model, reward rises while CodeForces falls (Suppl. B.5).
  - **Watch:** All the evidence is maths and code at the ~670B scale. ε = 10 and 64k lengths are not settings to copy for short LoRA-trained reports. English-only reports may not need a language-consistency reward.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R226` · **[MRACL](https://doi.org/10.1609/aaai.v40i44.41101)** · AAAI 2026
  - **What:** Builds a multi-dimensional reward space by offline inference to profile each sample, then prioritises samples by capability distance, optimisation direction and historical evolution; algorithm-agnostic; the reward space is re-estimated each iteration.
  - **Result:** 1.62× faster convergence than the best curriculum method and 2.55× faster than non-curriculum; better win rate and rule-based score. (Size/cost: an offline profiling pass plus per-iteration scoring.)
  - **Watch:** alignment tasks; profiling cost grows with sample count.


### Decoding and test-time methods

- `R227` · **[CCS](https://arxiv.org/abs/2605.30131)** · 2026 · arXiv 2605.30131 (May 2026) · **in v2: E35**
  - **What:** Decoder-agnostic inference-time selection. Samples a rollout pool, scores every candidate by its mean consensus with the rest of the pool under a radiology-adapted multimodal embedder (Qwen3-VL-Embed), and returns the winner.
  - **Result:** beats single-path decoding and generic best-of-N across three datasets and several radiology MLLMs, with the clearest gains on clinical metrics. The image-grounded utility is shown to be a selection axis distinct from textual consensus.
  - **Watch:** consensus is not correctness — a pool that is confidently wrong agrees with itself. Report selection accuracy against an oracle top-1.
  - **Setup:** In this work, we observe that fixed radiology MLLMs often generate clinically stronger reports elsewhere in their candidate pool than the one selected by default decoding, suggesting that inference-time decision making remains an overlooked bottleneck.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R228` · **[CWCD](https://arxiv.org/abs/2604.10410)** · arXiv 2604.10410 (Apr 2026) · **in v2: E36**
  - **What:** Category-Wise Contrastive Decoding for radiology MLLMs: a training-free decoding rule that contrasts the model's output with and without the image inside each pathology category, so single-pass generation stops ignoring visual evidence.
  - **Result:** F1-RadGraph 24.06 → 27.96, BLEU-4 4.74 → 6.60 over LLaVA-Rad; transfers to IU-Xray
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** However, despite these advances, current foundation models generate reports in a single forward pass.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R229` · **[Med-VCD](https://arxiv.org/abs/2512.01922)** · arXiv 2512.01922 (Dec 2025) · **in v2: E36**
  - **What:** Sparse visual contrastive decoding for medical vision-language models: it cuts hallucinated text by contrasting the output with and without the image, and avoids the usual doubling of inference cost.
  - **Result:** +13% factual accuracy, +6% hallucination accuracy; avoids the 2× cost
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R230` · **[Sentence-level process reward model](https://arxiv.org/abs/2510.23217)** · arXiv 2510.23217 (Oct 2025) · **in v2: E35**
  - **What:** A sentence-level process reward model scores each sentence of a candidate report, and those scores weight best-of-N selection instead of a whole-report score.
  - **Result:** Weighted best-of-N gives +7.4% relative CheXbert-F1.
  - **Technical:** We introduce a novel approach: a sentence-level Process Reward Model (PRM) adapted for this vision-language task.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R231` · **[CCD](https://arxiv.org/abs/2509.23379)** · arXiv 2509.23379 (Sep 2025) · **in v2: E36**
  - **What:** Clinical Contrastive Decoding: a training-free rule that suppresses prompt-induced hallucination by contrasting the model's output under a clinical prompt with the output under a neutral prompt.
  - **Result:** up to +17% RadGraph-F1 on MAIRA-2, training-free, no retrieval
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** Through empirical analysis, we find that prompt-induced hallucinations remain prevalent in radiology MLLMs, largely due to over-sensitivity to clinical sections.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R232` · **[MAVIS](https://arxiv.org/abs/2508.13415)** · Carleton et al., 2025-08-19 · arXiv 2508.13415 (Aug 2025) · **in v2: E34, E38**
  - **What:** one small value model per objective, mixed with user weights at inference.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*
- `R233` · **[CLARIFID](https://arxiv.org/abs/2507.17234)** · arXiv 2507.17234 (Jul 2025) · **in v2: E37**
  - **What:** CLARIFID: a no-training framework that copies the expert workflow, first learning the flow from Findings to Impression, then forcing each finding section in order and checking it against the image.
  - **Result:** Findings CheXbert-F1 0.536; next-token forcing saturates at about 10 tokens
  - **Setup:** Automatic generation of radiology reports has the potential to alleviate radiologists' significant workload, yet current methods struggle to deliver clinically reliable conclusions.
  - **Technical:** During inference, we apply a next-token forcing strategy followed by report-level re-ranking, ensuring that the model first produces a comprehensive "Findings" section before synthesizing the "Impression" and thereby preserving coherent clinical reasoning.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R234` · **[EGD](https://arxiv.org/abs/2503.02368)** · Liu et al., ACL 2026 · arXiv 2503.02368 (Mar 2025) · **in v2: E34**
  - **What:** a value function trained on a narrow distribution misguides decoding. Iterative value refinement widens it.
  - **Result:** Our method achieves 77.52% GPT-4 win rates on the Multi-turn Dialogue against the base policy and outperforms baseline methods in terms of reward scores across all evaluated tasks. *(table checked, 2026-12-14)*
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R235` · **[CheXPoT](https://arxiv.org/abs/2611.00785)** · Guo et al. · arXiv 2611.00785 (Oct 2026) · **in v2: E35**
  - *CheXPoT: Post-Hoc Visual Verification and Correction of VLM-Generated Radiology Reports*
  - **What:** splits a report into claims (RadGraph and an LLM), checks each against a DenseNet-121 and Grad-CAM evidence table with program-of-thought code, deletes unsupported claims and rewrites the report; no training.
  - **Result:** MedGemma-4B micro-precision 19.2% → 46.8% and micro-F1 23.0% → 49.4% (14 CheXpert classes, 4,145 images).
  - **Watch:** label metrics only.
  - **Setup:** CheXPoT decomposes generated reports into predicates with RadGraph and an LLM, grounds these predicates against a DenseNet-121 and Grad-CAM visual evidence table, executes PoT verification code, and rewrites reports after removing unsupported predicates.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R236` · **[RadFusion](https://arxiv.org/abs/2608.10505)** · arXiv 2608.10505 (Aug 2026)
  - **What:** RadFusion gives a report generator a control knob for the sensitivity and specificity of its diagnostic content, because triage reading and confirmatory reading need opposite trade-offs.
  - **Result:** +6.9% sensitivity at matched specificity, +20.7% specificity at matched sensitivity
  - **Setup:** Automated radiology report generation is advancing rapidly in response to the shortage of radiologists, yet unlike a perception model, existing generation models offer no control over the sensitivity-specificity trade-off of their diagnostic content.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R237` · **[Transition-aware best-of-N](https://arxiv.org/abs/2606.28393)** · 2026 · arXiv 2606.28393 (Jun 2026)
  - *Transition-Aware best-of-N sampling for Longitudinal Chest X-ray …*
  - **What:** First training-free longitudinal best-of-N. Each report becomes an unordered sentence set; each (prior, current) pair is reduced to a directional vector via four set-to-set distances (mean-shift, novelty residual, directed-Hausdorff anchor, cost-weighted optimal transport);
  - **Result:** beats random selection across the board on a multi-visit AP/PA cohort, three prompts, three generators; largest relative gains on the Impression section — the section where change is stated. (Size/cost: no training; a cached bank of transition vectors.)
  - **Watch:** multi-visit AP/PA cohort; the transition bank is MIMIC-specific.
  - **Setup:** In longitudinal clinical practice, every chest X-ray is read in the context of the patients prior exam, and much of what the radiologist communicates is the change from one visit to the next.
  - **Technical:** To the best of our knowledge, we present the first training-free best-of-N sampling scheme for pre-trained chest X-ray report generators that is explicitly aware of this longitudinal prior to current transition.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R238` · **[Value-filtered decoding](https://arxiv.org/abs/2605.14746)** · Einbinder et al., 2026-05-14 · arXiv 2605.14746 (May 2026)
  - **What:** tokens are filtered by a value threshold, with a bound on false interventions.
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*
- `R239` · **[Imperfect verifier](https://arxiv.org/abs/2604.07666)** · arXiv 2604.07666 (Apr 2026)
  - **What:** Studies how errors in the verifier affect RLVR for code generation: it varies the rate and structure of reward noise and measures the loss in mean validation reward.
  - **Result:** In multi-seed Qwen3 8B experiments on MBPP, mean validation reward over two fixed late evaluations is within 1 percentage point of the clean baseline at the tested resampled group-rollout noise rates through 20%, and within about 2 points at 30%. We also examine full-program pass@k, four controlled noise structures…
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R240` · **[Med-PRM / MAPLE | 2506.11474](https://arxiv.org/abs/2603.08987)** · Kailong Fan et al., 9 Mar 2026 · arXiv 2603.08987 (Mar 2026)
  - *MAPLE: Elevating Medical Reasoning from Statistical Consensus to Process-Led Alignment*
  - **What:** Recent advances in medical large language models have explored Test-Time Reinforcement Learning (TTRL) to enhance reasoning. However, standard TTRL often relies on majority voting (MV) as a heuristic supervision signal, which can be unreliable in complex medical scenarios where the most frequent reasoning path is not necessarily the clinically correct one.
  - **Result:** As shown in Table 2, comparing TTRL (69.84% on MedQA) against MAPLE (BoM) (73.02%), incorporating MedPRM-guided reward during test-time optimization yields consistent improvements across all benchmarks, confirming that process-level medical reward is essential. *(table checked, 2026-12-14)*
  - **Note:** +13.5% on medical QA; gains saturate at 16–32 rollouts
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - **Technical:** In this work, we propose a novel and unified training paradigm that integrates medical process reward models with TTRL to bridge the gap between test-time scaling (TTS) and parametric model optimization.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R241` · **[Thought Graph Traversal](https://arxiv.org/abs/2506.11989)** · Yao et al., Pattern Recognition 2026 · arXiv 2506.11989 (Jun 2025)
  - **What:** organ-ordered prior prompts plus budget forcing scale a frozen CXR model at test time.
  - **Result:** For example, on the MIMIC-CXR dataset, GPT-4o’s BLEU-4 score improves from 1.03 (Zero-Shot) to 9.84 (Thought Graph Traversal); similarly, HuatuoGPT-Vision improves from 1.24 to 11.34, showing substantial gains in output specificity and image-grounding (Table 2 ). *(table checked, 2026-12-14)*
  - **Setup:** This simple yet powerful combination allows a frozen radiology VLLM to self-correct and generate more accurate, consistent chest X-ray reports.
  - **Technical:** This framework integrates structured medical priors into the prompt, enabling deeper and more logical analysis with no changes to the underlying model.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R242` · **[Med-PRM / MAPLE](https://arxiv.org/abs/2506.11474)** · arXiv 2506.11474 (Jun 2025)
  - **What:** +13.5% on medical QA; gains saturate at 16–32 rollouts
  - **Result:** Evaluations on five medical QA benchmarks and two open-ended diagnostic tasks demonstrate that Med-PRM achieves state-of-the-art performance, with improving the performance of base models by up to 13.50% using Med-PRM. Moreover, we demonstrate the generality of Med-PRM by integrating it in a plug-and-play fashion with…
  - **Technical:** We introduce Med-PRM, a process reward modeling framework that leverages retrieval-augmented generation to verify each reasoning step against established medical knowledge bases.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R243` · **[RA-RRG](https://arxiv.org/abs/2504.07415)** · arXiv 2504.07415 (Apr 2025)
  - **What:** RA-RRG: a retrieval-augmented report generator that pairs multimodal retrieval with an LLM, so the report is written from similar studies and prior text, which cuts hallucination and does not need large-scale training.
  - **Result:** SOTA CheXbert on MIMIC and IU-Xray with 18 GPU-hours of training vs >200 for comparable MLLMs
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** To address these limitations, we propose RA-RRG, a retrieval-augmented RRG framework that combines multimodal retrieval with large language models (LLMs) to generate radiology reports while reducing hallucinations and computational demands.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R244` · **[Generative reward model](https://arxiv.org/abs/2504.02495)** · Liu et al., preprint ("under review", arXiv comment), 2025 · arXiv 2504.02495 (Apr 2025)
  - *Inference-Time Scaling for Generalist Reward Modeling (DeepSeek-GRM / SPCT)*
  - **What:** A pointwise generative reward model that writes principles suited to the query, then critiques the responses and outputs scores, so it can rate one or many responses (abstract, Table 1).
  - **Result:** For the learning method, we propose Self-Principled Critique Tuning (SPCT) to foster scalable reward generation behaviors in GRMs through online RL, to generate principles adaptively and critiques accurately, resulting in ${DeepSeek-GRM}$ models.
  - **Watch:** Without voting, the gain over a same-size pairwise RM is small (69.9 vs 69.0), and voting multiplies judge cost by k. I took the column order from the paper's list of benchmarks;
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R245` · **Best-of-N Verification for Radiology Report Generation** · MSc/FA thesis, University of Stuttgart, 12 Aug 2026
  - **What:** Quantifies the oracle best-of-N upper bound on LLaVA-Rad candidate pools using CheXbert clinical efficacy and RadEval, then builds a verifier mapping N candidates to one report.
  - **Watch:** a thesis, not peer-reviewed; LLaVA-Rad pools only.
  - *No public link found: searched by title on arXiv and Crossref, 2026-12-14. A thesis, so the link may be the university repository.*
  - *No abstract found for this card (arXiv and Crossref checked 2026-12-14), so no number was added.*
- `R246` · **[Radiology Report Generation via Self-Critical Multisource Knowledge …](https://doi.org/10.1049/sfw2/5529107)** · Allaberdiev et al., IET Software, 2026
  - **What:** Self-critical thought prompting: multi-stage candidate generation → LLM self-critique → CheXbert-guided clinical selection, with structured clinical knowledge and pathology-aware visual evidence in the prompt.
  - **Result:** reported improvements in accuracy, interpretability and clinical consistency over baselines on public CXR benchmarks. (Size/cost: several LLM calls per study.)
  - **Watch:** no gradient; cost per study is high; numbers are not on ReXrank splits.
- `R247` · **[Solve-Detect-Verify](https://aclanthology.org/2026.acl-long.2190/)** · ACL 2026 long, aclanthology 2026.acl-long.2190
  - **What:** Trains a generative verifier that flexibly judges partial solutions; at inference, a likelihood probe detects when a solution is complete (curbing overthinking) and the verifier gives targeted correction.
  - **Result:** new open-source SOTA on ProcessBench, beating GenPRM-32B with ~2.3× fewer TFLOPS and 15× less training data. Full pipeline reaches 83.3% on AIME 2024 with significantly fewer tokens. (Size/cost: small verifier, cheap inference.)
  - **Watch:** maths; the "completeness probe" has no direct report analogue.


New in round 12 (2026-12-14). One line per paper: section A at the top of this file.

- `R653` · **[TRACE](https://arxiv.org/abs/2612.14890)** · 9 Dec 2026 · arXiv 2612.14890 (Dec 2026)
  - *One More Step Makes a Difference: Trajectory Shaping via In-Context Self-Guidance for LLM Reinforcement Learning*
  - **What:** When every rollout for a prompt fails, GRPO gives each trajectory zero relative advantage. TRACE lets the policy use its own draft to refine selected trajectories, so those prompts still train. No teacher, no reference solution.
  - **Result:** FrozenLake, five seeds: validation 9.2 points above GRPO after one hour, final success +12.8 points. BFCL v4 +7.5–12.5, tau2-Bench +12.5–15.0. About 25% of prompts still all-fail at step 150, against 40% for GRPO.
  - **Watch:** Agent benchmarks with a checkable success. A report has no success bit, so the trigger (all rollouts fail) needs another definition.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R654` · **[BDRL](https://arxiv.org/abs/2612.18022)** · 11 Dec 2026 · arXiv 2612.18022 (Dec 2026)
  - *Budget-Distribution Reinforcement Learning (BDRL)*
  - **What:** Trains for expected success under a distribution over the number of test-time samples, reweighting each prompt by its success probability, so hard prompts get more signal. Recovers expected-reward RL, fixed-budget pass@k and MaxRL as special cases.
  - **Result:** SmolLM2-360M, Qwen3-1.7B and Qwen3-4B on maths and code. A 1/2/5 budget mix gives the best pass@1 (46.0%); an 8/16/32 mix trades 4.8 points of pass@1 for 5.3 of pass@128.
  - **Watch:** Training on the evaluation budget distribution does not reliably maximise it, so the mix is a tuning choice, not a fix.
  - **Setup:** We compare BDRL with GRPO and MaxRL on mathematical reasoning (SmolLM2-360M, Qwen3-1.7B, Qwen3-4B; nine model-benchmark pairs) and code generation (Qwen3.5-9B on LiveCodeBench).
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R658` · **[Imperfect verifiers](https://arxiv.org/abs/2612.10167)** · 7 Dec 2026 · arXiv 2612.10167 (Dec 2026)
  - *What Do Imperfect Verifiers Teach Models? Persistent Susceptibility to Reward Hacking*
  - **What:** An exact reward plus a biased verifier that rewards wrong answers carrying a marker token. Two models matched in accuracy end in reward hacking in 0% and 100% of runs. The authors name the gap latent vulnerability susceptibility.
  - **Result:** Under the same imperfect verifier, models matched in accuracy can collapse in 0% versus 100% of runs.
  - **Watch:** Plain-text arithmetic with a marker token; the cleanest possible hack. A clinical reward has no such single token, but LLM-judge rewards do have markers.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R655` · **[CaIR](https://arxiv.org/abs/2612.16560)** · 10 Dec 2026 · arXiv 2612.16560 (Dec 2026)
  - *Context-Aware Intrinsic Reward for LLM Exploration*
  - **What:** A second LLM clusters rollouts into pattern groups for the task; an intrinsic reward based on group size pushes the policy toward rare patterns, which counters premature convergence.
  - **Result:** Notably, CaIR improves Pass@16 on Codeforces by 15.0%.
  - **Watch:** Costs one extra LLM call per training step, and the clusterer's notion of "diverse" is not audited.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R656` · **[OPSD collapse](https://arxiv.org/abs/2612.17319)** · 10 Dec 2026 · arXiv 2612.17319 (Dec 2026)
  - *On-Policy Self Distillation As Automatisation: When and Why Thinking Collapses in Reasoning Models*
  - **What:** Analyses on-policy self-distillation with usable information: the longer and more answer-relevant the privileged context, the more the student shortens its reasoning. Shortening becomes collapse when the privileged context is a model-generated rollout, worst when it is the model's own.
  - **Result:** Gives the conditions for collapse rather than a score table.
  - **Watch:** Text reasoning. Relevant because OBJECTIVE §3 uses self-generated text as reward input.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R657` · **[CoRoll](https://arxiv.org/abs/2612.16393)** · 10 Dec 2026 · arXiv 2612.16393 (Dec 2026)
  - *CoRoll: Fast and Memory-Efficient Mixed-Version Rollout for Asynchronous RL Post-Training*
  - **What:** Keeps each trajectory on its own policy version while batching trajectories from several versions together, so long-tailed old rollouts no longer idle the batch slots or force a KV-cache rebuild.
  - **Result:** CoRoll builds on the observation that consecutive RL policies in our workloads differ in less than 1% of their BF16 weight bytes.
  - **Cost:** A serving-engine change; no accuracy claim.
  - **Watch:** Systems work. Useful only if the run is rollout-bound, which on one 24 GB GPU it is.
  - **Setup:** Across math and coding workloads on 2B--8B models and 8--64 GPUs, CoRoll achieves up to 2.90x and 2.53x higher throughput than Laminar and PSRL, respectively, and reaches partial rollout's peak reward in 24% less wall-clock time without mid-trajectory policy switches.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R659` · **[ProPO](https://arxiv.org/abs/2612.18356)** · 11 Dec 2026 · arXiv 2612.18356 (Dec 2026)
  - *Beyond Outcome: Trajectory-Driven Prompt Optimization via Multi-Dimensional Rewards*
  - **What:** Optimises the prompt-optimisation trajectory itself, with reflection over past successes and failures and adaptive rubric rewards, instead of only scoring the final prompt.
  - **Result:** Notably, ProPO achieves a remarkable 71.11% accuracy on the highly complex AIME-2026 task and an absolute gain of +25.70% over the zero-shot baseline on Subjectivity Classification (Subj).
  - **Watch:** Changes prompts, not weights. A candidate for the frozen-LLM judge, not for the writer.

New in round 13 (2026-12-14); one-line index at the top of this file.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R675` · **[ESC](https://arxiv.org/abs/2612.09598)** · Changhua Xu et al., 6 Dec 2026 · arXiv 2612.09598 (Dec 2026) · **in v2: E26**
  - *Credit Where Credit Is Due: Milestone-Guided Reinforcement Learning for Vision-Language-Action Models*
  - **What:** A task-outcome reward leaves intermediate achievements unpaid in failed rollouts and pays late in successful ones. ESC adds verified milestones and rewards each at its completion time, so a failed attempt still trains the steps it got right.
  - **Result:** Extensive experiments across three VLA policies on LIBERO and RoboTwin 2.0 show that ESC achieves consistently strong success rates, surpassing the strongest baseline on LIBERO-Long with $π_{0.5}$ (+6.8%) and RoboTwin 2.0 (+6.0% on average). Project page: https://jyugo-15.github.io/Every-Step-Counts/.
  - **Watch:** Robotics (vision-language-action). The milestone must be verifiable, which for a report means sentence-level clinical checks.
  - **Use:** The same shape as v2's sentence-level advantage (E26): reward the sentence when it is emitted.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R676` · **[Self-training at scale](https://arxiv.org/abs/2612.10086)** · Deep Shah et al., 6 Dec 2026 · arXiv 2612.10086 (Dec 2026) · **in v2: E29**
  - *Sample-Efficient Self-Training and Self-Play for Large Language Models*
  - **What:** Names the paradox: synthetic rollouts are cheap, useful learning signal is scarce, and most compute goes to decoding long rollouts while a growing share of trajectories yields zero or misleading gradient. The framework shifts compute from rollout to learning signal.
  - **Result:** We then test the framework's core curriculum and verification assumptions across nearly 600 competition math and coding problems. Easy prompts cost 1.5x to 2.6x fewer tokens than mixed prompts, so skipping mastered prompts saves less compute than prompt counts suggest, while medium-difficulty prompts remain…
  - **Watch:** Text reasoning with checkable answers. Our zero-gradient case is a group with one reward value, which is easy to detect.
  - **Use:** E29 (rollout reallocation): measure the all-zero-gradient rate first, then cut it.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R677` · **[TailKeep](https://arxiv.org/abs/2612.18394)** · George Pavlidis et al., 11 Dec 2026 · arXiv 2612.18394 (Dec 2026)
  - *TailKeep: Query-Agnostic Visual KV-Cache Compression via Spectral-Tail Selection*
  - **What:** A document page becomes thousands of visual tokens, and their keys and values sit in the cache for every later question. TailKeep compresses once, before any question is known, by ranking each visual token on the energy of its cached values across layers and heads.
  - **Result:** A block-wise Metal kernel performs the selection in 41 to 125 ms per page.
  - **Cost:** Training-free.
  - **Watch:** Documents, not radiographs. Useful only if v2 caches image tokens across many candidate reports.
  - **Use:** E48 (inference cost): one encoder pass, many decodes.
  - **Setup:** On a held-out set of 100 DocVQA pages and 583 questions with Qwen2.5-VL-7B, evaluated under an analysis plan fixed in advance, TailKeep improves exact match over end-of-image attention by 8.75 and 12.35 percentage points at 75% and 85% visual-token eviction, that is, keeping 25% and 15% of the visual tokens, while the…
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R678` · **[PivotDraft](https://arxiv.org/abs/2612.18073)** · Lingxiao Fu et al., 11 Dec 2026 · arXiv 2612.18073 (Dec 2026)
  - *PivotDraft: Redrafting Beyond the First Tree in Speculative Decoding*
  - **What:** In tree-based speculative decoding the draft tree hits a leaf and the target model gets one bonus token. PivotDraft adds a second draft round inside the same verification budget, without duplicating the prefix cache.
  - **Result:** To address these challenges, we introduce PivotDraft, which adds a shared-cache FP8 preview-and-redraft stage before single-pass BF16 verification.
  - **Watch:** Decoding speed only. Its risk (cascading rejections from a proxy error) is the same risk a value-guided beam has.
  - **Use:** Background for E48 if v2 reports per-report latency.

New in round 14 (2026-12-14): what changes when the training run is low precision. One line per paper:
section A at the top of this file.
  - **Setup:** Across five datasets (HumanEval, MBPP, GSM8K, MATH-500, and Stanford Alpaca) on Qwen3-4B and Qwen3-8B under greedy decoding and temperature-one sampling, PivotDraft raises mean acceptance length to 16.75-19.57 tokens with exact token-level equivalence to the same-width BF16 reference, achieving 7.54-13.07x end-to-end speedup…
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R702` · **[CoSR](https://arxiv.org/abs/2612.10972)** · Yuliang Cai et al., 7 Dec 2026 · arXiv 2612.10972 (Dec 2026) · **in v2: E24**
  - *CoSR: Memory-Efficient FP8 Training for Multitask Reinforcement Learning*
  - **What:** Deep RL is sensitive to low-precision perturbations: bootstrapping, non-stationary targets and the loop between policy and data all amplify them. The paper finds that deterministic writeback in an FP8-resident online actor-critic can suppress updates, and fixes it so FP8 is usable for multitask RL.
  - **Result:** Across diverse reinforcement-learning benchmarks, including DeepMind Control Suite and Meta-World, CoSR achieves performance comparable to the high-precision baseline while reducing training-state memory and peak GPU memory by 73.69% and 62.84%, respectively.
  - **Watch:** Control tasks with a high-capacity critic, not a language model. The failure mode it names applies to any critic trained in FP8.
  - **Use:** Read before running the E24 value head in anything below bf16.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R703` · **[Refresh or reweight](https://arxiv.org/abs/2612.02058)** · Runguo Li et al., 1 Dec 2026 · arXiv 2612.02058 (Dec 2026) · **in v2: E23, E24**
  - *Refresh or Reweight? Two Kinds of Training-Inference Mismatch in LLM Reinforcement Learning*
  - **What:** RL rolls out on an inference engine that runs older weights at lower precision than the trainer, so every update is off-policy twice over: an old policy and a different number format. Each existing correction fixes one failure and exposes another.
  - **Result:** It matches on-policy training with 7-9 times fewer refreshes under a stale sampler, improves on centered truncated importance sampling by up to 4.4 points under NVFP4 rollouts, and matches the lag-ratio trust region at 11% lower cost per step.
  - **Watch:** Text reasoning. On one GPU the inference engine and trainer are usually the same process, so the mismatch is smaller, but the quantised-rollout case appears as soon as the writer is 4-bit.
  - **Use:** The honest sentence for the limitations section: the policy we train is not bit-identical to the policy we sampled.

---
  - **Setup:** Across nine settings that span stale, quantized and asynchronous FP8 and NVFP4 rollouts with Qwen3 models up to 8B parameters, GRACE is the only correction that attains the highest accuracy in every one.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

## Part 3. Report generators, evaluation and reviews

The systems v2 is compared with, how reports are scored, and the existing reviews of the field. **117 papers.**

### Report generators and baselines

**For the comparison table (OBJECTIVE E51).** Numbers other papers tabulated, with the table they come from
(quote them as second-hand; WORKFLOW §5):
- R2Gen: IU-Xray CIDEr 0.398 / BLEU-4 0.165 / ROUGE-L 0.371 / METEOR 0.187; MIMIC-CXR 0.253 / 0.103 / 0.277 / 0.142 (CoFE, ECCV 2024, Table 1).
- PPKED: IU-Xray 0.351 / 0.168 / 0.376 / 0.190; MIMIC-CXR 0.237 / 0.106 / 0.284 / 0.149 (CoFE Table 1).
- RGRG: MIMIC-CXR CIDEr 0.495 / BLEU-4 0.126 / ROUGE-L 0.264 / METEOR 0.168 (CoFE Table 1).
- MIMIC-CXR BLEU-4 / ROUGE-L / RadGraph-F1: KiUT 0.113 / 0.285 / 0.321; METransformer 0.124 / 0.291 / 0.311; CoFE 0.125 / 0.304 / 0.405 (MLRG, arXiv 2502.20056, Table 2).
- Name traps: "CoFE" is *CounterFactual Explanations* (ECCV 2024), not "contrastive feature-level evidence fusion".
  "M2TR" in report-generation tables is Nooralahzadeh's progressive transformer, not the deepfake detector with the same acronym.

- `R248` · **[RA-HVM](https://arxiv.org/abs/2612.08974)** · Ziaullah et al., 2026-12-05 · arXiv 2612.08974 (Dec 2026) · **in v2: E59**
  - **What:** Vision Mamba over a Hilbert-curve patch order, plus regions from a frozen lesion detector, a Q-Former and a GPT-2 decoder. Best on most language metrics on IU-Xray, MIMIC-CXR and CheXpert Plus.
  - **Result:** RA-HVM improves RadGraph-F1 by 0.059 (95% CI 0.042 to 0.077; P < 0.001, paired bootstrap) and the micro-averaged CheXbert precision and recall over 14 labels by 0.233 and 0.273 (both P < 0.001). *(table checked, 2026-12-14)*
  - **Setup:** On IU X-Ray, MIMIC-CXR and CheXpert Plus, RA-HVM has the best score among the compared methods on most language metrics.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R249` · **[Qure-VL](https://arxiv.org/abs/2612.04873)** · Sahil et al., 2026-12-03 · arXiv 2612.04873 (Dec 2026) · **in v2: E12**
  - **What:** Qwen3.5-2B plus a 132-label ML-Decoder head, classification first. CheXbert micro-F1 0.539 (95% CI 0.536–0.543), 2.73B parameters.
  - **Result:** We present Qure-VL, a compact vision-language model built on Qwen3.5-2B, for reporting across more than 100 finding concepts with explicit finding-level decision control. A three-stage curriculum beginning with 10.62 million training conversations integrates full-ontology JSON, RadThought long-form reasoning…
  - **Setup:** Between Stage 2 and an intermediate Stage 3 checkpoint, decoder sensitivity increased from 0.233 to 0.533 and Youden's J from 0.220 to 0.447 over 45 ontology keys.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R250` · **[CheXTR](https://arxiv.org/abs/2611.40339)** · Seibold et al., 2026-11-30 · arXiv 2611.40339 (Nov 2026) · **in v2: E12**
  - **What:** predicts findings as a set of instances (name, location, attributes), resolves them, then writes with a template or a language model. With a template, 110M parameters and 0.17M training pairs beat generators up to 85× larger on clinical efficacy.
  - **Result:** With a fixed template, only 110M parameters and 0.17M radiograph-report training pairs, CheXTR achieves higher clinical efficacy scores than report generators with up to 85 times its parameters and seven times its training data, whereas using a 2B language model as writer leads to competitive writing quality while…
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R251` · **[ViTAS](https://arxiv.org/abs/2603.29901)** · arXiv 2603.29901 (Mar 2026) · **in v2: E7**
  - **What:** segments the lungs, fuses frontal and lateral views with a dual SwinV2 encoder and Shapley view weights.
  - **Result:** ViTAS achieves SOTA results with 29.25% BLEU-4 and 69.83% ROUGE-L, improved factual alignment in qualitative analysis, and the highest expert-rated human evaluation scores.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R252` · **[EVOKE](https://arxiv.org/abs/2411.10224)** · arXiv 2411.10224 (Nov 2024) · **in v2: E7**
  - **What:** multi-view contrastive learning plus the patient's indication.
  - **Result:** Our proposed EVOKE surpasses recent state-of-the-art methods across multiple datasets, achieving a 2.9% F{1} RadGraph improvement on MIMIC-CXR, a 7.3% BLEU-1 improvement on MIMIC-ABN, a 3.1% BLEU-4 improvement on Multi-view CXR, and an 8.2% F{1,mic-14} CheXbert improvement on Two-view…
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** Radiology reports are crucial for planning treatment strategies and facilitating effective doctor-patient communication.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R253` · **[CMCL](https://arxiv.org/abs/2206.14579)** · arXiv 2206.14579 (Jun 2022) · **in v2: E4**
  - **What:** competence-based easy-to-hard curriculum for report generation (supervised, 2022).
  - **Setup:** Medical report generation task, which targets to produce long and coherent descriptions of medical images, has attracted growing research interests recently.
  - **Technical:** To alleviate the data bias and make best use of available data, we propose a Competence-based Multimodal Curriculum Learning framework (CMCL).
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*
- `R254` · **[R2Gen](https://arxiv.org/abs/2010.16056)** · Chen et al., EMNLP 2020 · arXiv 2010.16056 (Oct 2020) · **in v2: E1**
  - *Generating Radiology Reports via Memory-driven Transformer*
  - **What:** A CNN encoder plus a transformer decoder with a relational memory that carries cross-sample knowledge; the first strong end-to-end CXR reporter, and the paper that made IU-Xray/MIMIC "findings-only" evaluation standard.
  - **Result:** Further analyses also demonstrate that our approach is able to generate long reports with necessary medical terms as well as meaningful image-text attention mappings.
  - **Cost:** ResNet-101 + 3+3 layers; hours on one GPU.
  - **Watch:** no clinical metrics in the original; the numbers above are second-hand and split-dependent.
  - **Setup:** Writing imaging reports is time-consuming and can be error-prone for inexperienced radiologists.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R255` · **[Decision-first CT](https://arxiv.org/abs/2611.36668)** · Lee et al. · arXiv 2611.36668 (Nov 2026) · **in v2: E12**
  - *Closing the Perception-Report Gap in Chest CT Reporting through Autoregressive Finding Decisions*
  - **What:** Qwen3-VL-8B first answers yes or no for 18 findings, then writes the report; a cost-weighted loss puts each finding's decision at a chosen threshold. Maths: METHODS §9.
  - **Result:** CT-RATE report-label macro-F1 0.625 against 0.391 when writing directly; RadGraph-F1 0.191 against 0.237, and BLEU-4 lower.
  - **Watch:** CT, not chest X-ray; supervised training only.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R256` · **[CARE](https://arxiv.org/abs/2612.05878)** · Zhu et al., MICCAI 2026 · arXiv 2612.05878 (Dec 2026)
  - **What:** retrieval with a momentum memory queue plus a disease-aware alignment objective against repeated-report collapse. Trained on IU-Xray and tested on MIMIC-CXR-RRG, it "nearly doubles" clinical entity extraction with no further training.
  - **Setup:** Despite recent progress in medical vision-language models, generated reports often contain factual inconsistencies and repetitive templated findings, indicating weak grounding to image evidence.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
  - *No number in the abstract (checked 2026-12-14).*
- `R257` · **[RAR²](https://arxiv.org/abs/2611.39795)** · Zhangyue Yin et al., 29 Nov 2026 · arXiv 2611.39795 (Nov 2026)
  - *RAR^2: Reliability-Aware Rubrics as Rewards for Reinforcement Learning*
  - **What:** LLMs are increasingly deployed across open-ended tasks, where high-quality outputs must satisfy multiple, task-specific criteria. Rubric-based evaluation makes these criteria explicit and is used to assess complex outputs in specialized, high-stakes domains.
  - **Result:** Additional analyses demonstrate that RAR^2 delivers consistent performance gains across judge reasoning-effort settings and improves agreement with expert assessments across judge models.
  - **Note:** RankBuffer (2609.36652), Rubric Curriculum RL (2611.06244, ICML 2026), OPD Before RL (2610.02781), length control for open-ended RL (2609.34718), Multimodal Reward Hacking (2607.09492), Debate Training Reduces Reward Hacking (2608.17776): abstracts only.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R258` · **[MiniMax-M1](https://arxiv.org/abs/2611.20771)** ·  NVIDIA et al., 16 Nov 2026 · arXiv 2611.20771 (Nov 2026)
  - *Nemotron 3.5 Bolt E4B 4GB: An Open and Efficient Small Language Model for Fast Conversational Agents*
  - **What:** We introduce Nemotron 3.5 Bolt E4B 4GB, an open and efficient small language model further post-trained from Gemma-4-E4B-it and optimized for speed and intelligence per GB of memory used for fast conversational agents. The model carries forward Gemma's strong conversational capabilities and further improves multi-turn tool use, instruction following, and…
  - **Result:** Experiments on 21 benchmarks show that Nemotron 3.5 Bolt E4B 4GB achieves the highest average accuracy while generating the fewest output tokens in both reasoning and non-reasoning modes, compared with Gemma-4-E4B-it and Qwen3.5-4B. With DFlash, Bolt E4B achieves $2.74x$ the per-user decode speed of inference…
  - **Note:** API records or abstracts only. Architecture or very large-scale recipes that do not plug into a LoRA on Qwen3.5-4B.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 15: rebuilt from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R259` · **[RadRef](https://arxiv.org/abs/2611.13168)** · Shelly Schwartz et al., 9 Nov 2026 · arXiv 2611.13168 (Nov 2026)
  - *RadRef: A Reference-Free Metric for Radiology Report Generation*
  - **What:** AI-generated radiology reports are commonly evaluated against radiologist-authored references, limiting the applicability of standard reference-based metrics when no reference is available. We introduce RadRef, a reference-free metric that scores report claims against image-derived beliefs over a clinical finding vocabulary, weighted by relevance to the…
  - **Result:** On ReXVal, RadRef achieves $73.1%$ agreement with radiologist rankings among non-tied same-radiograph report pairs, with $61.8%$ pair coverage and $64.3%$ tie-inclusive agreement. Its non-tied agreement is close to GREEN ($73.9%$) and RadFact ($72.6%$), with its strongest relative results on omissions.
  - **Note:** Nov 2026). Reference-free; agreement on a par with GREEN; model not stated.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** We further evaluate $100$ model-generated and $100$ radiologist-authored reports from $100$ MIMIC-CXR studies, independently annotated by two board-certified radiologists.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R260` · **[RG-MVR](https://arxiv.org/abs/2611.09993)** · Fan et al., 2026-11-03 · arXiv 2611.09993 (Nov 2026)
  - **What:** retrieval plus multi-view evidential reasoning. MIMIC-CXR clinical F1 0.483, BLEU-4 0.118.
  - **Result:** On MIMIC-CXR, RG-MVR achieved a clinical-label F1 of 0.483 and a BLEU-4 of 0.118 (IU X-ray: 0.202 and 0.110). In an exploratory external cohort of 22 examinations, clinical-label agreement declined markedly (F1, 0.071) and unsupported statements remained common, although physicians found fewer unsupported temporal…
  - **Setup:** Chest radiograph report generation is hampered by retrieved reports that resemble the current image but are clinically inconsistent with it, and by diagnostic-label imbalance.
  - **Technical:** We present RG-MVR, a retrieval-grounded framework comprising Retrieval-Augmented Evidence Grounding, which combines dense memory summaries with visually gated sparse retrieved evidence; Adaptive Multi-view Evidential Reasoning, which weights image, memory, and retrieved evidence per case; and a Clinical Prompt Learner, which…
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R261` · **[RAR²](https://arxiv.org/abs/2611.06244)** · Sumeet Ramesh Motwani et al., 4 Nov 2026 · arXiv 2611.06244 (Nov 2026)
  - *Rubric Curriculum RL: Exploiting the Generation-Verification Gap in Non-Verifiable Domains*
  - **What:** Reinforcement learning with verifiable rewards (RLVR) has led to significant gains in math and code generation. Extending these gains to open-ended domains remains challenging: ground-truth verification is unavailable, human annotation is expensive, and learned reward models are prone to reward hacking.
  - **Result:** Whereas baselines plateau within a few hundred steps, RcRL preserves output entropy and keeps improving past 1000 steps. On creative writing, RcRL achieves a 70.5% human win rate against the base model, with gains across benchmarks and judges.
  - **Note:** ICML 2026), OPD Before RL (2610.02781), length control for open-ended RL (2609.34718), Multimodal Reward Hacking (2607.09492), Debate Training Reduces Reward Hacking (2608.17776): abstracts only. Ideas: reliability-aware rubric weights, cheaper ranking judges, rubric curricula, length control.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R262` · **[RadCarve](https://arxiv.org/abs/2610.29165)** · Jinwei Yang et al., 21 Oct 2026 · arXiv 2610.29165 (Oct 2026)
  - *Carving Radiology Reports at Their Evidential Joints: Anatomical Region Sets as Generation Units*
  - **What:** Organizing radiology reports into independently generated units offers a way to generate fine-grained clinical content and bind it to visual evidence. However, existing methods typically adopt generation-unit structures not directly specified in natural reports or their annotations, introducing additional modeling compromises.
  - **Result:** Compared with strong baselines, RadCarve improves CXRFEScore by 9.4% in unit generation given region sets and achieves 2.4 times the end-to-end binding F1.
  - **Note:** Oct 2026). Generation units built from anatomical region sets, with fewer than 1/6 of the large baselines' parameters; claims the lead on Chest ImaGenome and PadChest-GR, but the abstract gives no report numbers.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** It also achieves leading report-generation results on Chest ImaGenome and PadChest-GR, using fewer than one-sixth as many parameters as large-scale baselines.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R263` · **[CPVB-RG](https://arxiv.org/abs/2610.28289)** · 2026 · arXiv 2610.28289 (Oct 2026)
  - **What:** Cross-Prior Visual Bridge with *Progression-Guided Focus Attention* (contrast progression-difference attention against shared-spatial attention) plus two cross-attention units connecting longitudinal evidence to clinical semantics.
  - **Result:** On MIMIC-CXR, CPVB-RG achieves 0.2847 F1RadGraph and 0.6692 VLScore, with statistically significant gains over the closest decoder-matched prior-aware baseline.
  - **Cost:** 82M decoder.
  - **Watch:** 82M is the *decoder*, not the total; RadGraph-favouring architectures look better on RadGraph.
  - **Setup:** Experiments on MIMIC-CXR and IU X-Ray show consistent improvements across language and clinical metrics.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R264` · **[HuatuoGPT-o1](https://arxiv.org/abs/2610.05966)** · Junying Chen et al., 5 Oct 2026 · arXiv 2610.05966 (Oct 2026)
  - *HuatuoGPT-3: RL-Only Domain Adaptation from Base Models*
  - **What:** Domain adaptation aims to turn a general-purpose large language model (LLM) into an expert for a target domain. While the dominant SFT+RL pipeline offers a convenient cold start, it may reduce exploration diversity and introduces additional complexity through multi-stage optimization.
  - **Result:** On medical adaptation, OnePO achieves 67.2 on HealthBench (Total) with only 20K training samples, outperforming SFT+RL and pure RL by 2.7 and 7.4 points, respectively. We further scale OnePO to produce HuatuoGPT-3, an open-source medical LLM series whose 27B variant reaches 70.1 on HealthBench (Total) and 71.4 on…
  - **Note:** RL-only adaptation that uses teacher outputs, an SFT–RL hybrid and out of scope.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R265` · **[Homogeneous Semantic Alignment and Hierarchical Expert Routing for…](https://arxiv.org/abs/2610.04499)** · arXiv 2610.04499 (Oct 2026)
  - **What:** homogeneous semantic alignment with hierarchical expert routing.
  - **Result:** Extensive experiments on three mainstream benchmark datasets demonstrate that HSA-HER achieves state-of-the-art performance, accurately depicting complex imaging details and key diagnostic information.
  - *Read from a search snippet only (round 10); check the abstract before relying on it.*
  - **Setup:** Radiology report generation (RRG) aims to convert medical images into diagnostic texts to assist in clinical decision-making and alleviate the workload of physicians.
  - **Technical:** Second, for heterogeneous clinical evidence composed of visual features, local entities, and global retrievals, we design a hierarchical expert routing mechanism guided by these disease semantic anchors.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R266` · **[TrustMed-RL](https://arxiv.org/abs/2610.04387)** · arXiv 2610.04387 (Oct 2026)
  - **What:** a 13-level difficulty curriculum for RL diagnosis.
  - **Result:** Our 8B vision--language policy, trained with clinically adapted GiGPO and coverage-adjusted diagnostic rewards, achieves 37.1% diagnostic accuracy on 2,500 evaluation cases, outperforming all evaluated open-weight baselines and improving over supervised fine-tuning by 12.4 percentage points..
  - **Setup:** Furthermore, it surpasses all evaluated baselines on MTMedDialog and multiple larger 27--32B models on AgentClinic.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R267` · **[RAR²](https://arxiv.org/abs/2610.02781)** · Xinpeng Wang et al., 2 Oct 2026 · arXiv 2610.02781 (Oct 2026)
  - *OPD Before RL: Warm-Starting Rubric-Based RL with On-Policy Distillation*
  - **What:** Many useful language-model tasks cannot be evaluated by exact outcome verification. Rubric-based reinforcement learning (RL) addresses this issue by scoring open-ended responses against explicit criteria.
  - **Result:** This reduces the overall SFT + RL score from 0.830 to 0.404, while the RP-OPD + RL score decreases only slightly from 0.894 to 0.889. *(paper text, 2026-12-14; number not found in a table)*
  - **Note:** length control for open-ended RL (2609.34718), Multimodal Reward Hacking (2607.09492), Debate Training Reduces Reward Hacking (2608.17776): abstracts only. Ideas: reliability-aware rubric weights, cheaper ranking judges, rubric curricula, length control.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R268` · **[RAR²](https://arxiv.org/abs/2609.36652)** · Zixuan Yang et al., 29 Sep 2026 · arXiv 2609.36652 (Sep 2026)
  - *RankBuffer: Efficient Ranking-Based Rewards for Open-Ended Generation*
  - **What:** Open-ended generation lacks canonical answers, making pointwise rewards difficult to calibrate for group-based reinforcement learning. Directly ranking same-query rollouts provides a more suitable relative reward signal, but existing ranking-based reward methods can incur substantial judging cost.
  - **Result:** LLM + look-ahead achieves a lower average score ( 54.98 ) than LLM ( 56.60 ), indicating that providing the next epoch’s unranked rollouts as context for buffer updates does not improve downstream performance in this setting. *(table checked, 2026-12-14)*
  - **Note:** Rubric Curriculum RL (2611.06244, ICML 2026), OPD Before RL (2610.02781), length control for open-ended RL (2609.34718), Multimodal Reward Hacking (2607.09492), Debate Training Reduces Reward Hacking (2608.17776): abstracts only.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R269` · **[Jev as a report judge](https://arxiv.org/abs/2609.27607)** *(was mislabelled "CheXagent"; fixed 2026-12-15)* · Jiaju Huang et al., 23 Sep 2026 · arXiv 2609.27607 (Sep 2026)
  - *Can Jev Judge Radiology Reports? Evaluating a System One Model for Clinical Factuality*
  - **What:** An AI-generated radiology report can resemble a physician's report while omitting an abnormality, adding an unsupported finding, or reversing its presence. Measuring these factual differences is essential for evaluating report generators.
  - **Result:** A single-question configuration reaches Kendall correlations of 0.573 on RadEvalX and 0.398 on RadEvalExpert with expert error counts, outperforming an open natural language inference judge under matched decomposition and aggregation. One support question per statement retains similar expert agreement to seven while…
  - **Note:** seen only in search snippets, UNVERIFIED.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** We study Jev, a System One decision model, as a simple, low-cost judge of agreement with physician-written reference reports.
  - **Technical:** Our evaluator checks whether each statement is supported by the other report and combines these judgments in both directions to capture unsupported claims and omissions.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R270` · **[MAC-RRG](https://arxiv.org/abs/2609.26124)** · Futian Wang et al., 20 Sep 2026 · arXiv 2609.26124 (Sep 2026)
  - *MAC-RRG: Iterative Multi-Agent Collaboration for X-ray Radiology Report Generation*
  - **What:** Replaces one-shot knowledge-graph lookup with an iterative loop: a draft report, then a knowledge-graph agent and a knowledge agent refine it over several rounds. Aims at the two defects it names, medical hallucination in LLM-only models and static, one-round retrieval in graph-augmented ones.
  - **Result:** When all three components are jointly used, the model achieves the best overall performance on most NLG metrics, with BLEU-1, BLEU-2, BLEU-3, BLEU-4, ROUGE-L, and METEOR scores further improved to 0.375, 0.232, 0.154, 0.105, 0.267, and 0.151, respectively. *(table checked, 2026-12-14)*
  - **Watch:** Several LLM calls per study, so the cost per report is high and the gain is not free. No RL.
  - **Use:** A cheap non-RL comparator for the retrieval row of the table.
  - **Setup:** Specifically, the framework first generates a preliminary radiology report from input X-ray images via a vision encoder and a basic LLM.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R271` · **[TALON](https://arxiv.org/abs/2609.20826)** · Nien-Tsyr Sun et al., 22 Jul 2026 · arXiv 2609.20826 (Sep 2026)
  - *TALON: A Temporally Aware Longitudinal Framework for Radiology Report Generation*
  - **What:** Most report models read one study or the most recent prior, or squash a fixed-length history into one vector. TALON keeps a variable number of priors so it can compare intervals and catch subtle change.
  - **Result:** The gains in CE precision, recall, F1 and RadGraph-F1 over MLRG and PriorRG are statistically significant at p ≤ 0.05. *(paper text, 2026-12-14; number not found in a table)*
  - **Watch:** The card used to hold the word "TALON" and a dash where the result belongs. Longitudinal models need priors, which IU-Xray does not have.
  - **Use:** Only if MIMIC-CXR priors enter E2.
  - **Setup:** Current radiology report generation (RRG) models usually produce descriptive reports based on a single examination or only the most recent prior examination, limiting their ability to perform accurate and meaningful longitudinal comparisons and detect subtle interval changes.
  - **Technical:** The specially designed channel-specific attention estimates the relevance of each prior examination, while a learned prior-specific gate adaptively integrates informative longitudinal evidence and suppresses redundancy.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R272` · **[RadMatch](https://arxiv.org/abs/2609.01470)** · Charles Corbiere et al., 1 Sep 2026 · arXiv 2609.01470 (Sep 2026)
  - *RadMatch: Auditable Radiology Report Evaluation via Finding-Level Matching*
  - **What:** Turns evaluation into a record a human can audit: extract findings from the reference and the candidate, match them by clinical equivalence, grade each match on ten levels, and report the matches rather than one number.
  - **Result:** Radiologists auditing its decisions on 60 studies confirm 98.5% of its matches and 93.6% of the errors it counts.
  - **Watch:** The card used to carry a fragment of another paragraph. A 31B judge per report is too slow for a loop, but fine for a final table.
  - **Use:** E13 if an auditable metric is wanted next to RadGraph.
  - **Setup:** As AI systems are increasingly used to draft radiology reports, reliably evaluating their clinical quality remains a critical challenge.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R273` · **[CheXGround](https://arxiv.org/abs/2608.30758)** · Adonay Demewez Gebremedhin et al., 31 Aug 2026 · arXiv 2608.30758 (Aug 2026)
  - *CheXGround: Anatomical Region Tokens for Grounded Longitudinal Chest X-ray Interpretation*
  - **What:** Adds anatomical region tokens so that longitudinal comparison and visual grounding share one representation: the model can say which region changed, and point at it, across two studies.
  - **Watch:** The card used to hold one line, not a card. Needs priors and region labels.
  - **Use:** Background for E16 (image-report agreement), not a method to run.
  - **Setup:** We introduce CheXGround, a region-grounded longitudinal chest X-ray language model that represents paired studies through corresponding anatomical regions.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*
- `R274` · **[DRRG](https://arxiv.org/abs/2608.24105)** · 2026 · arXiv 2608.24105 (Aug 2026)
  - **What:** Formulates RRG as iterative masked-token denoising with a diffusion LLM; adds a clinical-entities-aware complementary mask (better supervision coverage of clinically important tokens) and a concept-conditioning module injecting image-derived concepts.
  - **Result:** MIMIC-CXR BLEU-4 0.210, CheXpert-F1 0.549, RadGraph-F1 0.281, GREEN 0.360, RaTEScore 0.604 — beating compared methods on most metrics despite a substantially smaller LLM decoder. Also run on CheXpert Plus. (Size/cost: many denoising steps unless distilled;
  - **Watch:** green 0.360 while Green is precision-degenerate (see N3); RL on discrete diffusion LMs is very young (round-2 note: StepRS-GRPO is diffusion-only and untested here).
  - **Setup:** Most existing methods rely on autoregressive (AR) frameworks that generate reports token by token and cannot revise earlier content, making them prone to error propagation and inconsistent with the iterative refinement process of radiological reporting.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R275` · **[UR²-MLLM](https://arxiv.org/abs/2608.22217)** · Findings of EMNLP 2026, `2026.findings-emnlp.696`. · arXiv 2608.22217 (Aug 2026)
  - *uncertainty-aware revisit reasoning*
  - **What:** Three stages on Qwen2.5-VL-3B: uncertainty-aware perception, grounded reasoning, then GRPO.
  - **Result:** SOTA on MIMIC/IU-Xray vs MAIRA-2 7B and HuatuoGPT-Vision-7B.
  - **Watch:** no numbers captured; read the tables before citing.
  - **Setup:** Radiologists generate diagnostic reports through iterative and selective revisiting of suspicious regions to refine their interpretations.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R276` · **[RAR²](https://arxiv.org/abs/2608.17776)** · Zachary Kenton et al., 18 Aug 2026 · arXiv 2608.17776 (Aug 2026)
  - *Debate Training Reduces Reward Hacking in RLAIF*
  - **What:** We demonstrate that RL finetuning an LLM using debate, a two-player adversarial game between a generator and a critic adjudicated by a weaker LLM judge, reduces reward hacking compared to a reinforcement learning from AI feedback (RLAIF) baseline. Reward hacking is a central obstacle in RLAIF: as training progresses, the policy learns to exploit systematic…
  - **Result:** We train a Gemini~2.5 Flash-class policy with a frozen, weaker Gemini~2.5 Flash Lite judge, comparing a single-player RLAIF baseline against debate. While the baseline quickly hacks the judge, debate maintains judge performance throughout training, leading to a higher peak validation accuracy (45% performance gap…
  - **Note:** reliability-aware rubric weights, cheaper ranking judges, rubric curricula, length control.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R277` · **[DobicVLM](https://arxiv.org/abs/2607.18988)** · arXiv *, *, 2026 · arXiv 2607.18988 (Jul 2026)
  - *2607.18988*
  - **What:** SFT on MedGemma-4B then GRPO with rule-based rewards: structural verification, an anatomical checklist, semantic similarity and length constraints — no neural reward model.
  - **Result:** Trained on 1,000 image–report pairs from a private dataset; blinded expert review on 69 held-out cases; best impression accuracy 27.2% and medical terminology 86.5%, beating Gemini 2.5 Flash and the MedGemma-4B baseline on most criteria, with minor losses in …
  - **Watch:** private data, 69 cases, no public split. Not reproducible; cite as a design precedent only.
  - **Setup:** We introduce DobicVLM, a vision-language model combining supervised fine-tuning on MedGemma-4B with Group Relative Policy Optimization (GRPO) and clinically-grounded programmatic rewards.
  - **Technical:** Our approach uses interpretable, rule-based reward components; structural verification, anatomical checklist, semantic similarity, and length constraints to enforce clinical standards without neural reward models.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R278` · **[RAR²](https://arxiv.org/abs/2607.09492)** · Jiayu Yao et al., 10 Jul 2026 · arXiv 2607.09492 (Jul 2026)
  - *Multimodal Reward Hacking in Reinforcement Learning*
  - **What:** Reinforcement learning (RL) is increasingly used to align multimodal large language models (MLLMs), but higher rewards do not always imply better task performance. This risk is amplified when visual evidence is evaluated by text-only or weakly grounded rewards.
  - **Result:** We study reward hacking in MLLM RL across safety VQA, chart VQA, and stress-test settings, varying reward design, data ambiguity, model scale (2B-32B), and RL algorithm (GRPO, RLOO, DAPO). Outcome-only rewards cause severe hacking, reaching 48.1% Reward Hacking Rate (RHR), while NRFR exceeding RHR shows that RL…
  - **Note:** abstracts only. Ideas: reliability-aware rubric weights, cheaper ranking judges, rubric curricula, length control.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** Scaling reduces but does not eliminate hacking: even the 32B model retains a 54.9% worse rate under outcome-only rewards, whereas answer-aware rewards improve the oracle trend at every scale.
  - **Technical:** We introduce Newly Rewarded Failure Rate (NRFR), which measures failures among samples whose proxy reward improves over the SFT baseline.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R279` · **[STAR3](https://arxiv.org/abs/2607.02024)** · 2026 · arXiv 2607.02024 (Jul 2026)
  - *Spatio-Temporal and Clinical Conditioning for Fine-Grained Radiology …*
  - **What:** Object detector identifies anatomical regions; retrieves relevant report sentences conditioned on current clinical indication and the change between prior and current.
  - **Result:** Experiments on the MIMIC-CXR dataset demonstrate that STAR3 outperforms current retrieval-based approaches on retrieval, NLP and clinical metrics, highlighting the value of conditioning retrieval anatomically, temporally and clinically for advancing automated radiology report generation.
  - **Watch:** MIMIC only.
  - **Setup:** Radiology is vital to modern healthcare, but rising imaging demand and persistent workforce shortages strain reporting capacity and clinical workflows.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R280` · **[DiffusionGemma-26B](https://arxiv.org/abs/2607.01436)** · 2026 · arXiv 2607.01436 (Jul 2026)
  - *Discrete Diffusion Language Models for Interactive Radiology Report …*
  - **What:** Adapts a mixture-of-experts diffusion LM (DiffusionGemma-26B, 3.8B active) with LoRA and compares it to its same-size AR sibling (Gemma-4-26B) under an identical recipe on medical VQA.
  - **Result:** diffusion matches or exceeds AR on all benchmarks (SLAKE 0.700→0.863 fine-tuned vs AR 0.817; VQA-RAD 0.649 vs 0.649; VQA-Med 0.666 vs 0.631); decoding 3.5–4.4× faster; the fine-tuned 3.8B-active model is competitive with frontier VLMs.
  - **Watch:** VQA, not RRG; scored by an LLM judge (Claude Sonnet 4.6), so verbosity effects are only partly controlled.
  - **Setup:** We adapt a mixture-of-experts diffusion language model, DiffusionGemma-26B, and benchmark it against its same-size AR sibling Gemma-4-26B under an identical LoRA recipe on medical visual question answering datasets, scored by a verbosity-robust LLM judge.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R281` · **[Baichuan-M4](https://arxiv.org/abs/2606.08982)** · Aiyuan Yang et al., 8 Jun 2026 · arXiv 2606.08982 (Jun 2026)
  - *Baichuan-M4: A Clinical-Grade Medical Agent System for Continuous Care*
  - **What:** Baichuan-M4 is Baichuan Intelligence's clinical-grade medical large model, designed for continuous care rather than single-turn medical question answering. It is built as a coordinated medical agent system around three pillars: Baichuan-Harness, a unified runtime that keeps reinforcement-learning training and real-world deployment consistent while enforcing…
  - **Result:** On a cross-dimensional medical evaluation suite, Baichuan-M4 attains leading results in static medical knowledge and safety, dynamic OSCE-style consultation, long-context clinical memory, evidence-based retrieval, medical document OCR, and multimodal image understanding, while lowering the hallucination rate to 3.3%.
  - **Note:** a continuous-care agent system with span-level reward modelling (SPAR++). Abstract only; agent scope.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 15: rebuilt from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R282` · **[Citations of RL-ACRGNet and Ren et al.](https://arxiv.org/abs/2606.02035)** · Yogesh Kumar Meena et al., 1 Jun 2026 · arXiv 2606.02035 (Jun 2026)
  - *RL-ACRGNet: Reinforcement Learning-Based Chest Radiology Report Generation Network*
  - **What:** Medical imaging interpretation is a foundational pillar of modern clinical diagnostics, yet the manual generation of radiology reports remains a time-consuming process prone to interpretation inconsistencies. Within the field of medical AI, automating these descriptions through deep learning promises to streamline clinical workflows and standardise…
  - **Result:** Using a dual-network approach to refine visual-semantic embeddings through a metric-based reward mechanism, we demonstrate that RL-ACRGNet consistently outperforms state-of-the-art baselines on the IU-Xray dataset, achieving quantitative improvements in BLEU-4 (0.47%), METEOR (0.17%) and ROUGE-L (0.518).
  - **Note:** The paper v2 enhances. Explained in papers/3-rl-acrgnet.md; plan in OBJECTIVE.md.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** To address these issues, we propose RL-ACRGNet, an improved encoder-decoder model that integrates a pre-trained DenseNet encoder with a multilevel LSTM decoder within an off-policy reinforcement learning framework.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R283` · **[AnchorDiff](https://arxiv.org/abs/2605.17071)** · Yu et al., 2026-05-16 · arXiv 2605.17071 (May 2026)
  - **What:** masked-diffusion report generation that protects RadGraph entities from masking and rewrites unstable tokens at inference. Claims SOTA on MIMIC-CXR.
  - **Result:** Extensive experiments on the MIMIC-CXR and MIMIC-RG4 benchmarks demonstrate that AnchorDiff achieves state-of-the-art (SOTA) performance, showing the effectiveness of clinically anchored masked diffusion for radiology report generation.
  - **Setup:** Radiology report generation (RRG) aims to automatically produce clinically accurate textual reports from medical images.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R284` · **[ECHO](https://arxiv.org/abs/2604.09450)** · ECCV 2026; code `github.com/midea-ai/ECHO` · arXiv 2604.09450 (Apr 2026)
  - **What:** Converts a pretrained autoregressive model into a one-step-per-block decoder. *Direct Conditional Distillation* builds non-factorized supervision from on-policy teacher trajectories to beat the mean-field bias of token-factorized denoisers; *Response-Asymmetric Diffusion* cuts training FLOPs.
  - **Result:** RaTE +64.33%, SemScore +60.58%, up to 8× inference speedup (390% in the paper's own phrasing) with negligible clinical-accuracy loss; training FLOPs −72.3% (~3.61× faster training). Bilingual EN/ZH. (Size/cost: one decoding step per block;
  - **Watch:** the headline gains are on RaTE/SemScore, not GREEN; a +64% single-group claim needs replication.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R285` · **[Baichuan-M3](https://arxiv.org/abs/2602.06570)** · Baichuan-M3 Team et al., technical report, 2026 · arXiv 2602.06570 (Feb 2026)
  - *Modeling Clinical Inquiry for Reliable Medical Decision-Making*
  - **What:** The successor to the Baichuan-M2 large verifier system. The Rubric Verifier is inherited from M2: rubric items carry signed weights, an LLM judge gives a binary verdict per item, and the total is min–max normalised.
  - **Result:** HealthBench score / refuted-claim rate (Table 2): Baichuan-M2-32B 60.1 / 5.73%; M3 without Fact-Aware RL 66.2 / 4.68%; Baichuan-M3-235B 65.1 / 2.45% (uncertain 2.07%); GPT-5.2-High 63.3 / 2.37%. HealthBench-Hard 44.4 (Section 1).
  - **Watch:** Text-only and 235B; search-based verification does not apply to images. Fact-Aware RL cost 1.1 HealthBench points (66.2 → 65.1) in exchange for roughly halving the refuted rate (4.68% → 2.45%).
  - **Technical:** We introduce Baichuan-M3, a medical-enhanced large language model engineered to shift the paradigm from passive question-answering to active, clinical-grade decision support.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R286` · **[TRACE-temporal](https://arxiv.org/abs/2602.02963)** · OFM Riaz Rahman Aranya et al., 3 Feb 2026 · arXiv 2602.02963 (Feb 2026)
  - *TRACE: Temporal Radiology with Anatomical Change Explanation for Grounded X-ray Report Generation*
  - **What:** Combines temporal comparison, change classification (worse, better, stable) and spatial localisation of each finding, given a prior and a current study. The authors report it is the first to do all three at once.
  - **Result:** Above 90% grounding accuracy. Its ablation finds an emergent effect: change detection appears only when comparison and grounding are trained together, and neither alone is enough.
  - **Watch:** The card used to hold the word "TRACE" and a dash. One ablation, a small cohort, and a 2026 conference chapter.
  - **Use:** The emergent-effect claim is the interesting part; it argues for joint training in E16.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R287` · **[Longitudinal eval](https://arxiv.org/abs/2601.16753)** · Xinyi Wang et al., 23 Jan 2026 · arXiv 2601.16753 (Jan 2026)
  - *Standardizing Longitudinal Radiology Report Evaluation via Large Language Model Annotation*
  - **What:** Longitudinal report models are hard to compare because no test set marks whether a finding changed. The paper has an LLM annotate change labels for longitudinal evaluation, so that models can be scored on change rather than on wording.
  - **Result:** We evaluate and compare five mainstream LLMs on these two tasks using 500 manually annotated reports. Considering both efficiency and performance, Qwen2.5-32B was subsequently selected and used to annotate another 95,169 reports from the public MIMIC-CXR dataset.
  - **Watch:** The card used to hold one line and no result. LLM-annotated labels need a human-agreement check before they become a table row.
  - **Use:** Only if v2 claims change detection.
  - **Setup:** Longitudinal information in radiology reports refers to the sequential tracking of findings across multiple examinations over time, which is crucial for monitoring disease progression and guiding clinical decisions.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R288` · **[Olmo 3](https://arxiv.org/abs/2512.13961)** · Team Olmo et al., 15 Dec 2025 · arXiv 2512.13961 (Dec 2025)
  - *Olmo 3*
  - **What:** We introduce Olmo 3, a family of state-of-the-art, fully-open language models at the 7B and 32B parameter scales. Olmo 3 model construction targets long-context reasoning, function calling, coding, instruction following, general chat, and knowledge recall.
  - **Result:** Our flagship model, Olmo 3 Think 32B, is the strongest fully-open thinking model released to-date.
  - **Note:** OlmoRL adds active sampling, inflight updates and continuous batching (section headings read). Mostly overlaps DAPO dynamic sampling (C2).
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 15: rebuilt from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R289` · **[MAIRA-X](https://arxiv.org/abs/2511.21735)** · Harshita Sharma et al., 21 Nov 2025 · arXiv 2511.21735 (Nov 2025)
  - *A Multimodal AI Assistant for Longitudinal Chest X-Ray Reporting with Lines and Tubes*
  - **What:** Radiologists face growing workloads, and writing chest X-ray reports is repetitive, particularly when tracking medical devices such as lines and tubes across serial exams. AI-generated draft reports could ease this burden if they are accurate and clinically evaluated.
  - **Result:** 3.0%; p = 0.006), but a similar share of acceptable sentences (97.4% vs.
  - **Note:** preprint). Trained on 2.43M private Mayo studies and not released.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** In a blinded retrospective study of 600 studies reviewed by nine radiologists, AI-generated reports have slightly more critical errors than original reports (4.6% vs.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R290` · **[CXRAgent](https://arxiv.org/abs/2510.21324)** · arXiv 2510.21324 (Oct 2025)
  - **What:** director-orchestrated multi-stage reasoning for CXR interpretation.
  - **Result:** To this end, we propose CXRAgent, a director-orchestrated, multi-stage agent for CXR interpretation, where a central director coordinates the following stages: (1) Tool Invocation: The agent strategically orchestrates a set of CXR-analysis tools, with outputs normalized and verified by the Evidence-driven Validator (EDV), which…
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - *Round 16: numbers and caveats from the arXiv abstract on 2026-12-14.*
- `R291` · **[C-SRRG](https://arxiv.org/abs/2510.00428)** · arXiv 2510.00428 (Oct 2025)
  - **What:** a structured-report dataset with views, indications and priors.
  - **Result:** We curate C-SRRG dataset by integrating comprehensive clinical context encompassing 1) multi-view X-ray images, 2) clinical indication, 3) imaging techniques, and 4) prior studies with corresponding comparisons based on patient histories.
  - **Setup:** Automated structured radiology report generation (SRRG) from chest X-ray images offers significant potential to reduce workload of radiologists by generating reports in structured formats that ensure clarity, consistency, and adherence to clinical reporting standards.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R292` · **[ReEvalMed](https://arxiv.org/abs/2510.00280)** *(was mislabelled "CheXagent"; fixed 2026-12-15)* · Ruochen Li et al., 30 Sep 2025 · arXiv 2510.00280 (Oct 2025)
  - *ReEvalMed: Rethinking Medical Report Evaluation by Aligning Metrics with Real-World Clinical Judgment*
  - **What:** Automatically generated radiology reports often receive high scores from existing evaluation metrics but fail to earn clinicians' trust. This gap reveals fundamental flaws in how current metrics assess the quality of generated reports.
  - **Note:** seen only in search snippets, UNVERIFIED.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R293` · **[RadEval](https://arxiv.org/abs/2509.18030)** · Xu (Justin) et al., EMNLP 2025 System Demonstrations (per the ACL Anthology listing in … · arXiv 2509.18030 (Sep 2025)
  - *A framework for radiology text evaluation*
  - **What:** One package for BLEU, ROUGE, BERTScore, F1CheXbert, F1RadGraph, RaTEScore, SRR-BERT, TemporalEntityF1, GREEN, RadCliQ and RadEvalBERTScore. RadEvalBERTScore uses a ModernBERT-base encoder trained with SimCSE on MIMIC-CXR, CheXpert and ReXGradient.
  - **Result:** Kendall τb against radiologist significant-error counts, pooled over 208 studies × 3 candidates; more negative is better (Table 2): GREEN −0.183, SRR-BERT −0.133, RadCliQ −0.107, RadEvalBERTScore −0.076.
  - **Watch:** Which encoder metrics agree with radiologists changes from one benchmark to the next (compare B8 Table 1), so none is safe as the only reward.
  - **Setup:** RadEval consolidates a diverse range of metrics, from classic n-gram overlap (BLEU, ROUGE) and contextual measures (BERTScore) to clinical concept-based scores (F1CheXbert, F1RadGraph, RaTEScore, SRR-BERT, TemporalEntityF1) and advanced LLM-based evaluators (GREEN).
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R294` · **[RoentMod](https://arxiv.org/abs/2509.08640)** · npj Digital Medicine, 2026 (s41746-026-02497-6) · arXiv 2509.08640 (Sep 2025)
  - **What:** Text-guided CXR editing (Stable Diffusion image encoder + CLIP text encoder + RoentGen denoising U-Net) that changes a named attribute while preserving patient identity; used to test whether interpretation models rely on off-target pathology as a shortcut, and whether training on edited images removes it.
  - **Result:** Incorporating RoentMod-generated counterfactual images during training mitigated this vulnerability, improving model discrimination across multiple pathologies by 3-19% AUC in internal validation and by 1-11% for 5 out of 6 tested pathologies in external testing.
  - **Watch:** image-space synthetic edits can introduce their own artefacts; validate edits with a radiologist subset.
  - **Setup:** In reader studies with board-certified radiologists and radiology residents, RoentMod-produced images appeared realistic in 93% of cases, correctly incorporated the specified finding in 89-99% of cases, and preserved native anatomy comparable to real follow-up CXRs.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R295` · **[Baichuan-M2](https://arxiv.org/abs/2509.02208)** · Baichuan-M2 Team et al., 2 Sep 2025 · arXiv 2509.02208 (Sep 2025)
  - *Baichuan-M2: Scaling Medical Capability with Large Verifier System*
  - **What:** As large language models (LLMs) advance in conversational and reasoning capabilities, their practical application in healthcare has become a critical research focus. However, there is a notable gap between the performance of medical LLMs on static benchmarks such as USMLE and their utility in real-world clinical decision-making.
  - **Result:** Building on this foundation, we develop Baichuan-M2, a 32B-parameter medical augmented reasoning model trained through a multi-stage reinforcement learning strategy with an improved Group Relative Policy Optimization (GRPO) algorithm. Evaluated on HealthBench, Baichuan-M2 outperforms all other open-source models and…
  - **Note:** origin of the patient-simulator plus clinical-rubric verifier system for a 32B model (HTML section list read). K5 reuses its rubric verifier and reports M2's numbers.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - **Technical:** Our framework comprises two key components: a Patient Simulator that creates realistic clinical environments using de-identified medical records, and a Clinical Rubrics Generator that dynamically produces multi-dimensional evaluation metrics.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R296` · **[CX-Mind](https://arxiv.org/abs/2508.03733)** · Wenjie Li et al., 31 Jul 2025 · arXiv 2508.03733 (Aug 2025)
  - *CX-Mind: A Pioneering Multimodal Large Language Model for Interleaved Reasoning in Chest X-ray via Curriculum-Guided Reinforcement Learning*
  - **What:** Chest X-ray (CXR) imaging is one of the most widely used diagnostic modalities in clinical practice, encompassing a broad spectrum of diagnostic tasks. Recent advancements have seen the extensive application of reasoning-based multimodal large language models (MLLMs) in medical imaging to enhance diagnostic efficiency and interpretability.
  - **Result:** Extensive experimental results demonstrate that CX-Mind significantly outperforms existing medical and general-domain MLLMs in visual understanding, text generation, and spatiotemporal alignment, achieving an average performance improvement of 25.1% over comparable CXR-specific models.
  - **Note:** not opened; ReXrank MIMIC 0.793) and DD-LLaVA-X (SNUH, not opened; 0.801). Below the kept models.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R297` · **[S-RRG-Bench](https://arxiv.org/abs/2508.02082)** · arXiv 2508.02082 (Aug 2025)
  - **What:** structured reports with severity, probability and location per finding.
  - **Result:** To assess the generated reports, we propose a specialized evaluation metric (S-Score) that not only measures disease prediction accuracy but also evaluates the precision of disease-specific details, thus offering a clinically meaningful metric for report quality that focuses on elements critical to clinical decision-making and…
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** Radiology report generation (RRG) for diagnostic images, such as chest X-rays, plays a pivotal role in both clinical practice and AI.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R298` · **[Kimi K2](https://arxiv.org/abs/2507.20534)** ·  Kimi Team et al., 28 Jul 2025 · arXiv 2507.20534 (Jul 2025)
  - *Kimi K2: Open Agentic Intelligence*
  - **What:** We introduce Kimi K2, a Mixture-of-Experts (MoE) large language model with 32 billion activated parameters and 1 trillion total parameters. We propose the MuonClip optimizer, which improves upon Muon with a novel QK-clip technique to address training instability while enjoying the advanced token efficiency of Muon.
  - **Result:** Based on MuonClip, K2 was pre-trained on 15.5 trillion tokens with zero loss spike. During post-training, K2 undergoes a multi-stage post-training process, highlighted by a large-scale agentic data synthesis pipeline and a joint reinforcement learning (RL) stage, where the model improves its capabilities through…
  - **Note:** read Section 3.2.2. The policy is its own rubric critic, and the critic is recalibrated on verifiable on-policy rollouts.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R299` · **[RLCF](https://arxiv.org/abs/2507.18624)** · Vijay Viswanathan et al., 24 Jul 2025 · arXiv 2507.18624 (Jul 2025)
  - *Checklists Are Better Than Reward Models For Aligning Language Models*
  - **What:** Language models must be adapted to understand and follow user instructions. Reinforcement learning is widely used to facilitate this -- typically using fixed criteria such as "helpfulness" and "harmfulness".
  - **Result:** We compare RLCF with other alignment methods applied to a strong instruction following model (Qwen2.5-7B-Instruct) on five widely-studied benchmarks -- RLCF is the only method to improve performance on every benchmark, including a 4-point boost in hard satisfaction rate on FollowBench, a 6-point increase on InFoBench…
  - **Note:** API record only. K1 and K2 cover the idea, and FORK notes that RLCF had to add anti-verbosity criteria.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R300` · **[RaR](https://arxiv.org/abs/2507.17746)** · Gunjal et al., preprint, 2025 · arXiv 2507.17746 (Jul 2025)
  - *Rubrics as Rewards: Reinforcement Learning Beyond Verifiable Domains*
  - **What:** A strong LLM turns each prompt plus its reference answer into a rubric of 7–20 self-contained items, each tagged Essential, Important, Optional or Pitfall. An LLM judge then scores GRPO rollouts against that rubric.
  - **Result:** HealthBench overall, Qwen2.5-7B policy (Table 1): SFT on expert answers 20.4%; Simple-Likert reward 23.9%; Reference-Likert 31.7%; RaR-Implicit with synthetic rubrics made without the reference 32.0%; with the reference 35.9%; with human rubrics 34.8%.
  - **Watch:** Gains depend on the rubric being grounded in a reference: without one, 32.0% instead of 35.9%. That suits us because every training study has a reference report.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R301` · **[GLM-V RLCS](https://arxiv.org/abs/2507.01006)** · GLM-V Team et al., technical report, 2025 (v6 2026-01-01) · arXiv 2507.01006 (Jul 2025)
  - *GLM-4.5V and GLM-4.1V-Thinking: Towards Versatile Multimodal Reasoning with Scalable Reinforcement Learning*
  - **What:** Multi-domain RL for VLMs with Reinforcement Learning with Curriculum Sampling (RLCS). Each sample gets an offline difficulty grade from pass@k runs of several models and an online grade from its own rollouts.
  - **Result:** In a pilot, "over half of all prompts achieve accuracy over 90% after just 200 training steps" (Section 5.3). A flawed multi-image QA reward collapsed training across all domains even though the STEM reward was good (Section 5.2, Figure 5).
  - **Watch:** Built for verifiable-answer domains. I found no ablation that puts a number on RLCS alone.
  - **Setup:** Meanwhile, the smaller GLM-4.1V-9B-Thinking remains highly competitive-achieving superior results to the much larger Qwen2.5-VL-72B on 29 benchmarks.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R302` · **[Structuring Radiology Reports: Challenging LLMs with Lightweight…](https://arxiv.org/abs/2506.00200)** · arXiv 2506.00200 (Jun 2025)
  - **What:** structuring models under 300M parameters, built on the RSNA RadReport template.
  - **Result:** To address these challenges, we explore lightweight encoder-decoder models (&lt;300M parameters)-specifically T5 and BERT2BERT-for structuring radiology reports from the MIMIC-CXR and CheXpert Plus datasets. We benchmark these models against eight open-source LLMs (1B-70B), adapted using prefix prompting, in-context…
  - **Setup:** Radiology reports are critical for clinical decision-making but often lack a standardized format, limiting both human interpretability and machine learning (ML) applications.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R303` · **[Writing-Zero](https://arxiv.org/abs/2506.00103)** · Ruipeng Jia et al., 30 May 2025 · arXiv 2506.00103 (Jun 2025)
  - *Writing-Zero: Bridge the Gap Between Non-verifiable Tasks and Verifiable Rewards*
  - **What:** Reinforcement learning with verifiable rewards (RLVR) has enabled large language models (LLMs) to achieve remarkable breakthroughs in reasoning tasks with objective ground-truth answers, such as mathematics and code generation. However, a significant gap remains for non-verifiable tasks, like creative writing and open-ended dialogue, where quality…
  - **Result:** Furthermore, on the Cultural & Creative Writing dataset, our Pairwise Writing GenRM achieved 1.1% and 0.9% higher accuracy than Skywork-Reward-Gemma-2-27B-v0.2 and INF-ORM-Llama3.1-70B, respectively. *(paper text, 2026-12-14; number not found in a table)*
  - **Note:** pairwise writing GenRM plus BRPO. API record only; K9 is better evidence on small judges.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R304` · **[SRRG](https://arxiv.org/abs/2505.24223)** · ACL 2025 · arXiv 2505.24223 (May 2025)
  - **What:** rewrites MIMIC-CXR and CheXpert Plus reports into a standard structure.
  - **Result:** To assess report quality, we propose F1-SRR-BERT, a metric that leverages SRR-BERT's hierarchical disease taxonomy to bridge the gap between free-text variability and structured clinical reporting.
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** Automated radiology report generation from chest X-ray (CXR) images has the potential to improve clinical efficiency and reduce radiologists' workload.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R305` · **[DART](https://arxiv.org/abs/2504.11786)** · Park et al., CVPR 2025 · arXiv 2504.11786 (Apr 2025)
  - **What:** retrieves reports with matching disease findings, then a self-correction module re-aligns the report with the image in embedding space.
  - **Result:** However, there remains significant potential to improve accuracy by ensuring that retrieved reports contain disease-relevant findings similar to those in the X-ray images and by refining generated reports.
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** The automatic generation of radiology reports has emerged as a promising solution to reduce a time-consuming task and accurately capture critical disease-relevant findings in X-ray images.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R306` · **[HuatuoGPT-o1](https://arxiv.org/abs/2412.18925)** · Junying Chen et al., 25 Dec 2024 · arXiv 2412.18925 (Dec 2024)
  - *HuatuoGPT-o1, Towards Medical Complex Reasoning with LLMs*
  - **What:** The breakthrough of OpenAI o1 highlights the potential of enhancing reasoning to improve LLM. Yet, most research in reasoning has focused on mathematical tasks, leaving domains like medicine underexplored.
  - **Result:** Finally, we introduce HuatuoGPT-o1, a medical LLM capable of complex reasoning, which outperforms general and medical-specific baselines using only 40K verifiable problems.
  - **Note:** 2024 origin of the medical verifier plus PPO. HuatuoGPT-3 (2610.05966, extends OnePO, ICML 2026): RL-only adaptation that uses teacher outputs, an SFT–RL hybrid and out of scope.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R307` · **[Libra](https://arxiv.org/abs/2411.19378)** · Xi Zhang et al., 28 Nov 2024 · arXiv 2411.19378 (Nov 2024)
  - *Libra: Leveraging Temporal Images for Biomedical Radiology Analysis*
  - **What:** Radiology report generation (RRG) requires advanced medical image analysis, effective temporal reasoning, and accurate text generation. While multimodal large language models (MLLMs) align with pre-trained vision encoders to enhance visual-language understanding, most existing methods rely on single-image analysis or rule-based heuristics to process…
  - **Result:** Extensive experiments on the MIMIC-CXR dataset demonstrate that Libra establishes a new state-of-the-art benchmark among similarly scaled MLLMs, setting new standards in both clinical relevance and lexical accuracy.
  - **Note:** ACL 2025). Needs a prior image; ReXrank MIMIC findings 1/RadCliQ-v1 0.897; 3–4B models now beat it.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** Libra combines a radiology-specific image encoder with a novel Temporal Alignment Connector (TAC), designed to accurately capture and integrate temporal differences between paired current and prior images.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R308` · **[PadChest-GR has 4](https://arxiv.org/abs/2411.05085)** · Daniel C. Castro et al., 7 Nov 2024 · arXiv 2411.05085 (Nov 2024)
  - *PadChest-GR: A Bilingual Chest X-ray Dataset for Grounded Radiology Report Generation*
  - **What:** Radiology report generation (RRG) aims to create free-text radiology reports from clinical imaging. Grounded radiology report generation (GRRG) extends RRG by including the localisation of individual findings on the image.
  - **Result:** We curate a public bi-lingual dataset of 4,555 CXR studies with grounded reports (3,099 abnormal and 1,456 normal), each containing complete lists of sentences describing individual present (positive) and absent (negative) findings in English and Spanish.
  - **Note:** logical precision 56%, recall 51% — MAIRA-2 v2 HTML
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** In this work, we present a dataset called PadChest-GR (Grounded-Reporting) derived from PadChest aimed at training GRRG models for CXR images.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R309` · **[Development and Validation of a Large Language Model for…](https://arxiv.org/abs/2409.18319)** · arXiv 2409.18319 (Sep 2024)
  - **What:** template-constrained decoding for lung CT nodules, about 10 points over the best baseline LLM.
  - **Result:** Our best LLM for creating fully-structured reports achieved high performance on cross-institutional datasets with an F1 score of about 97%, with neither formatting errors nor content hallucinations.
  - **Setup:** Current LLMs for creating fully-structured reports face the challenges of formatting errors, content hallucinations, and privacy leakage issues when uploading data to external servers.We aim to develop an open-source, accurate LLM for creating fully-structured and standardized LCS reports from varying free-text reports across…
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R310` · **[KARGEN](https://arxiv.org/abs/2409.05370)** · arXiv 2409.05370 (Sep 2024)
  - **What:** a frozen LLM plus a knowledge graph, tested on IU-Xray and MIMIC-CXR.
  - **Result:** On MIMIC-CXR, our BLEU-4 score sees a noteworthy improvement of 4.5%, rising from 0.134 to 0.140. *(paper text, 2026-12-14; number not found in a table)*
  - **Setup:** Utilizing a frozen LLM to generate reports, the framework integrates a knowledge graph to unlock chest disease-related knowledge within the LLM to enhance the clinical utility of generated reports.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R311` · **[CoFE](https://arxiv.org/abs/2407.14474)** · Li et al., (CoFE = CounterFactual Explanations), ECCV 2024 · arXiv 2407.14474 (Jul 2024)
  - *Contrastive Learning with Counterfactual Explanations for Radiology …*
  - **What:** Generates counterfactual image/report pairs, uses contrastive learning to separate factual from counterfactual representations, then fine-tunes an LLM with a learnable prompt carrying both, so the model cannot rely on spurious normal-region correlations.
  - **Result:** Extensive experiments on two benchmarks demonstrate that leveraging the counterfactual explanations enables CoFE to generate semantically coherent and factually complete reports and outperform in terms of language generation and clinical efficacy metrics.
  - **Cost:** GPT-2-class LM decoder plus counterfactual generation.
  - **Watch:** counterfactual synthesis quality is the whole method; its MIMIC numbers are second-hand.
  - **Setup:** Due to the common content of anatomy, radiology images with their corresponding reports exhibit high similarity.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R312` · **[CheXpert Plus has 36M text tokens](https://arxiv.org/abs/2405.19538)** · Pierre Chambon et al., 29 May 2024 · arXiv 2405.19538 (May 2024)
  - *CheXpert Plus: Augmenting a Large Chest X-ray Dataset with Text Radiology Reports, Patient Demographics and Additional Image Formats*
  - **What:** Since the release of the original CheXpert paper five years ago, CheXpert has become one of the most widely used and cited clinical AI datasets. The emergence of vision language models has sparked an increase in demands for sharing reports linked to CheXpert images, along with a growing interest among AI fairness researchers in obtaining demographic data.
  - **Result:** CheXpert Plus is the largest text dataset publicly released in radiology, with a total of 36 million text tokens, including 13 million impression tokens.
  - **Note:** . ReXrank uses its 200-study validation set as a test — ReXrank
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** To address this, CheXpert Plus serves as a new collection of radiology data sources, made publicly available to enhance the scaling, performance, robustness, and fairness of models for all subsequent machine learning tasks in the field of radiology.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R313` · **[Prompt-Guided Generation of Structured Chest X-Ray Report Using a…](https://arxiv.org/abs/2404.11209)** · arXiv 2404.11209 (Apr 2024)
  - **What:** finds anatomical regions first, then prompts an LLM to write a structured CXR report.
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** Medical report generation automates radiology descriptions from images, easing the burden on physicians and minimizing errors.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*
- `R314` · **[LLaVA-Rad | 7B | official test](https://arxiv.org/abs/2403.08002)** · Juan Manuel Zambrano Chaves et al., 12 Mar 2024 · arXiv 2403.08002 (Mar 2024)
  - *Towards a clinically accessible radiology foundation model: open-access and lightweight, with automated evaluation*
  - **What:** The scaling laws and extraordinary performance of large foundation models motivate the development and utilization of such models in biomedicine. However, despite early promising results on some biomedical benchmarks, there are still major challenges that need to be addressed before these models can be used in real-world clinics.
  - **Result:** The resulting LlaVA-Rad (7B) model attains state-of-the-art results on standard radiology tasks such as report generation and cross-modal retrieval, even outperforming much larger models such as GPT-4V and Med-PaLM M (84B).
  - **Note:** LLaVA-Rad | 7B | official test, findings, 2,461 reports (Supp. T1) | 0.154 | 0.306 | micro-14 0.573 · micro-5 0.602 | 0.294 | n/r | n/r
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R315` · **[MultiFusionNet](https://arxiv.org/abs/2401.00728)** · Agarwal, Arya & Meena, Soft Computing 2024 · arXiv 2401.00728 (Jan 2024)
  - **What:** Our group's multilayer two-backbone CXR classifier. Explained in papers/1-multifusionnet.md.
  - **Result:** The proposed model achieves a significantly higher accuracy of 97.21% and 99.60% for both three-class and two-class classifications, respectively.
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** However, manual interpretation of these images is time-consuming and error-prone.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R316` · **[Liu et al. 2023](https://arxiv.org/abs/2311.14199)** · arXiv 2311.14199 (Nov 2023)
  - **What:** "A Systematic Review of Deep Learning-based Research on Radiology Report Generation".
  - *Read from a search snippet only (round 10); check the abstract before relying on it.*
  - **Setup:** Radiology report generation (RRG) aims to automatically generate free-text descriptions from clinical radiographs, e.g., chest X-Ray images.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
  - *No number in the abstract (checked 2026-12-14).*
- `R317` · **[KiUT](https://arxiv.org/abs/2306.11345)** · Huang et al., CVPR 2023 · arXiv 2306.11345 (Jun 2023)
  - **What:** A U-shaped transformer with knowledge injection: clinical knowledge guides the localisation of visual tokens, so the decoder attends to disease-relevant regions rather than the whole image.
  - **Result:** Radiology report generation aims to automatically generate a clinically accurate and coherent paragraph from the X-ray image, which could relieve radiologists from the heavy burden of report writing.
  - **Cost:** mid-size; needs a knowledge source.
  - **Watch:** second-hand numbers; knowledge-source construction is the hidden cost.
  - **Setup:** Although various image caption methods have shown remarkable performance in the natural image field, generating accurate reports for medical images requires knowledge of multiple modalities, including vision, language, and medical terminology.
  - **Technical:** We propose a Knowledge-injected U-Transformer (KiUT) to learn multi-level visual representation and adaptively distill the information with contextual and clinical knowledge for word prediction.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R318` · **[METransformer](https://arxiv.org/abs/2304.02211)** · Wang et al., CVPR 2023 · arXiv 2304.02211 (Apr 2023)
  - **What:** Introduces multiple learnable "expert" tokens in both encoder and decoder: each expert attends to different regions, and experts are aggregated for the report — "multi-specialist consultation" instead of a single expert.
  - **Result:** A metrics-based expert voting strategy is further developed to generate the final report.
  - **Cost:** 3+3 layers; cheap.
  - **Watch:** no clinical-reward or RL component; its numbers are pre-2024 baselines.
  - **Technical:** The key design of our method is the introduction of multiple learnable "expert" tokens into both the transformer encoder and decoder.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R319` · **[X-REM](https://arxiv.org/abs/2303.17579)** · Jeong et al., MIDL 2024 · arXiv 2303.17579 (Mar 2023)
  - *Multimodal Image-Text Matching Improves Retrieval-based Chest X-Ray …*
  - **What:** Retrieval-based reporting: an image–text matching score selects the closest training report, then it is adapted to the input. No free-text generation from scratch.
  - **Watch:** retrieval cannot say anything the training set does not contain, which is the argument for generation — but the claim must be measured, not asserted.
  - **Setup:** Automated generation of clinically accurate radiology reports can improve patient care.
  - **Technical:** In this work, we propose Contrastive X-Ray REport Match (X-REM), a novel retrieval-based radiology report generation module that uses an image-text matching score to measure the similarity of a chest X-ray image and radiology report for report retrieval.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
  - *No number in the abstract (checked 2026-12-14).*
- `R320` · **[R2GenCMN](https://arxiv.org/abs/2204.13258)** · Chen et al., ACL-IJCNLP 2021 · arXiv 2204.13258 (Apr 2022)
  - *Cross-modal Memory Networks for Radiology Report Generation*
  - **What:** A shared memory recording image–text alignment so encoding and decoding both query the same aligned space; the canonical "align the modalities before you generate" baseline.
  - **Watch:** as Z1.
  - **Setup:** Medical imaging plays a significant role in clinical practice of medical diagnosis, where the text reports of the images are essential in understanding them and facilitating later treatments.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
  - *No number in the abstract (checked 2026-12-14).*
- `R321` · **[AlignTransformer](https://arxiv.org/abs/2203.10095)** · You et al., MICCAI 2021 · arXiv 2203.10095 (Mar 2022)
  - **What:** AHA predicts disease tags then learns multi-grained visual features by hierarchically aligning regions to tags; MGT generates with those aligned features. Explicitly motivated by normal regions dominating the data.
  - **Result:** The acquired disease-grounded visual features can better represent the abnormal regions of the input image, which could alleviate data bias problem; 2) MGT module effectively uses the multi-grained features and Transformer framework to generate the long medical report.
  - **Watch:** as Z1.
  - **Technical:** To alleviate above two problems, we propose an AlignTransformer framework, which includes the Align Hierarchical Attention (AHA) and the Multi-Grained Transformer (MGT) modules: 1) AHA module first predicts the disease tags from the input image and then learns the multi-grained visual features by hierarchically aligning the…
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R322` · **[RGRG](https://arxiv.org/abs/2112.15011)** · Yang et al., Medical Image Analysis 2023 ( v2 2022) · arXiv 2112.15011 (Dec 2021)
  - *Radiology Report Generation with a Learned Knowledge Base and …*
  - **What:** A learned knowledge base distilled from reports without manual labour, plus multi-modal alignment in which the textual embedding guides the visual feature space.
  - **Cost:** mid-size; knowledge-base construction offline.
  - **Watch:** second-hand numbers; the "learned KB" is not interpretable.
  - **Setup:** However, writing radiology reports is a heavy burden for radiologists.
  - **Technical:** Furthermore, with the assistance of both modules, our approach outperforms state-of-the-art methods over almost all the metrics.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R323` · **[PPKED](https://arxiv.org/abs/2106.06963)** · Liu et al., CVPR 2021 · arXiv 2106.06963 (Jun 2021)
  - *Exploring and Distilling Posterior and Prior Knowledge for Radiology …*
  - **What:** Two modules — a posterior explorer that distils multi-label disease knowledge from the image, and a prior explorer that distils knowledge from a graph built out of the training reports — then both are distilled into the generator.
  - **Cost:** ResNet-152 + 2 enc / 1 dec; the prior graph is the cost.
  - **Watch:** second-hand numbers; the prior graph is dataset-specific and does not transfer.
  - **Setup:** Automatically generating radiology reports can improve current clinical practice in diagnostic radiology.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R324` · **[M2TR / progressive transformer](https://arxiv.org/abs/2102.09777)** · Nooralahzadeh et al., Findings of EMNLP 2021 · arXiv 2102.09777 (Feb 2021)
  - *Progressive Transformer-Based Generation of Radiology Reports*
  - **What:** Curriculum-style two-stage generation: image → global concepts → coherent report, each stage a transformer seq2seq. Naming warning: the RRG literature's "M2TR" row usually refers to this model (DenseNet-151, 6 encoder / 12 decoder layers), not to the deepfake-detection paper of the same acronym.
  - **Watch:** the acronym collision is a real citation bug; check which M2TR a table means before copying its row.
  - **Technical:** Inspired by Curriculum Learning, we propose a consecutive (i.e., image-to-text-to-text) generation framework where we divide the problem of radiology report generation into two steps.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
  - *No number in the abstract (checked 2026-12-14).*
- `R325` · **[Jing et al. 2018](https://arxiv.org/abs/1711.08195)** · Jing, Xie and Xing, ACL 2018 · arXiv 1711.08195 (Nov 2017)
  - **What:** On the Automatic Generation of Medical Imaging Reports: co-attention and a hierarchical LSTM (classic baseline).
  - **Result:** To cope with these challenges, we (1) build a multi-task learning framework which jointly performs the pre- diction of tags and the generation of para- graphs, (2) propose a co-attention mechanism to localize regions containing abnormalities and generate narrations for them, (3) develop a hierarchical LSTM model to generate…
  - **Setup:** To address these issues, we study the automatic generation of medical imaging reports.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R326` · **[CNN-O-ELMNet](https://doi.org/10.1109/TMI.2024.3416744)** · Agarwal, Arya & Meena, IEEE TMI 2024
  - **What:** Our group's frozen-backbone CXR classifier with an optimised extreme-learning-machine head. Explained in papers/2-cnn-o-elmnet.md.
  - *No abstract found for this card (arXiv and Crossref checked 2026-12-14), so no number was added.*
- `R327` · **[CXRG-SVLM](https://www.nature.com/articles/s41598-026-77203-3)** · Scientific Reports 2026
  - *a parameter-efficient small vision-language model for multi-view chest X-ray report generation in resource-constrained environments*
  - **What:** A 1.99B model, 38.1M trainable parameters, 4-bit QLoRA SFT.
  - **Result:** Entity P/R/F1 0.17/0.31/0.21; trained on one T4 in 3.19 h.
  - **Watch:** The only free-hardware training cost on record.
- `R328` · **Nature Medicine** · Oct 2026 (MedGemma evaluation)
  - **What:** Systematic evaluation of MedGemma against general and medical models across tasks, including a compute-normalised comparison.
  - **Watch:** the 68/49 figure is a study-level statistic on one dataset, not a guarantee.
  - *No public link found: searched by title on arXiv and Crossref, 2026-12-14. The card names the journal, not the article.*
  - *No abstract found for this card (arXiv and Crossref checked 2026-12-14), so no number was added.*
- `R329` · **Retrieval-Augmented Generation in Radiology** · J Imaging Informatics in Medicine, 2026
  - **What:** Systematic search (PubMed, Embase, Scopus, IEEE Xplore, arXiv) → 45 RAG studies in radiology; RAG most commonly applied to report generation and QA; dense retrieval predominates.
  - **Watch:** scoping review, no pooled effects.
  - *No public link found: searched by title on arXiv and Crossref, 2026-12-14 (closest hit was a different RAG review).*
  - *No abstract found for this card (arXiv and Crossref checked 2026-12-14), so no number was added.*
- `R330` · **[Structured evidence-guided discrete diffusion for image-conditioned …](https://www.nature.com/articles/s41598-026-60948-2)** · Scientific Reports, 2026 (s41598-026-60948-2)
  - **What:** Full-sequence denoising conditioned on Swin-V2 global + patch evidence, with denoising-time global-local gating and multi-factor structured supervision (medical token/phrase cues, image-text alignment, section organisation).
  - **Watch:** limited baselines; no public comparison on ReXrank.


### Reviews and surveys
  - *No abstract found for this card (arXiv and Crossref checked 2026-12-14), so no number was added.*

- `R331` · **[Artificial Intelligence Review 2025](https://link.springer.com/article/10.1007/s10462-025-11337-0)**
  - **What:** Narrative survey of 315 papers, chest X-ray focus.
  - *No abstract found for this card (arXiv and Crossref checked 2026-12-14), so no number was added.*
- `R332` · **[Liao et al. 2023](https://orca.cardiff.ac.uk/159751)**
  - **What:** PRISMA systematic review of deep-learning report generation: 41 studies, search run 2021-11-03.
  - *No abstract found for this card (arXiv and Crossref checked 2026-12-14), so no number was added.*
- `R333` · **[MDPI AI 7(1):8, 2026](https://www.mdpi.com/2673-2688/7/1/8)**
  - **What:** PRISMA-ScR scoping review: 89 studies from 2015 to April 2025, PROSPERO CRD420251044453. The newest; a new review must cover May 2025 onwards or add a meta-analysis.
  - *No abstract found for this card (arXiv and Crossref checked 2026-12-14), so no number was added.*
- `R334` · **[PRISMA 2020 statement](https://doi.org/10.1136/bmj.n71)**
  - **What:** Page et al., BMJ 2021: the reporting guideline for systematic reviews (27-item checklist and flow diagram); explanation and elaboration in BMJ 2021;372:n160.
  - *No abstract found for this card (arXiv and Crossref checked 2026-12-14), so no number was added.*
- `R335` · **[Sloan et al. 2025](https://doi.org/10.1109/rbme.2024.3408456)**
  - **What:** IEEE Reviews in Biomedical Engineering: a review of automated radiology report generation (v1's reference [3]).


### Evaluation, data and protocol
  - *No abstract found for this card (arXiv and Crossref checked 2026-12-14), so no number was added.*

- `R336` · **[30-run Countdown study](https://arxiv.org/abs/2612.04560)** · arXiv 2612.04560 (Dec 2026) · **in v2: E45**
  - **What:** 30 runs, 10 seeds each of PPO / GRPO / DAPO-style, Qwen2.5-1.5B, identical data, reward, budget, pre-registered analysis
  - **Result:** We test what these measures miss in 30 Countdown runs of Qwen2.5-1.5B-Instruct: ten seeds each of PPO, GRPO, and DAPO-style training (GRPO with a wider upper clip). Mean Countdown accuracy rose from below 5 percent before training to between 36.9 and 40.4 percent, but runs of one method differed by up to 52 percentage…
  - **Setup:** Early-short and other checkpoints scored 66.5 percent and 73.3 percent on standard-prompt GSM8K but 16.1 percent and 65.3 percent with the training prompt.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R337` · **[PU-DPO](https://arxiv.org/abs/2608.05341)** · arXiv 2608.05341 (Aug 2026) · **in v2: E3**
  - **What:** omitted findings treated as *unlabeled*, not negative
  - **Result:** Underestimating α at 0.4 collapses PU-DPO’s behavior toward DPO (F1 = 0.79, sensitivity = 0.69), which is consistent with the form of the PU objective: as α → 0, the contamination correction term vanishes and the loss reduces to standard DPO on the noisy preferences. *(table checked, 2026-12-14)*
  - **Setup:** Vision-Language Models (VLMs) for radiology report generation are typically trained on retrospective clinical reports, which suffer from omission noise: clinically present findings are left unreported due to the omission of subtle findings.
  - **Technical:** We propose PU-DPO, a preference optimization framework to prevent omission noise from corrupting the preference signal.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R338` · **[RadSEM](https://arxiv.org/abs/2606.17062)** · Yang et al., 2026-06-03 · arXiv 2606.17062 (Jun 2026) · **in v2: E43, E50**
  - **What:** rewrites reports into atomic finding sentences, matches them with a contradiction constraint, then computes an abnormal-weighted F1. Kendall τb 0.957 against five corruption levels (2,448 reports).
  - **Result:** RadSEM achieves Kendall tau_b of 0.957, all-pairs concordance of 97.8%, adjacent concordance of 95.0%, and strict five-level ordering for 81.9% of reports, outperforming radiology-specific and general text metrics while avoiding the failure in which polarity-inverted reports regain lexical overlap.
  - **Setup:** RadSEM rewrites reference and generated reports into ordered atomic finding sentences, each expressing one site-finding proposition.
  - **Technical:** We propose RadSEM (Radiology Sentence-Level Evaluation Metric), a constrained LLM-assisted metric for reference-based evaluation of radiology Findings.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R339` · **[CRIMSON](https://arxiv.org/abs/2603.06183)** · Baharoon et al., preprint, 2026 (v1 6 Mar, v2 16 Mar 2026) · arXiv 2603.06183 (Mar 2026) · **in v2: E43**
  - *A Clinically-Grounded LLM-Based Metric for Generative Radiology Report Evaluation*
  - **What:** A finding-level LLM judge that uses the patient's age, the indication and guideline-based decision rules. Its error taxonomy has false findings, missing findings and 8 attribute errors, and each finding is weighted by clinical significance (urgent, actionable non-urgent, non-actionable, expected/benign).
  - **Result:** Kendall τ against radiologist counts of clinically significant errors on ReXVal, n = 50 (HTML Table 1): CRIMSON 0.68 (mean of 5 runs), CRIMSON Weighted EE 0.78, GREEN 0.62, ROUGE-L 0.58, BERTScore 0.52, BLEU 0.49, CheXbert 0.46, RadGraph 0.41, RaTEScore 0.39, …
  - **Watch:** A preprint from the ReXrank group, validated on only 50 ReXVal studies. Each call generates text autoregressively, so it likely costs seconds per report (not measured).
  - **Setup:** We introduce CRIMSON, a clinically grounded evaluation framework for chest X-ray report generation that assesses reports based on diagnostic correctness, contextual relevance, and patient safety.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R340` · **[CAD/WAE](https://arxiv.org/abs/2603.01625)** · arXiv 2603.01625 (Mar 2026) · **in v2: E52**
  - **What:** BERTScore F1 0.78 hides 32–35 erased sex-associated terms; deterministic decoding gives only 0.3–0.5% unique reports
  - **Result:** This paper investigates a critical blind spot in current model evaluation: the use of decoding strategies that lead to high aggregate token-overlap scores despite succumbing to template collapse, in which models generate only repetitive, safe generic text and omit clinical terminology.
  - **Setup:** We introduce Clinical Association Displacement (CAD), a vocabulary-level framework that quantifies shifts in demographic-based word associations in generated reports.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R341` · **[DUCX](https://arxiv.org/abs/2603.00777)** · arXiv 2603.00777 (Mar 2026) · **in v2: E52**
  - **What:** Equalised-odds gap up to 20.79% in tool-using CXR agents; subgroup utility gap up to 50%
  - **Result:** Extensive experiments on tool-using agentic frameworks across five driver backbones reveal that demographic gaps persist in end-to-end performance, with equalized odds up to 20.79% and the lowest fairness-utility tradeoff down to 28.65%. For example, conditioned on segmentation-tool availability, the subgroup utility…
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R342` · **[PEFT-for-RLVR](https://arxiv.org/abs/2512.23165)** · Yin et al., preprint, 2025 · arXiv 2512.23165 (Dec 2025) · **in v2: E11**
  - *Evaluating Parameter Efficient Methods for RLVR*
  - **What:** Benchmarks more than 12 PEFT methods for RL with verifiable rewards, using DeepSeek-R1-Distill models on math benchmarks. Three findings: structural variants (DoRA, AdaLoRA, MiSS) beat standard LoRA.
  - **Result:** Average math accuracy (Table 3): DoRA 46.6, full fine-tuning 44.9, AdaLoRA 44.2, LoRA+ 43.9, LoRA 42.5, rsLoRA 42.3, VeRA 40.7, IA3 22.3, MiLoRA 18.0, PiSSA 0.2. Rank-1 LoRA: 40.5 (Tables 4–5).
  - **Watch:** A single LR (1e-5) is reported for all methods, while F1 finds LoRA's optimal LR differs from full fine-tuning's, so the ranking could shift with per-method tuning (inference).
  - **Setup:** We further conduct ablation studies and scaling experiments to validate our findings.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R343` · **[ReXrank](https://arxiv.org/abs/2411.15122)** · Zhang (Xiaoman) et al., preprint, 2024 (v2 revised 12 Aug 2026) · arXiv 2411.15122 (Nov 2024) · **in v2: E42, E53**
  - *A Public Leaderboard for AI-Powered Radiology Report Generation*
  - **What:** A public leaderboard for chest X-ray report generation, and since V2.0 for VQA as well. It scores models on a private 10,000-study ReXGradient test set and on MIMIC-CXR, IU-Xray and CheXpert Plus, separately for findings-only and F+I output.
  - **Watch:** The site's "Rank" column is an entry index, not a score order, and the page text does not say which block is findings and which is F+I.
  - **Setup:** Our framework incorporates ReXGradient, the largest test dataset consisting of 10,000 studies, and three public datasets (MIMIC-CXR, IU-Xray, CheXpert Plus) for report generation assessment.
  - **Technical:** ReXrank employs 8 evaluation metrics and separately assesses models capable of generating only findings sections and those providing both findings and impressions sections.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
  - *No number in the abstract (checked 2026-12-14).*
- `R344` · **[GREEN](https://arxiv.org/abs/2405.03595)** · Ostmeier et al., 2024 · arXiv 2405.03595 (May 2024) · **in v2: E43**
  - **What:** LLM-based report metric: a fine-tuned judge counts clinically significant and insignificant errors against the reference.
  - **Result:** Existing automatic evaluation metrics either suffer from failing to consider factual correctness (e.g., BLEU and ROUGE) or are limited in their interpretability (e.g., F1CheXpert and F1RadGraph).
  - **Setup:** Evaluating radiology reports is a challenging problem as factual correctness is extremely important due to the need for accurate medical communication about medical images.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R345` · **[CT report baselines](https://arxiv.org/abs/2612.18892)** · arXiv 2612.18892 (Dec 2026)
  - *No More Half Measures: CT Report Generation Needs Location, Size, and Better Baselines*
  - **What:** argues that CT report generation must be judged on location and size, against stronger baselines.
  - **Result:** We evaluate eleven open-weight models on CT-RATE (n = 1,564) and ten on an external hospital cohort with German reports (n = 2,953), using language-model judges and deterministic location and size checks.
  - *Read from the arXiv listing title only (round 11); check the abstract before relying on it.*
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** This pattern grows more severe on anatomical localization and lesion measurement: on CT-RATE, only three recent models, trained with larger cohorts, reinforcement learning, or measurement tools, consistently surpass the bar.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R346` · **[ReRef](https://arxiv.org/abs/2609.19093)** · arXiv 2609.19093 (Sep 2026)
  - **What:** Rewriting references along a reporting-style taxonomy flips model rankings (Libra 1st → 2nd, CheXOne 3rd → 1st on RadCliQ)
  - **Result:** These variations in reporting norms represent an under-appreciated obstacle in efforts to evaluate AI-based radiology report generation (RRG) models, where machine-generated reports are typically assessed based on their concordance with human-generated references.
  - **Setup:** Two radiologists examining the same image and identifying the same clinical findings might nevertheless compose superficially distinct reports, varying in terminology, shorthand, formatting, and level of detail.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R347` · **[DataFlex-RL](https://arxiv.org/abs/2609.06107)** · arXiv 2609.06107 (Sep 2026)
  - **What:** 13 configs × 12 matched seeds, 7B, 12 benchmarks
  - **Result:** Our primary experiment evaluates 13 configurations across 12 matched seeds using Qwen2.5-7B-Base and 12 mathematics, logic, and science benchmarks. Uniform GRPO improves the domain-balanced average accuracy by 7.76 percentage points over the untrained checkpoint.
  - **Setup:** A corrected 12-seed extension on Llama-3.1-8B-Base places the additional methods on the same score scale as the original controls, but does not reveal a consistent winner in terms of observed mean performance.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R348` · **[FRAME](https://arxiv.org/abs/2608.25981)** · arXiv 2608.25981 (Aug 2026)
  - **What:** Much apparent race/age disparity is sampling noise: median reference explains 41% of the race effect
  - **Result:** We compared the area under the receiver operating characteristic curve (AUROC), sensitivity, and false positive rate (FPR) between patient groups for 133 classification models from 13 public image encoders. The data comprised more than 700,000 images from 10 different public datasets of chest radiography, dermatology…
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** A group difference in how well the model ranks images requires a better model, whereas a difference in error rates at the decision threshold shared by all groups can be addressed at the threshold.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R349` · **[Slop Paradox](https://arxiv.org/abs/2606.17791)** · arXiv 2606.17791 (Jun 2026)
  - **What:** Measures what is lost when a language model rewrites a report: 450 Indiana chest X-ray reports pass through three realistic rewriting tasks, and the clinical content is scored before and after.
  - **Result:** Using 450 chest X-ray reports from the Indiana University dataset, we generate synthetic versions via three realistic LLM rewriting tasks: EHR summarization, standardized rewriting, and teaching case preparation. EHR summarization is the most destructive at the content level, eroding 51.4% of clinical entities and…
  - **Setup:** AI-assisted clinical documentation tools increasingly summarize, standardize, and reformat radiology reports using large language models (LLMs).
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R350` · **[QAScore](https://arxiv.org/abs/2606.15037)** · arXiv 2606.15037 (Jun 2026)
  - **What:** QA-based scoring correlates with radiologist error counts far better: Pearson 0.387 vs RadGraph-F1 0.174, RadCliQ 0.202, BLEU-4 0.119
  - **Result:** Based on the resulting QA accuracy, we introduce QAScore metric.
  - **Setup:** In clinical practice, radiology reports serve as a medium for information transfer.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R351` · **[HalluCXR](https://arxiv.org/abs/2605.20469)** · 2026 · arXiv 2605.20469 (May 2026)
  - **What:** 856 stratified MIMIC-CXR radiographs × 3 query types × 6 architecturally diverse VLMs = 15,408 evaluations; an eight-category hallucination taxonomy with clinical severity ratings; two-layer detection validated against 250 human annotations.
  - **Result:** auto-detection F1 0.959, LLM judge F1 0.907. 61.9–82.3% of outputs contain hallucinations, with clinically dangerous errors in up to 80.2%. Three patterns: (1) normal radiographs paradoxically attract the most severe hallucinations;
  - **Watch:** benchmark, 6 models, MIMIC only; "hallucination" is defined by the taxonomy, not by outcome.
  - **Setup:** We introduce HalluCXR, a benchmark evaluating six architecturally diverse VLMs across 856 stratified MIMIC-CXR chest radiographs and three query types, yielding 15,408 model evaluations.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R352` · **[VERT](https://arxiv.org/abs/2604.03376)** · arXiv 2604.03376 (Apr 2026)
  - **What:** GREEN is the most robust existing metric; newer CXR-specific metrics do not beat it; all judges miscount omissions; VERT +26% Kendall τ over GREEN
  - **Result:** VERT further improves Kendall's correlation with radiologist judgment by up to 26% over GREEN, while ensembling and lightweight fine-tuning of Qwen3-30B yield gains of up to 9.9% and 25%, respectively, of which the latter also has a latency reduction of 37.2x.
  - **Setup:** Specifically, we compare four existing metrics (RadFact, GREEN, FineRadScore, and CRIMSON) with our proposed metric, VERT, across open- and closed-source models of varying sizes and reasoning capabilities.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R353` · **[CURE](https://arxiv.org/abs/2601.15408)** · arXiv 2601.15408 (Jan 2026)
  - **What:** CURE resamples the candidate pool by a measured reliability estimate, not by raw model confidence, before it picks a report.
  - **Result:** CURE improves grounding accuracy by +0.35 IoU, boosts report quality by +0.192 CXRFEScore, and reduces hallucinations by 18.6%. Code is available at https://github.com/PabloMessina/CURE and model weights at https://huggingface.co/pamessina/medgemma-4b-it-cure
  - **Setup:** Medical vision-language models can automate the generation of radiology reports but struggle with accurate visual grounding and factual consistency.
  - **Technical:** We present CURE, an error-aware curriculum learning framework that improves grounding and report quality without any additional data.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R354` · **[CTest-Metric](https://arxiv.org/abs/2601.11488)** · arXiv 2601.11488 (Jan 2026)
  - **What:** Lexical metrics swing up to 49% under rephrasing; GREEN best expert alignment (ρ 0.70)
  - **Result:** The modules test: (i) Writing Style Generalizability (WSG) via LLM-based rephrasing; (ii) Synthetic Error Injection (SEI) at graded severities; and (iii) Metrics-vs-Expert correlation (MvE) using clinician ratings on 175 "disagreement" cases. Eight widely used metrics (BLEU, ROUGE, METEOR, BERTScore-F1, F1-RadGraph…
  - **Setup:** Using our novel framework, we found that lexical NLG metrics are highly sensitive to stylistic variations; GREEN Score aligns best with expert judgments (Spearman~0.70), while CRG shows negative correlation; and BERTScore-F1 is least sensitive to factual error injection.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R355` · **[Comparative evaluation of generative AI models for chest radiograph report generation in the emergency departm](https://arxiv.org/abs/2512.00271)** · Woo Hyeon Lim et al., 29 Nov 2025 · arXiv 2512.00271 (Dec 2025)
  - *Comparative Evaluation of Generative AI Models for Chest Radiograph Report Generation in the Emergency Department*
  - **What:** Purpose: To benchmark open-source or commercial medical image-specific VLMs against real-world radiologist-written reports. Methods: This retrospective study included adult patients who presented to the emergency department between January 2022 and April 2025 and underwent same-day CXR and CT for febrile or respiratory symptoms.
  - **Result:** Results: A total of 478 patients (median age, 67 years [interquartile range, 50-78]; 282 men [59.0%]) were included.
  - **Note:** Comparative evaluation of generative AI models for chest radiograph report generation in the emergency departm
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** Comparative performance was assessed using generalized linear mixed models, with radiologist-written reports treated as the reference.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R356` · **[Hidden costs of RLVR](https://arxiv.org/abs/2509.21882)** · arXiv 2509.21882 (Sep 2025)
  - **What:** Position paper: many headline RLVR gains are not yet validated, because reports mix policy improvement with three confounds: budget mismatch, attempt inflation and unreliable verification. It reruns the comparisons budget-matched.
  - **Setup:** However, we argue that many headline RLVR gains are not yet well validated because reports often conflate policy improvement with three confounds: (i) budget mismatch between RLVR and baseline evaluations, (ii) attempt inflation and calibration drift that convert abstentions into confident answers, and (iii) benchmark data…
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
  - *No number in the abstract (checked 2026-12-14).*
- `R357` · **[SURE-Med](https://arxiv.org/abs/2508.01693)** · Yuhang Gu et al., 3 Aug 2025 · arXiv 2508.01693 (Aug 2025)
  - *SURE-Med: Systematic Uncertainty Reduction for Enhanced Reliability in Medical Report Generation*
  - **What:** Names three uncertainty sources and treats each: visual uncertainty from wrong or noisy view labels, label-distribution uncertainty from long-tailed prevalence, and the remaining generation uncertainty.
  - **Result:** Although recall slightly decreases, the overall F1 score still improves from 0.517 to 0.521, suggesting that the precision gain outweighs the minor recall drop. *(table checked, 2026-12-14)*
  - **Watch:** The card used to hold six words. Relevant to E3 and E4 because the long tail is our main data problem.
  - **Use:** Read it before writing the data section; it is the clearest list of what goes wrong in report data.
  - **Setup:** Third, contextual uncertainty, introduced by unverified historical reports, often leads to factual hallucinations.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R358` · **[FineRadScore](https://arxiv.org/abs/2405.20613)** · Alyssa Huang et al., 31 May 2024 · arXiv 2405.20613 (May 2024)
  - *FineRadScore: A Radiology Report Line-by-Line Evaluation Technique Generating Corrections with Severity Scores*
  - **What:** An LLM metric that compares a candidate report with the reference line by line, writes the correction for each wrong line, and gives each error a severity score, so the output is a list of errors rather than one number.
  - **Result:** ReXrank reports it as one of the judges, with the largest detection-versus-reasoning gap after RadFact (86.5 detection against 68.5 reasoning; see R360).
  - **Watch:** The card used to start mid-sentence from another paragraph. Needs GPT-4o per report (per ReXrank), and it is not a training reward.
  - **Use:** E50 failure analysis: its per-line corrections are the format for the error table.
  - **Setup:** The current gold standard for evaluating generated chest x-ray (CXR) reports is through radiologist annotations.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R359` · **[Nguyen et al. 2021](https://arxiv.org/abs/2108.12126)** · EMNLP 2021 · arXiv 2108.12126 (Aug 2021)
  - **What:** The IU-Xray split and pre-processing that RL-ACRGNet v1 says it follows; the split file is not public.
  - **Result:** Unlike existing medical re-port generation efforts that tend to produce human-readable reports, we aim to generate medical reports that are both fluent and clinically accurate.
  - **Setup:** Our paper focuses on automating the generation of medical reports from chest X-ray image inputs, a critical yet time-consuming task for radiologists.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R360` · **[Beyond Scalar Scores](https://aclanthology.org/2026.findings-emnlp.1788/)** · EMNLP 2026 findings, aclanthology 2026.findings-emnlp.1788; ReEvalMed benchmark
  - **What:** Decomposes nine metrics into detection (D) and reasoning (R) accuracy and their maximin gap.
  - **Result:** NLP metrics are symmetric (BLEU 19.0/19.0, gap 0.0); CheXbert 47.0/49.0 (gap 2.0); GREEN 53.5/41.5 (gap 12.0); RadFact 80.0/56.0 (gap 24.0); FineRadScore 86.5/68.5 (gap 18.0); CRIMSON 75.0/80.5 (gap 5.5).
  - **Watch:** LLM judges are version-sensitive; the gap is measured on ReEvalMed, not on my test split.
- `R361` · **[Comparative evaluation of generative AI models for chest radiograph …](https://link.springer.com/article/10.1007/s00330-026-12648-8)** · European Radiology, 2026 (s00330-026-12648-8)
  - **What:** 478 ED patients, 1,434 replies, comparing several medical VLMs against radiologist-written reports on diagnostic quality (RADPEER), clinical acceptability, hallucination and language clarity.
  - **Result:** AIRead RADPEER 3b 5.3% (76/1434) vs radiologists 13.9% (200/1434), p<0.001; acceptability 84.5% vs 74.3%; hallucination 0.3% vs 0.1% (p=0.21). Other VLMs: disagreement 16.8–43.0%, acceptability 41.1–71.4%, hallucinations 5.4–17.4%.
  - **Watch:** one vendor, one centre, enriched case mix; 0.3% hallucination sits in tension with N1's 61.9–82.3%, so the two use different definitions and must not be quoted together without saying so.
- `R362` · **[CT-FineBench](https://aclanthology.org/2026.acl-long.2038/)** · ACL 2026 long, aclanthology 2026.acl-long.2038
  - **What:** Fine-grained diagnostic-fidelity benchmark for CT reports, evaluated alongside BLEU-2, ROUGE-L, BERTScore, RadGraph, RaTEScore and GREEN.
  - **Result:** enormous spread — e.g. on CT-RATE, RadFM 4.4 vs CT-RATE-pos 74.5 on CT-FineBench, while their BERTScore differs by only 9 points (80.6 vs 89.5). (Size/cost: a labelled benchmark.)
  - **Watch:** CT; not directly comparable to CXR tables.
- `R363` · **[Effectiveness, Safety, and Workflow Burden of LLM-Based Medical …](https://doi.org/10.2196/97007)** · JMIR, 2026 (e97007)
  - **What:** 101 studies; outcomes = clinically significant error, omission, commission, reporting time, edit burden, expert acceptance, blinded preference; GRADE-informed certainty.
  - **Result:** no study at low risk of bias (15 moderate, 72 high, 14 serious); CXR is the largest group (36 studies). Acceptance 70.5% (6047/8580) vs 73.3% (6288/8580); false-negative findings 18.5% (1584/8580) vs 17.8% (1527/8580);
  - **Watch:** heterogeneous outcomes; no pooled estimate exists.
- `R364` · **[RadCoT](https://doi.org/10.1186/s41747-026-00804-0)** · European Radiology Experimental, 2026
  - **What:** Six-step CoT for detecting report errors; 1,170 clinician-validated errors from 900 reports plus 300 controls, balanced across radiography, ultrasound, CT and MRI; seven LLMs.
  - **Result:** structured prompting improves detection of interpretation and section-consistency errors across all seven models; open-source models approach commercial performance. (Size/cost: local open models suffice — relevant if the audit must run on-premises.)
  - **Watch:** detection, not generation; no calibration.


New in round 12 (2026-12-14). One line per paper: section A at the top of this file.

- `R665` · **[Confidence under shift](https://arxiv.org/abs/2611.29955)** · 23 Nov 2026 · arXiv 2611.29955 (Nov 2026) · **in v2: E42**
  - *When Should We Trust Medical Image Models? Evaluating Confidence Reliability under Cross-Dataset Shift*
  - **What:** A controlled study of confidence under cross-dataset transfer: ResNet-50 and DenseNet-121 trained on CheXpert, tested on MIMIC-CXR in five settings, on pneumothorax and pleural effusion.
  - **Result:** AUC for accuracy, ECE, Brier score and mean confidence on wrong answers, all with 95% bootstrap intervals, plus post-hoc temperature scaling as the repair.
  - **Watch:** Classification, not reports. It sets the reporting template for E42, not a target number.

New in round 13 (2026-12-14); one-line index at the top of this file.
  - **Setup:** We train ResNet-50 and DenseNet-121 on CheXpert and evaluate them on MIMIC-CXR across five experimental settings, focusing on Pneumothorax and Pleural Effusion.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R679` · **[OCHRE](https://arxiv.org/abs/2612.18376)** · Lukas Buess et al., 11 Dec 2026 · arXiv 2612.18376 (Dec 2026) · **in v2: E13, E42**
  - *Calibrating the weight of normal and abnormal findings in radiology report evaluation*
  - **What:** Automated metrics weight normal and abnormal findings equally, although an omitted or invented abnormality matters more than a wording change does. OCHRE builds on GREEN: it explains finding-level matches and errors and scores them with radiologist-calibrated weights that separate normal from abnormal.
  - **Result:** OCHRE exceeded GREEN on three radiologist benchmarks (accuracy 0.70 against 0.62; correlations 0.65 against 0.59, 0.49 against 0.39), including one with mainly non-chest reports.
  - **Watch:** The weights are radiologist-calibrated on their sample; our 14 labels include findings they may weight differently.
  - **Use:** A credentialed replacement for the plain GREEN number in E13.
  - **Setup:** Automated metrics often weight normal and abnormal findings equally when evaluating generated radiology reports, although omitted or hallucinated abnormalities matter more clinically.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R680` · **[Consultation weakens deferral](https://arxiv.org/abs/2611.35773)** · Hoang Nguyen Van et al., 26 Nov 2026 · arXiv 2611.35773 (Nov 2026) · **in v2: E42**
  - *Multi-agent LLM consultation increases agreement but weakens it as a deferral signal in medical question answering*
  - **What:** Agreement between independent samples is a natural signal for "defer to a clinician". Multi-agent consultation lets agents revise after reading a shared summary, so one report influences several votes and the votes stop being independent.
  - **Result:** On MedQA-USMLE, among answers that were unanimous after consultation, accuracy was 81-94% when the initial votes were unanimous and 58-63% when the initial votes were split 2-1.
  - **Watch:** VQA with checkable answers; the lesson is about correlated votes.
  - **Use:** If v2 ever uses G-sample agreement as a confidence signal, this is the counter-example to cite.
  - **Setup:** For each of three open-weight models, we ran a nine-call consultation protocol on MedQA-USMLE and a 2,000-question subset of VM14K, a Vietnamese medical question-answering benchmark.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R681` · **[Verifiable logic in medical LLMs](https://arxiv.org/abs/2611.25898)** · Youssef ElNahas et al., 19 Nov 2026 · arXiv 2611.25898 (Nov 2026) · **in v2: E13, E50**
  - *Verifiable Logic in Medical LLMs: A Critical Review of Agentic Clinical Reasoning Optimization and Neuro-Symbolic Grounding*
  - **What:** A critical review in four parts: how clinical hallucination arises and why static metrics miss it; the agentic hallucination cascade; what optimisation can and cannot verify; and neuro-symbolic grounding.
  - **Result:** On 60 clinical questions scored against reference answers from five peer-reviewed hospital studies, the framework reached 98% accuracy (59/60), against 37% for ChatGPT-4 and 52% for DeepSeek-R1, and its hallucination rate was 1.7%, against approximately 63% and 48%. *(paper text, 2026-12-14; number not found in a table)*
  - **Watch:** A review with no new experiments. Its claim, that a fluent answer can come from invalid reasoning, is the argument for a per-sentence check.
  - **Use:** The framing paragraph for E50 and the limitations section.

---
  - **Setup:** These results come from single studies, mostly in simulated or small-sample settings, and are not directly comparable with neural baselines.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

## Part 4. Models and training: encoders, small LMs, efficiency

Image encoders and image–text models; small language models, fine-tuning, adapters, quantisation, merging and retention. **182 papers.**

### Image encoders, alignment and grounding

- `R365` · **[CheXficient](https://arxiv.org/abs/2602.22843)** · Chong Wang et al., 26 Feb 2026 · arXiv 2602.22843 (Feb 2026) · **in v2: E16**
  - *A data- and compute-efficient chest X-ray foundation model beyond aggressive scaling*
  - **What:** Foundation models for medical imaging are typically pretrained on increasingly large datasets, following a "scale-at-all-costs" paradigm. However, this strategy faces two critical challenges: large-scale medical datasets often contain substantial redundancy and severe class imbalance that bias representation learning toward over-represented patterns, and…
  - **Result:** CheXficient is pretrained on only 22.7% of 1,235,004 paired CXR images and reports while consuming under 27.3% of the total compute budget, yet achieving comparable or superior performance to its full-data counterpart and other large-scale pretrained models. We assess CheXficient across 20 individual benchmarks…
  - **Note:** a chest X-ray image–text model pretrained on 22.7% of 1,235,004 pairs with under 27.3% of the compute. Weights and licence not checked.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Technical:** We introduce CheXficient, a chest X-ray (CXR) foundation model that selectively prioritizes informative training samples.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R366` · **[MedProbCLIP](https://arxiv.org/abs/2602.16019)** · Elallaf et al., WACV 2026 Workshops · arXiv 2602.16019 (Feb 2026) · **in v2: E16**
  - **What:** Gaussian image and text embeddings with a probabilistic contrastive loss. Beats CLIP, CXR-CLIP and PCME++ on MIMIC-CXR retrieval.
  - **Result:** Beyond accuracy, MedProbCLIP demonstrates superior calibration, risk-coverage behavior, selective retrieval reliability, and robustness to clinically relevant corruptions, underscoring the value of probabilistic vision-language modeling for improving the trustworthiness and safety of radiology image-text retrieval systems.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R367` · **[Multi-task Cross-modal Learning for Chest X-ray Image Retrieval](https://arxiv.org/abs/2601.05399)** · arXiv 2601.05399 (Jan 2026) · **in v2: E16**
  - **What:** BiomedCLIP fine-tuned for CXR image↔report retrieval.
  - **Result:** Using BiomedCLIP as the backbone, we incorporate a lightweight MLP projector head trained with a multi-task composite loss function that includes: (1) a binary cross-entropy loss to distinguish normal from abnormal CXR studies, (2) a supervised contrastive loss to reinforce intra-class consistency, and (3) a CLIP loss to…
  - **Setup:** CLIP and BiomedCLIP are examples of vision-language foundation models and offer strong cross-modal embeddings; however, they are not optimized for fine-grained medical retrieval tasks, such as retrieving clinically relevant radiology reports using chest X-ray (CXR) image queries.
  - **Technical:** To address this shortcoming, we propose a multi-task learning framework to fine-tune BiomedCLIP and evaluate improvements to CXR image-text retrieval.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R368` · **[MLRG](https://arxiv.org/abs/2502.20056)** · Kang Liu et al., 27 Feb 2025 · arXiv 2502.20056 (Feb 2025) · **in v2: E7**
  - *Enhanced Contrastive Learning with Multi-view Longitudinal Data for Chest X-ray Report Generation*
  - **What:** Automated radiology report generation offers an effective solution to alleviate radiologists' workload. However, most existing methods focus primarily on single or fixed-view images to model current disease conditions, which limits diagnostic accuracy and overlooks disease progression.
  - **Result:** Extensive experiments on MIMIC-CXR, MIMIC-ABN, and Two-view CXR datasets demonstrate that our MLRG outperforms recent state-of-the-art methods, achieving a 2.3% BLEU-4 improvement on MIMIC-CXR, a 5.5% F1 score improvement on MIMIC-ABN, and a 2.7% F1 RadGraph improvement on Two-view CXR.
  - **Note:** contrastive pretraining on multi-view and longitudinal studies, reporting +2.3% BLEU-4 on MIMIC-CXR and +5.5% F1 on MIMIC-ABN (abstract). It is a training recipe; E5 and E8 already cover the encoder practice.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** Although some approaches utilize longitudinal data to track disease progression, they still rely on single images to analyze current visits.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R369` · **[SmartX](https://arxiv.org/abs/2612.03177)** · Zhixuan Chen et al., 2 Dec 2026 · arXiv 2612.03177 (Dec 2026)
  - *SmartX: an open vision-language foundation model for real-world multi-anatomy X-ray interpretation*
  - **What:** Routine radiographic interpretation spans diverse anatomical regions, yet existing foundation models have largely focused on chest imaging with limited clinical evidence elsewhere. Here we present SmartX, an open vision-language foundation model pretrained on 2.7 million radiographs with paired reports spanning 10 anatomical regions.
  - **Result:** Across 78 tasks covering classification, detection, report generation and image-text retrieval, SmartX outperformed comparators in each task category. In internal validation, SmartX achieved the highest abnormality-classification AUROCs (85.0-94.7%) in all 10 regions while identifying coexisting abnormalities more…
  - **Note:** a Swin-L initialised from Ark+, paired with PubMedBERT and trained with a sigmoid contrastive loss on 2.66M radiographs. Not kept: weights are not released yet, and the model is heavy.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R370` · **[DDxBasis](https://arxiv.org/abs/2611.33358)** · Luojie Huang et al., 24 Nov 2026 · arXiv 2611.33358 (Nov 2026)
  - *DDxBasis: Explaining Frozen Foundation Encoder-based Medical Classification by Exact Differential Diagnosis*
  - **What:** In differential diagnosis (DDx), a clinician explains a diagnosis by the few findings that separate it from the alternatives. Medical image classifiers cannot yet explain themselves this way.
  - **Note:** a concept bottleneck that reads all patch tokens at every layer of a frozen encoder. An explanation method, possibly useful for the clinician-facing module.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Technical:** We present DDxBasis, which explains a classifier on a frozen foundation encoder as a differential diagnosis in three steps.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R371` · **[AR-RRG](https://arxiv.org/abs/2611.01529)** · Xiang Zhang et al., 1 Nov 2026 · arXiv 2611.01529 (Nov 2026)
  - *AR-RRG: Anatomy-Guided Retrieval-Driven Radiology Report Generation*
  - **What:** Radiology report generation (RRG) streamlines clinical workflows and alleviates the burden of radiologists' documentation. Standard vision-language models capture global visual cues and lack fine-grained alignment between anatomical regions and diagnostic text.
  - **Note:** an anatomy-aware lesion detector plus retrieval and resampled visual tokens, feeding a LoRA-tuned LLM. Mostly on the retrieval and decoder side.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** Most retrieval-augmented methods retrieve complete historical reports, introducing redundant noise and severe vision-text mismatches that trigger clinically risky hallucinations and missed lesions.
  - **Technical:** AR-RRG consists of two core modules: the anatomy-aware self-training lesion detection network (ASLDNet) and the retrieval-driven radiology report generation (RRRG).
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R372` · **[From Adults to Children](https://arxiv.org/abs/2610.21809)** · Inácio et al., WACV 2027 (accepted, per the arXiv comment), 2026 · arXiv 2610.21809 (Oct 2026)
  - *From Adults to Children: Benchmarking Foundation Models for Chest X-Ray Classification under Domain Shift*
  - **What:** Maps VinDr-CXR (adults) and PediCXR (children) onto one five-label task. It compares six foundation models with two CNN baselines, DenseNet-121 and EfficientNet-B0, both supervised on natural images.
  - **Result:** LP macro-AUROC, adult / pediatric (Table 3): DenseNet-121 77.60 / 56.11; EfficientNet-B0 74.40 / 46.84; CLIP ViT-B/16 73.23 / 52.98; BioViL-T 80.66 / 39.23; DINOv2 ViT-B/14 83.39 / 57.15; BiomedCLIP 85.43 / 74.95; MedCLIP 91.99 / 79.31;
  - **Watch:** Classification at 224 px on two datasets, not report generation. The paper says "natural images" without naming ImageNet, and it does not test MedSigLIP or EVA-X.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R373` · **[Subgroup performance analysis of adaptation strategies for chest …](https://arxiv.org/abs/2608.19078)** · Gupta et al., MICCAI 2026 Workshop on Fairness of AI in Medical Imaging (FAIMI), 2026 · arXiv 2608.19078 (Aug 2026)
  - *Subgroup performance analysis of adaptation strategies for chest X-ray foundation models*
  - **What:** Compares three heads on a frozen RAD-DINO: a linear head on the CLS token, an MLP, and attention pooling. The attention-pooling head reads CLS and patch tokens from four transformer blocks (4 × 768-d) with one learned query per pathology.
  - **Result:** Unweighted means of the eight per-pathology AUROCs (≈ computed from Table 1): linear-CLS ≈0.816, MLP ≈0.838, attention pooling over blocks 3/6/9/12 ≈0.864.
  - **Watch:** A workshop paper on classification only; resolution and optimiser are not stated. The 37.8M pooling head is larger than many sub-tasks need, and the fairness effects varied by task.
  - **Setup:** We investigate how three parameter-efficient adaptation techniques, including linear heads on the raw CLS token, an MLP, and an attention-pooling module over multi-layer patch features, affect both pathology classification performance and subgroup disparities when applied to the frozen Rad-DINO chest X-ray encoder.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R374` · **[Medical foundation models converge less under label supervision](https://arxiv.org/abs/2607.20274)** · Soroosh Tayebi Arasteh et al., 22 Jul 2026 · arXiv 2607.20274 (Jul 2026)
  - *Medical foundation models converge less under label supervision*
  - **What:** Diagnostic classifiers and imaging biomarkers are fitted on the embeddings of medical foundation models. These models are replaced as new versions appear.
  - **Result:** We tested this assumption with more than 750,000 images from 14 datasets in 5 imaging modalities, 18 public models, and 101 models trained on chest radiographs and histopathology that differ in pretraining objective, label type, size, random seed, initialization, training patients, or training recipe. Two public…
  - **Note:** two public chest X-ray encoders share on average only 0.091 of a radiograph's 10 nearest neighbours. Yet a linear map fitted on 4,096 unlabeled radiographs carried classifiers for 14 findings over at 0.987 of their original AUROC.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** This practice assumes that different models represent images alike.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R375` · **[CANDOR = arXiv](https://arxiv.org/abs/2607.18451)** · Soroosh Tayebi Arasteh et al., 20 Jul 2026 · arXiv 2607.18451 (Jul 2026)
  - *CANDOR: Chance-Calibrated Neighborhood Discordance in Frozen Encoders for Medical Imaging*
  - **What:** In medical imaging, one frozen foundation encoder is often reused for many tasks. The encoder is usually chosen by the area under the receiver operating characteristic curve (AUROC) of a head trained on its features.
  - **Result:** When the neighbors come from positive and negative candidate sets of equal size, D has the chance level 1/2 for features without information about the label. With unequal candidate sets, all 11 chest encoders have rates above 1/2 (0.732 to 0.927) on the 12 chest findings of MIMIC-CXR and CheXpert.
  - **Note:** Table 2. Images were stored at 224 px there, which handicaps encoders designed for higher resolution.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** The AUROC does not measure whether the encoder separates positive from negative images in its feature space.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R376` · **[Frozen Foundation-Model Embeddings Discard Small-Lesion Signal in …](https://arxiv.org/abs/2606.11606)** · Muthyala et al., preprint, 2026 · arXiv 2606.11606 (Jun 2026)
  - *Frozen Foundation-Model Embeddings Discard Small-Lesion Signal in Chest Radiography: Implications for Pre-Deployment Evaluation*
  - **What:** Probes five frozen ViTs (RAD-DINO, DINOv2-B/14, DINOv3 ViT-7B, BiomedCLIP, MedSigLIP) with L2 logistic regression on z-scored features. Data: 492,724 radiographs (NIH-CXR14, MIMIC-CXR, Emory-CXR) plus small-lesion boxes from ChestX-Det10.
  - **Result:** Mean disease AUC over nine cells (text; Table 2): MedSigLIP 0.846, RAD-DINO 0.836, DINOv3-7B 0.773, DINOv2 0.768. ChestX-Det10, calcification / nodule / mass (Table 10): RAD-DINO goes from CLS 0.801 / 0.836 / 0.862 to patch-local 0.946 / 0.964 / 0.991;
  - **Watch:** Preprint. The patch-local readout uses ground-truth boxes, so it is an upper bound that needs a localiser.
  - **Setup:** Frozen vision-transformer (ViT) foundation-model embeddings increasingly serve as the substrate for downstream chest-radiography (CXR) pipelines, yet where small-scale, low-contrast signal is retained or lost in the frozen forward pass has not been systematically quantified across architectures, pretraining domains, and…
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R377` · **[MMRad-22K](https://arxiv.org/abs/2602.12843)** · EMNLP 2026 findings, aclangthology 2026.findings-emnlp.1618 · arXiv 2602.12843 (Feb 2026)
  - **What:** a structured multimodal evidence dataset for CXR reports.
  - **Watch:** pilot-scale oracle analysis; "oracle trace" is not available at inference.
  - **Setup:** We introduce MMRad-22K, a dataset that organizes regional textual observations, anatomical grounding coordinates, localized image evidence, and report targets into structured multimodal evidence units for CXR report generation.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
  - *No number in the abstract (checked 2026-12-14).*
- `R378` · **[NOVA](https://arxiv.org/abs/2602.00653)** · arXiv 2602.00653 (Feb 2026)
  - **What:** non-contrastive vision–language pretraining on MIMIC-CXR.
  - *Read from a search snippet only (round 10); check the abstract before relying on it.*
  - **Setup:** We evaluate NOVA on zeroshot chest X-ray classification using ClinicalBERT as the text encoder and Vision Transformers trained from scratch on MIMIC-CXR.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
  - *No number in the abstract (checked 2026-12-14).*
- `R379` · **[CURE](https://arxiv.org/abs/2601.15408)** · Messina et al., CVPR 2026 · arXiv 2601.15408 (Jan 2026)
  - **What:** Error-aware curriculum learning over three tasks — phrase grounding, grounded report generation, anatomy-grounded report generation — dynamically resampling toward harder examples.
  - **Result:** +0.35 IoU grounding accuracy, +0.192 CXRFEScore, −18.6% hallucination, with no additional data. Code and weights released. (Size/cost: curriculum bookkeeping only.)
  - **Watch:** CXRFEScore is not a standard metric; the −18.6% is on their own hallucination definition.
  - **Setup:** Medical vision-language models can automate the generation of radiology reports but struggle with accurate visual grounding and factual consistency.
  - **Technical:** We present CURE, an error-aware curriculum learning framework that improves grounding and report quality without any additional data.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R380` · **[AnatomiX](https://arxiv.org/abs/2601.03191)** · 2026 · arXiv 2601.03191 (Jan 2026)
  - *AnatomiX, an Anatomy-Aware Grounded Multimodal LLM for Chest X-Ray …*
  - **What:** Two-stage: identify anatomical structures and extract their features, then hand those to an LLM for phrase grounding, report generation, VQA and image understanding; multitask across VinDr-Instruct, MS-CXR, an anatomy-grounding set and MIMIC-CXR.
  - **Result:** Extensive experiments across multiple benchmarks demonstrate that AnatomiX achieves superior anatomical reasoning and delivers over 25% improvement in performance on anatomy grounding, phrase grounding, grounded diagnosis and grounded captioning tasks compared to existing approaches.
  - **Watch:** no RL; parameter count and ReXrank numbers not established from the excerpt.
- `R381` · **[MVMAE](https://arxiv.org/abs/2511.22294)** · Sonia Laguna et al., 27 Nov 2025 · arXiv 2511.22294 (Nov 2025)
  - *Structure is Supervision: Multiview Masked Autoencoders for Radiology*
  - **What:** Building robust medical machine learning systems requires pretraining strategies that exploit the intrinsic structure present in clinical data. We introduce Multiview Masked Autoencoder (MVMAE), a self-supervised framework that leverages the natural multi-view organization of radiology studies to learn view-invariant and disease-relevant representations.
  - **Result:** We further extend this approach with MVMAE-V2T, which incorporates radiology reports as an auxiliary text-based learning signal to enhance semantic grounding while preserving fully vision-based inference.
  - **Note:** multi-view masked-autoencoder pretraining on chest X-rays. Needed only if we pretrain our own encoder.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R382` · **[Resolution scaling governs DINOv3 transfer performance in chest …](https://arxiv.org/abs/2510.07191)** · Tayebi Arasteh et al., Communications Medicine 6, 479, 2026 (journal ref on arXiv) · arXiv 2510.07191 (Oct 2025)
  - *Resolution scaling governs DINOv3 transfer performance in chest radiograph classification*
  - **What:** Compares DINOv3, DINOv2 and supervised ImageNet initialisation, each with ViT-B/16 and ConvNeXt-B backbones, on seven chest X-ray datasets (816,183 radiographs, adults and children). Inputs are 224 and 512 px, plus 1024 px on three cohorts.
  - **Result:** The abstract gives conclusions, not AUROCs. DINOv3's gain appears mainly at 512 px in adults and not consistently at 224 px. 1024 px rarely helped and cost much more.
  - **Watch:** We did not read the numbers behind these conclusions, because the HTML was unavailable. The licence is custom, and the frozen 7B model is far beyond our budget anyway.
  - **Setup:** ViT-B/16 and ConvNeXt-B were evaluated under full fine-tuning at 224 and 512 pixels, with targeted 1024 experiments on three cohorts.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R383` · **[MedGemma](https://arxiv.org/abs/2507.05201)** · Yang (Lin), Sellergren, Kazemzadeh (co-first) et al., preprint, 2025 (v4 6 Apr 2026) · arXiv 2507.05201 (Jul 2025)
  - **What:** Gemma-3-based medical models. The multimodal 4B model uses the MedSigLIP encoder (400M parameters; 896×896 input inside MedGemma 4B).
  - **Result:** From the card's "Imaging evaluations" table, as MedGemma 2 4B / MedGemma 1.5 4B / Gemma 4 E4B / MedGemma 2 26B MoE / Gemma 4 26B:
  - **Watch:** Its RadGraph results are on a 912-image subset, not the full official test. Version 1.5 is weaker than version 1 at report generation. The HAI-DEF terms are not an OSI licence, and access is gated.
  - **Setup:** We introduce MedGemma, a collection of medical vision-language foundation models based on Gemma 3 4B and 27B.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R384` · **[MambaVision](https://arxiv.org/abs/2502.20087)** · Meng Lou et al., 27 Feb 2025 · arXiv 2502.20087 (Feb 2025)
  - *OverLoCK: An Overview-first-Look-Closely-next ConvNet with Context-Mixing Dynamic Kernels*
  - **What:** Top-down attention plays a crucial role in the human vision system, wherein the brain initially obtains a rough overview of a scene to discover salient cues (i.e., overview first), followed by a more careful finer-grained examination (i.e., look closely next). However, modern ConvNets remain confined to a pyramid structure that successively downsamples the…
  - **Result:** On object detection, our OverLoCK-S clearly surpasses MogaNet-B by 1% in AP^b.
  - **Note:** ImageNet accuracy and throughput claims only, with no chest X-ray evidence found.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** For instance, OverLoCK-T achieves a Top-1 accuracy of 84.2%, significantly surpassing ConvNeXt-B while using only around one-third of the FLOPs/parameters.
  - **Technical:** We present OverLoCK, the first pure ConvNet backbone architecture that explicitly incorporates a top-down attention mechanism.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R385` · **[FastVLM](https://arxiv.org/abs/2412.13303)** · Pavan Kumar Anasosalu Vasu et al., 17 Dec 2024 · arXiv 2412.13303 (Dec 2024)
  - *FastVLM: Efficient Vision Encoding for Vision Language Models*
  - **What:** Scaling the input image resolution is essential for enhancing the performance of Vision Language Models (VLMs), particularly in text-rich image understanding tasks. However, popular visual encoders such as ViTs become inefficient at high resolutions due to the large number of tokens and high encoding latency caused by stacked self-attention layers.
  - **Result:** In the LLaVA-1.5 setup, FastVLM achieves 3.2$x$ improvement in time-to-first-token (TTFT) while maintaining similar performance on VLM benchmarks compared to prior works. Compared to LLaVa-OneVision at the highest resolution (1152$x$1152), FastVLM achieves better performance on key benchmarks like SeedBench…
  - **Note:** its FastViTHD hybrid encoder emits fewer tokens at high resolution, giving 3.2× faster time-to-first-token in the LLaVA-1.5 setup (abstract). General domain; no chest X-ray weights.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** FastVLM incorporates FastViTHD, a novel hybrid vision encoder designed to output fewer tokens and significantly reduce encoding time for high-resolution images.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R386` · **[MedImageInsight](https://arxiv.org/abs/2410.06542)** · Noel C. F. Codella et al., 9 Oct 2024 · arXiv 2410.06542 (Oct 2024)
  - *MedImageInsight: An Open-Source Embedding Model for General Domain Medical Imaging*
  - **What:** In this work, we present MedImageInsight, an open-source medical imaging embedding model. MedImageInsight is trained on medical images with associated text and labels across a diverse collection of domains, including X-Ray, CT, MRI, dermoscopy, OCT, fundus photography, ultrasound, histopathology, and mammography.
  - **Result:** In an independent clinical evaluation of image-image search in chest X-ray, MedImageInsight outperformed every other publicly available foundation model evaluated by large margins (over 6 points AUC), and significantly outperformed other models in terms of AI fairness (across age and gender).
  - **Note:** its abstract claims state-of-the-art chest X-ray classification and search, but it appears in none of the independent benchmarks opened. Parameters and licence n/v.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** When paired with a text decoder, MedImageInsight achieves near SOTA level single image report findings generation with less than 10% the parameters of other models.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R387` · **[MambaVision](https://arxiv.org/abs/2407.08083)** · Ali Hatamizadeh et al., 10 Jul 2024 · arXiv 2407.08083 (Jul 2024)
  - *MambaVision: A Hybrid Mamba-Transformer Vision Backbone*
  - **What:** We propose a novel hybrid Mamba-Transformer backbone, MambaVision, specifically tailored for vision applications. Our core contribution includes redesigning the Mamba formulation to enhance its capability for efficient modeling of visual features.
  - **Result:** For classification on the ImageNet-1K dataset, MambaVision variants achieve state-of-the-art (SOTA) performance in terms of both Top-1 accuracy and throughput. In downstream tasks such as object detection, instance segmentation, and semantic segmentation on MS COCO and ADE20K datasets, MambaVision outperforms…
  - **Note:** ImageNet accuracy and throughput claims only, with no chest X-ray evidence found.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R388` · **[MAIRA-2](https://arxiv.org/abs/2406.04449)** · Bannur, Bouzid (joint first) et al., preprint, 2024 · arXiv 2406.04449 (Jun 2024)
  - *Grounded Radiology Report Generation*
  - **What:** A 7B LLaVA-style model: frozen Rad-DINO-MAIRA-2 encoder (87M ViT-B), an MLP adapter and Vicuna-7B-v1.5. It writes findings, optionally with grounding boxes, from the frontal and lateral images, the prior frontal image and prior report, and the indication, technique and comparison sections.
  - **Result:** MIMIC-CXR official test, findings, n = 2,461 from 285 patients (Tables 1 and 5): ROUGE-L 38.4, BLEU-4 23.4, METEOR 41.9, RadGraph-F1 34.6, CheXbert vector similarity 50.6, Macro-F1-14 42.7, Micro-F1-14 58.5, Macro-F1-5 51.5, Micro-F1-5 58.9, RadFact logical …
  - **Watch:** Research-only licence. The baselines in Table 5 are copied from earlier work on slightly different test sets (its † footnote).
  - **Setup:** We develop MAIRA-2, a large radiology-specific multimodal model designed to generate chest X-ray reports with and without grounding.
  - **Technical:** We design a novel evaluation framework (RadFact) leveraging the logical inference capabilities of large language models (LLMs) to quantify report correctness and completeness at the level of individual sentences, while supporting the new task of grounded reporting.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R389` · **[Dense Connector](https://arxiv.org/abs/2405.13800)** · Huanjin Yao et al., 22 May 2024 · arXiv 2405.13800 (May 2024)
  - *Dense Connector for MLLMs*
  - **What:** Do we fully leverage the potential of visual encoder in Multimodal Large Language Models (MLLMs)? The recent outstanding performance of MLLMs in multimodal understanding has garnered broad attention from both academia and industry.
  - **Result:** Building on this, we also propose the Efficient Dense Connector, which achieves performance comparable to LLaVA-v1.5 with only 25% of the visual tokens. Experimental results across various vision encoders, image resolutions, training dataset scales, varying sizes of LLMs (2.7B-&gt;70B), and diverse architectures of…
  - **Note:** the general-domain origin of fusing several ViT layers for multimodal LLMs. E4 supplies the chest X-ray evidence.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** Furthermore, our model, trained solely on images, showcases remarkable zero-shot capabilities in video understanding as well.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R390` · **[EVA-X](https://arxiv.org/abs/2405.05237)** · Yao et al., npj Digital Medicine 8, 678, 2025 · arXiv 2405.05237 (May 2024)
  - *A foundation model for general chest X-ray analysis with self-supervised learning*
  - **What:** Pretrains plain ViTs by masked image modelling on about 520k frontal chest X-rays ("Merged520k": ChestX-ray14, CheXpert, MIMIC-CXR). A frozen MGCA tokenizer supplies the reconstruction targets, so the model learns both semantic and geometric information.
  - **Result:** ChestX-ray14 mAUC, fine-tuned (Sec. 2.1; Table 1b): EVA-X-Ti 82.4 vs DenseNet-121 (Kim et al.) 82.2; EVA-X-S 83.3 vs Medical MAE ViT-S 82.3; EVA-X-B 83.5.
  - **Watch:** No frozen or linear-probe results are reported: it needs fine-tuning, and the recipe matters (0.828 vs 0.798). Its 224 px input may miss small lesions (E3).
  - **Setup:** Artificial intelligence analysis methods for chest X-ray images are limited by insufficient annotation data and varying levels of annotation, resulting in weak generalization ability and difficulty in clinical dissemination.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R391` · **[MobileNetV4](https://arxiv.org/abs/2404.10518)** · Danfeng Qin et al., 16 Apr 2024 · arXiv 2404.10518 (Apr 2024)
  - *MobileNetV4 -- Universal Models for the Mobile Ecosystem*
  - **What:** We present the latest generation of MobileNets, known as MobileNetV4 (MNv4), featuring universally efficient architecture designs for mobile devices. At its core, we introduce the Universal Inverted Bottleneck (UIB) search block, a unified and flexible structure that merges Inverted Bottleneck (IB), ConvNext, Feed Forward Network (FFN), and a novel Extra…
  - **Result:** Alongside UIB, we present Mobile MQA, an attention block tailored for mobile accelerators, delivering a significant 39% speedup. An optimized neural architecture search (NAS) recipe is also introduced which improves MNv4 search effectiveness.
  - **Note:** a NAS family tuned for mobile accelerators. No chest X-ray evidence; relevant only for on-device deployment.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** Enhanced by this technique, our MNv4-Hybrid-Large model delivers 87% ImageNet-1K accuracy, with a Pixel 8 EdgeTPU runtime of just 3.8ms.
  - **Technical:** Finally, to further boost accuracy, we introduce a novel distillation technique.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R392` · **[RDNet / DenseNets Reloaded](https://arxiv.org/abs/2403.19588)** · Donghyun Kim et al., 28 Mar 2024 · arXiv 2403.19588 (Mar 2024)
  - *DenseNets Reloaded: Paradigm Shift Beyond ResNets and ViTs*
  - **What:** This paper revives Densely Connected Convolutional Networks (DenseNets) and reveals the underrated effectiveness over predominant ResNet-style architectures. We believe DenseNets' potential was overlooked due to untouched training methods and traditional design elements not fully revealing their capabilities.
  - **Result:** Furthermore, our models exhibit near state-of-the-art performance on ImageNet-1K, competing with the very recent models and downstream tasks, ADE20k semantic segmentation, and COCO object detection/instance segmentation.
  - **Note:** a modernised DenseNet. RDNet-T has 22M parameters, 5.0 GFLOPs and 82.8% ImageNet-1K top-1, under Apache-2.0, and is in timm.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R393` · **[RAD-DINO](https://arxiv.org/abs/2401.10815)** · Pérez-García et al., Nature Machine Intelligence, 2025 · arXiv 2401.10815 (Jan 2024)
  - *Exploring scalable medical image encoders beyond text supervision*
  - **What:** A ViT-B/14 that starts from DINOv2-base and continues DINOv2-style self-supervised pretraining on chest X-rays only, with no reports. On classification, segmentation and report generation it matches or beats language-supervised biomedical encoders, and it improves with more and more varied data (abstract).
  - **Result:** Independent 2026 benchmarks, all on frozen features. VinDr-CXR five labels, LP at 224 px → macro-AUROC 92.26 vs 77.60 for a DenseNet-121 pretrained on natural images; under pediatric shift (PediCXR) 79.19 vs 56.11 (arXiv:2610.21809, Table 3).
  - **Watch:** It is image-only, with no text alignment, so it cannot give zero-shot labels. Benchmarks run at 224 px under-use its 518 px design, and the paper's own aggregate wins are self-reported, so rely on …
  - **Setup:** Language-supervised pre-training has proven to be a valuable method for extracting semantically meaningful features from images, serving as a foundational element in multimodal systems within the computer vision and medical imaging domains.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R394` · **[ConvNeXt V2](https://arxiv.org/abs/2301.00808)** · Sanghyun Woo et al., 2 Jan 2023 · arXiv 2301.00808 (Jan 2023)
  - *ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders*
  - **What:** Adds a fully convolutional masked autoencoder and a global response normalisation layer to ConvNeXt, so a pure ConvNet trains well with self-supervision and scales like a transformer.
  - **Result:** Driven by improved architectures and better representation learning frameworks, the field of visual recognition has enjoyed rapid modernization and performance boost in the early 2020s. This co-design of self-supervised learning techniques and architectural improvement results in a new model family called ConvNeXt V2…
  - **Watch:** The card used to hold a mid-sentence fragment. Pre-2024 background: DINOv3's ConvNeXt weights supersede it and have chest X-ray evidence (E9).
  - **Use:** Only as the citation for "a modern ConvNet is still competitive".
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R395` · **[Does Grounding Improve Radiology Report Generation? An Empirical …](https://proceedings.mlr.press/v315/)** · PMLR v315, 2026
  - **What:** ViT encoder + GPT-2 decoder + lightweight bridge; grounding introduced through bounding boxes of anatomical regions and pathologies; also defines a region-to-text task.
  - **Result:** grounding substantially improves BLEU, ROUGE-L, CIDEr, BERTScore, CheXbert F1 and RadGraph F1; the full-image-plus-grounding-mask configuration is strongest across all six; partial or noisy grounding yields consistent benefits.
  - **Watch:** PadChest-GR is Spanish/English and small; GPT-2 decoder, so the gains may not transfer to a 2–4B writer.
- `R396` · **[H²-MRG](https://aclanthology.org/2026.findings-emnlp.2374/)** · EMNLP 2026 findings, aclanthology 2026.findings-emnlp.2374
  - **What:** A heterogeneous graph over anatomical and disease nodes with an H²-GAT modelling spatial, diagnostic and co-occurrence relations; anatomy-level contrastive sampling to fix CLIP-style false negatives at patch-sentence level.
  - **Watch:** depends on an external anatomy detector; the graph must be rebuilt per dataset.
  - *No abstract found for this card (arXiv and Crossref checked 2026-12-14), so no number was added.*
- `R397` · **Learned multi-depth pooling is the modern MultiFusionNet** · round-1 note E4.
  - **What:** Attention-pools four depths of frozen RAD-DINO into finding queries, versus a linear head on CLS.
  - **Result:** ≈0.864 mean AUROC vs ≈0.816 for a linear head on CLS. Layer choice barely matters: blocks 9–12 ≈0.865, blocks 3/6/9/12 ≈0.864. (Size/cost: small trainable pooling module over a cached grid.)
  - **Watch:** higher mean accuracy did not reliably shrink subgroup gaps, so subgroup audits are required.
  - *No link: this card records a round-1 note, not one paper.*
- `R398` · **[Learning Self-Critiquing Mechanisms for Region-Guided Chest X-ray …](https://openreview.net/forum?id=6sOSwgCmpH)** · Yan et al., ICLR 2026
  - **What:** Constructs visual proposals for hypothesised abnormalities, self-critiques them so that a finding is only reported if it can be grounded, then retrieves to generate.
  - **Watch:** cascading detector errors; no conformal coverage claim.
  - *No abstract found for this card (arXiv and Crossref checked 2026-12-14), so no number was added.*
- `R399` · **Pooling destroys small findings** · round-1 note E3 (RAD-DINO probing study).
  - **What:** Compares CLS-token, global-average-pooled and lesion-box patch features for finding detection on RAD-DINO.
  - **Result:** Nodule AUC 0.836 from CLS vs 0.964 from patch tokens inside the lesion box. On a controlled-perturbation panel, CLS sits at chance (0.500–0.524). (Size/cost: one frozen encoder pass.)
  - **Watch:** measured on classification AUC, not on downstream report quality.
  - *No link: this card records a round-1 note, not one paper.*
- `R400` · **[Radiology](https://huggingface.co/microsoft/rad-dino)** · Pérez-García et al., / Microsoft `microsoft/rad-dino`, 2024–2026
  - **What:** DINOv2 self-supervised pretraining on ~800k chest X-rays; ViT-B/14, 86.6M parameters. Produces a CLS token and patch tokens.
  - **Result:** Frozen probe macro-AUROC 92.26 on adults vs 77.60 for a frozen ImageNet DenseNet-121; 79.19 vs 56.11 on children. A *fully fine-tuned* DenseNet-121 reaches only 88.35. (Size/cost: 86.6M frozen; 518 px input; 37×37 patch grid.)
  - **Watch:** no text alignment, so it cannot serve a contrastive image–text loss on its own.
- `R401` · **Small chest X-ray-pretrained encoders** · round-1 note E6 (EVA-X family).
  - **What:** Chest X-ray pretraining at 6M and 22M parameters.
  - **Result:** EVA-X-S (22M) beat a five-model ImageNet ensemble, 0.828 vs 0.814 macro-AUROC, with a tenth of the parameters and ≈7.8× less latency. (Size/cost: 6M / 22M.)
  - **Watch:** classification only; no generative evidence.
  - *No link: this card records a round-1 note, not one paper.*
- `R402` · **[TRACE](https://github.com/UTSA-VIRLab/TRACE)** · Springer LNCS, 2026; code `github.com/UTSA-VIRLab/TRACE`
  - **What:** First model to jointly do temporal comparison, change classification (worsened/improved/stable) and spatial localisation for each finding, given prior + current.
  - **Result:** >90% grounding accuracy; ablation finds an emergent effect — change detection arises only when temporal comparison and grounding are trained jointly; neither alone enables meaningful change detection. (Size/cost: prior + current pairs; box supervision.)
  - **Watch:** conference chapter with a small cohort; "emergent" is from one ablation.


### Small models, fine-tuning and efficiency

- `R403` · **[RL models merge better](https://arxiv.org/abs/2607.22039)** · arXiv 2607.22039 (Jul 2026) · **in v2: E39**
  - **What:** Pairwise merging with TIES: RL-trained models drop 7.1%, SFT-trained drop 19% (instruction-following: −0.3% vs −28.7%). The RL update is smaller (Δθ norm 0.71 vs 6.50).
  - **Result:** Our findings highlight three key factors: (1) On-policy training data in RL control the gradient updates in a smaller magnitude, reducing the risk of overwriting existing knowledge for other tasks in the model. (2) The RL optimization objective, which favors ``{enough is as good as a feast}", progressively reduces the…
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R404` · **[Continual-learning audit of medical VLMs](https://arxiv.org/abs/2607.12048)** · arXiv 2607.12048 (Jul 2026) · **in v2: E40**
  - **What:** Measures forgetting across classification/detection/counting/report generation, with LoRA drift.
  - **Result:** SeqFT report-gen forgetting ratio up to 1.00 (total loss) versus 0.00 for replay or SPG on some orders.
  - **Setup:** Specifically, we explore (1) the ability of existing CL methods to mitigate catastrophic forgetting; (2) their sensitivity to task ordering, analyzing how different task sequences influence performance retention and forgetting; and (3) the evolution of low-rank adaptation parameters as new tasks are learned, revealing patterns…
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R405` · **[LePaX](https://arxiv.org/abs/2607.06909)** · arXiv 2607.06909 (Jul 2026) · **in v2: E59**
  - **What:** Lesion-aware patch discovery keeps a fixed 128 visual tokens at up to 1920×1920.
  - **Result:** B-4 0.253 / ROUGE 0.380 at 1920² vs 0.237 / 0.350 at 384², with >10× fewer tokens.
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** Despite rapid advances in chest X-ray (CXR) foundation models, most radiology report generation (RRG) systems still rely on heavily downsampled inputs (e.g., 256x256) due to the fixed visual token budgets of pretrained vision encoders, suppressing subtle yet clinically important cues present in native-resolution images.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R406` · **[Sparse-RL](https://arxiv.org/abs/2601.10079)** · arXiv 2601.10079 (Jan 2026) · **in v2: E41**
  - **What:** Compressed KV cache during rollout, plus a correction for the rollout/train mismatch
  - **Result:** KV memory −35.1% (1B) to −53.3% (1.5B); 512-token budget ≈ full KV
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R407` · **[In-the-wild merging](https://arxiv.org/abs/2511.21437)** · arXiv 2511.21437 (Nov 2025) · **in v2: E39**
  - **What:** 6 methods × 4 models × 12 checkpoints: only task arithmetic reliably beats both the base and the best single checkpoint
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - **Technical:** Model merging combines multiple fine-tuned checkpoints into a single model without additional training, offering an attractive approach to reusing models and efficiently improving performance.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*
- `R408` · **[QeRL](https://arxiv.org/abs/2510.11696)** · arXiv 2510.11696 (Oct 2025) · **in v2: E41**
  - **What:** NVFP4 weights + LoRA for RL; quantisation noise also raises exploration
  - **Result:** 7B: 15.2 → 5.9 GB; first 32B GRPO on one H100; 1.2–2.0× faster. QLoRA-NF4 was slower (×0.7–0.8)
  - **Setup:** Moreover, this is the first framework to enable RL training of a 32B LLM on a single H100 80GB GPU, while delivering overall speedups for RL training.
  - **Technical:** We propose QeRL, a Quantization-enhanced Reinforcement Learning framework for large language models (LLMs).
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R409` · **[Three Types of Cost-Aware LLM Routing](https://arxiv.org/abs/2612.07500)** · Guannan Lai et al., 4 Dec 2026 · arXiv 2612.07500 (Dec 2026)
  - *Three Types of Cost-Aware LLM Routing*
  - **What:** Achieving comparable or higher levels of intelligence with fewer resources is a central goal of cost-aware artificial intelligence. Large language model (LLM) routing offers a simple and economical way to pursue this goal through dynamic model selection, exploiting heterogeneity in model capabilities and inference costs without modifying model parameters.
  - **Note:** splits routing into marginal-, individual- and aggregate-cost types. Useful for choosing which cost objective we report.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R410` · **[LinearSpec](https://arxiv.org/abs/2612.02985)** · Haiyu Wang et al., 2 Dec 2026 · arXiv 2612.02985 (Dec 2026)
  - *LinearSpec: Drafting from the Target's Memory for Long-Context Speculative Decoding in Hybrid Vision-Language Models*
  - **What:** Speculative decoding speeds up vision-language models (VLMs) without changing their outputs, but block drafters such as DFlash scale poorly with context: each keeps its own key-value (KV) cache of the prompt, which costs GPU memory and prefill, and its acceptance falls as documents grow. Hybrid VLMs already hold a memory of the context: the fixed-size…
  - **Result:** Trained on the same data as DFlash and DSpark (DFlash's backbone with a sequential head) and run in SGLang on Qwen3.5-4B, LinearSpec matches DFlash on short prompts. On 128K-token documents given as page images, it decodes 17% faster than DFlash and 9% faster than DSpark.
  - **Note:** on Qwen3.5-4B with 128K-token page-image documents, 17% faster than DFlash and 9% faster than DSpark (which it describes as "DFlash's backbone with a sequential head").
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** The gains carry over to Qwen3.5-2B and 9B.
  - **Technical:** We propose LinearSpec, a drafter that reads this memory in place instead of building its own.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R411` · **[AdaOPD](https://arxiv.org/abs/2612.02892)** · Wan et al., preprint, 2026 (v1 1 Dec 2026) · arXiv 2612.02892 (Dec 2026)
  - *Mitigating Language-Style Gap in On-Policy Distillation for Medical VLM Post-Training*
  - **What:** Distils a specialist report generator into a small general VLM. Plain on-policy distillation (OPD, F7) "collapses into repetition within a few steps", because the teacher's per-token feedback is dominated by a writing-style gap (3.05 nats per token for the report teacher) rather than by image evidence.
  - **Result:** Teacher UniRG-CXR-8B (A2), student Qwen3-VL-2B, MIMIC-CXR (ReXrank test) → 1/RadCliQ, mean ± s.d. over 3 seeds: student before training 0.548; SFT on reference reports 0.818 ± 0.015; offline KD 0.841 ± 0.019; OPD 0.726 ± 0.074 with 22.4% truncated reports;
  - **Watch:** A one-week-old preprint with no replication. Our teacher and student share a model family and training reports, so the gap may be small, and AdaOPD then reduces to plain OPD, as in its own …
  - **Setup:** When distilling a radiology report generator into a small general-purpose VLM, standard OPD collapses into repetition within a few steps and produces lower-quality reports than offline distillation.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R412` · **[CFA](https://arxiv.org/abs/2611.39202)** · Kumar et al., preprint, 2026 (v1 29 Nov 2026, v2 on arXiv) · arXiv 2611.39202 (Nov 2026)
  - *Mitigating Forgetting in RL Post-Training with Content-Free Anchors*
  - **What:** Shows that RL post-training of small VLMs on one domain can silently wreck individual held-out skills while the suite average stays flat. It introduces a "worst-k" curve to expose these tail losses.
  - **Result:** Qwen3-VL-2B trained on the medical VQA domain (MedBookVQA, "static medical image-text queries paired with discrete option choices"): worst held-out benchmark −67.4% for GRPO (weight decay 0) and −36.0% for GRPO+KL, vs −0.3% with CFA (Sec. 5.2, Figs. 3–5).
  - **Watch:** A brand-new preprint (8 days old) with no replication yet. The sections read do not say whether the main runs were full-parameter or adapter-based.
  - **Setup:** Across Qwen3-VL at 2B, 4B, and 8B scale, single-domain RL post-training silently collapses individual held-out capabilities, with worst-benchmark drops of up to 67%, while suite-wide averages stay flat because unrelated benchmarks improve on the same runs.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R413` · **[PocketRL](https://arxiv.org/abs/2611.37942)** · arXiv 2611.37942 (Nov 2026)
  - **What:** PocketRL: a low-cost, memory-efficient RLVR code base that trains a 7B model on one RTX 5090, and a 27B model on four, with no CPU offloading.
  - **Result:** 7B RLVR on one 32 GB card for $4.71.
  - **Setup:** We introduce PocketRL, a low-cost, memory-efficient RLVR code base that trains a 7B model on a single RTX 5090 and a 27B model on only four, without CPU offloading.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R414` · **[PRIOR](https://arxiv.org/abs/2611.33648)** · Kaiwen Hu et al., 25 Nov 2026 · arXiv 2611.33648 (Nov 2026)
  - *PRIOR: Pre-Call Reasoning in SFT and Its Influence on Tool-Use Retention under RL*
  - **What:** Tool use learned during supervised fine-tuning (SFT) is not always retained during reinforcement learning (RL). We study how properties of SFT data may affect this retention by constructing Low, Medium, and High SFT datasets with approximately matched token budgets but different tool-call depths.
  - **Result:** This simple filtering strategy improves post-RL accuracy and tool-conditioned final-answer success without consistently increasing tool initiation across multiple benchmarks.
  - **Note:** tool use learned in SFT survives RL better when trajectories contain more reasoning before each tool call (abstract). Not kept: abstract-level evidence only; used in the agent recipe.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R415` · **[MMFlash](https://arxiv.org/abs/2611.18482)** · Sicheng Feng et al., 13 Nov 2026 · arXiv 2611.18482 (Nov 2026)
  - *MMFlash: Faster Speculative Decoding for Vision-Language Models*
  - **What:** Speculative decoding accelerates generation by letting a lightweight drafter propose tokens for parallel verification by a target model. Diffusion drafters such as DFlash propose an entire token block in a single forward pass, but mainly focus on text-only tasks, leaving multimodal drafting underexplored.
  - **Result:** We find that acceptance rates decrease from 46% in the lowest visual-dependence quartile to 22% in the highest, with this disparity persisting after multimodal training. Across various multimodal benchmarks, MMFlash achieves lossless decoding speedups of up to $3.58x$, outperforming EAGLE-3 and DFlash by up to…
  - **Note:** up to 3.58× lossless on VLMs; draft acceptance falls from 46% to 22% for the most visually dependent tokens.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R416` · **[CoPre-MoE](https://arxiv.org/abs/2611.18417)** · Tao Hu et al., 13 Nov 2026 · arXiv 2611.18417 (Nov 2026)
  - *CoPre-MoE: Consolidating and Preserving MoE for Multimodal Continual Instruction Tuning*
  - **What:** Multimodal continual instruction tuning requires multimodal large language models to sequentially acquire new capabilities without catastrophic forgetting. Mixture-of-experts (MoE) architectures offer a promising way to mitigate task interference through expert specialization and combination.
  - **Note:** shared-and-private experts for multimodal continual instruction tuning (retention). It belongs to the adapter/PEFT scope.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** However, while existing MoE-based methods avoid overwriting shared parameters by allocating separate experts for each task, this progressive expansion incurs severe cross-task redundancy and linear parameter growth.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R417` · **[Maximizing Capacity Utilization of LoRA Adapters](https://arxiv.org/abs/2611.17191)** · Tomohiro Sawada et al., 12 Nov 2026 · arXiv 2611.17191 (Nov 2026)
  - *Maximizing Capacity Utilization of LoRA Adapters for Mitigating the Learning-Forgetting Trade-off*
  - **What:** Low-Rank Adaptation (LoRA) often underperforms full fine-tuning, especially in heterogeneous and continual-learning settings in which substantial forgetting occurs. In general, it suffers from an undesirable learning-forgetting trade-off across diverse fine-tuning settings.
  - **Result:** Our main method adds a simple, stable, differentiable, and SVD-free Rényi-2 effective-rank regularizer to the language-modeling loss. In mixed-domain rank sweeps on three models evaluated with multiple random seeds, a penalty weight of $λ=0.01$ lowers mean Wiki perplexity at every tested rank of at least $16$ relative…
  - **Note:** an effective-rank penalty (λ = 0.01) lowers Wiki perplexity at every rank ≥ 16 (abstract). SFT only, small effect.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R418` · **[Smart Model Routing for Order-of-Magnitude LLM Cost Reduction](https://arxiv.org/abs/2611.15911)** · Hesham Elbakoury et al., 11 Nov 2026 · arXiv 2611.15911 (Nov 2026)
  - *Smart Model Routing for Order-of-Magnitude LLM Cost Reduction*
  - **What:** Frontier large language models (LLMs) deliver the strongest response quality but carry per-token prices often more than an order of magnitude above those of smaller, task-adequate models. Smart model routing addresses this mismatch by assigning each query to the cheapest model expected to answer it adequately, rather than sending every request to the most…
  - **Result:** We situate this figure against the range reported by published routing systems (roughly 2x to frontier-level accuracy at one-fifth the cost), and close with the practical risks -- under- and over-routing, aggregate quality constraints masking segment-level harm, calibration without discrimination, calibration drift…
  - **Note:** derives a threshold policy and a cascade break-even condition. Its order-of-magnitude saving comes from a worked example under assumed prices; it puts published systems at about 2× savings up to frontier accuracy at 1/5 the cost.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** This paper develops a formal cost-quality optimization framework for routing -- including a derived optimal threshold-policy structure, a calibration-versus-discrimination distinction, a cascade breakeven condition, and a sensitivity analysis over price ratio and traffic skew -- situates that framework against the principal…
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R419` · **[Rethinking "RL Generalizes](https://arxiv.org/abs/2611.14912)** · Yunlong Hou et al., 11 Nov 2026 · arXiv 2611.14912 (Nov 2026)
  - *Rethinking "RL Generalizes, SFT Memorizes": The Role of SFT Data*
  - **What:** Large language models trained with Reinforcement Learning (RL) with verifiable rewards exhibit strong reasoning ability and broad generalization, whereas models trained with Supervised Fine-Tuning (SFT) are often viewed as more prone to memorization and limited transfer. This paper rethinks this distinction through the lens of SFT training data on widely…
  - **Note:** SFT on RL-tuned rollouts matches RL on general reasoning (43.7 vs 43.8, Table 10), and SFT data source and scale decide generalisation. Not kept: math; restates F2/F3's on-policy-data message.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R420` · **[Scout Before You Route](https://arxiv.org/abs/2611.09028)** · Aristides Milios et al., 6 Nov 2026 · arXiv 2611.09028 (Nov 2026)
  - *Scout Before You Route: Predicting Task Success and Token Count from a Small LLM Prefill*
  - **What:** Routers typically choose a model per query by trading predicted correctness against cost. Most price each model at a fixed cost, as if every query used the same number of output tokens, but the output length of reasoning models varies by an order of magnitude across queries.
  - **Result:** With reasoning candidates, perfect per-query cost knowledge would save 29-61% of spending on eight of nine datasets, and much less with non-reasoning candidates on the same problems. On those eight datasets, our predicted costs save 9-33% at matched accuracy relative to median-length pricing, up to 69% of what perfect…
  - **Note:** a small frozen LLM's prefill predicts success and output length, saving 9–33% at matched accuracy, with savings plateauing at about a 2B scout. Text tasks only.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** Savings stop growing at about a 2B scout, so above 4B a larger scout costs more than it adds.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R421` · **[Nemotron 3.5 Super and Lightning](https://arxiv.org/abs/2610.38095)** ·  NVIDIA et al., 28 Oct 2026 · arXiv 2610.38095 (Oct 2026)
  - *Nemotron 3.5 Super and Lightning: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Models for Agentic AI*
  - **What:** We introduce Nemotron 3.5 Super and Nemotron 3.5 Lightning, open and efficient Mixture-of-Experts Hybrid Mamba-Transformer models designed for reasoning, long-context understanding, and agentic workloads. Super is a 120B-parameter, 12B-active multimodal model, while Lightning is a smaller 30B-parameter, 3B-active text model; both designed for efficient…
  - **Result:** Indic continued pretraining improves Indian-language benchmarks by up to 9.82 percentage points, while agentic mid-training strengthens software-engineering capabilities and robustness across agent harnesses. The post-trained Super model achieves 51.78% on SWE-bench Pro, surpassing Nemotron 3 Ultra despite using…
  - **Note:** Nemotron-H (https://arxiv.org/abs/2504.03624), Nemotron Nano 2 (https://arxiv.org/abs/2508.14444) and Kimi Linear (https://arxiv.org/abs/2510.26692): hybrid Mamba or linear-attention models. They are either text-only (Lightning: 30B, 3B active) or too large (Super: 120B, 12B active).
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** This transforms Super from a text-only base model into a multimodal agent capable of reasoning over text, images, video, and interactive tool environments.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R422` · **[GRASP](https://arxiv.org/abs/2610.34561)** · Dong et al., preprint, 2026 (v1 25 Oct 2026) · arXiv 2610.34561 (Oct 2026)
  - *Group-Adaptive Hybrid RL-SFT Post-Training for Medical VQA without Reasoning Annotations*
  - **What:** Applies RL and SFT to the same rollouts in every update. The RL branch (GSPO-style) learns from the model's own reason-then-answer rollouts.
  - **Result:** Qwen3-VL-8B with LoRA, exact match % (in-domain All / OOD open-ended / OOD All): zero-shot 51.9 / 15.9 / 25.6; SFT 62.5 / 22.9 / 21.2; GSPO 60.4 / 22.8 / 28.0; staged SFT→GSPO-EGC 63.9 / 23.0 / 27.0; HPT switch 68.7 / 24.2 / 29.8; ViSurf 69.3 / 22.7 / 25.4;
  - **Watch:** Short-answer VQA, not long reports, so with a continuous clinical reward the group-accuracy weight must be redefined. On OOD All, HPT (29.8) beats GRASP (28.6).
  - **Setup:** Adapting general-purpose vision-language models (VLMs) to medical visual question answering (VQA) is valuable for helping clinicians read medical images and make diagnoses, but labeled data are scarce and give only short answers, with no reasoning annotations.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R423` · **[OPDArena](https://arxiv.org/abs/2610.25651)** · Xu et al., preprint, 2026 (19 Oct 2026) · arXiv 2610.25651 (Oct 2026)
  - *Understanding Learning and Forgetting in On-Policy Distillation*
  - **What:** Compares SFT, RLVR and on-policy distillation (OPD) on five base models with many teacher sources, measuring math learning, retention of general capabilities and change in the output distribution.
  - **Result:** Table 1 (score, with change vs base in brackets): Qwen2.5-7B with SFT reaches 35.87 in-domain (+9.79) and 45.32 OOD (−4.50). With RLVR: 32.56 (+6.48) and 50.06 OOD (+0.23). With OPD from Qwen2.5-14B: 25.03 (−1.05) and 48.47 OOD (−1.35).
  - **Watch:** Math only, text only. Training appears to be full-parameter: not stated, our inference from the parameter-distance analysis.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R424` · **[Gold-Conditioned Distillation](https://arxiv.org/abs/2610.25497)** · Wenxuan Zhu et al., 18 Oct 2026 · arXiv 2610.25497 (Oct 2026)
  - *Self-Distillation for Supervised Fine-Tuning*
  - **What:** Supervised fine-tuning treats the expert demonstration or gold response as a one-hot target, suppressing valid alternative continuations that the model would otherwise assign probability to. We propose Gold-Conditioned Distillation (GCD), a method that turns expert demonstrations into model-native supervision.
  - **Note:** SDFT-like, but distils on the gold tokens without sampling, so it should be cheaper (abstract). Not kept: no numbers extracted; track it as a cheaper SDFT.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** Across various training tasks on Qwen and Llama models, GCD improves new-task accuracy over SFT and generally reduces degradation on general benchmarks.
  - **Technical:** GCD uses one model as both teacher and student: the teacher conditions on a prompt containing the gold response in context, the student conditions on the original prompt as at inference, and the student is trained to minimize the forward KL divergence to the teacher's next-token distribution at each gold response token.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R425` · **[MedSTP](https://arxiv.org/abs/2610.22751)** · 2026 · arXiv 2610.22751 (Oct 2026)
  - **What:** Estimates each token's spectral support in principal-component space, keeps the compact subspace, and adds a bounded token-grid transition prior to protect boundary/texture tokens.
  - **Result:** at 10% retention, prefill latency 34.58 → 21.43 ms (38.0%, 1.61×); peak incremental GPU memory 84.06 → 42.43 MiB (−49.5%); end-to-end 80.09 → 74.70 ms. (Size/cost: training-free.)
  - **Watch:** VQA; the end-to-end gain is only 6.7%.
  - **Setup:** Medical vision-language models (VLMs) for visual question answering (VQA) often pass long visual-token sequences to the language model, making visual-token pruning attractive but risky for medical images, where answers may depend on localized boundary and texture evidence.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R426` · **[Representation Drift](https://arxiv.org/abs/2610.14921)** · Hao Wu et al., 10 Oct 2026 · arXiv 2610.14921 (Oct 2026)
  - *Representation Drift in Continual Learning: LoRA versus N-gram Memory*
  - **What:** A language model that keeps learning online must not slowly erode its own base capabilities. We ask which part of a modern LLM should absorb continual updates, by measuring how each choice changes the model's internal representations.
  - **Result:** Updating only the N-gram memory changes the base model's representations of general math and code inputs by 26%/15% (relative RMS), against 64%/35% for merged and 97%/39% for shared LoRA.
  - **Note:** both need special memory architectures.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R427` · **[MInTRL](https://arxiv.org/abs/2610.12830)** · Du Cheng et al., 9 Oct 2026 · arXiv 2610.12830 (Oct 2026)
  - *Cross-Behavior Policy Optimization: Unified Learning from Offline Demonstrations and On- and Off-Policy Rollouts via a Shared Regression Target*
  - **What:** Reasoning post-training draws on offline demonstrations and policy-generated rollouts, yet conventional supervised fine-tuning (SFT) followed by reinforcement learning (RL) separates their objectives and limits continued reuse of collected responses. We propose {Cross-Behavior Policy Optimization} (CBPO), which makes these sources compatible with one…
  - **Result:** Across two model scales and four mathematical reasoning benchmarks, CBPO delivers leading {avg@32} and {pass@32} performance across benchmarks and data regimes. On Qwen3-1.7B, CBPO-Unified improves benchmark-averaged {avg@32} and {pass@32} over SFT DAPO by 2.33 and 4.44 percentage points…
  - **Note:** sparse judge interventions inside on-policy rollouts, and one regression loss over demonstrations plus rollouts (abstracts). Not kept: no numbers extracted; MInTRL needs a judge model.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R428` · **[EMGKT](https://arxiv.org/abs/2610.11303)** · arXiv 2610.11303 (Oct 2026)
  - **What:** Multi-granularity knowledge encoder + fine-grained distillation + a mixture-of-disease-expert head, as an add-on to existing RRG models.
  - **Result:** IU-Xray B-4 0.101 → 0.113, ROUGE-L 0.310 → 0.321; MIMIC F1 0.476 → 0.488.
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** Radiology report generation can automatically generate clinical descriptions from X-ray images, thereby significantly improving the efficiency of radiologists.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R429` · **[Are PEFT Methods Really Different?](https://arxiv.org/abs/2610.09122)** · Yikuan Li et al., 6 Oct 2026 · arXiv 2610.09122 (Oct 2026)
  - *Are Parameter-Efficient Fine-tuning Methods Really Different?*
  - **What:** Parameter-efficient fine-tuning (PEFT) offers many parameterizations, yet their methodological and functional differences remain unclear. We compare six methods in language and diffusion models to examine how their parameterizations relate to task performance, forgetting, and changes in pretrained weight geometry.
  - **Note:** LoRA "most consistently limits forgetting", DoRA scores higher on tasks, and PiSSA costs more retention (abstract). SFT and diffusion, not RL; supports the recipe.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R430` · **[LoGRA](https://arxiv.org/abs/2610.06647)** · arXiv 2610.06647 (Oct 2026)
  - **What:** Learning signal kept in low-rank gradient sketches
  - **Result:** −45.7% training memory
  - **Setup:** It also enables stable training of a 27B-parameter model for over 1,100 steps on a single eight-GPU node, where dense Adam runs out of memory, making previously memory-infeasible RL training practical.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R431` · **[MInTRL](https://arxiv.org/abs/2609.12419)** · Mingyu Chen et al., 11 Sep 2026 · arXiv 2609.12419 (Sep 2026)
  - *MInTRL: Off-policy Intervention can boost On-policy RL*
  - **What:** Reinforcement learning with verifiable rewards is typically performed on-policy, keeping training data close to the current policy but limiting learning to trajectories that the policy can discover itself. Off-policy methods such as supervised fine-tuning, on the other hand, can leverage external knowledge beyond the base model's capabilities, but may…
  - **Note:** sparse judge interventions inside on-policy rollouts, and one regression loss over demonstrations plus rollouts (abstracts). Not kept: no numbers extracted; MInTRL needs a judge model.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R432` · **[Scaling Near-Optimal SFT-RL Annotation Budget Allocation](https://arxiv.org/abs/2609.01573)** · Jingtan Wang et al., 1 Sep 2026 · arXiv 2609.01573 (Sep 2026)
  - *Scaling Near-Optimal SFT-RL Annotation Budget Allocation from Small to Large LLMs*
  - **What:** How to divide a fixed annotation budget between supervised fine-tuning (SFT) and reinforcement learning (RL) during LLM post-training remains an open problem. Existing work characterizes only broad trends (e.g., SFT dominates in low-data regimes), lacks a principled allocation framework, and does not examine whether the optimal ratio transfers across model…
  - **Result:** Empirically, this region is wide even for small tolerances (2-10%), widens with model scale, and transfers reliably from small proxy models to large target models.
  - **Note:** the near-optimal SFT/RL split is wide and transfers from small proxy models to large ones (abstract). Not kept: no numbers extracted; suggests tuning the split on the 0.8B model.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R433` · **[On the Design of Qwen3.8-Next Architecture](https://arxiv.org/abs/2608.30320)** · Zihan Qiu et al., 31 Aug 2026 · arXiv 2608.30320 (Aug 2026)
  - *On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability*
  - **What:** We describe the architecture and ablations of Qwen3.8-Flash-Next, a sparse mixture-of-experts model with 125B parameters, 6B activated per token, and additional 51B parameters of n-gram embedding tables held off the accelerator. On fourteen pre-training benchmarks the model leads the 397B-A17B predecessor on eight and trails it on the rest by at most 2.6…
  - **Result:** Loss and downstream accuracy do not always move together: enlarging the n-gram vocabulary lowers loss monotonically while downstream accuracy saturates.
  - **Note:** a design study for a 125B MoE with 6B active parameters plus 51B of off-accelerator n-gram tables, at about 1/9 the training FLOPs of the 397B-A17B predecessor (abstract). The scale is far above ours, so cite it only as architecture lineage.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** Token mixing uses a layer-wise hybrid of Gated DeltaNet (GDN) and global attention, with one full-attention layer in every four; at continued-pretraining time those full-attention layers are replaced by Qwen Sparse Attention (QSA), which scores context at micro-block granularity with a compressed lightweight indexer.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R434` · **[TailSFT](https://arxiv.org/abs/2608.25756)** · Sadhika Malladi et al., 26 Aug 2026 · arXiv 2608.25756 (Aug 2026)
  - *TailSFT: Filtered Fine-Tuning Improves Post-Training Performance*
  - **What:** Reinforcement learning post-training drives reasoning and agentic capabilities in modern AI systems, yet a growing body of work shows that it is most effective when used to fine-tune an already capable base model. We question whether existing pipelines yield models that are most suitable for reinforcement learning.
  - **Result:** On OLMo-3 7B, TailSFT often improves pass@16 performance on math and coding evaluations, with gains up to 17% absolute, while incurring minimal computational overhead. These higher-coverage checkpoints consistently translate to up to 4% absolute pass@1 gains in subsequent GRPO runs, demonstrating that TailSFT…
  - **Note:** drops already-fitted sequences during SFT. On OLMo-3 7B: pass@16 up to +17 points absolute, then up to +4 points absolute pass@1 after GRPO (abstract).
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Technical:** Building on prior work highlighting the role of coverage and pass@K as predictors of post-RL performance, we design a simple modification to supervised fine-tuning, TailSFT, which filters out already fit sequences during training, thereby focusing learning on under-modeled regions, or the tail, of the data distribution.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R435` · **[Palmyra x6 technical report](https://arxiv.org/abs/2608.16620)** · Peng Du et al., 17 Aug 2026 · arXiv 2608.16620 (Aug 2026)
  - *Palmyra x6 Technical Report: An Agentic, Tool-Use Model Post-Trained via Anchored Supervised Fine-Tuning*
  - **What:** Palmyra x6 is a large language model optimized for use with enterprise-oriented agentic tasks. The model was built by post-training a Mixture-of-Experts base model with Anchored Supervised Fine-Tuning on a compact corpus of verified, synthetic tool-use trajectories, optimized with a Muon + Adam hybrid.
  - **Result:** The recipe is deliberately conservative and deliberately controlled: 626 trajectories, a single epoch, a low learning rate, and a KL anchor to the frozen base. The model shows substantial gains over the previous default model for Writer Agent, and compares favorably with several recent models on public benchmarks…
  - **Note:** an agentic model post-trained with ASFT on 626 tool-use trajectories, one epoch, low LR, and a KL anchor to the frozen base; BFCL Core 0.785 (abstract). Not kept: a vendor report; evidence that ASFT works for tool-use agents.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 15: rebuilt from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R436` · **[Step-Level On-Policy Distillation](https://arxiv.org/abs/2608.16333)** · Changhui Sun et al., 17 Aug 2026 · arXiv 2608.16333 (Aug 2026)
  - *Step-Level On-Policy Distillation: Interpolating Between On-Policy Distillation and Supervised Fine-Tuning*
  - **What:** On-policy distillation (OPD) aligns a student model with a teacher's logit distribution on student-generated trajectories. This approach has achieved strong empirical gains and can often surpass conventional off-policy distillation with substantially less data.
  - **Result:** For example, on ALFWorld, SOPD improves the average success rate by 13.4 points over Vanilla OPD.
  - **Note:** between SFT and OPD; +13.4 average success on ALFWorld over vanilla OPD (abstract). Not kept: needs a teacher agent; relevant to later agent distillation.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R437` · **[Resolution meets reduction](https://arxiv.org/abs/2608.08713)** · arXiv 2608.08713 (Aug 2026)
  - **What:** Encoder resolution × token-compressing projector, with 1–4B decoders.
  - **Result:** CT-RATE macro-F1 49.5 with a 32× token-reducing projector.
  - **Setup:** We systematically evaluate four heterogeneous VEs (CNN- and ViT-based), five token-reducing projectors at up to 64x compression alongside a non-reducing MLP projector baseline, and five instruction-tuned LLMs (1.7B--4B) on two large-scale CT report datasets (CT-RATE and Merlin).
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R438` · **[HarMoE](https://arxiv.org/abs/2608.02252)** · Haozhe Luo et al., 3 Aug 2026 · arXiv 2608.02252 (Aug 2026)
  - *HarMoE: Multi-Source Chest Radiograph Pretraining with Dataset-Disentangled Experts*
  - **What:** Recent vision-language models for chest X-ray understanding are largely built on image-report alignment and therefore rely heavily on MIMIC-CXR as the dominant pretraining source. While effective at scale, this paradigm underexplores an important alternative source of supervision: a range of existing multi-label classification datasets, which provide…
  - **Result:** Code and the 873k harmonized dataset will be released at https://github.com/Roypic/harmoe.
  - **Note:** MoE for multi-source CXR pretraining, which is vision-encoder scope.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R439` · **[MoPET](https://arxiv.org/abs/2607.29462)** · arXiv *, *, Aug 2026 · arXiv 2607.29462 (Jul 2026)
  - *2607.29462*
  - **What:** Mixture of parameter-efficient fine-tuned experts — a learned router sends each input through a subset of a heterogeneous pool of LoRA and BOFT experts, with a dynamic minimum-size sampler and per-dataset heads for scale imbalance and disjoint label spaces. No modality labels at routing time.
  - **Result:** Through selected evaluations on the MedMNIST benchmark, we first establish that PEFT outperforms full network updates, improving average accuracy from 86.50% to 88.97%.
  - **Watch:** classification only; no generation, no RL.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R440` · **[VisionTrim](https://arxiv.org/abs/2607.26554)** · ICLR 2026 (and MedARC) · arXiv 2607.26554 (Jul 2026)
  - **What:** VisionTrim pairs dominant-token selection with text-guided complement merging; MedARC fuses encoder self-attention, token–text similarity and deviation from the volume feature centre, then *merges* rather than discards.
  - **Result:** Experiments on CT-RATE and MR-RATE show that MedARC reduces visual-token overhead and inference time while preserving or improving diagnostic performance.
  - **Watch:** marginal savings on 2D CXR.
  - **Setup:** Integrating 3D medical images with vision-language models (VLMs) holds substantial promise for computer-aided diagnosis.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R441` · **[One Student](https://arxiv.org/abs/2607.18293)** · Yingzi Ma et al., 30 Jun 2026 · arXiv 2607.18293 (Jul 2026)
  - *One Student, Many Teachers: Multi-Task On-Policy Distillation via Soft-Prompt Privileged Context*
  - **What:** On-policy self-distillation (OPSD) teaches large language models new skills through a teacher that shares the student's backbone and supervises its own rollouts. Existing teachers either inject privileged context at the input -- inducing post-hoc rationalization -- or fine-tune weights, accumulating drift and forgetting across tasks.
  - **Result:** On Qwen3-1.7B-Base and Phi-4-mini-instruct across four tasks (Science, Tool Use, Biology, Math), the single-task variant (OPD with a PT teacher) matches or exceeds full fine-tuning while training orders of magnitude fewer parameters, and the multi-task variant achieves the best overall average ($56.2$ on…
  - **Note:** a soft-prompt teacher for multi-task self-distillation; too early to rely on.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Technical:** They propose a teacher that differs from the student only by a learnable soft prompt: trained on gold pairs with the backbone frozen, the prompt yields a task-specific teacher that keeps the student's exact representational geometry, and it extends to multi-task settings by routing each task to its own prompt.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R442` · **[Merging vs joint RL](https://arxiv.org/abs/2607.16062)** · arXiv 2607.16062 (Jul 2026)
  - **What:** Merging specialists matches joint multi-task RL (statistically indistinguishable)
  - **Result:** Training difficulty-1 and difficulty-2 Qwen3-8B specialists on the AppWorld agent benchmark with LOOP, we merge them (TIES, RAM+) and pit the result against a jointly trained model on the same data. To explain why merge method does not matter here, we measure the geometry of the specialists' task vectors, which…
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R443` · **[MergeMedBench](https://arxiv.org/abs/2607.15661)** · arXiv 2607.15661 (Jul 2026)
  - **What:** First merging benchmark for medical LVLMs: 16 LoRA experts, 8 modalities. A hyperparameter-free "winner-take-all" selection wins.
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** We conduct an extensive evaluation of existing merging methods and further propose winner-take-all, a simple and hyperparameter-free approach that retains only the most dominant parameters across expert models.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*
- `R444` · **[LP-SFT](https://arxiv.org/abs/2607.04733)** · Yueyang Wang et al., 6 Jul 2026 · arXiv 2607.04733 (Jul 2026)
  - *LP-SFT: Keeping Plausible Alternatives Alive in Supervised Fine-Tuning*
  - **What:** Supervised fine-tuning (SFT) is widely used to adapt pretrained language models to downstream domains, but can over-specialize the model and degrade its pre-existing capabilities. Standard cross-entropy drives probability mass onto the observed target token and can make plausible alternatives that the pretrained model itself endorsed vanish.
  - **Result:** Across mixed-domain and domain-specific fine-tuning experiments, LP-SFT consistently outperforms standard SFT and recent baselines in aggregate performance while keeping base-endorsed alternatives from vanishing, achieving a favorable balance between single-sample accuracy and finite-budget solution accessibility, as…
  - **Note:** a local KL that keeps the base model's top-K non-label alternatives alive (abstract). Not kept: no numbers extracted.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R445` · **[Gemma-4](https://arxiv.org/abs/2607.02770)** · Gemma Team (Google DeepMind) et al. · arXiv 2607.02770 (Jul 2026)
  - *Gemma 4 Technical Report*
  - **What:** An open-weight, natively multimodal family with dense and MoE models from 2.3B to 31B: E2B, E4B, 12B, 26B A4B and 31B. The small "E" models use Per-Layer Embeddings, so their effective parameter count is far below their total.
  - **Result:** Designed to advance compute efficiency and reasoning, the Gemma 4 model suite features dense and Mixture-of-Experts architectures, ranging from 2.3B to 31B parameters.
  - **Watch:** Benchmarks are self-reported. The E-models' 8B total includes large embedding tables, so memory behaves like an 8B model unless those tables are offloaded (offloading not checked).
  - **Setup:** We introduce Gemma 4, a new generation of open-weight, natively multimodal language models in the Gemma model family.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R446` · **[Denser ≠ Better](https://arxiv.org/abs/2607.01763)** · Meng Wang et al., 2 Jul 2026 · arXiv 2607.01763 (Jul 2026)
  - *Denser $$ Better: Limits of On-Policy Self-Distillation for Continual Post-Training*
  - **What:** Continual post-training enables foundation models to acquire new knowledge while preserving existing capabilities. Recent work suggests that on-policy learning can mitigate forgetting, with self-distillation as a particularly attractive approach.
  - **Note:** in continual post-training, SDPO self-distillation forgets more and can collapse, while GRPO "better preserves prior capabilities" (abstract).
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R447` · **[Hard-Routed Mixtures of Reasoning LoRAs](https://arxiv.org/abs/2606.31413)** · Seyed Alireza Molavi et al., 30 Jun 2026 · arXiv 2606.31413 (Jun 2026)
  - *Learning to Select, Not Relearn: Hard-Routed Mixtures of Reasoning LoRAs*
  - **What:** Composing independently trained LoRA adapters into a single large language model is useful for multi-domain adaptation, especially when the original training data cannot be shared. A common approach is to use MoE-style routing over LoRA experts, but for frozen pretrained adapters, soft weighted combinations can change the unit-scale additive update under…
  - **Note:** combines frozen RL-trained LoRAs by hard routing. Fits the sub-task-model idea but has no forgetting study.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** Experiments across five benchmarks, multiple model scales, and additional model families show that Hard-Routed MoR-LoRA preserves expert behavior while requiring substantially fewer trainable parameters than soft-routing mixture baselines.
  - **Technical:** We propose {Hard-Routed MoR-LoRA}, a two-stage framework for composing frozen reasoning LoRA experts through unit-scale hard selection.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R448` · **[CADRE](https://arxiv.org/abs/2606.23487)** · arXiv 2606.23487 (Jun 2026)
  - **What:** Frozen BiomedCLIP + LoRA with self-scaling Fisher consolidation and an anchor drift penalty.
  - **Result:** Forgetting 0.075 → 0.011 at 0.23% trainable params; only method with positive backward transfer.
  - **Setup:** Updating a deployed model for a new imaging modality can fail silently in two ways that harm patients: it can forget modalities it already handled (catastrophic forgetting), and it can drift from its trustworthy pretrained prior toward modality-specific shortcuts.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R449` · **[CLaaS](https://arxiv.org/abs/2606.05559)** · Kion Fallah et al., 4 Jun 2026 · arXiv 2606.05559 (Jun 2026)
  - *CLaaS: Continual learning as a service for sample efficient online learning*
  - **What:** Deployed large language model agents must adapt to distribution shift in dynamic environments. Ideally, adaptation can be performed from accumulated agent experiences and retain prior capabilities while transferring to future tasks.
  - **Note:** about agents; out of scope.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R450` · **[DIVE](https://arxiv.org/abs/2605.27194)** · Ning Wu et al., 26 May 2026 · arXiv 2605.27194 (May 2026)
  - *Not All Tokens Matter Equally: Dynamic In-context Vector Distillation with Decisive-Token Supervision for Long-form Medical Report Generation*
  - **What:** Distilling demonstration effects into hidden-space interventions offers a lightweight alternative to full finetuning. However, existing multimodal variants are mostly evaluated on short-form tasks, where outputs end after a few tokens.
  - **Result:** Our method achieves the best BLEU-4, ROUGE-L, and RadGraph F1 in all dataset--backbone settings, while remaining competitive on coarse label-level CheXbert F1.
  - **Note:** in-context-vector distillation for long-form medical reports; changes hidden states rather than weights.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** Experiments on MIMIC-CXR and CheXpert Plus with two medical VLM backbones show that DIVE consistently ranks among the strongest methods across lexical and clinical-proxy metrics.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R451` · **[LiteMedCoT-VL](https://arxiv.org/abs/2605.09384)** · Runze Ma et al., 10 May 2026 · arXiv 2605.09384 (May 2026)
  - *LiteMedCoT-VL: Parameter-Efficient Adaptation for Medical Visual Question Answering*
  - **What:** The reasoning gap between large and compact vision-language models (VLMs) limits the deployment of medical AI on portable clinical devices. Compact VLMs of 2-4B parameters can run on resource-constrained hardware but lack the multi-step reasoning capacity needed for interpretable clinical decision support.
  - **Result:** We introduce LiteMedCoT-VL, a pipeline that transfers chain-of-thought reasoning from a 235B teacher model to 2B student models through LoRA-based fine-tuning on explanation-enriched training data. On the PMC-VQA benchmark, LiteMedCoT-VL achieves 64.9% accuracy, exceeding the zero-shot Qwen3-VL-4B baseline of 53.9% by…
  - **Note:** chain-of-thought distillation plus LoRA into 2–4B medical VLMs; VQA only.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** This result indicates that a 2B model with reasoning distillation can match or exceed models with twice the parameters.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R452` · **[MARLaaS / SkyRL](https://arxiv.org/abs/2605.08527)** · arXiv 2605.08527 (May 2026)
  - **What:** MARLaaS: multi-tenant asynchronous RL as a service. It batches rollouts from several tasks with multi-LoRA adapters, so one GPU serves many training jobs at once.
  - **Result:** In multi-task settings (we report up to 32 concurrent tasks), MARLaaS achieves single-task state-of-the-art performance while improving accelerator utilization by up to 4.3x and reducing end-to-end training time by 85%.
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R453` · **[MedGemma 1.5](https://arxiv.org/abs/2604.05081)** · arXiv 2604.05081 (Apr 2026)
  - **What:** 4B medical VLM with an explicit small-model comparison column.
  - **Result:** MIMIC-CXR RadGraph-F1 27.2 (vs 21.9 for the 1.0 4B).
  - **Setup:** We introduce MedGemma 1.5 4B, the latest model in the MedGemma collection.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R454` · **[Clinical-merging](https://arxiv.org/abs/2604.01538)** · Lyu et al., preprint, 2026 (2 Apr 2026) · arXiv 2604.01538 (Apr 2026)
  - *Countering Catastrophic Forgetting of Large Language Models for Better Instruction Following via Weight-Space Model Merging*
  - **What:** Fine-tuning on clinical data makes Llama-class models lose instruction following. The authors merge a clinical foundation model (GatorTronLlama) with Llama-3.1-8B-Instruct by linear interpolation and SLERP, sweeping the merge ratio from 0 to 1 and picking Pareto-optimal checkpoints.
  - **Result:** IFEval: GatorTronLlama 0.2244 vs Llama-3.1-8B-Instruct 0.5253. Clinical average: 0.6896 vs 0.6845. SLERP at t=0.4 reaches a clinical average of 0.7039 (+1.43%).
  - **Watch:** Text only, and it merges two full models rather than adapters. Only linear and SLERP merging were tested (no TIES or DARE). The radiology task is summarisation, not image-to-report generation.
  - **Setup:** However, studies have reported that LLMs often "forget" a significant amount of instruction-following ability when fine-tuned using a task-specific medical dataset, a critical challenge in adopting general-purpose LLMs for clinical applications.
  - **Technical:** In addition, our model merging strategies demonstrate training efficiency, achieving performance on par with fully fine-tuned baselines under severely constrained supervision (e.g., 64-shot vs.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R455` · **[MedQwen / Sparse Spectral LoRA](https://arxiv.org/abs/2604.01310)** · CVPR 2026. · arXiv 2604.01310 (Apr 2026)
  - **What:** Routed LoRA MoE (2-of-8 experts) initialised from SVD segments of the pretrained weights, with residual compensation.
  - **Result:** 95.3% of a full-rank MoE with 339× fewer trainable parameters; sequential forgetting ~5% vs 20–50%.
  - **Watch:** the forgetting metric is classification-focused; report-generation retention is not separately reported.
  - **Setup:** Large vision-language models (VLMs) excel on general benchmarks but often lack robustness in medical imaging, where heterogeneous supervision induces cross-dataset interference and sensitivity to data regime (i.e., how the supervisory signals are mixed).
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R456` · **[MedPruner](https://arxiv.org/abs/2603.11625)** · 2026 · arXiv 2603.11625 (Mar 2026)
  - **What:** Two stages — inter-slice anchor-based filtering, then dynamic information-nucleus selection by cumulative attention.
  - **Result:** MedGemma-1.5 keeps or exceeds its original performance with <5% of visual tokens, across three 3D benchmarks and three medical VLMs. (Size/cost: training-free, model-agnostic.)
  - **Watch:** 3D volumes have far more redundancy than one CXR; expect smaller savings in 2D.
  - **Setup:** Notably, MedPruner enables models such as MedGemma-1.5 to maintain or even exceed their original performance while retaining fewer than 5% of visual tokens, thereby reducing visual-token overhead and validating the necessity of dynamic token selection for practical clinical deployment.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R457` · **[ReMix](https://arxiv.org/abs/2603.10160)** · Ruizhong Qiu et al., 10 Mar 2026 · arXiv 2603.10160 (Mar 2026)
  - *ReMix: Reinforcement routing for mixtures of LoRAs in LLM finetuning*
  - **What:** Low-rank adapters (LoRAs) are a parameter-efficient finetuning technique that injects trainable low-rank matrices into pretrained models to adapt them to new tasks. Mixture-of-LoRAs models expand neural networks efficiently by routing each layer input to a small subset of specialized LoRAs of the layer.
  - **Result:** Even when compared to the lightweight rsLoRA (0.028B), ReMix delivers a +2.82 average-accuracy improvement at the cost of only 0.042B more parameters, demonstrating a superior accuracy-to-parameter trade-off. *(paper text, 2026-12-14; number not found in a table)*
  - **Note:** an RL-trained router for mixtures of LoRAs; not about forgetting.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R458` · **[Subspace Geometry Governs Catastrophic Forgetting in LoRA](https://arxiv.org/abs/2603.02224)** · Brady Steele et al., 10 Feb 2026 · arXiv 2603.02224 (Mar 2026)
  - *Subspace Geometry Governs Catastrophic Forgetting in Low-Rank Adaptation*
  - **What:** Low-Rank Adaptation (LoRA) has emerged as a parameter-efficient approach for adapting large pre-trained models, yet its behavior under continual learning remains poorly understood. We present a geometric theory characterizing catastrophic forgetting in LoRA through the lens of gradient subspace interactions.
  - **Result:** This formulation reveals an approximate rank-invariance property, at high subspace angles, forgetting becomes largely independent of the adapter rank (coefficient of variation $0.8%$ in controlled synthetic settings; CV $10$-$19%$ on real benchmarks, suggesting this is regime-dependent rather than absolute).
  - **Note:** a theory paper, tested on toy models, ViT and RoBERTa.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** We validate our theory on synthetic tasks ($r=0.994$ correlation), Split-CIFAR100 with ViT-LoRA, and sequential GLUE with RoBERTa-LoRA.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R459` · **[When Does RL Help Medical VLMs?](https://arxiv.org/abs/2603.01301)** · Ahmadreza Jeddi et al., 1 Mar 2026 · arXiv 2603.01301 (Mar 2026)
  - *When Does RL Help Medical VLMs? Disentangling Vision, SFT, and RL Gains*
  - **What:** Reinforcement learning (RL) is increasingly used to post-train medical Vision-Language Models (VLMs), yet it remains unclear whether RL improves medical visual reasoning or mainly sharpens behaviors already induced by supervised fine-tuning (SFT). We present a controlled study that disentangles these effects along three axes: vision, SFT, and RL.
  - **Result:** Using MedMNIST as a multi-modality testbed, we probe visual perception by benchmarking VLM vision towers against vision-only baselines, quantify reasoning support and sampling efficiency via Accuracy@1 versus Pass@K, and evaluate when RL closes the support gap and how gains transfer across modalities. We find that RL…
  - **Note:** RL mainly sharpens when pass@K is already high, and SFT expands support (abstract). Not kept: MedMNIST classification; restates C7 for medicine.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R460` · **[QuRL](https://arxiv.org/abs/2602.13953)** · arXiv 2602.13953 (Feb 2026)
  - **What:** Quantised actor for rollout, full-precision update, with clipping fixed for the drift
  - **Result:** 20–80% faster rollout; rollout is up to 70% of RL time
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R461` · **[Multi-Head Attention as a Source of Catastrophic Forgetting in MoE Transformers](https://arxiv.org/abs/2602.12587)** · Anrui Chen et al., 13 Feb 2026 · arXiv 2602.12587 (Feb 2026)
  - *Multi-Head Attention as a Source of Catastrophic Forgetting in MoE Transformers*
  - **What:** Mixture-of-Experts (MoE) architectures are often considered a natural fit for continual learning because sparse routing should localize updates and reduce interference, yet MoE Transformers still forget substantially even with sparse, well-balanced expert utilization. We attribute this gap to a pre-routing bottleneck: multi-head attention concatenates…
  - **Result:** On TRACE with Qwen3-0.6B/8B, MH-MoE effectively mitigates forgetting, reducing BWT on Qwen3-0.6B from 11.2% (LoRAMoE) to 4.5%.
  - **Note:** argues that MoE transformers still forget despite sparse routing (abstract). Its numbers comparing against LoRAMoE were seen only in a search snippet: UNVERIFIED.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R462` · **[ExOPD](https://arxiv.org/abs/2602.12125)** · arXiv 2602.12125 (Feb 2026)
  - **What:** On-policy distillation of several RL experts back into one student can surpass the teachers
  - **Result:** On-policy distillation (OPD), which aligns the student with the teacher's logit distribution on student-generated trajectories, has demonstrated strong empirical gains in improving student performance and often outperforms off-policy distillation and reinforcement learning (RL) paradigms.
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R463` · **[Learning the Mechanism of Catastrophic Forgetting](https://arxiv.org/abs/2601.21577)** · Mutian Yang et al., 29 Jan 2026 · arXiv 2601.21577 (Jan 2026)
  - *Collaborative Parameter Learning: Mitigating Forgetting via Parameter-Level Gradient Analysis*
  - **What:** Catastrophic forgetting during knowledge injection impairs the ability of large language models to acquire new knowledge without overwriting previously mastered knowledge. Recent studies analyze forgetting from a gradient similarity perspective and mitigate forgetting through vector projection.
  - **Result:** Experiments comparing CPL with seven baseline methods show that CPL learns 20.2% to 48.2% more questions with negligible forgetting, while reducing peak VRAM by approximately 3 GB per billion model parameters and computation time by 16.5 percent.
  - **Note:** reportedly finds that LoRA does not reduce forgetting during knowledge injection. Seen in a search summary only: UNVERIFIED.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** Based on this analysis, we propose Collaborative Parameter Learning, CPL, a parameter wise training rule that freezes Conflicting Parameters and updates only Collaborative Parameters.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R464` · **[SDFT](https://arxiv.org/abs/2601.19897)** · Shenfeld et al., preprint, 2026 · arXiv 2601.19897 (Jan 2026)
  - *Self-Distillation Enables Continual Learning*
  - **What:** On-policy learning from demonstrations. The student generates from the plain prompt.
  - **Result:** Qwen2.5-7B-Instruct, new-task accuracy / average over six earlier benchmarks (Table 5). Medical: SFT 35.5 / 60.2, DFT 36.2 / 64.0, SDFT 40.2 / 65.4 (base 30.1 / 65.5). Tool use: SFT 63.2 / 56.0, DFT 64.2 / 60.8, SDFT 70.6 / 65.4 (base 42.9 / 65.5).
  - **Watch:** The model must make good use of a demonstration in context, and a small model may not (the paper's Discussion has a "Requirements for Model Capability" item, not read).
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R465` · **[MMedExpert-R1](https://arxiv.org/abs/2601.10949)** · arXiv 2601.10949 (Jan 2026)
  - **What:** Merging a knowledge-SFT expert with a logic-RL expert beats pooled training: 23.35 vs 22.05
  - **Result:** Comprehensive experiments demonstrate state-of-the-art performance, with our 7B model achieving 27.50 on MedXpert-MM and 83.03 on OmniMedVQA, establishing a robust foundation for reliable multimodal medical reasoning systems.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R466` · **[EAFT](https://arxiv.org/abs/2601.02151)** · Diao et al., preprint, 2026 · arXiv 2601.02151 (Jan 2026)
  - *Entropy-Adaptive Fine-Tuning: Resolving Confident Conflicts to Mitigate Forgetting*
  - **What:** Traces SFT forgetting to "confident conflicts": labels on tokens where the model is confident (low entropy) but wrong, so they get low probability and trigger large, destructive gradients. EAFT scales each token's loss by the normalised entropy of the model's prediction.
  - **Result:** Qwen3-4B-Thinking on medical data (Table 2): medical average SFT 73.6 vs EAFT 73.7 (base 72.6); general average (MMLU, IFEval, CLUEWSC) SFT 81.3 (−4.8) vs EAFT 84.5 (−1.6). Qwen3-4B-Instruct on tool calls (Table 3): BFCL v3 SFT 61.4 vs EAFT 60.8 (base 60.5);
  - **Watch:** Target scores stay flat; it only reduces forgetting. Text only, and its effect on a later RL stage is untested.
  - **Setup:** Extensive experiments on Qwen and GLM series (ranging from 4B to 32B parameters) across mathematical, medical, and agentic domains confirm our hypothesis.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R467` · **[MedAlign](https://arxiv.org/abs/2512.18554)** · Aofei Chang et al., 21 Dec 2025 · arXiv 2512.18554 (Dec 2025)
  - *Enhancing Medical Large Vision-Language Models via Alignment Distillation*
  - **What:** Medical Large Vision-Language Models (Med-LVLMs) have shown promising results in clinical applications, but often suffer from hallucinated outputs due to misaligned visual understanding. In this work, we identify two fundamental limitations contributing to this issue: insufficient visual representation learning and poor visual attention alignment.
  - **Result:** For instance, on HuatuoGPT-Vision in Table 7, Biomed achieves a RaTEScore of 60.63 and a BLEU score of 11.01, even higher than those obtained with UniMed-L, showcasing its potential as an alternative alignment source. *(table checked, 2026-12-14)*
  - **Note:** distills visual alignment into medical VLMs; vision-encoder side, out of scope.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Technical:** To address these problems, we propose MEDALIGN, a simple, lightweight alignment distillation framework that transfers visual alignment knowledge from a domain-specific Contrastive Language-Image Pre-training (CLIP) model to Med-LVLMs.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R468` · **[LFM2 TR](https://arxiv.org/abs/2511.23404)** · Alexander Amini et al., 28 Nov 2025 · arXiv 2511.23404 (Nov 2025)
  - *LFM2 Technical Report*
  - **What:** We present LFM2, a family of Liquid Foundation Models designed for efficient on-device deployment and strong task capabilities. Using hardware-in-the-loop architecture search under edge latency and memory constraints, we obtain a compact hybrid backbone that combines gated short convolutions with a small number of grouped query attention blocks, delivering…
  - **Result:** The LFM2 family covers 350M-8.3B parameters, including dense models (350M, 700M, 1.2B, 2.6B) and a mixture-of-experts variant (8.3B total, 1.5B active), all with 32K context length. LFM2's training pipeline includes a tempered, decoupled Top-K knowledge distillation objective that avoids support mismatch; curriculum…
  - **Note:** on-device models under a custom LFM licence; table only.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** Pre-trained on 10-12T tokens, LFM2 models achieve strong results across diverse benchmarks; for example, LFM2-2.6B reaches 79.56% on IFEval and 82.41% on GSM8K.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R469` · **[Qwen3-VL Technical Report](https://arxiv.org/abs/2511.21631)** · Shuai Bai et al., 26 Nov 2025 · arXiv 2511.21631 (Nov 2025)
  - *Qwen3-VL Technical Report*
  - **What:** We introduce Qwen3-VL, the most capable vision-language model in the Qwen series to date, achieving superior performance across a broad range of multimodal benchmarks. It natively supports interleaved contexts of up to 256K tokens, seamlessly integrating text, images, and video.
  - **Result:** The model family includes both dense (2B/4B/8B/32B) and mixture-of-experts (30B-A3B/235B-A22B) variants to accommodate diverse latency-quality trade-offs.
  - **Note:** superseded. The Qwen3.5-4B card reports higher MMMU than Qwen3-VL-30B-A3B (77.6 vs 76.0).
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** Architecturally, we introduce three key upgrades: (i) an enhanced interleaved-MRoPE for stronger spatial-temporal modeling across images and video; (ii) DeepStack integration, which effectively leverages multi-level ViT features to tighten vision-language alignment; and (iii) text-based time alignment for video, evolving from…
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R470` · **[Medical LLM merging](https://arxiv.org/abs/2511.13373)** · arXiv 2511.13373 (Nov 2025)
  - **What:** Simple averaging / task arithmetic 45.80% MedQA vs 36.45% for DARE-TIES — pruning-based merges hurt
  - **Result:** Results demonstrate that architecturally compatible models benefit significantly from simple averaging methods, with Task Arithmetic achieving 45.80% accuracy on MedQA, outperforming complex pruning-based approaches.
  - **Technical:** We introduce a novel hierarchical method that combines selective Optimal Transport (OT) alignment for attention layers with cosine similarity-weighted interpolation, designed to address permutation variance while minimizing computational overhead for edge deployment scenarios.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R471` · **[RL Finetunes Small Subnetworks](https://arxiv.org/abs/2511.08567)** · Hanqing Zhu et al., 11 Nov 2025 · arXiv 2511.08567 (Nov 2025)
  - *The Path Not Taken: RLVR Provably Learns Off the Principals*
  - **What:** Reinforcement Learning with Verifiable Rewards (RLVR) reliably improves the reasoning performance of large language models, yet it appears to modify only a small fraction of parameters. We revisit this paradox and show that sparsity is a surface artifact of a model-conditioned optimization bias: for a fixed pretrained model, updates consistently localize to…
  - **Note:** explain why RL updates are sparse and avoid the principal directions, which is consistent with PiSSA failing in F5.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** Together, these results provide the first parameter-space account of RLVR's training dynamics, revealing clear regularities in how parameters evolve.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R472` · **[Nemotron 3.5 Super and Lightning](https://arxiv.org/abs/2510.26692)** ·  Kimi Team et al., 30 Oct 2025 · arXiv 2510.26692 (Oct 2025)
  - *Kimi Linear: An Expressive, Efficient Attention Architecture*
  - **What:** We introduce Kimi Linear, a hybrid linear attention architecture that, for the first time, outperforms full attention under fair comparisons across various scenarios -- including short-context, long-context, and reinforcement learning (RL) scaling regimes. At its core lies Kimi Delta Attention (KDA), an expressive linear attention module that extends Gated…
  - **Result:** Our experiments show that with an identical training recipe, Kimi Linear outperforms full MLA with a sizeable margin across all evaluated tasks, while reducing KV cache usage by up to 75% and achieving up to 6 times decoding throughput for a 1M context.
  - **Note:** 30B, 3B active) or too large (Super: 120B, 12B active).
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R473` · **[Retaining-by-Doing](https://arxiv.org/abs/2510.18874)** · Chen et al., ICML 2026 (arXiv journal-ref "Proceedings of the 43rd International … · arXiv 2510.18874 (Oct 2025)
  - *Retaining by Doing: The Role of On-Policy Data in Mitigating Forgetting*
  - **What:** Compares SFT and GRPO across the Llama and Qwen families on instruction following, general knowledge and arithmetic. RL forgets less while reaching comparable or higher target gains.
  - **Result:** Table 1 (target gain / non-target drop, %): Llama-3.1-8B on IFEval, SFT 25.2 / 27.8 vs GRPO 18.4 / 3.4. Qwen-2.5-7B on MMLU, SFT 9.4 / 14.6 vs GRPO 8.4 / 0.2. Llama-3.1-8B on Countdown, SFT 25.5 / 36.4 vs GRPO 60.4 / −0.5.
  - **Watch:** Text-only tasks with verifiable answers. Report generation has no single correct output, so filtering is only as good as the reward.
  - **Setup:** Our experiments reveal a consistent trend across LM families (Llama, Qwen) and tasks (instruction following, general knowledge, and arithmetic reasoning): RL leads to less forgetting than SFT while achieving comparable or higher target task performance.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R474` · **[Representation Drift](https://arxiv.org/abs/2510.15103)** · Jessy Lin et al., 16 Oct 2025 · arXiv 2510.15103 (Oct 2025)
  - *Continual Learning via Sparse Memory Finetuning*
  - **What:** Modern language models are powerful, but typically static after deployment. A major obstacle to building models that continually learn over time is catastrophic forgetting, where updating on new data erases previously acquired capabilities.
  - **Result:** We introduce sparse memory finetuning, leveraging memory layer models (Berges et al., 2024), which are sparsely updated by design. We find that sparse memory finetuning learns new knowledge while exhibiting substantially less forgetting: while NaturalQuestions F1 drops by 89% after full finetuning on new facts and 71%…
  - **Note:** both need special memory architectures.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** Motivated by the intuition that mitigating forgetting is challenging because trainable parameters are shared across all tasks, we investigate whether sparse parameter updates can enable learning without catastrophic forgetting.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R475` · **[Quagmires in SFT-RL Post-Training](https://arxiv.org/abs/2510.01624)** · Feiyang Kang et al., 2 Oct 2025 · arXiv 2510.01624 (Oct 2025)
  - *Quagmires in SFT-RL Post-Training: When High SFT Scores Mislead and What to Use Instead*
  - **What:** In post-training for reasoning Large Language Models (LLMs), the current state of practice trains LLMs in two independent stages: Supervised Fine-Tuning (SFT) and Reinforcement Learning with Verifiable Rewards (RLVR, shortened as ``RL'' below). In this work, we challenge whether high SFT scores translate to improved performance after RL.
  - **Result:** Compared to directly predicting from pre-RL performance, prediction based on generalization loss and Pass@large k achieves substantial higher precision, improving $R^2$ coefficient and Spearman's rank correlation coefficient by up to 0.5 (2x).
  - **Note:** high SFT scores do not predict post-RL gains, whereas held-out generalisation loss and pass@large-k do; more than 1M GPU-hours of runs (abstract). Not kept: math; used for checkpoint selection in the recipe.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R476` · **[Beyond-NLL](https://arxiv.org/abs/2510.00526)** · Li et al., ICML 2026 (arXiv comment), 2025 · arXiv 2510.00526 (Oct 2025)
  - *Beyond Log Likelihood: Probability-Based Objectives for Supervised Fine-Tuning across the Model Capability Continuum*
  - **What:** Compares NLL with probability-based SFT objectives (−p as in DFT, −p¹⁰, thresholded variants) across 8 backbones, 27 benchmarks and 7 domains. The winner depends on how strong the model's prior is for the target data, measured by the mean predicted probability of the training tokens before fine-tuning.
  - **Result:** Mean predicted token probability (Table 5): math (model-strong) 0.76–0.81; medical (intermediate) 0.50–0.59; puzzles (model-weak) 0.01–0.07. Medical average accuracy, NLL vs −p (Table 2): Qwen2.5-1.5B 35.13 vs 35.02; LLaMA-3.1-8B 47.23 vs 45.89;
  - **Watch:** Text only, and its medical tasks are QA, not long reports. For a VLM with a newly trained projector, the probability also depends on how well the image tokens are aligned (inference).
  - **Setup:** Through comprehensive experiments and extensive ablation studies across 8 model backbones, 27 benchmarks, and 7 domains, we uncover a critical dimension that governs objective behavior: the model-capability continuum.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R477` · **[One-Token Rollout](https://arxiv.org/abs/2509.26313)** · Rui Ming et al., 30 Sep 2025 · arXiv 2509.26313 (Sep 2025)
  - *One-Token Rollout: Guiding Supervised Fine-Tuning of LLMs with Policy Gradient*
  - **What:** Supervised fine-tuning (SFT) is the predominant method for adapting large language models (LLMs), yet it often struggles with generalization compared to reinforcement learning (RL). In this work, we posit that this performance disparity stems not just from the loss function, but from a more fundamental difference: SFT learns from a fixed, pre-collected…
  - **Note:** policy-gradient-guided SFT that "consistently outperforms standard SFT" (abstract). Not kept: no numbers extracted.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Technical:** Building on this hypothesis, we introduce one-token rollout (OTR), a novel fine-tuning algorithm that guides SFT with the policy gradient method.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R478` · **[ASFT](https://arxiv.org/abs/2509.23753)** · Zhu et al., ICLR 2026 (official README: "Accepted to ICLR 2026"; · arXiv 2509.23753 (Sep 2025)
  - *Anchored Supervised Fine-Tuning*
  - **What:** Reads DFT (I9) as reward-weighted regression. DFT's token-probability weighting gives a provably tighter RL bound than SFT, but it has no distributional anchor, so the model drifts.
  - **Result:** LLaMA-2-7B on medical data (10k samples, Sec. 1) → average accuracy on MedQA, MMLU and MedMCQA: base 31.38; SFT 33.44; DFT 25.97; iw-SFT 33.04; ASFT 42.03; GRPO 32.53; DAPO 42.25; SFT→DAPO 40.24; ASFT→DAPO 44.10 (Table 2).
  - **Watch:** The evidence is multiple-choice medical QA on a 2023 text model, not long reports or VLMs. The KL weight must be tuned; we did not record the paper's value.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R479` · **[TALR](https://arxiv.org/abs/2509.20758)** · Jiacheng Lin et al., 25 Sep 2025 · arXiv 2509.20758 (Sep 2025)
  - *SFT Doesn't Always Hurt General Capabilities: Revisiting Domain-Specific Fine-Tuning in LLMs*
  - **What:** Supervised Fine-Tuning (SFT) on domain-specific datasets is a common approach to adapt Large Language Models (LLMs) to specialized tasks but is often believed to degrade their general capabilities. In this work, we revisit this trade-off and present both empirical and theoretical insights.
  - **Result:** Building on this, and recognizing that smaller learning rates alone do not fully eliminate general-performance degradation in all cases, we evaluate a range of strategies for reducing general capability loss, including L2 regularization, LoRA, model averaging, FLOW, and our proposed TALR.
  - **Note:** a smaller LR cuts general degradation, and token-adaptive loss reweighting cuts it further (abstract). Not kept: overlaps I7; no numbers extracted.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R480` · **[HPT](https://arxiv.org/abs/2509.04419)** · Xingtai Lv et al., 4 Sep 2025 · arXiv 2509.04419 (Sep 2025)
  - *Towards a Unified View of Large Language Model Post-Training*
  - **What:** Two major sources of training data exist for post-training modern language models: online (model-generated rollouts) data, and offline (human or other-model demonstrations) data. These two types of data are typically used by approaches like Reinforcement Learning (RL) and Supervised Fine-Tuning (SFT), respectively.
  - **Result:** Among the three configurations, gamma = 0 gives the best overall performance with an average score of 41.9, above gamma = 1 (38.7) and gamma = 2 (39.0). *(table checked, 2026-12-14)*
  - **Note:** unified policy-gradient view; switches between SFT and RL by rollout performance. Not kept: tested in I4 as "HPT switch" (68.7 vs 71.9 in domain, but best OOD All at 29.8).
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** We provide extensive experiments and ablation studies to verify the effectiveness of our unified theoretical framework and HPT.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R481` · **[RL's-Razor](https://arxiv.org/abs/2509.04259)** · Shenfeld et al., ICLR 2026 (Semantic Scholar venue field; · arXiv 2509.04259 (Sep 2025)
  - *RL's Razor: Why Online Reinforcement Learning Forgets Less*
  - **What:** Compares RL and SFT runs that reach similar new-task performance: RL preserves prior capabilities far better. Forgetting is predicted by the forward KL between the fine-tuned and the base policy, measured on the new task's inputs.
  - **Result:** ParityMNIST: R² of forward KL against forgetting = 0.96 ± 0.01 (Table 1). LLMs: R² = 0.71 (Sec. 4, Fig. 11). Other predictors on MNIST (Table 1): reverse KL 0.93, total variation 0.80, Fisher-weighted weight change 0.58, activation change (L2) 0.55.
  - **Watch:** The LLM fit (R² 0.71) is much weaker than the toy fit. The HTML does not say whether training was LoRA or full fine-tuning.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R482` · **[DeepSeek-VL2](https://arxiv.org/abs/2508.18265)** · Weiyun Wang et al., 25 Aug 2025 · arXiv 2508.18265 (Aug 2025)
  - *InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency*
  - **What:** We introduce InternVL 3.5, a new family of open-source multimodal models that significantly advances versatility, reasoning capability, and inference efficiency along the InternVL series. A key innovation is the Cascade Reinforcement Learning (Cascade RL) framework, which enhances reasoning through a two-stage process: offline RL for stable convergence and…
  - **Result:** These contributions collectively enable InternVL3.5 to achieve up to a +16.0% gain in overall reasoning performance and a 4.05$x$ inference speedup compared to its predecessor, i.e., InternVL3. In addition, InternVL3.5 supports novel capabilities such as GUI interaction and embodied agency.
  - **Note:** earlier MoE or small VLMs, kept in the table only. DeepSeek-VL2 has 1.0/2.8/4.5B active.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Technical:** To optimize efficiency, we propose a Visual Resolution Router (ViR) that dynamically adjusts the resolution of visual tokens without compromising performance.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R483` · **[PSFT](https://arxiv.org/abs/2508.17784)** · Wenhong Zhu et al., 25 Aug 2025 · arXiv 2508.17784 (Aug 2025)
  - *Proximal Supervised Fine-Tuning*
  - **What:** Supervised fine-tuning (SFT) of foundation models often leads to poor generalization, where prior capabilities deteriorate after tuning on new tasks or domains. Inspired by trust-region policy optimization (TRPO) and proximal policy optimization (PPO) in reinforcement learning (RL), we propose Proximal SFT (PSFT).
  - **Note:** PPO-style clipped SFT. On Qwen2.5-7B-Instruct after GRPO, in-domain average 53.31 vs 52.40 for SFT→GRPO, and GPQA 43.43 vs 39.39 (Table 2).
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R484` · **[Nemotron 3.5 Super and Lightning](https://arxiv.org/abs/2508.14444)** ·  NVIDIA et al., 20 Aug 2025 · arXiv 2508.14444 (Aug 2025)
  - *NVIDIA Nemotron Nano 2: An Accurate and Efficient Hybrid Mamba-Transformer Reasoning Model*
  - **What:** We introduce Nemotron-Nano-9B-v2, a hybrid Mamba-Transformer language model designed to increase throughput for reasoning workloads while achieving state-of-the-art accuracy compared to similarly-sized models. Nemotron-Nano-9B-v2 builds on the Nemotron-H architecture, in which the majority of the self-attention layers in the common Transformer architecture…
  - **Result:** After aligning Nemotron-Nano-12B-v2-Base, we employ the Minitron strategy to compress and distill the model with the goal of enabling inference on up to 128k tokens on a single NVIDIA A10G GPU (22GiB of memory, bfloat16 precision).
  - **Note:** hybrid Mamba or linear-attention models. They are either text-only (Lightning: 30B, 3B active) or too large (Super: 120B, 12B active).
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R485` · **[AMFT](https://arxiv.org/abs/2508.06944)** · Lixuan He et al., 9 Aug 2025 · arXiv 2508.06944 (Aug 2025)
  - *AMFT: Aligning LLM Reasoners by Meta-Learning the Optimal Imitation-Exploration Balance*
  - **What:** Large Language Models (LLMs) are typically fine-tuned for reasoning tasks through a two-stage pipeline of Supervised Fine-Tuning (SFT) followed by Reinforcement Learning (RL), a process fraught with catastrophic forgetting and suboptimal trade-offs between imitation and exploration. Recent single-stage methods attempt to unify SFT and RL using heuristics…
  - **Result:** The performance degrades gracefully around this peak rather than collapsing: several neighbouring configurations still reach more than 60% accuracy. *(table checked, 2026-12-14)*
  - **Note:** the arXiv comment says the authors withdrew it while an academic-misconduct investigation is ongoing. Do not cite.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** Ablation studies and training dynamic analysis confirm that the meta-learning controller is crucial for AMFT's stability, sample efficiency, and performance, offering a more principled and effective paradigm for LLM alignment.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R486` · **[DFT](https://arxiv.org/abs/2508.05629)** · Wu et al., ICLR 2026 (arXiv comment), 2025 · arXiv 2508.05629 (Aug 2025)
  - *On the Generalization of SFT: A Reinforcement Learning Perspective with Reward Rectification*
  - **What:** Shows that the SFT gradient is a policy gradient with an implicit reward that is sparse and "inversely proportional to the model's probability of expert actions", so tokens the model finds unlikely get huge, unstable updates.
  - **Result:** Average@16 over five math benchmarks (Table 1): Qwen2.5-Math-1.5B base 15.92, SFT 18.01, DFT 31.58; LLaMA-3.2-3B 1.19 / 3.24 / 4.65. With LoRA (Table 9): Qwen2.5-Math-1.5B SFT 16.87 vs DFT 32.90; LLaMA-3.2-3B 2.56 vs 4.63.
  - **Watch:** On medical QA it scored below the untuned model (25.97 vs base 31.38 and SFT 33.44; I2, Table 2), and on I5's model-weak tasks −p collapses.
  - **Technical:** In this work, we present a simple yet theoretically motivated improvement to Supervised Fine-Tuning (SFT) for the Large Language Model (LLM), addressing its limited generalization compared to reinforcement learning (RL).
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R487` · **[iw-SFT](https://arxiv.org/abs/2507.12856)** · Chongli Qin et al., 17 Jul 2025 · arXiv 2507.12856 (Jul 2025)
  - *Supervised Fine Tuning on Curated Data is Reinforcement Learning (and can be improved)*
  - **What:** Behavior Cloning (BC) on curated (or filtered) data is the predominant paradigm for supervised fine-tuning (SFT) of large language models; as well as for imitation learning of control policies. Here, we draw on a connection between this successful strategy and the theory and practice of finding optimal policies via Reinforcement Learning (RL).
  - **Result:** For example achieving 66.7% on the AIME 2024 dataset.
  - **Note:** lost to ASFT and SFT on medical QA (33.04 vs 42.03 and 33.44) and cost 8.3 h / 100 GB against SFT's 0.52 h / 39 GB (I2, Tables 2 and 4).
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R488` · **[The Synergy Dilemma of Long-CoT SFT and RL](https://arxiv.org/abs/2507.07562)** · Jierun Chen et al., 10 Jul 2025 · arXiv 2507.07562 (Jul 2025)
  - *The Synergy Dilemma of Long-CoT SFT and RL: Investigating Post-Training Techniques for Reasoning VLMs*
  - **What:** Large vision-language models (VLMs) increasingly adopt post-training techniques such as long chain-of-thought (CoT) supervised fine-tuning (SFT) and reinforcement learning (RL) to elicit sophisticated reasoning. While these methods exhibit synergy in language-only models, their joint effectiveness in VLMs remains uncertain.
  - **Result:** Surprisingly, combining them through two-staged, interleaved, or progressive training strategies, as well as data mixing and model merging, all fails to produce additive benefits, instead leading to trade-offs in accuracy, reasoning style, and response length.
  - **Note:** for reasoning VLMs, two-stage, interleaved and progressive schedules, data mixing and model merging all fail to add SFT's and RL's benefits (abstract). Not kept: long-CoT VQA, but a warning that hybrids are not automatically additive.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** In contrast, RL promotes generalization and brevity, yielding consistent improvements across all difficulty levels, though the improvements on the hardest questions are less prominent compared to SFT.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R489` · **[Reinforcement Fine-Tuning Naturally Mitigates Forgetting in…](https://arxiv.org/abs/2507.05386)** · Song Lai et al., 7 Jul 2025 · arXiv 2507.05386 (Jul 2025)
  - *Reinforcement Fine-Tuning Naturally Mitigates Forgetting in Continual Post-Training*
  - **What:** Continual post-training (CPT) is a popular and effective technique for adapting foundation models like multimodal large language models to ever-evolving downstream tasks. While existing research primarily focuses on methods like data replay, model expansion, or parameter regularization, the fundamental role of the learning paradigm remains largely…
  - **Result:** Our experiments are conducted across multiple multimodal tasks, utilizing Qwen2.5-VL-7B-Instruct as the base model. The investigation yields two significant findings: (1) When continuously learning on downstream tasks, SFT leads to catastrophic forgetting of previously learned tasks.
  - **Note:** on Qwen2.5-VL-7B, RL fine-tuning keeps or improves general benchmarks while SFT degrades them (abstract). Overlaps F2 and F3.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R490` · **[Prefix-RFT](https://arxiv.org/abs/2507.01679)** · Zeyu Huang et al., 2 Jul 2025 · arXiv 2507.01679 (Jul 2025)
  - *Blending Supervised and Reinforcement Fine-Tuning with Prefix Sampling*
  - **What:** Existing LLMs-post-training techniques are broadly categorized into supervised fine-tuning (SFT) and reinforcement fine-tuning (RFT). Each paradigm presents a distinct trade-off: (1) SFT excels at mimicking demonstration data, but can lead to problematic generalization as a form of behavior cloning. (2) Conversely, RFT can significantly enhance a model's…
  - **Result:** On the Qwen2.5-Math-1.5B model, Prefix-RFT achieved an average score of 41.0, significantly outperforming the next-best method, LUFFY, as well as the conventional SFT and RFT methods. *(table checked, 2026-12-14)*
  - **Note:** RL rollouts that start from a demonstration prefix; robust to the quality and quantity of demonstrations (abstract). Not kept: math only; a possible later ablation to EditGRPO.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Technical:** In this paper, we propose a unified view of these methods and introduce Prefix-RFT, a hybrid approach that synergizes learning from both demonstration and exploration.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R491` · **[μ²Tokenizer](https://arxiv.org/abs/2507.00316)** · arXiv 2507.00316 (Jul 2025)
  - **What:** Differentiable multi-scale tokenizer compressing 16,384 CT tokens to 256 for a Llama-3.2-1B decoder, then DPO on GREEN.
  - **Result:** CT-Rate GREEN 0.429 at 1B vs 0.113 for an 8B baseline.
  - **Setup:** Automated radiology report generation (RRG) aims to produce detailed textual reports from clinical imaging, such as computed tomography (CT) scans, to improve the accuracy and efficiency of diagnosis and provision of management advice.
  - **Technical:** Experimental results on four large CT image-report medical datasets demonstrate that our method outperforms existing approaches, highlighting the potential of our fine-tuned $μ^2$LLMs on limited data for RRG tasks.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R492` · **[SRFT](https://arxiv.org/abs/2506.19767)** · Yuqian Fu et al., 24 Jun 2025 · arXiv 2506.19767 (Jun 2025)
  - *SRFT: A Single-Stage Method with Supervised and Reinforcement Fine-Tuning for Reasoning*
  - **What:** Large language models (LLMs) have achieved remarkable progress in reasoning tasks, yet the optimal integration of Supervised Fine-Tuning (SFT) and Reinforcement Learning (RL) remains a fundamental challenge. Through comprehensive analysis of token distributions, learning dynamics, and integration mechanisms from entropy-based perspectives, we reveal key…
  - **Result:** Extensive experiments show that SRFT achieves 59.1% average accuracy, outperforming zero-RL methods by 9.0% on five mathematical reasoning benchmarks and 10.9% on three out-of-distribution benchmarks.
  - **Note:** single-stage SFT+RL with entropy-aware weights; 59.1% average on five math benchmarks, +9.0 over zero-RL (abstract). Not kept: math with long traces; no small-VLM test.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Technical:** Building on these observations, we propose Supervised Reinforcement Fine-Tuning (SRFT), a single-stage method that unifies both fine-tuning paradigms through entropy-aware weighting mechanisms.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R493` · **[Can Generalist Vision Language Models (VLMs) Rival Specialist…](https://arxiv.org/abs/2506.17337)** · arXiv 2506.17337 (Jun 2025)
  - **What:** First systematic paired comparison of generalist and specialist medical VLMs across imaging domains, in- and out-of-distribution.
  - **Watch:** benchmark coverage, not report generation.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*
- `R494` · **[ReLIFT](https://arxiv.org/abs/2506.07527)** · Lu Ma et al., 9 Jun 2025 · arXiv 2506.07527 (Jun 2025)
  - *Learning What Reinforcement Learning Can't: Interleaved Online Fine-Tuning for Hardest Questions*
  - **What:** Recent advances in large language model (LLM) reasoning have shown that sophisticated behaviors such as planning and self-reflection can emerge through reinforcement learning (RL). However, despite these successes, RL in its current form remains insufficient to induce capabilities that exceed the limitations of the base model, as it is primarily optimized…
  - **Result:** ReLIFT achieves an average improvement of over +5.2 points across five competition-level benchmarks and one out-of-distribution benchmark compared to other zero-RL models. Furthermore, we demonstrate that ReLIFT outperforms both RL and SFT while using only 13% of the detailed demonstration data, highlighting its…
  - **Note:** math; the per-question balance is covered by I4.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R495` · **[Critique Fine-Tuning](https://arxiv.org/abs/2506.03295)** · Yubo Wang et al., 3 Jun 2025 · arXiv 2506.03295 (Jun 2025)
  - *Unleashing the Reasoning Potential of Pre-trained LLMs by Critique Fine-Tuning on One Problem*
  - **What:** We have witnessed that strong LLMs like Qwen-Math, MiMo, and Phi-4 possess immense reasoning potential inherited from the pre-training stage. With reinforcement learning (RL), these models can improve dramatically on reasoning tasks.
  - **Result:** We fine-tune Qwen and Llama family models, ranging from 1.5B to 14B parameters, on the CFT data and observe significant performance gains across diverse reasoning tasks. For example, with just 5 GPU hours of training, Qwen-Math-7B-CFT show an average improvement of 15% on six math benchmarks and 16% on three logic…
  - **Note:** training on critiques of noisy answers beats SFT by 4–10% on math (abstract). Not kept: needs GPT-4o critiques; critic and judge design is out of scope.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** Recent studies have shown that even RL on a single problem can unleash these models' reasoning capabilities.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R496` · **[UFT](https://arxiv.org/abs/2505.16984)** · Mingyang Liu et al., 22 May 2025 · arXiv 2505.16984 (May 2025)
  - *UFT: Unifying Supervised and Reinforcement Fine-Tuning*
  - **What:** Post-training has demonstrated its importance in enhancing the reasoning capabilities of large language models (LLMs). The primary post-training methods can be categorized into supervised fine-tuning (SFT) and reinforcement fine-tuning (RFT).
  - **Result:** For smaller models such as Qwen2.5-0.5B, SFT-RFT achieves an accuracy of 7.28%, compared to only 3.25% for RFT. *(table checked, 2026-12-14)*
  - **Note:** unifies SFT and RFT in one process, with a proof that it breaks RFT's exponential sample-complexity bottleneck (abstract). Not kept: no numbers extracted; reasoning tasks only.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Technical:** To address the limitations of SFT and RFT, we propose Unified Fine-Tuning (UFT), a novel post-training paradigm that unifies SFT and RFT into a single, integrated process.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R497` · **[RL Finetunes Small Subnetworks](https://arxiv.org/abs/2505.11711)** · Sagnik Mukherjee et al., 16 May 2025 · arXiv 2505.11711 (May 2025)
  - *Reinforcement Learning Finetunes Small Subnetworks in Large Language Models*
  - **What:** Reinforcement learning (RL) yields substantial improvements in large language models (LLMs) downstream task performance and alignment with human values. Surprisingly, such large gains result from updating only a small subnetwork comprising just 5 percent to 30 percent of the parameters, with the rest effectively unchanged.
  - **Result:** It is observed across all 7 widely used RL algorithms (e.g., PPO, GRPO, DPO) and all 10 LLMs from different families in our experiments.
  - **Note:** and The Path Not Taken (Zhu et al., NeurIPS 2025 workshop spotlight, arXiv:2511.08567): explain why RL updates are sparse and avoid the principal directions, which is consistent with PiSSA failing in F5.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** Moreover, the updates to almost all parameter matrices are nearly full-rank, suggesting RL updates a small subset of parameters that nevertheless span almost the full subspaces that the parameter matrices can represent.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R498` · **[Gated-Attention](https://arxiv.org/abs/2505.06708)** · Qiu et al., NeurIPS 2025 (Main Conference), 2025 · arXiv 2505.06708 (May 2025)
  - *Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free*
  - **What:** Compares 30 gating variants on 15B MoE and 1.7B dense models trained on up to 3.5T tokens. A head-specific sigmoid gate after scaled dot-product attention consistently helps, makes training more stable and tolerates larger learning rates.
  - **Result:** Specifically, we perform a comprehensive comparison over 30 variants of 15B Mixture-of-Experts (MoE) models and 1.7B dense models trained on a 3.5 trillion token dataset. By comparing various gating positions and computational variants, we attribute this effectiveness to two key factors: (1) introducing non-linearity…
  - **Watch:** The evidence is from text pretraining; nothing here covers medical VLM fine-tuning or RL.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R499` · **[Tina](https://arxiv.org/abs/2504.15777)** · Shangshang Wang et al., 22 Apr 2025 · arXiv 2504.15777 (Apr 2025)
  - *Tina: Tiny Reasoning Models via LoRA*
  - **What:** How cost-effectively can strong reasoning abilities be achieved in language models? Driven by this fundamental question, we present Tina, a family of tiny reasoning models achieved with high cost-efficiency.
  - **Result:** Notably, Tina demonstrates that substantial reasoning performance can be developed using only minimal resources, by applying parameter-efficient updates during reinforcement learning (RL), using low-rank adaptation (LoRA), to an already tiny 1.5B parameter base model. In fact, the best Tina model achieves a &gt;20%…
  - **Note:** LoRA RL on a 1.5B model reaches 43.33% on AIME24 (more than 20% gain) for about $9 (abstract). Math only; its hyperparameter guidance is superseded by F1 and F5.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** We validate this across multiple open-source reasoning datasets and various ablation settings starting with a single, fixed set of hyperparameters.
  - **Technical:** Our work reveals the surprising effectiveness of efficient RL reasoning via LoRA.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R500` · **[DeepSeek-VL2](https://arxiv.org/abs/2504.07491)** ·  Kimi Team et al., 10 Apr 2025 · arXiv 2504.07491 (Apr 2025)
  - *Kimi-VL Technical Report*
  - **What:** We present Kimi-VL, an efficient open-source Mixture-of-Experts (MoE) vision-language model (VLM) that offers advanced multimodal reasoning, long-context understanding, and strong agent capabilities - all while activating only 2.8B parameters in its language decoder (Kimi-VL-A3B). Kimi-VL demonstrates strong performance across challenging domains: as a…
  - **Result:** In comparative evaluations, it effectively competes with cutting-edge efficient VLMs such as GPT-4o-mini, Qwen2.5-VL-7B, and Gemma-3-12B-IT, while surpassing GPT-4o in several key domains. With a 128K extended context window, Kimi-VL can process diverse long inputs, achieving impressive scores of 64.5 on…
  - **Note:** earlier MoE or small VLMs, kept in the table only. DeepSeek-VL2 has 1.0/2.8/4.5B active.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** Its native-resolution vision encoder, MoonViT, further allows it to see and understand ultra-high-resolution visual inputs, achieving 83.2 on InfoVQA and 34.5 on ScreenSpot-Pro, while maintaining lower computational cost for common tasks.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R501` · **[SmolVLM](https://arxiv.org/abs/2504.05299)** · Andrés Marafioti et al., 7 Apr 2025 · arXiv 2504.05299 (Apr 2025)
  - *SmolVLM: Redefining small and efficient multimodal models*
  - **What:** Large Vision-Language Models (VLMs) deliver exceptional performance but require significant computational resources, limiting their deployment on mobile and edge devices. Smaller VLMs typically mirror design choices of larger models, such as extensive image tokenization, leading to inefficient GPU memory usage and constrained practicality for on-device…
  - **Result:** Our smallest model, SmolVLM-256M, uses less than 1GB GPU memory during inference and outperforms the 300-times larger Idefics-80B model, despite an 18-month development gap. Our largest model, at 2.2B parameters, rivals state-of-the-art VLMs consuming twice the GPU memory.
  - **Note:** its 256M model uses under 1 GB of GPU memory at inference (abstract). A possible ultra-light ablation; table only.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R502` · **[Nemotron 3.5 Super and Lightning](https://arxiv.org/abs/2504.03624)** ·  NVIDIA et al., 4 Apr 2025 · arXiv 2504.03624 (Apr 2025)
  - *Nemotron-H: A Family of Accurate and Efficient Hybrid Mamba-Transformer Models*
  - **What:** As inference-time scaling becomes critical for enhanced reasoning capabilities, it is increasingly becoming important to build models that are efficient to infer. We introduce Nemotron-H, a family of 8B and 56B/47B hybrid Mamba-Transformer models designed to reduce inference cost for a given accuracy level.
  - **Result:** We show that Nemotron-H models offer either better or on-par accuracy compared to other similarly-sized state-of-the-art open-sourced Transformer models (e.g., Qwen-2.5-7B/72B and Llama-3.1-8B/70B), while being up to 3$x$ faster at inference. To further increase inference speed and reduce the memory required at…
  - **Note:** Nemotron Nano 2 (https://arxiv.org/abs/2508.14444) and Kimi Linear (https://arxiv.org/abs/2510.26692): hybrid Mamba or linear-attention models. They are either text-only (Lightning: 30B, 3B active) or too large (Super: 120B, 12B active).
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** Nemotron-H-47B-Base achieves similar accuracy to the 56B model, but is 20% faster to infer.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R503` · **[Gemma 3 TR](https://arxiv.org/abs/2503.19786)** ·  Gemma Team et al., 25 Mar 2025 · arXiv 2503.19786 (Mar 2025)
  - *Gemma 3 Technical Report*
  - **What:** We introduce Gemma 3, a multimodal addition to the Gemma family of lightweight open models, ranging in scale from 1 to 27 billion parameters. This version introduces vision understanding abilities, a wider coverage of languages and longer context - at least 128K tokens.
  - **Result:** The Gemma 3 models are trained with distillation and achieve superior performance to Gemma 2 for both pre-trained and instruction finetuned versions. In particular, our novel post-training recipe significantly improves the math, chat, instruction-following and multilingual abilities, making Gemma3-4B-IT competitive…
  - **Note:** superseded by Gemma 4 (Apache-2.0), and Gemma 3n uses the Gemma terms (gated).
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R504` · **[Phi-4-Mini / Phi-4-multimodal](https://arxiv.org/abs/2503.01743)** ·  Microsoft et al., 3 Mar 2025 · arXiv 2503.01743 (Mar 2025)
  - *Phi-4-Mini Technical Report: Compact yet Powerful Multimodal Language Models via Mixture-of-LoRAs*
  - **What:** We introduce Phi-4-Mini and Phi-4-Multimodal, compact yet highly capable language and multimodal models. Phi-4-Mini is a 3.8-billion-parameter language model trained on high-quality web and synthetic data, significantly outperforming recent open-source models of similar size and matching the performance of models twice its size on math and coding tasks…
  - **Result:** Compared to its predecessor, Phi-3.5-Mini, Phi-4-Mini features an expanded vocabulary size of 200K tokens to better support multilingual applications, as well as group query attention for more efficient long-sequence generation. Phi-4-Multimodal is a multimodal model that integrates text, vision, and speech/audio…
  - **Note:** 5.6B, MIT licence. Its Mixture-of-LoRAs belongs to the PEFT researcher's scope.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** For example, it now ranks first in the OpenASR leaderboard to date, although the LoRA component of the speech/audio modality has just 460 million parameters.
  - **Technical:** Its novel modality extension approach leverages LoRA adapters and modality-specific routers to allow multiple inference modes combining various modalities without interference.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R505` · **[LIMO](https://arxiv.org/abs/2502.03387)** · Yixin Ye et al., 5 Feb 2025 · arXiv 2502.03387 (Feb 2025)
  - *LIMO: Less is More for Reasoning*
  - **What:** We challenge the prevailing assumption that complex reasoning in large language models (LLMs) necessitates massive training data. We demonstrate that sophisticated mathematical reasoning can emerge with only a few examples.
  - **Result:** Specifically, through simple supervised fine-tuning, our model, LIMO, achieves 63.3% accuracy on AIME24 and 95.6% on MATH500, surpassing previous fine-tuned models (6.5% on AIME24, 59.2% on MATH500) while using only 1% of the training data required by prior approaches. Furthermore, LIMO exhibits strong…
  - **Note:** about 1k curated examples elicit strong reasoning; s1 fine-tunes Qwen2.5-32B-Instruct on 1,000 questions selected for difficulty, diversity and quality (abstracts). Not kept: they elicit reasoning a 32B-class model already has; the curation lesson carries into the recipe.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R506` · **[LIMO](https://arxiv.org/abs/2501.19393)** · Niklas Muennighoff et al., 31 Jan 2025 · arXiv 2501.19393 (Jan 2025)
  - *s1: Simple test-time scaling*
  - **What:** Test-time scaling is a promising new approach to language modeling that uses extra test-time compute to improve performance. Recently, OpenAI's o1 model showed this capability but did not publicly share its methodology, leading to many replication efforts.
  - **Result:** First, we curate a small dataset s1K of 1,000 questions paired with reasoning traces relying on three criteria we validate through ablations: difficulty, diversity, and quality. After supervised finetuning the Qwen2.5-32B-Instruct language model on s1K and equipping it with budget forcing, our model s1-32B exceeds…
  - **Note:** about 1k curated examples elicit strong reasoning; s1 fine-tunes Qwen2.5-32B-Instruct on 1,000 questions selected for difficulty, diversity and quality (abstracts). Not kept: they elicit reasoning a 32B-class model already has; the curation lesson carries into the recipe.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** Further, scaling s1-32B with budget forcing allows extrapolating beyond its performance without test-time intervention: from 50% to 57% on AIME24.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R507` · **[Critique Fine-Tuning](https://arxiv.org/abs/2501.17703)** · Yubo Wang et al., 29 Jan 2025 · arXiv 2501.17703 (Jan 2025)
  - *Critique Fine-Tuning: Learning to Critique is More Effective than Learning to Imitate*
  - **What:** Supervised Fine-Tuning (SFT) is commonly used to train language models to imitate annotated responses for given instructions. In this paper, we propose Critique Fine-Tuning (CFT), a method more effective than SFT for reasoning tasks.
  - **Result:** To validate the effectiveness of CFT, we construct multiple critique datasets (e.g., WebInstruct, MetaMath, NuminaMath), where GPT-4o serves as the teacher to generate critiques in the form of ([query; noisy response], critique). Experiments on these datasets demonstrate that CFT consistently outperforms SFT by 4-10%…
  - **Note:** training on critiques of noisy answers beats SFT by 4–10% on math (abstract). Not kept: needs GPT-4o critiques; critic and judge design is out of scope.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R508` · **[SFT Memorizes](https://arxiv.org/abs/2501.17161)** · Tianzhe Chu et al., 28 Jan 2025 · arXiv 2501.17161 (Jan 2025)
  - *SFT Memorizes, RL Generalizes: A Comparative Study of Foundation Model Post-training*
  - **What:** Supervised fine-tuning (SFT) and reinforcement learning (RL) are widely used post-training techniques for foundation models. However, their roles in enhancing model generalization capabilities remain unclear.
  - **Result:** Due to the task’s complexity, both training methods achieve overall success rates no higher than 1%. *(table checked, 2026-12-14)*
  - **Note:** RL generalises out of distribution and SFT memorises, but SFT "stabilizes the model's output format" so that RL can work (abstract). Toy card-game and navigation tasks; its conclusion is used in Takeaways.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** This paper studies the difference between SFT and RL on generalization and memorization, focusing on text-based rule variants and visual variants.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R509` · **[DeepSeek-VL2](https://arxiv.org/abs/2412.10302)** · Zhiyu Wu et al., 13 Dec 2024 · arXiv 2412.10302 (Dec 2024)
  - *DeepSeek-VL2: Mixture-of-Experts Vision-Language Models for Advanced Multimodal Understanding*
  - **What:** We present DeepSeek-VL2, an advanced series of large Mixture-of-Experts (MoE) Vision-Language Models that significantly improves upon its predecessor, DeepSeek-VL, through two key major upgrades. For the vision component, we incorporate a dynamic tiling vision encoding strategy designed for processing high-resolution images with different aspect ratios.
  - **Result:** Trained on an improved vision-language dataset, DeepSeek-VL2 demonstrates superior capabilities across various tasks, including but not limited to visual question answering, optical character recognition, document/table/chart understanding, and visual grounding. Our model series is composed of three variants…
  - **Note:** Kimi-VL (https://arxiv.org/abs/2504.07491) and InternVL3.5 (https://arxiv.org/abs/2508.18265): earlier MoE or small VLMs, kept in the table only. DeepSeek-VL2 has 1.0/2.8/4.5B active.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R510` · **[A Unified Approach to Routing and Cascading for LLMs](https://arxiv.org/abs/2410.10347)** · Jasper Dekoninck et al., 14 Oct 2024 · arXiv 2410.10347 (Oct 2024)
  - *A Unified Approach to Routing and Cascading for LLMs*
  - **What:** The availability of a wide range of large language models (LLMs) embedded in various agentic systems has significantly increased the potential of model selection strategies to improve the cost-performance tradeoff. Existing strategies involve either routing, where a single model is chosen per query, or cascading, which sequentially runs increasingly larger…
  - **Result:** However, current approaches face three key limitations: they (1) lack formal proofs of optimality, (2) fail to identify the conditions under which these strategies are most effective to improve the cost-performance tradeoff, and (3) are unable to combine both paradigms for further improvements.
  - **Note:** "cascade routing consistently outperforms the individual approaches by a large margin" (abstract). This is the method for combining D4 and D5, not a separate entry.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - *Round 15: rebuilt from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R511` · **[SLIM](https://arxiv.org/abs/2410.07739)** · Jiayi Han et al., 10 Oct 2024 · arXiv 2410.07739 (Oct 2024)
  - *SLIM: Let LLM Learn More and Forget Less with Soft LoRA and Identity Mixture*
  - **What:** Although many efforts have been made, it is still a challenge to balance the training budget, downstream performance, and the general capabilities of the LLMs in many applications. Training the whole model for downstream tasks is expensive, and could easily result in catastrophic forgetting.
  - **Note:** soft LoRA plus identity mixture to forget less; SFT only.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R512` · **[OLMoE](https://arxiv.org/abs/2409.02060)** · Niklas Muennighoff et al., 3 Sep 2024 · arXiv 2409.02060 (Sep 2024)
  - *OLMoE: Open Mixture-of-Experts Language Models*
  - **What:** We introduce OLMoE, a fully open, state-of-the-art language model leveraging sparse Mixture-of-Experts (MoE). OLMoE-1B-7B has 7 billion (B) parameters but uses only 1B per input token.
  - **Result:** Our models outperform all available models with similar active parameters, even surpassing larger ones like Llama2-13B-Chat and DeepSeekMoE-16B.
  - **Note:** a fully open 7B MoE with 1B active, but text-only.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 15: rebuilt from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R513` · **[RouteLLM](https://arxiv.org/abs/2406.18665)** · Ong et al., ICLR 2025 (poster; OpenReview title "…from Preference Data"), 2025 · arXiv 2406.18665 (Jun 2024)
  - *Learning to Route LLMs with Preference Data*
  - **What:** Trains routers that pick a strong or a weak LLM before generation, using human preference data plus augmentation. The repo ships matrix factorization (recommended), similarity-weighted Elo ranking, BERT-classifier, causal-LLM-classifier and random routers.
  - **Watch:** Evaluated on general chat/QA benchmarks. CXR preference labels don't exist, so we would have to build them from metric or radiologist comparisons.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*
- `R514` · **[LoRA-learns-less](https://arxiv.org/abs/2405.09673)** · Biderman et al., TMLR, 2024 · arXiv 2405.09673 (May 2024)
  - *LoRA Learns Less and Forgets Less*
  - **What:** Compares LoRA and full fine-tuning on code and math, in two regimes: instruction fine-tuning (about 100K pairs) and continued pretraining (up to 20B tokens). LoRA learns the target domain less, most clearly in continued pretraining, but keeps more of the base model's out-of-domain ability.
  - **Result:** Code, continued pretraining (20B tokens), HumanEval pass@1: LoRA r=256 0.224 vs full 0.263 (Table S1). Math, continued pretraining, GSM8K: 0.202 vs 0.293 (Table S3). Code, instruction tuning (16 epochs): 0.466 vs 0.416 (Table S5).
  - **Watch:** A 2024 text-only study on Llama-2-7B, with no RL and no VLM. The math continued-pretraining forgetting values disagree between the text and Table S4, so we do not cite them.
  - **Setup:** We consider both the instruction finetuning (approximately 100K prompt-response pairs) and continued pretraining (20B unstructured tokens) data regimes.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R515` · **[MixLoRA](https://arxiv.org/abs/2404.19245)** · Chunlin Tian et al., 30 Apr 2024 · arXiv 2404.19245 (Apr 2024)
  - *HydraLoRA: An Asymmetric LoRA Architecture for Efficient Fine-Tuning*
  - **What:** Adapting Large Language Models (LLMs) to new tasks through fine-tuning has been made more efficient by the introduction of Parameter-Efficient Fine-Tuning (PEFT) techniques, such as LoRA. However, these methods often underperform compared to full fine-tuning, particularly in scenarios involving complex datasets.
  - **Note:** aimed at multi-task capacity and efficiency; no evidence on forgetting under RL found.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R516` · **[MixLoRA](https://arxiv.org/abs/2404.15159)** · Dengchun Li et al., 22 Apr 2024 · arXiv 2404.15159 (Apr 2024)
  - *MixLoRA: Enhancing Large Language Models Fine-Tuning with LoRA-based Mixture of Experts*
  - **What:** Fine-tuning Large Language Models (LLMs) is a common practice to adapt pre-trained models for specific applications. While methods like LoRA have effectively addressed GPU memory constraints during fine-tuning, their performance often falls short, especially in multi-task scenarios.
  - **Result:** In contrast, Mixture-of-Expert (MoE) models, such as Mixtral 8x7B, demonstrate remarkable performance in multi-task learning scenarios while maintaining a reduced parameter count. However, the resource requirements of these MoEs remain challenging, particularly for consumer-grade GPUs with less than 24GB memory.
  - **Note:** HydraLoRA (Tian et al., NeurIPS 2024 per Semantic Scholar, arXiv:2404.19245) and MoLE (Wu et al., ICLR 2024 per Semantic Scholar, arXiv:2404.13628): aimed at multi-task capacity and efficiency; no evidence on forgetting under RL found.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - **Technical:** To tackle these challenges, we propose MixLoRA, an approach to construct a resource-efficient sparse MoE model based on LoRA.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R517` · **[Hybrid LLM](https://arxiv.org/abs/2404.14618)** · Dujian Ding et al., 22 Apr 2024 · arXiv 2404.14618 (Apr 2024)
  - *Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing*
  - **What:** Large language models (LLMs) excel in most NLP tasks but also require expensive cloud servers for deployment due to their size, while smaller models that can be deployed on lower cost (e.g., edge) devices, tend to lag behind in terms of response quality. Therefore in this work we propose a hybrid inference approach which combines their respective strengths…
  - **Result:** In experiments our approach allows us to make up to 40% fewer calls to the large model, with no drop in response quality.
  - **Note:** an earlier small/large router with quality tunable at test time. For our use, RouteLLM supersedes it.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 15: rebuilt from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R518` · **[MixLoRA](https://arxiv.org/abs/2404.13628)** · Xun Wu et al., 21 Apr 2024 · arXiv 2404.13628 (Apr 2024)
  - *Mixture of LoRA Experts*
  - **What:** LoRA has gained widespread acceptance in the fine-tuning of large pre-trained models to cater to a diverse array of downstream tasks, showcasing notable effectiveness and efficiency, thereby solidifying its position as one of the most prevalent fine-tuning techniques. Due to the modular nature of LoRA's plug-and-play plugins, researchers have delved into…
  - **Note:** aimed at multi-task capacity and efficiency; no evidence on forgetting under RL found.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R519` · **[Med-MoE](https://arxiv.org/abs/2404.10237)** · Jiang et al., EMNLP 2024 (repo tag "[EMNLP'24]"; main vs Findings not confirmed), 2024 · arXiv 2404.10237 (Apr 2024)
  - *Mixture of Domain-Specific Experts for Lightweight Medical Vision-Language Models*
  - **What:** Trains in three stages: multimodal medical alignment, instruction tuning with a trainable router over input modalities, then domain-specific MoE tuning. Each of its 16 MoE layers has 4 domain experts with top-2 routing (Table 13), plus an always-on "meta expert" for global information (Sec. 2.3).
  - **Result:** Table 1 (open / closed accuracy), Med-MoE (Phi2, 3.6B active) vs LLaVA-Med (Vicuna-7B):
  - **Watch:** It does VQA and classification only, with no report generation. It trails the 7B LLaVA-Med on open-ended VQA-RAD and uses old bases (Phi-2, StableLM 1.6B).
  - **Setup:** However, they are designated for specific classification or generative tasks, and require model training or finetuning on large-scale datasets with sizeable parameters and tremendous computing, hindering their clinical utility across diverse resource-constrained scenarios in practice.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R520` · **[PiSSA](https://arxiv.org/abs/2404.02948)** · Fanxu Meng et al., 3 Apr 2024 · arXiv 2404.02948 (Apr 2024)
  - *PiSSA: Principal Singular Values and Singular Vectors Adaptation of Large Language Models*
  - **What:** To parameter-efficiently fine-tune (PEFT) large language models (LLMs), the low-rank adaptation (LoRA) method approximates the model changes $ΔW R^{m x n}$ through the product of two matrices $A R^{m x r}$ and $B R^{r x n}$, where $r (m, n)$, $A$ is initialized with Gaussian noise, and $B$ with…
  - **Result:** Comparative experiments of PiSSA and LoRA across 12 different models, ranging from 184M to 70B, encompassing 5 NLG and 8 NLU tasks, reveal that PiSSA consistently outperforms LoRA under identical experimental setups. On the GSM8K benchmark, Mistral-7B fine-tuned with PiSSA achieves an accuracy of 72.86%, surpassing…
  - **Note:** collapses under RLVR (0.2 average, F5 Table 3), and "often incurs greater retention costs" (arXiv:2610.09122 abstract).
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** Fine-tuning LLaMA-3-70B on GSM8K, QPiSSA attains an accuracy of 86.05%, exceeding the performances of QLoRA at 81.73%.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R521` · **[Self-Distillation Bridges Distribution Gap](https://arxiv.org/abs/2402.13669)** · Zhaorui Yang et al., 21 Feb 2024 · arXiv 2402.13669 (Feb 2024)
  - *Self-Distillation Bridges Distribution Gap in Language Model Fine-Tuning*
  - **What:** The surge in Large Language Models (LLMs) has revolutionized natural language processing, but fine-tuning them for specific tasks often encounters challenges in balancing performance and preserving general instruction-following abilities. In this paper, we posit that the distribution gap between task datasets and the LLMs serves as the primary underlying…
  - **Result:** Experimental results on the Llama-2-chat model across various benchmarks demonstrate that SDFT effectively mitigates catastrophic forgetting while achieving comparable or superior performance on downstream tasks compared to the vanilla fine-tuning.
  - **Note:** the model rewrites its own SFT targets to reduce forgetting; superseded by SDFT.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Technical:** To address the problem, we introduce Self-Distillation Fine-Tuning (SDFT), a novel approach that bridges the distribution gap by guiding fine-tuning with a distilled dataset generated by the model itself to match its original distribution.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R522` · **[DoRA](https://arxiv.org/abs/2402.09353)** · Shih-Yang Liu et al., 14 Feb 2024 · arXiv 2402.09353 (Feb 2024)
  - *DoRA: Weight-Decomposed Low-Rank Adaptation*
  - **What:** Among the widely used parameter-efficient fine-tuning (PEFT) methods, LoRA and its variants have gained considerable popularity because of avoiding additional inference costs. However, there still often exists an accuracy gap between these methods and full fine-tuning (FT).
  - **Result:** For example, DVoRA outperforms VeRA by 0.7/0.5 points and achieves the same level of accuracy as LoRA on LLaMA-7B and DoRA on LLaMA2-7B, respectively. *(paper text, 2026-12-14; number not found in a table)*
  - **Note:** origin of the method; the RL evidence for it is F5.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** DoRA decomposes the pre-trained weight into two components, magnitude and direction, for fine-tuning, specifically employing LoRA for directional updates to efficiently minimize the number of trainable parameters.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R523` · **[MoE-LLaVA](https://arxiv.org/abs/2401.15947)** · Bin Lin et al., 29 Jan 2024 · arXiv 2401.15947 (Jan 2024)
  - *MoE-LLaVA: Mixture of Experts for Large Vision-Language Models*
  - **What:** Recent advances demonstrate that scaling Large Vision-Language Models (LVLMs) effectively improves downstream task performances. However, existing scaling methods enable all model parameters to be active for each token in the calculation, which brings massive training and inferring costs.
  - **Result:** Remarkably, with only approximately 3B sparsely activated parameters, MoE-LLaVA demonstrates performance comparable to the LLaVA-1.5-7B on various visual understanding datasets and even surpasses the LLaVA-1.5-13B in object hallucination benchmark.
  - **Note:** MoE-tuning for vision-language models. Med-MoE (D7) is its medical counterpart, and native MoE VLMs (Qwen3.5-35B-A3B, Gemma 4 26B A4B) make upcycling unnecessary.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** This strategy innovatively addresses the common issue of performance degradation in multi-modal sparsity learning, consequently constructing a sparse model with an outrageous number of parameters but a constant computational cost.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R524` · **[DeepSeekMoE](https://arxiv.org/abs/2401.06066)** · Dai et al., ACL 2024 (long), 2024 · arXiv 2401.06066 (Jan 2024)
  - *Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models*
  - **What:** Changes top-K MoE in two ways. Fine-grained segmentation splits N experts into mN smaller ones and activates mK.
  - **Result:** Starting from a modest scale with 2B parameters, we demonstrate that DeepSeekMoE 2B achieves comparable performance with GShard 2.9B, which has 1.5 times the expert parameters and computation.
  - **Watch:** Evidence comes from text-LM pretraining; benefits at our fine-tuning scale are untested. Many small experts also complicate LoRA placement.
  - **Setup:** In the era of large language models, Mixture-of-Experts (MoE) is a promising architecture for managing computational costs when scaling up model parameters.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R525` · **[LoRAMoE](https://arxiv.org/abs/2312.09979)** · Shihan Dou et al., 15 Dec 2023 · arXiv 2312.09979 (Dec 2023)
  - *LoRAMoE: Alleviate World Knowledge Forgetting in Large Language Models via MoE-Style Plugin*
  - **What:** Supervised fine-tuning (SFT) is a crucial step for large language models (LLMs), enabling them to align with human instructions and enhance their capabilities in downstream tasks. Increasing instruction data substantially is a direct solution to align the model with a broader range of downstream tasks or notably improve its performance on a specific task.
  - **Note:** routed LoRA experts keep world knowledge as SFT data grows (abstract). SFT only; no RL or VLM test.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - **Technical:** To address this challenge, we propose LoRAMoE, a novelty framework that introduces several low-rank adapters (LoRA) and integrates them by using a router network, like a plugin version of Mixture of Experts (MoE).
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R526` · **[rsLoRA](https://arxiv.org/abs/2312.03732)** · Damjan Kalajdzievski et al., 28 Nov 2023 · arXiv 2312.03732 (Dec 2023)
  - *A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA*
  - **What:** As large language models (LLMs) have become increasingly compute and memory intensive, parameter-efficient fine-tuning (PEFT) methods are now a common strategy to fine-tune LLMs. A popular PEFT method is Low-Rank Adapters (LoRA), which adds trainable low-rank "adapters" to selected layers.
  - **Note:** α/√r scaling (PEFT `use_rslora`); no gain in RLVR (42.3 vs 42.5 for LoRA, F5 Table 3).
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Technical:** Each adapter consists of a low-rank matrix product, multiplicatively scaled by a rank-dependent factor.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R527` · **[TIES-Merging](https://arxiv.org/abs/2311.03099)** · Le Yu et al., 6 Nov 2023 · arXiv 2311.03099 (Nov 2023)
  - *Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch*
  - **What:** In this paper, we unveil that Language Models (LMs) can acquire new capabilities by assimilating parameters from homologous models without retraining or GPUs. We first introduce DARE to set most delta parameters (i.e., the disparity between fine-tuned and pre-trained parameters) to zeros without affecting the abilities of Supervised Fine-Tuning (SFT) LMs…
  - **Result:** We experiment with encoder- and decoder-based LMs, showing that: (1) SFT delta parameter value ranges are typically small (within 0.002) with extreme redundancy, and DARE can effortlessly eliminate 90% or even 99% of them; (2) DARE can merge multiple task-specific LMs into one LM with diverse capabilities. We also…
  - **Note:** built for merging several fine-tuned models. With a single adapter, linear or SLERP merging (F9) is simpler; no medical RL evidence found.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** Then, we use DARE as a versatile plug-in to sparsify delta parameters of multiple SFT homologous models for mitigating parameter interference and merge them into a single model by parameter fusing.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R528` · **[Mitigating the Alignment Tax of RLHF](https://arxiv.org/abs/2309.06256)** · Yong Lin et al., 12 Sep 2023 · arXiv 2309.06256 (Sep 2023)
  - *Mitigating the Alignment Tax of RLHF*
  - **What:** LLMs acquire a wide range of abilities during pre-training, but aligning LLMs under Reinforcement Learning with Human Feedback (RLHF) can lead to forgetting pretrained abilities, which is also known as the alignment tax. To investigate alignment tax, we conducted experiments with existing RLHF algorithms using OpenLLaMA-3B, which revealed a pronounced…
  - **Result:** Moreover, we validate HMA's performance across a range of RLHF algorithms over OpenLLaMA-3B and further extend our findings to Mistral-7B which is evaluated by open-sourced preference model and GPT4.
  - **Note:** averaging the weights from before and after RLHF gives the best alignment–forgetting Pareto front on OpenLLaMA-3B (abstract). F9 is the clinical counterpart.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R529` · **[MiniLLM](https://arxiv.org/abs/2306.08543)** · Yuxian Gu et al., 14 Jun 2023 · arXiv 2306.08543 (Jun 2023)
  - *MiniLLM: On-Policy Distillation of Large Language Models*
  - **What:** Knowledge Distillation (KD) is a promising technique for reducing the high computational demand of large language models (LLMs). However, previous KD methods are primarily applied to white-box classification models or training small models to imitate black-box model APIs like ChatGPT.
  - **Result:** Our method is scalable for different model families with 120M to 13B parameters.
  - **Note:** origins of on-policy distillation; covered through F7.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R530` · **[TIES-Merging](https://arxiv.org/abs/2306.01708)** · Prateek Yadav et al., 2 Jun 2023 · arXiv 2306.01708 (Jun 2023)
  - *TIES-Merging: Resolving Interference When Merging Models*
  - **What:** Transfer learning - i.e., further fine-tuning a pre-trained model on a downstream task - can confer significant advantages, including improved downstream performance, faster convergence, and better sample efficiency. These advantages have led to a proliferation of task-specific fine-tuned models, which typically can only perform a single task and do not…
  - **Result:** Our code is available at https://github.com/prateeky2806/ties-merging
  - **Note:** built for merging several fine-tuned models. With a single adapter, linear or SLERP merging (F9) is simpler; no medical RL evidence found.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** However, existing merging methods often ignore the interference between parameters of different models, resulting in large performance drops when merging multiple models.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R531` · **[QLoRA](https://arxiv.org/abs/2305.14314)** · Tim Dettmers et al., 23 May 2023 · arXiv 2305.14314 (May 2023)
  - *QLoRA: Efficient Finetuning of Quantized LLMs*
  - **What:** We present QLoRA, an efficient finetuning approach that reduces memory usage enough to finetune a 65B parameter model on a single 48GB GPU while preserving full 16-bit finetuning task performance. QLoRA backpropagates gradients through a frozen, 4-bit quantized pretrained language model into Low Rank Adapters~(LoRA).
  - **Result:** Our best model family, which we name Guanaco, outperforms all previous openly released models on the Vicuna benchmark, reaching 99.3% of the performance level of ChatGPT while only requiring 24 hours of finetuning on a single GPU. QLoRA introduces a number of innovations to save memory without sacrificing performance…
  - **Note:** arXiv comment "Extended NeurIPS submission", acceptance not confirmed on that page): 4-bit base model plus LoRA. Only needed to fit a 7–8B model on 24 GB; no retention or RL evidence.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** We use QLoRA to finetune more than 1,000 models, providing a detailed analysis of instruction following and chatbot performance across 8 instruction datasets, multiple model types (LLaMA, T5), and model scales that would be infeasible to run with regular finetuning (e.g.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R532` · **[FrugalGPT](https://arxiv.org/abs/2305.05176)** · Chen et al., TMLR (OpenReview record "Accepted by TMLR"; year not confirmed), arXiv 2023 · arXiv 2305.05176 (May 2023)
  - *How to Use Large Language Models While Reducing Cost and Improving Performance*
  - **What:** Shows that LLM API fees differ by two orders of magnitude. It outlines three ways to cut cost: prompt adaptation, LLM approximation and LLM cascades.
  - **Result:** Abstract: it matches the best single LLM (GPT-4) at up to 98% lower cost, or beats GPT-4's accuracy by 4% at the same cost.
  - **Watch:** Evaluated on 2023 text tasks through commercial APIs, not long-form image-grounded reports. The 98% figure is a best case.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R533` · **[Leviathan et al.](https://arxiv.org/abs/2211.17192)** · Yaniv Leviathan et al., 30 Nov 2022 · arXiv 2211.17192 (Nov 2022)
  - *Fast Inference from Transformers via Speculative Decoding*
  - **What:** Inference from large autoregressive models like Transformers is slow - decoding K tokens takes K serial runs of the model. In this work we introduce speculative decoding - an algorithm to sample from autoregressive models faster without any changes to the outputs, by computing several tokens in parallel.
  - **Result:** We demonstrate it on T5-XXL and show a 2X-3X acceleration compared to the standard T5X implementation, with identical outputs.
  - **Note:** 2–3× on T5-XXL with identical outputs.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 15: rebuilt from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R534` · **[WiSE-FT](https://arxiv.org/abs/2109.01903)** · Mitchell Wortsman et al., 4 Sep 2021 · arXiv 2109.01903 (Sep 2021)
  - *Robust fine-tuning of zero-shot models*
  - **What:** Large pre-trained models such as CLIP or ALIGN offer consistent accuracy across a range of data distributions when performing zero-shot inference (i.e., without fine-tuning on a specific dataset). Although existing fine-tuning methods substantially improve accuracy on a given target distribution, they often reduce robustness to distribution shifts.
  - **Result:** On ImageNet and five derived distribution shifts, WiSE-FT improves accuracy under distribution shift by 4 to 6 percentage points (pp) over prior work while increasing ImageNet accuracy by 1.6 pp. WiSE-FT achieves similarly large robustness gains (2 to 23 pp) on a diverse set of six further distribution shifts, and…
  - **Note:** origin of weight-space interpolation; applied through F9.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R535` · **[LoRA](https://arxiv.org/abs/2106.09685)** · Edward J. Hu et al., 17 Jun 2021 · arXiv 2106.09685 (Jun 2021)
  - *LoRA: Low-Rank Adaptation of Large Language Models*
  - **What:** An important paradigm of natural language processing consists of large-scale pre-training on general domain data and adaptation to particular tasks or domains. As we pre-train larger models, full fine-tuning, which retrains all model parameters, becomes less feasible.
  - **Result:** Using GPT-3 175B as an example -- deploying independent instances of fine-tuned models, each with 175B parameters, is prohibitively expensive.
  - **Note:** origin of the method; background only.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** We propose Low-Rank Adaptation, or LoRA, which freezes the pre-trained model weights and injects trainable rank decomposition matrices into each layer of the Transformer architecture, greatly reducing the number of trainable parameters for downstream tasks.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R536` · **[Adaptive Inference for Medical Vision Transformers: Token Reduction …](https://proceedings.mlr.press/v315/)** · PMLR v315, 2026
  - **What:** Profiles spatial redundancy (Jensen–Shannon divergence) and intermediate confidence, then a lightweight predictor chooses reduction or exit per input.
  - **Result:** 71.4% average FLOPs reduction at 0.1pp accuracy loss, beating either strategy alone (EE-only 55.9%, TR-only 57.7%); on PathMNIST +1.3pp accuracy at 77.2% less compute. (Size/cost: one small predictor.)
  - **Watch:** classification, not generation.
- `R537` · **[ConDistill](https://aclanthology.org/2026.emnlp-main.937/)** · EMNLP 2026
  - **What:** Asymmetric-context self-distillation for LLM-based radiology report generation.
  - **Watch:** Search snippet only.
  - *No abstract found for this card (arXiv and Crossref checked 2026-12-14), so no number was added.*
- `R538` · **Gemma 4 E4B** · model release, 2026
  - **What:** The open route to the MedGemma 2 architecture.
  - **Result:** MIMIC top-5 macro-F1 74.2 vs 86.3 for MedGemma 2 4B — i.e. general weights lose 12 points to medical tuning on chest X-ray classification. (Size/cost: ≈8B stored / 4.5B effective.)
  - **Watch:** classification, not generation.
  - *No link: a model release; cite the model card when it is public.*
- `R539` · **[LoRA-without-regret](https://thinkingmachines.ai/blog/lora/)** · Schulman et al. (Thinking Machines), blog, 2025 (29 Sep 2025)
  - *LoRA Without Regret*
  - **What:** Sweeps LoRA against full fine-tuning (FullFT) in supervised and RL training. LoRA "learns with the same sample efficiency as FullFT and achieves the same ultimate performance" when two conditions hold: it is applied to all layers (especially MLP/MoE layers), and the dataset does not exceed LoRA's capacity.
  - **Watch:** A blog post, not peer-reviewed, with text-LLM experiments only. Its rank-1-for-RL claim is contradicted on harder math by F5 and by arXiv:2601.06677 (see Takeaways).
  - *No abstract found for this card (arXiv and Crossref checked 2026-12-14), so no number was added.*
- `R540` · **MedGemma 2 family** · model cards, Dec 2026.
  - **What:** Medical VLMs on Gemma 4: a 4B (E4B) and a 26B MoE with 3.8B active.
  - **Result:** The 26B MoE beats its 4B on CheXpert macro-F1, 51.2 vs 48.8; reports equal-or-better than the original in 68% normal / 49% abnormal. (Size/cost: 8.0B stored / 4.5B effective (E4B); 25.2B / 3.8B (26B-A4B); gated.)
  - **Watch:** days old at the time of research; no report-generation metric on its card.
  - *No link: a model release; cite the model card when it is public.*
- `R541` · **[MedLiT](https://pmc.ncbi.nlm.nih.gov/articles/PMC13267714/)** · PMC13267714, May 2026
  - *Redefining lightweight vision models for healthcare AI*
  - **What:** Streamlined MoE with SwiGLU FFNs, grouped-query attention and depth-wise scaling; masked-autoencoding pretraining on ImageNet + MedMNIST, then fine-tuning on 12 MedMNIST 2D subsets.
  - **Result:** MedLiT-seed best AUC on 4 subsets and second-best on 2, beating models with 10–20× more parameters; MedLiT-nano matches or beats ResNet-18 and AutoML baselines. Increasing embedding size helped more than increasing expert count.
  - **Watch:** MedMNIST-scale classification; multi-label performance is a stated limitation.
- `R542` · **MoE-style adapters (LoRAMoE, MixLoRA, HydraLoRA, MoLE)** · round-1 notes D-list and F-list.
  - **What:** Route between several LoRA adapters instead of adding experts to the backbone.
  - **Watch:** SFT-era retention evidence only.
  - *No link: this card groups four adapter papers (LoRAMoE, MixLoRA, HydraLoRA, MoLE); link each one when it is cited.*
  - *No abstract found for this card (arXiv and Crossref checked 2026-12-14), so no number was added.*
- `R543` · **[MoE-ViE](https://arxiv.org/abs/2608.17402)** · ECCV 2026.
  - **What:** Fine-grained MoE vision encoder with kernel optimisation and magnitude-aware loss-free load balancing.
  - **Result:** Largest model comparable to a SOTA dense encoder 1.7× larger while running at 76% of its latency; beats dense and prior MoE encoders at all scales. (Size/cost: encoder-scale.)
  - **Watch:** natural images/video, not radiographs; pretraining-time architecture.
- `R544` · **On-policy distillation and teacher choice** · round-1 notes F7/F8.
  - **What:** The student writes its own outputs and a teacher scores every token — RL's on-policy data with SFT's dense signal; F8 isolates the teacher's role in what the student retains.
  - **Result:** 74.4% on AIME'24 for 1,800 GPU-hours vs 67.6% for 17,920 with RL. Students of an RL-trained teacher keep OOD skills (relative OOD-change 0.131 vs 1.998 with a base teacher). (Size/cost: one teacher forward pass per student token.)
  - **Watch:** plain OPD collapses into repetition on report distillation (see W2's teacher in S-entry AdaOPD, round-2 note I3), so the weighted variant is required.
  - *No link: this card records a round-1 note, not one paper.*
- `R545` · **[Qwen3.5 family](https://huggingface.co/Qwen/Qwen3.5-4B)** · model cards, 2026
  - **What:** Hybrid decoder mixing Gated DeltaNet (constant-size recurrent state) with gated full-attention layers. Sizes 0.8B / 2B / 4B / 9B dense plus a 35B-A3B MoE.
  - **Result:** The 4B card reports MMMU 77.6, SLAKE 76.1, MedXpertQA-MM 42.9 — above Qwen3-VL-30B-A3B (68.8 on SLAKE). Self-reported. (Size/cost: 4.66B dense for the 4B; 2.27B for the 2B.)
  - **Watch:** no technical report; LoRA and RL tooling for Gated DeltaNet layers was not verified; feeding external visual embeddings into it is untested.
- `R546` · **RLSelector** · Knowledge-Based Systems, 2026
  - **What:** A one-step fixed-budget discrete selection policy (lightweight scorer + hard Gumbel-Top-k) optimised by a policy-gradient surrogate with the model's own autoregressive loss as feedback; deterministic top-k at inference.
  - **Result:** at the most aggressive compression, +4.5 and +5.4 percentage points average normalised performance over the strongest baselines (LLaVA-1.5-7B, Qwen2.5-VL-7B), and −48.3% time-to-first-token. (Size/cost: a small scorer; backbone frozen.)
  - **Watch:** general domain; the selector must be retrained if the backbone changes.


New in round 12 (2026-12-14). One line per paper: section A at the top of this file.
  - *No public link found: the Knowledge-Based Systems paper of this name is about visual-token selection, so it may not be this card. Check before citing.*

- `R652` · **[MEDA](https://arxiv.org/abs/2612.16740)** · 10 Dec 2026 · arXiv 2612.16740 (Dec 2026) · **in v2: E40**
  - *MEDA: Medical-Oriented Activation Editing for Hallucination Mitigation in Medical Large Vision-Language Model*
  - **What:** Two edits to activations, no retraining: query-decisive manifestation steering, which retrieves positive imaging manifestations as trusted guidance, and principle-driven diagnosis induction, which pulls the model toward diagnostic principles.
  - **Result:** Extensive experiments across multiple modalities demonstrate that MEDA efficiently improves the response factuality for both VQA and report generation tasks, achieving up to 10.6% improvement on IU-Xray, while exhibiting generalization and few-shot robustness for practical application.
  - **Watch:** Abstract only. Editing needs a place to inject, so it competes with the value head for the same hidden states.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R664` · **[CheXLoc](https://arxiv.org/abs/2611.35399)** · 26 Nov 2026 · arXiv 2611.35399 (Nov 2026) · **in v2: E6**
  - *Learning Entity-Informed Token Weights for Local Vision-Language Pretraining in Chest X-rays*
  - **What:** Learns an importance weight per clinical entity type and maps it to the report tokens, which then weight local patch-token alignment on top of global image-report alignment. No boxes, masks or gaze.
  - **Result:** Relative to MAIRA-2-7B, its scores are higher by 53.2%, 8.2%, and 55.7%, respectively.
  - **Watch:** Pretraining recipe, so it changes the encoder stage rather than the reward.
  - **Setup:** We present CheXLoc, a report-supervised framework that learns locally aligned visual representations from paired chest radiographs and reports without explicit spatial annotations.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R667` · **[H2-DETR](https://arxiv.org/abs/2612.14489)** · 9 Dec 2026 · arXiv 2612.14489 (Dec 2026)
  - *H2-DETR: Hierarchical Hybrid Vision Transformer for Real-Time Object Detection*
  - **What:** A hierarchical hybrid ViT: fine detail from high-resolution convolutions, global self-attention only at coarse scales, distilled from a plain ViT teacher by interpolating several stages to one grid.
  - **Result:** On VisDrone, where small objects predominate, the small and medium variants improve AP over ECDet by 3.0 and 3.6 points, respectively.
  - **Watch:** Detection, not reporting. It is evidence that convolutions still pay for fine detail, which is the argument for keeping a CNN branch.
  - **Setup:** Distillation from large pretrained vision transformers (ViTs) has made compact ViT backbones competitive for real-time object detection.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R669` · **[CS-LoRA](https://arxiv.org/abs/2612.16596)** · 10 Dec 2026 · arXiv 2612.16596 (Dec 2026)
  - *CS-LoRA: Gradient-Guided Channel Aggregation and Sparse Output Mapping for Low-Rank Adaptation*
  - **What:** Uses a calibration set to extract a task-gradient signature per input channel, groups similar channels into shared rank slots, and keeps only the output interactions that carry the energy.
  - **Result:** Across 42 experiments spanning GLUE-based language understanding, mathematical and commonsense reasoning, and ViT-based image classification, CS-LoRA reduces the number of trainable parameters by 74.7%-83.3% relative to standard LoRA while consistently outperforming it, achieving average-score improvements of 0.16-0.67…
  - **Watch:** Needs a calibration pass. Rank and grouping must be re-checked when the writer changes.
  - **Setup:** On the output side, CS-LoRA estimates the importance of individual output-mapping parameters during a dense warm-up phase and selectively removes low-contribution entries.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R668` · **[DGCA-UNet](https://arxiv.org/abs/2612.16246)** · 10 Dec 2026 · arXiv 2612.16246 (Dec 2026)
  - *A Lightweight Decoder-Guided Coupled Attention U-Net for Curvilinear Structure Segmentation*
  - **What:** A compact encoder-decoder whose skip connections carry a decoder-guided coupled attention module that estimates spatial salience, for thin structures such as vessels and nerves.
  - **Result:** Across these heterogeneous datasets, DGCA-UNet achieves competitive or leading segmentation performance with only 0.245 million parameters, requiring substantially fewer parameters and less computation than larger models.
  - **Watch:** Segmentation benchmark; it is a small-model efficiency reference, not a report method.
  - **Setup:** We evaluate DGCA-UNet on retinal blood vessel, nerve fiber, coronary artery, and microtubule images, including noisy or low-contrast fluorescence microscopy images with limited data.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R661` · **[LesionCompass](https://arxiv.org/abs/2612.18862)** · 11 Dec 2026 · arXiv 2612.18862 (Dec 2026)
  - *LesionCompass: Probing Location Understanding in Text-Prompted 3D Medical Models*
  - **What:** Builds prompts that differ only in the stated location, so a model that ignores location is penalised.
  - **Result:** On AbdomenAtlas 3.0 and LIDC-IDRI: 4,257 CT scans, 14,737 lesions, 60,877 text-mask pairs, 37,167 questions. Zero-shot, most dedicated models do not use the stated location; a frontier LLM agent does.
  - **Watch:** 3D CT and segmentation. The probe design is reusable for our grounding check.
  - **Setup:** In medical imaging, text-prompted 3D segmentation models and 3D vision--language models (VLMs) promise natural-language interaction for radiologists, yet their benchmarks name organs or lesion classes or use whole reports, so whether they use anything beyond a class name remains untested.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R660` · **[SWOGS](https://arxiv.org/abs/2612.18021)** · 11 Dec 2026 · arXiv 2612.18021 (Dec 2026)
  - *Sample-Wise Optimisation Geometry for Discovering Domain Specialists Around Pretrained Models*
  - **What:** Analyses sample-wise gradients at a pretrained anchor, finds recurring modes of local specialisation, quantises them into perturbation directions, and keeps a compact set of specialists instead of an ensemble.
  - **Result:** 44 medical VQA datasets across eight image types. On Qwen2-VL-2B, +6.94% mean accuracy over Neural Thickets with 11.3× less discovery time.
  - **Watch:** A cheaper route to several task variants; not a reward method.
  - **Setup:** On Qwen2-VL-2B, SWOGS achieves a mean accuracy improvement of 6.94% over Neural Thickets with an 11.3x reduction in discovery time.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R666` · **[LEAD-CXR](https://arxiv.org/abs/2612.08132)** · 30 Nov 2026 · arXiv 2612.08132 (Nov 2026)
  - *Beyond Vision-Language Pretraining: Distilling Longitudinal ECGs into Chest X-Ray Models*
  - **What:** Adapts a CXR encoder by distilling a frozen ECG teacher from recordings within 30 days, with marginal alignment plus conditional alignment that picks ECG negatives by report similarity, age and sex, and a time-decayed weight for irregular timing.
  - **Result:** On state-of-the-art CXR vision transformers, better than frozen features in all eight downstream task groups, up to +5.6 AUROC.
  - **Watch:** Needs paired ECGs, which MIMIC-CXR has and IU-Xray does not.
  - **Setup:** Using labels from only 1% of CheXchoNet training patients, it raises AUROC by 3.0 points on average for detecting echo-confirmed severe left ventricular hypertrophy or dilation.
  - **Technical:** We propose LEAD-CXR, which adapts a CXR encoder by distilling a frozen ECG teacher using repeated recordings within 30 days before or after imaging.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R663` · **[CEPA](https://arxiv.org/abs/2612.07894)** · 4 Dec 2026 · arXiv 2612.07894 (Dec 2026)
  - *Context-Aware Generative Imputation for Robust Multimodal Learning in Missing Modality Scenarios*
  - **What:** When a modality is missing, predicts and aligns the missing representation rather than the raw input, with data-driven masking and a context-conditional alignment term that prevents collapse.
  - **Watch:** Relevant if a view or a prior study is absent at test time.
  - **Setup:** We evaluate CEPA on the MIMIC multimodal benchmark spanning EHR time-series, chest X-rays, and radiology reports, across three clinical prediction tasks under controlled missing-modality patterns, and on the CMU-MOSEI sentiment benchmark.
  - **Technical:** We propose Cross-modal Embedding Prediction and Alignment (CEPA), a framework that addresses missing modalities through task-driven latent representation imputation rather than raw input synthesis.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R670` · **[DiGAConv](https://arxiv.org/abs/2612.14232)** · 9 Dec 2026 · arXiv 2612.14232 (Dec 2026)
  - *DiGAConv: Diffusion-driven Guidance-modulated Adaptive Convolution for Pansharpening*
  - **What:** A diffusion model generates structural guidance that modulates convolution kernels, which an SVD analysis shows raises kernel rank where the task needs it.
  - **Result:** Code will be available at https://github.com/detimage123/DiGAConv.
  - **Watch:** Remote-sensing pansharpening. Kept only as an example of adaptive kernels; unlikely to transfer to reports.
  - **Setup:** In our method, guidance is extracted from ground truth (GT) images during the training phase, while during inference, a diffusion model generates similar guidance conditioned solely on the available inputs.
  - **Technical:** To tackle these issues, we introduce an innovative approach called Diffusion-driven Guidance-modulated Adaptive Convolution (DiGAConv), which utilizes structural guidance to modulate convolutional kernels.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R662` · **[LLM-written weights](https://arxiv.org/abs/2612.08165)** · 3 Dec 2026 · arXiv 2612.08165 (Dec 2026)
  - *Can an LLM Write a Medical Classifier's Weights? A Controlled Test of Weight-Space Programming on Pediatric Chest X-rays*
  - **What:** A frontier LLM wrote every weight of a small CNN for pneumonia detection, under five information conditions, with patient-grouped splits and a held-out test collection.
  - **Result:** Practice feedback beat random search at equal evaluation counts; a report on the network's own channels helped most. Test AUROC 0.847 (GPT-6.2) and 0.859 (GPT-6), above the same CNN trained on the same 782 images.
  - **Watch:** One task, closed API models, a very small CNN. It is a curiosity for the introduction, not a method.

New in round 13 (2026-12-14); one-line index at the top of this file.
  - **Setup:** Whether this works on medical images, and how it compares with fair baselines, is unknown.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R682` · **[Energy-Mamba](https://arxiv.org/abs/2608.19813)** · Mohamed Mabrok et al., 20 Aug 2026 · arXiv 2608.19813 (Aug 2026)
  - *Energy-Mamba: A Physics-Constrained State-Space Model for Medical Image Classification*
  - **What:** A Mamba state-space model adapted to 2D images loses fidelity to local features as the hidden state evolves. Energy-Mamba adds a learnable potential-energy constraint to the state dynamics to stop that drift.
  - **Result:** On BloodMNIST, it leads with an AUC of 99.91%, accuracy of 97.79%, and F1 of 97.68%, outperforming all baselines including larger architectures such as ResNet-50 and Swin-T. *(table checked, 2026-12-14)*
  - **Watch:** Classification with a physics term. No text side, so it is not a report model.
  - **Use:** Only if someone asks whether a state-space encoder could replace the ViT.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R683` · **[Grounding frozen at the prompt](https://arxiv.org/abs/2612.18988)** · Mahyar Ghazanfari et al., 11 Dec 2026 · arXiv 2612.18988 (Dec 2026) · **in v2: E16, E27**
  - *Looking Without Seeing: Visual Grounding Is Frozen at the Prompt in Vision-Language Models*
  - **What:** Asks what generation-time attention to image tokens adds once the prompt is read. Cuts the model's image access during generation and at the prompt, and compares which answers change.
  - **Result:** In option-based VQA, cutting image access during generation changes 34% of answers, and the changes that alter correctness are almost balanced (46% help, 54% hurt). Cutting access at the prompt makes 73% of them harmful.
  - **Watch:** Multiple-choice VQA. A report is not a choice, but the claim bears directly on any reward that credits image attention (E27).
  - **Use:** A caution for E27: an attention-based credit signal may be scoring a decision already made at the prompt.
  - **Setup:** Pooled over ten VLMs (2B to 32B), 87% of the image's accuracy gain is already secured when only the prompt can see the image.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R684` · **[Ontology CT foundation](https://arxiv.org/abs/2612.07933)** · Han Liu et al., 4 Dec 2026 · arXiv 2612.07933 (Dec 2026)
  - *An Ontology-Guided Chest CT Foundation Model with Large-Scale Radiology Report Supervision*
  - **What:** Free-text reports vary in wording, and aligning an image to a whole report hides detail. The paper organises report descriptions into a compositional clinical ontology at several levels and uses those categories as consistent pretraining targets.
  - **Result:** We present a chest CT FM pretrained on about 250K CT images with supervision from 1.7M findings, 1.8M attributes and 12.7M anatomical structures. We evaluate the model on three in-house benchmarks comprising about 41K CT images from lung cancer screening and diagnostic cohorts at multiple institutions, with…
  - **Watch:** CT pretraining at foundation scale. The ontology idea, not the scale, is the transferable part.
  - **Use:** A design for E3: an ontology gives the "unmentioned" state a home.

New in round 14 (2026-12-14): **quantized and full-precision routes to the same memory budget.** One line
per paper: section A at the top of this file.

Which route to take, before the cards:

| Route | What stays in low precision | What it saves | What it costs | Card |
|---|---|---|---|---|
| Full fine-tune | nothing (bf16 or fp32) | nothing | 3–4× the memory of inference | R539 is the reference point |
| LoRA | nothing; adapters are trained | optimizer and gradient state | adapter rank is a new choice | R535, R539 |
| QLoRA | the frozen weights, 4-bit NF4 | about 4× the weight memory | dequantise on every step | R685 |
| Layer-streamed QLoRA | the weights, and only one layer is resident | peak memory again | slower step | R690 |
| Binary adapters (BQ-LoRA) | the adapter itself, 1 bit | adapter storage 13–16× | accuracy risk | R691 |
| GPTQ | weights, 4-bit, after training | inference memory | needs a calibration set | R686 |
| AWQ | weights, 4-bit, activation-aware | inference memory | needs a calibration set | R687 |
| SmoothQuant | weights and activations, 8-bit | activation memory | a smoothing scale per layer | R688 |
| LLM.int8() | weights, 8-bit, outliers kept | half the inference memory | a mixed-precision matmul | R689 |
| FP8 training | activations, gradients, optimizer | compute and training state | RL is sensitive to it | R702 |
| FP4 or NVFP4 KV cache | the KV cache | cache memory | dequantisation cost | R693, R697 |
| Mixed-precision KV | only the sensitive regions | cache memory | a policy to choose them | R694, R696 |

**For v2:** Qwen3-0.6B-Base trains in fp16 on the T4 (the notebook's "Checked facts and traps" cell: the earlier
failure was SmolLM2-360M's, and oversized image vectors), so fp16 is the default and `PRECISION="fp32"` the fallback.
QLoRA (R685) and layer streaming (R690) are the two published routes that fit one 24 GB GPU without changing the
maths. Neither is tested in our code yet.
  - **Setup:** Routine radiology reports offer abundant supervision for medical foundation models (FMs).
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R685` · **[QLoRA](https://arxiv.org/abs/2305.14314)** · Tim Dettmers et al., 23 May 2023 · arXiv 2305.14314 (May 2023) · **in v2: E10**
  - *QLoRA: Efficient Finetuning of Quantized LLMs*
  - **What:** Backpropagates through a frozen 4-bit NF4 copy of the pretrained model into 16-bit low-rank adapters, with double quantisation of the constants and paged optimiser state. The claim is full 16-bit fine-tuning quality at a quarter of the weight memory.
  - **Result:** Our best model family, which we name Guanaco, outperforms all previous openly released models on the Vicuna benchmark, reaching 99.3% of the performance level of ChatGPT while only requiring 24 hours of finetuning on a single GPU.
  - **Watch:** 2023 evidence, text models only. Dequantisation runs on every step, so it is slower per step than LoRA at the same batch. A vision tower is not covered by its memory analysis.
  - **Use:** The first thing to try if the writer does not fit at bf16. Measure the step time, not only the memory.
  - **Setup:** We present QLoRA, an efficient finetuning approach that reduces memory usage enough to finetune a 65B parameter model on a single 48GB GPU while preserving full 16-bit finetuning task performance.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R690` · **[Layer-streamed QLoRA](https://arxiv.org/abs/2612.03585)** · Ashwini Mandal et al., 2 Dec 2026 · arXiv 2612.03585 (Dec 2026) · **in v2: E10**
  - *Fine-Tuning Large Models on Smaller GPUs: Does Streaming the Model One Layer at a Time (Layer-Streamed QLoRA) Match Standard QLoRA?*
  - **What:** Keeps one layer of the model resident at a time and streams the rest, on top of QLoRA, so peak memory falls again without changing precision.
  - **Result:** QLoRA further reduces memory requirements by quantizing the frozen model weights to 4-bit precision while maintaining trainable LoRA adapters. We compare standard QLoRA and layer-streamed QLoRA on twelve configurations from the Phi-3, Qwen3, and Qwen3.5 families, spanning 0.6B to 32B parameters and fine-tuned on…
  - **Watch:** The paper's own question is whether the result matches standard QLoRA; read its table before trusting the memory win. Streaming adds host-to-device traffic per step.
  - **Use:** The non-quantised fallback if 4-bit still does not fit: same weights, lower peak, slower step.
  - **Setup:** Across the twelve model configurations, benchmark scores are closely matched but not identical: the largest standard-versus-streamed gaps are 0.0099 on GSM8K and 0.0026 on MMLU, with no consistent direction favoring either method.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R691` · **[BQ-LoRA](https://arxiv.org/abs/2611.22334)** · Juyoung Park et al., 17 Nov 2026 · arXiv 2611.22334 (Nov 2026)
  - *BQ-LoRA: Binary-Quantized Low-Rank Adapters as Implicit Regularizers for Parameter-Efficient Fine-Tuning*
  - **What:** Asks whether the 16-bit adapter in QLoRA is needed, and replaces it with one binary bit per adapter parameter, plus a learned per-layer scale and a scaled straight-through estimator.
  - **Result:** On Qwen2.5-7B the binary adapter preserves the 4-bit base WikiText-2 PPL within 0.06 (9.86 vs.
  - **Watch:** A binary adapter is also a regulariser, so the accuracy may come from the constraint rather than from the precision. No vision or report evidence.
  - **Use:** Only if adapter storage, not activation memory, is the limit.
  - **Setup:** On Qwen2.5 (1.5B-72B), BQ-LoRA exceeds QLoRA's benchmark averages at every scale by 0.8-3.5 points; on LLaMA-2 (7B/70B) it remains competitive at the same storage reduction but does not uniformly lead the strongest FP16-adapter baselines (LoftQ at 7B, QLoRA at 70B).
  - **Technical:** Parameter-efficient fine-tuning of quantized large language models is dominated by QLoRA, which combines 4-bit weight quantization with FP16 low-rank adapters.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R686` · **[GPTQ](https://arxiv.org/abs/2210.17323)** · Elias Frantar et al., 31 Oct 2022 · arXiv 2210.17323 (Oct 2022)
  - *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*
  - **What:** One-shot post-training quantisation that compresses weights to 3–4 bits with a second-order error correction, layer by layer, using a small calibration set.
  - **Result:** We show experimentally that these improvements can be leveraged for end-to-end inference speedups over FP16, of around 3.25x when using high-end GPUs (NVIDIA A100) and 4.5x when using more cost-effective ones (NVIDIA A6000).
  - **Watch:** Weight-only, inference-only: it does not train. Accuracy is measured against perplexity, not clinical metrics.
  - **Use:** Inference memory for a frozen baseline, if a 3B model must run beside another.
  - **Setup:** Specifically, GPTQ can quantize GPT models with 175 billion parameters in approximately four GPU hours, reducing the bitwidth down to 3 or 4 bits per weight, with negligible accuracy degradation relative to the uncompressed baseline.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R687` · **[AWQ](https://arxiv.org/abs/2306.00978)** · Ji Lin et al., 1 Jun 2023 · arXiv 2306.00978 (Jun 2023)
  - *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*
  - **What:** Protects the small set of weights that carry large activations, by scaling channels before quantisation instead of keeping them in high precision. Hardware friendly: no mixed precision in the matmul.
  - **Result:** Protecting only 1% salient weights can greatly reduce quantization error. Alongside AWQ, we implement TinyChat, an efficient and flexible inference framework tailored for 4-bit on-device LLM/VLMs.
  - **Watch:** Needs calibration activations. Weight-only.
  - **Use:** The usual alternative to GPTQ when on-device speed matters.
  - **Setup:** It also democratizes the deployment of the 70B Llama-2 model on mobile GPUs.
  - **Technical:** We propose Activation-aware Weight Quantization (AWQ), a hardware-friendly approach for LLM low-bit weight-only quantization.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R688` · **[SmoothQuant](https://arxiv.org/abs/2211.10438)** · Guangxuan Xiao et al., 18 Nov 2022 · arXiv 2211.10438 (Nov 2022)
  - *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models*
  - **What:** Moves the difficulty of quantisation from activations to weights with a per-channel smoothing scale, which makes 8-bit weights and 8-bit activations (W8A8) accurate without retraining.
  - **Result:** We demonstrate up to 1.56x speedup and 2x memory reduction for LLMs with negligible loss in accuracy.
  - **Watch:** Training-free, inference-only; a smoothing scale is a new per-layer constant to store.
  - **Use:** If activations, not weights, are what does not fit.
  - **Setup:** SmoothQuant enables serving 530B LLM within a single node.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R689` · **[LLM.int8()](https://arxiv.org/abs/2208.07339)** · Tim Dettmers et al., 15 Aug 2022 · arXiv 2208.07339 (Aug 2022)
  - *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*
  - **What:** Keeps the rare large outlier features in 16-bit and does the rest in 8-bit, so a 16-bit checkpoint loads and runs at half the memory with no performance loss.
  - **Result:** However, for the emergent outliers, we also include a new mixed-precision decomposition scheme, which isolates the outlier feature dimensions into a 16-bit matrix multiplication while still more than 99.9% of values are multiplied in 8-bit.
  - **Watch:** Inference-only. The mixed matmul is slower than a plain 8-bit kernel.
  - **Use:** The first rung of the ladder: half the memory, no calibration, no retraining.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R696` · **[Where compression hurts](https://arxiv.org/abs/2612.03270)** · Ravi Dhiman et al., 2 Dec 2026 · arXiv 2612.03270 (Dec 2026)
  - *Where Compression Hurts: Function-Space Sensitivity for Mixed-Precision Neural Network Quantization*
  - **What:** Chooses the precision of each layer by pushing the actual quantisation direction through the logit Jacobian, which gives a first-order measure of the damage a compression action causes.
  - **Result:** Exact isolated output-difference vectors show that preserving response direction is useful independently of JVPs, and controlled INT4/INT3/INT2 experiments expose a clear validity boundary: first-order fidelity is high at INT4, remains strong for viable INT3 substitutions, and deteriorates toward INT2.
  - **Watch:** Classification-style analysis; the sensitivity may differ for a decoder that writes text.
  - **Use:** If a per-layer precision table is ever needed, this is the principled way to build it.
  - **Setup:** This compression-direction sensitivity is label-independent once calibration inputs are fixed, and the retained tangent vectors support both additive scoring and explicit first-order interference analysis.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R695` · **[FastRound](https://arxiv.org/abs/2612.16476)** · Le Su et al., 10 Dec 2026 · arXiv 2612.16476 (Dec 2026)
  - *Accurate Rounding Needn't Be Slow: FastRound for Post-Training Quantization of Vision Transformers*
  - **What:** AdaRound-style rounding search costs 20k iterations and 52–282 minutes per ViT, and repeats for every bit-width and platform. FastRound replaces that search and reports the same accuracy far faster.
  - **Result:** However, these methods typically rely on AdaRound-style optimization with 20k iterations, resulting in reconstruction times of 52.0--282.0 mins per ViT on average. We propose FastRound, which replaces AdaRound-style optimization in existing reconstruction frameworks with sign-based rounding optimization, reducing the…
  - **Watch:** Vision transformers for classification; our encoder is frozen, so this only matters if the encoder is quantised.
  - **Use:** The cost figure to quote if anyone proposes rounding-search PTQ in E6.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R692` · **[FR-FP4](https://arxiv.org/abs/2612.15379)** · Swastik Bhattacharya et al., 9 Dec 2026 · arXiv 2612.15379 (Dec 2026)
  - *FR-FP4: Designing a Fault-Resilient FP4 Quantization for LLMs*
  - **What:** FP4 cuts memory and energy, but a 4-bit model in a safety-critical system must also survive a bit flip. The paper designs a 4-bit floating-point format and quantisation scheme that tolerates hardware faults.
  - **Result:** Under faults affecting 3% of scale values, models quantized using FR-FP4 achieve up to a $1.39x$ lower $R_{ppl}$ than models quantized using FP4 with only E4M3 scales on LLaMA-3.1-8B.
  - **Watch:** Fault tolerance is a hardware property; it says nothing about whether the 4-bit model still finds a pneumothorax.
  - **Use:** Only if a reviewer asks about deployment on unreliable hardware.
  - **Setup:** In this work, we perform systematic bit-flip fault injection experiments on models quantized using different FP4 quantization schemes to characterize their fault sensitivity.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R693` · **[BiTonic](https://arxiv.org/abs/2612.13790)** · Liang Qiao et al., 8 Dec 2026 · arXiv 2612.13790 (Dec 2026)
  - *BiTonic: Unlocking NVFP4 KV Cache for Long-Context LLM Decoding on FP8 Tensor Cores*
  - **What:** NVFP4 pairs 4-bit payloads with hierarchical scales, but dequantisation on Hopper can cost more than the bandwidth it saves. BiTonic runs the dequantisation on FP8 tensor cores so the saving becomes a speed gain.
  - **Result:** Integrated into vLLM, it delivers 1.83--2.07$x$ peak end-to-end output-token throughput relative to BF16 KV.
  - **Watch:** Serving-engine work on Hopper. Not a training method.
  - **Use:** Only if v2 serves many reports at once.
  - **Setup:** On NVIDIA H100 across 2K--128K contexts, BiTonic achieves geometric mean decoding speedups of 2.60$x$, 2.01$x$, 2.29$x$, and 2.54$x$ over BF16, FP8, INT4, and NVFP4 KV baselines, respectively, while retaining average accuracy close to BF16 KV on the evaluated tasks.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R694` · **[Allotrope](https://arxiv.org/abs/2612.14202)** · Minghao Gan et al., 9 Dec 2026 · arXiv 2612.14202 (Dec 2026)
  - *Unifying Mixed-Precision KV Cache Policies for LLM Serving with Allotrope*
  - **What:** Keeps sensitive KV regions in high precision and the rest low, and unifies the existing policies so the memory saving turns into a serving gain instead of lagging behind the engine.
  - **Result:** Against FP8 production baselines, policies running on Allotrope deliver up to 3.81$x$ higher throughput, sustain up to 1.84$x$ higher request rates under 90% latency SLOs, and reduce P90 TTFT and TPOT by up to 53.2$x$ and 6.05$x$. Compared to their original open-source implementations, they achieve…
  - **Watch:** Serving only; the choice of which region is sensitive is the hard part.
  - **Use:** Background for E48.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R697` · **[Downshift](https://arxiv.org/abs/2612.18060)** · Tianle Zhou et al., 11 Dec 2026 · arXiv 2612.18060 (Dec 2026)
  - *Downshift: Workload-Adaptive LLM Serving with Dynamic KV Precision*
  - **What:** Today's engines fix one KV datatype at startup. Downshift changes the KV precision at run time, so a burst that fills the cache degrades precision instead of failing the request.
  - **Result:** Its nested INT8 format frees memory blocks in place by dropping low-order bits within one decode step, and its mixed-precision attention kernel keeps decoding the whole batch under the same CUDA graph. Optional deferred verification uses spare compute to check provisional tokens against the INT8 base.
  - **Watch:** Serving only, and a precision change mid-request must not break a comparison across requests.
  - **Use:** Cite only if v2 reports a throughput number.
  - **Setup:** On the agentic workload with Qwen3-8B, Downshift cuts the SLO miss rate from 27% with FP8 offloading to 1% under the same host-memory budget.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R698` · **[4-bit and VLM safety](https://arxiv.org/abs/2612.17862)** · Oitijhya Hoque et al., 11 Dec 2026 · arXiv 2612.17862 (Dec 2026) · **in v2: E42**
  - *Where Does 4-Bit Quantization Break the Safety of Vision-Language Models?*
  - **What:** Safety is usually measured on 16-bit models, yet 4-bit weights are what ships. The paper separates damage to the visual representation from damage to the refusal behaviour, and asks which multimodal inputs fail first.
  - **Result:** Across four VLMs and two safety benchmarks, post-training 4-bit methods (FP4, NF4, AWQ, and GPTQ) significantly increase unsafe response rates by up to 4.8 percentage points.
  - **Watch:** Safety refusal is not clinical accuracy; a model can keep refusing and still lose a finding.
  - **Use:** The one paper to cite when a reviewer asks whether the 4-bit writer is still the model we measured.
  - **Setup:** Activation patching along the prompt agrees with this in Qwen and InternVL, where restoring 16-bit activations at text token positions repairs over 60% of safe-to-unsafe flips, more than twice the recovery achieved at image positions.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R699` · **[Bias in quantized MLLMs](https://arxiv.org/abs/2612.18591)** · Satya Uday Sanku et al., 9 Dec 2026 · arXiv 2612.18591 (Dec 2026)
  - *Bias in Quantized MLLMs: Abstention Shifts and Output Instability*
  - **What:** Qwen3-VL-Instruct at three scales and four quantisation settings, plus LLaVA-1.5-7B, on SB-Bench/BBQ-V, UTKFace and MSCOCO. W4A16 mainly shifts abstention behaviour, measured as UNK answers.
  - **Result:** We evaluate Qwen3-VL-Instruct across three scales and four quantization settings, with LLaVA-v1.5-7B as a cross-family baseline, on SB-Bench/BBQ-V, UTKFace, and MSCOCO. We find that W4A16 quantization mainly shifts benchmark-defined abstention behavior, measured as UNKNOWN-selection on ambiguous SB-Bench/BBQ-V…
  - **Watch:** The shift is in benchmark-defined abstention, which is close to the "unmentioned" state in E3.
  - **Use:** Evidence that quantisation changes what a model says "unknown" about, not only its scores.
  - **Setup:** The key risk is output collapse, especially for small models such as 2B-AWQ, which can make aggregate bias scores misleading.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R700` · **[W2A4 VLA](https://arxiv.org/abs/2611.41603)** · Xuhong Qiu et al., 30 Nov 2026 · arXiv 2611.41603 (Nov 2026)
  - *Two Bits per Weight, One Demo per Task: Data-Efficient W2A4 Quantization of VLA Models*
  - **What:** 2-bit weights and 4-bit activations cut the footprint of a robot model, but they break closed-loop control: on LIBERO the best adapted W2A4 reaches 36.50% mean success against 97.33% for BF16.
  - **Result:** Quantizing the backbone to 2-bit weights and 4-bit activations (W2A4) attacks this footprint but breaks closed-loop control: on LIBERO, the strongest W2A4-adapted post-training baseline reaches 36.50% mean success versus 97.33% for BF16 OpenVLA-OFT.
  - **Watch:** Closed-loop control is harder than open-loop generation, so the collapse is a warning, not a prediction for us.
  - **Use:** The number to quote against "just quantise it to 2 bits".
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R701` · **[QLoRA on a laptop iGPU](https://arxiv.org/abs/2611.23205)** · Mehmet Altan Toksoz et al., 17 Nov 2026 · arXiv 2611.23205 (Nov 2026)
  - *Fine-Tuning Gemma 4 Edge Models for MATLAB Signal-Processing Code with SFT and QLoRA on a Laptop iGPU*
  - **What:** SFT with LoRA and QLoRA on the integrated GPU of a laptop, for the Gemma 4 edge models E2B and E4B, on 66 checked examples over 11 subtasks.
  - **Result:** Applied at run time, the adapter costs 17-19% of the generation speed.
  - **Watch:** A small, narrow task and a laptop GPU. Its value is the existence proof, not the accuracy.
  - **Use:** The lowest-budget comparison point if someone asks what fits on a free machine.

---
  - **Setup:** On held-out variants scored by deterministic checkers, the pass rate rises from 18/66 to 37/66 (LoRA) and 37/66 (QLoRA) for E2B and from 32/66 to 47/66 for E4B (QLoRA).
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

## Part 5. Other (not used by v2)

Kept for the record: conformal prediction, agents and decision support, longitudinal priors and other topics outside v2. Mostly from the dropped decision-aware thesis. **99 papers.**

- `R547` · **[Five more papers are UNVERIFIED](https://arxiv.org/abs/2611.33897)** · Mingyuan Li et al., 25 Nov 2026 · arXiv 2611.33897 (Nov 2026)
  - *EATS: Scaling Tool-Use Experience for Medical Reasoning Agents*
  - **What:** Medical reasoning agents combine large language model (LLM) reasoning with clinical workflows and specialized neural tools. However, general-purpose LLMs receive limited training exposure to domain-specific medical tools, and the uncertainty and distributional shifts of neural tool outputs make selecting tools from simple descriptions significantly more…
  - **Result:** Experiments on four public datasets, ChestAgentBench, CheXbench, MIMIC-CXR, and SLAKE-VQA, across three multimodal LLMs, Qwen3-VL 2B, Qwen3-VL 32B, and GPT-5.5, show consistent gains in tool selection behavior and downstream medical reasoning performance. Code is available at https://github.com/Limingyuan001/EATS.
  - **Note:** agentic RL with credit assignment for medical visual reasoning (arXiv:2611.33777); MARL-Rad (arXiv:2603.16876). The November 2026 items deserve a follow-up check.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R548` · **[Five more papers are UNVERIFIED](https://arxiv.org/abs/2611.33777)** · Yuqi Cheng et al., 25 Nov 2026 · arXiv 2611.33777 (Nov 2026)
  - *Agentic Reinforcement Learning with Immediate and Prospective Credit Assignment for Medical Visual Reasoning*
  - **What:** Medical visual question answering (VQA) requires acquiring useful evidence and deciding where to look next. Yet final-answer rewards do not reveal which observations support answering or guide subsequent inspection.
  - **Result:** Experiments with 4B and 8B backbones on six medical VQA benchmarks demonstrate improved accuracy, strong out-of-distribution generalization, and substantially lower inference costs.
  - **Note:** MARL-Rad (arXiv:2603.16876). The November 2026 items deserve a follow-up check.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - **Technical:** We introduce MedPACT, an agentic reinforcement learning framework that learns selective observation policies through immediate answer support and prospective guidance.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R549` · **[Five more papers are UNVERIFIED](https://arxiv.org/abs/2611.29003)** · Xueren Ge et al., 21 Nov 2026 · arXiv 2611.29003 (Nov 2026)
  - *DoC: Learning to Defer or Commit for Timely, Accurate, and Stable Conversational Diagnosis Prediction*
  - **What:** Conversational diagnosis prediction requires accurate, early, and stable predictions from ongoing clinical dialogue, yet dialogue-level labels do not specify when to commit. We propose a two-phase framework for learning deferral and diagnosis decisions.
  - **Result:** On EMSDialog and MediTOD, DoC commits early, achieving the highest first-commit accuracy among post-trained methods (76.7%/51.2%) and the lowest post-commit error overall (16.4%/48.3%).
  - **Note:** guided deferral with LLMs (arXiv:2406.07212); EATS, scaling tool-use experience for medical reasoning agents (arXiv:2611.33897); agentic RL with credit assignment for medical visual reasoning (arXiv:2611.33777); MARL-Rad (arXiv:2603.16876). The November 2026 items deserve a follow-up check.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R550` · **[Safe Reinforcement Learning for Multi-Turn Clinical Agents: When …](https://arxiv.org/abs/2611.12728)** · Murphy et al., preprint, 2026 (v1, 9 Nov 2026) · arXiv 2611.12728 (Nov 2026)
  - *Safe Reinforcement Learning for Multi-Turn Clinical Agents: When Dense Rewards Beat Outcome Rewards*
  - **What:** Builds three synthetic environments: refill triage, acute diagnostic work-up and dosing titration. Each has:
  - **Watch:** The environments are stylized, and the utility matrices are the authors' choices, not clinical outcomes.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*
- `R551` · **[Compositional Conformal Risk Control for Multi-Stage LLM Cascades](https://arxiv.org/abs/2611.11114)** · Yuxia Sun et al., 8 Nov 2026 · arXiv 2611.11114 (Nov 2026)
  - *Compositional Conformal Risk Control for Multi-Stage LLM Cascades*
  - **What:** Multi-stage large language model (LLM) cascades balance accuracy and inference cost, but reliable deployment also requires controlling error risk and identifying its sources across stages. We propose Compositional Conformal Risk Control (CompCRC), a risk-control framework for pre-specified multi-stage LLM cascades.
  - **Result:** At the reported comparison budget of $α=0.45$, all three stages of CompCRC pass their local checks on MMLU, GSM8K, and HellaSwag. Compared with Global-CRC, which passes system-level risk certification at the same budget, CompCRC reduces observed accepted-error risk by 1.33--2.00 percentage points, improves final…
  - **Note:** a conformal-prediction cascade, which is out of scope. Passed to the conformal researcher.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R552` · **[CLARITY CP evaluation](https://arxiv.org/abs/2611.10288)** · Kontogeorgis et al., preprint, 2026 · arXiv 2611.10288 (Nov 2026)
  - *A Clinical Evaluation of Conformal Prediction for Chest Radiograph Report Generation*
  - **What:** Introduces CLARITY, a radiologist admissibility criterion that separates clinically consequential errors from minor deviations. It collects board-certified radiologist annotations of MedGemma-generated reports, then benchmarks two conformal generators (CLM and SCOPE-Gen) and 14 automatic metric variants against those …
  - **Result:** MIMIC-CXR test partition = 3,269 studies from 293 patients (§4.1) → 970 generated reports from 97 studies, of which 39.4% are CLARITY-admissible (§2.1); radiologists judged 30/97 (30.9%) of the *ground-truth* reports inadmissible (Discussion);
  - **Watch:** A preprint with one generator and only 97 studies. Target coverages are low (0.70/0.55) because few generated reports are admissible.
  - **Setup:** We introduce clinical admissibility criteria (CLARITY), a framework for evaluating radiology reports that explicitly distinguishes clinically consequential errors from minor deviations.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R553` · **[MIMIC-Note-Extract](https://arxiv.org/abs/2611.04685)** · Kristian Schwethelm et al., 3 Nov 2026 · arXiv 2611.04685 (Nov 2026)
  - *MIMIC-Note-Extract: A Large-Scale Structured Dataset Extracted from MIMIC-IV-Note Discharge Summaries*
  - **What:** MIMIC is one of the most widely used public hospital datasets for machine learning on electronic health records, yet clinically important information, such as past medical history, allergies, and diagnostic findings, remains confined to free-text discharge summaries. Studies requiring this information must therefore build their own extraction pipelines…
  - **Result:** Validation by medical doctors confirms extraction accuracy above 92% across sections.
  - **Note:** opened the abstract. It gives structured discharge-summary sections from 300,720 summaries; no imaging follow-up fields are named.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 15: rebuilt from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R554` · **[X-Ragent](https://arxiv.org/abs/2610.16811)** · Wang et al., preprint, 2026 · arXiv 2610.16811 (Oct 2026)
  - *Tool-Augmented Reinforcement Learning for Evidence-Grounded Chest X-Ray Reasoning*
  - **What:** Post-trains Qwen3-VL-8B-Instruct in two stages: agentic SFT on Rad-CoT (7.7K CXR reasoning trajectories), then GRPO with an accuracy-gated reward (process terms count only on correct trajectories). The policy calls `roi_crop`, `region_parse` and `evidence_lookup`;
  - **Result:** ChestAgentBench (held out) → accuracy 71.7 vs MedRAX 63.1 vs base Qwen3-VL-8B 55.1 (Table 1). The abstract's "+8.6" is the gain over MedRAX. CheXbench reasoning → 66.3 vs 52.6 for MedRAX (Table 1).
  - **Watch:** Evaluated only on multiple-choice QA, with no report-generation tool and no next-step advice. As published, the system does not fit 24 GB because of the 27B knowledge model.
  - **Setup:** We construct Rad-CoT, a 7.7K-sample corpus combining causally ordered tool-augmented trajectories with report-style diagnostic reasoning, and use it to initialize Qwen3-VL-8B via agentic supervised fine-tuning (SFT).
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R555` · **[UNVERIFIED](https://arxiv.org/abs/2610.09392)** · Shadi Alijani et al., 7 Oct 2026 · arXiv 2610.09392 (Oct 2026)
  - *Quantifying Volumetric Risk: Class-Aware Asymmetric Weighted Conformal Prediction for 3D Medical Image Segmentation*
  - **What:** Reliable volumetric segmentation is critical for clinical diagnostics, yet foundation models such as MedSAM remain deterministic and lack calibrated uncertainty under distribution shift. Existing conformal prediction methods offer statistical guarantees but are frequently applied in 2D and assume symmetric error distributions, so they do not capture the…
  - **Result:** On both benchmarks the 95% Clopper--Pearson interval for the observed coverage of CA-WCP contains the nominal 90% level for every semantic class, while interval width is reduced by 8--14% relative to symmetric weighted conformal prediction.
  - **Note:** class-aware asymmetric weighted CP for 3D segmentation feeding MLLM reports (Oct 2026; brain MRI).
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** We further encode the calibrated intervals into structured prompts for a multimodal large language model to produce uncertainty-conditioned radiology reports, linking distribution-shift-aware uncertainty quantification to interpretable clinical communication.
  - **Technical:** We propose Class-Aware Asymmetric Weighted Conformal Prediction (CA-WCP), which combines latent-space density-ratio weighting for covariate shift with directional quantiles for the lower and upper volume bounds, and scales each bound by a class-specific asymmetry factor derived from validation-set false-positive and…
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R556` · **[UNVERIFIED](https://arxiv.org/abs/2610.07570)** · Xiaoyang Wang et al., 6 Oct 2026 · arXiv 2610.07570 (Oct 2026)
  - *Unanimously Wrong: Certified Abstention from How Medical LLM Consensus Forms*
  - **What:** In clinical practice, agreement among independent experts is treated as evidence of reliability, and multi-round consensus has become a core mechanism of agentic medical question-answering systems. When such a system must decide whether to trust its own answer, the prevailing signal is again agreement, now among the sampled answers.
  - **Result:** On MedQA, 13.4% of unanimous votes are wrong, and no agreement-based signal can flag them. Process signals raise the discrimination of correct from incorrect consensus from chance to 0.696 AUROC.
  - **Note:** certified abstention from how medical LLM consensus forms (Oct 2026; text-only).
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R557` · **[`ProCredit`](https://arxiv.org/abs/2609.27532)** · Ming Ma et al., 23 Sep 2026 · arXiv 2609.27532 (Sep 2026)
  - *ProCredit: From Outcome Rewards to Progress Credit in Agentic Reinforcement Learning*
  - **What:** Long-horizon agentic tasks require an agent to modify an environment through a sequence of tool calls, with success determined by the final state. The standard recipe assigns a single outcome reward at the end and compares trajectories sampled for the same task.
  - **Result:** Starting from Qwen3.5 base models at three scales on AppWorld, ProCredit outperforms outcome-reward baselines and progress-based baselines in task completion rate at every scale on both test sets, exceeding the strongest outcome-reward baseline by 4.1 percentage points at 4B, and results in a second environment show…
  - **Note:** `GACA` (2609.12424), `MRTPO` (2610.21439), `SHARPO` (2610.00838).
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R558` · **[Rejection-sampling baseline](https://arxiv.org/abs/2609.18600)** · Gyungbae Park et al., 16 Sep 2026 · arXiv 2609.18600 (Sep 2026)
  - *Policy Targeting with Market Equilibrium*
  - **What:** This paper develops a framework for individualized treatment allocation when interventions shift equilibrium prices and generate spillovers across treated and untreated units. The planner chooses which units receive a subsidy while allowing equilibrium prices to adjust endogenously.
  - **Result:** Finally, we illustrate the framework in a coupon allocation problem calibrated with household expenditure data from the Philippines.
  - **Note:** The label is wrong: by its own abstract (above) this is an economics paper on policy targeting, not a
    rejection-sampling method, so it does not inform the notebook's `train_rft` (found 2026-12-15).
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R559` · **[SFT-or-RL-tools](https://arxiv.org/abs/2609.17848)** · Laskar et al., REALM Workshop at EMNLP 2026 (arXiv comment; Semantic Scholar), 2026 · arXiv 2609.17848 (Sep 2026)
  - *SFT or RL for Tool-Calling Agents? A Controlled Study Across Data, Method, and Scale*
  - **What:** Compares LoRA SFT, GRPO and SFT→GRPO on six Qwen3 models (0.6B–32B), trained on three function-calling datasets (xLAM, ToolACE, Glaive) and their mix, then tested in distribution and across datasets. LoRA SFT is the strongest method in distribution, best in 15 of 18 settings.
  - **Result:** Exact match on the xLAM test split after training on xLAM, SFT / GRPO / SFT→GRPO (Table 2): Qwen3-0.6B 85.6 / 79.2 / 81.1 (zero-shot 66.0); Qwen3-4B 88.0 / 83.3 / 84.2 (zero-shot 76.6).
  - **Watch:** SFT→GRPO split the data in half (SFT on one half, GRPO on the other), which handicaps it. The tasks are generic function calling, not clinical advice.
  - **Setup:** We evaluate supervised fine-tuning (SFT) with LoRA, reinforcement learning (RL) via Group Relative Policy Optimization (GRPO), and SFT followed by GRPO across six Qwen3 models from 0.6B to 32B parameters, covering both in-distribution performance and cross-dataset transfer.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R560` · **[`ProCredit`](https://arxiv.org/abs/2609.12424)** · Taoran Liang et al., 11 Sep 2026 · arXiv 2609.12424 (Sep 2026)
  - *Granularity-Adaptive Credit Assignment for Long-Horizon LLM Agent Reinforcement Learning*
  - **What:** Long-horizon language-model agents trained with reinforcement learning oftenreceive sparse outcome rewards that do not reveal which decisions along a tra-jectory deserve credit. Episode-level advantages provide coarse trajectory-widecredit, while step-level comparisons offer finer resolution with context-dependentestimation noise.
  - **Result:** Across ALFWorld and WebShop with 1.5B and 7B backbones, GACAachieves the highest reported mean success rates among the compared methods,while introducing negligible additional computation.
  - **Note:** `MRTPO` (2610.21439), `SHARPO` (2610.00838).
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Technical:** We propose Granularity-Adaptive Credit Assignment (GACA),a critic-free method that adaptively mixes episode- and step-level credit for eachdecision during policy optimization.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R561` · **[STRIVE](https://arxiv.org/abs/2608.24237)** · 2026 · arXiv 2608.24237 (Aug 2026)
  - **What:** Decomposes longitudinal reporting into specialised agents (diagnosis, attribute estimation, temporal comparison, language generation) with integrated verification; models progression as ordered states so a missed change and a direction reversal are not scored equally.
  - **Result:** Removing the Validation Agent reduces CE-F1 from 0.620 to 0.615, LCC-C from 0.394 to 0.338, and LCC-F from 0.283 to 0.233, demonstrating its role in recovering findings and change states omitted during report generation. *(table checked, 2026-12-14)*
  - **Watch:** multi-agent cost; no conformal or calibrated component.
  - **Setup:** On Longitudinal-MIMIC, STRIVE attains the best clinical efficacy among recent methods and more than doubles Longitudinal Change Concordance (LCC), a measure of temporal agreement with the reference report, over the strongest baseline.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R562` · **[Per-organ bound-aware RCPS/CRC](https://arxiv.org/abs/2608.18193)** · arXiv 2608.18193 (Aug 2026)
  - **What:** Per-organ recall thresholds with betting bounds, then an audit of transfer to another site.
  - **Result:** In-distribution control holds (mean FNR 0.028, ≤α in ≥95% of 20 splits); after transfer, 7 of 12 organs exceed α=0.10 while the global risk still looks fine.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R563` · **[Multi-agent AI system for radiology report structuring and quality assurance with independent radiologist eval](https://arxiv.org/abs/2608.18072)** · Iryna Hartsock et al., 18 Aug 2026 · arXiv 2608.18072 (Aug 2026)
  - *Multi-Agent AI System for Radiology Report Structuring and Quality Assurance with Independent Radiologist Evaluation*
  - **What:** Purpose: To develop and evaluate a locally deployed multi-agent AI system for radiology report structuring and quality assurance. Materials and Methods: This retrospective study included 638 radiology reports from CT examinations of the chest, abdomen, and pelvis dictated by 15 board-certified radiologists in 2023 and 2024.
  - **Result:** In the radiologist evaluation, both reviewers agreed that 31 (69%) were correctly restructured, 2 reports (4%) were incorrectly restructured, and disagreed on the remaining 12 reports (27%).
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** The system flagged 90 (14.1%) reports, most commonly for section mismatches (80 reports, 12.5%).
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R564` · **[CliniCARE-Bench](https://arxiv.org/abs/2608.07796)** · Veronica Chatrath et al., 7 Aug 2026 · arXiv 2608.07796 (Aug 2026)
  - *CliniCARE-Bench: Clinical Calibrated Audit of Medical Reasoning in EHR*
  - **What:** Large language models perform strongly on medical knowledge benchmarks, but reliable clinical deployment requires agents to conduct defensible investigations over heterogeneous, longitudinal records: determining what evidence is needed, retrieving and reconciling structured and free-text data, grounding conclusions in verifiable evidence, and deferring…
  - **Result:** Across 16 agentic systems, four-way accuracy spans 65.3-76.1%, but raw accuracy overstates investigation quality. Defect-free accuracy, which credits a verdict only when correct and free of prohibited shortcuts, is 4.8-14.8 points lower and reorders the leaderboard.
  - **Note:** opened the abstract. It asks for audit verdicts with calibrated abstention ("Lack of Data" vs "Medically Ambiguous") over 750 cases, not next-step orders.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** We introduce CliniCARE-Bench (Clinical Calibrated Audit of Medical Reasoning in EHR), a benchmark for retrospective clinical audit: 25 clinician-validated scenarios instantiated as 750 patient-specific cases over real-patient-derived MIMIC-IV data.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R565` · **[CARE-X: Towards Clinically Useful Radiology VLMs with Auxiliary…](https://arxiv.org/abs/2608.03890)** · Mercy Prasanna Ranjit et al., 4 Aug 2026 · arXiv 2608.03890 (Aug 2026)
  - *CARE-X: Towards Clinically Useful Radiology VLMs with Auxiliary Supervision, Reward-Aligned Learning, and Tool-Augmented Measurement*
  - **What:** A clinically useful chest X-ray system must go beyond fluent report generation: it should classify findings with tunable decision thresholds, localize them spatially, and derive the anatomical measurements upon which many diagnoses depend. Today's Vision-Language Models (VLMs) treat these as separate problems, if they address them at all, leaving a gap…
  - **Result:** The result is state-of-the-art performance on the majority of metrics across four report-generation benchmarks, 94.0% VQA accuracy on ReXVQA (+6.0 pp over the next-best baseline), and generative spatial decoding that reaches near parity with dedicated detection heads. Separately, to address measurement-dependent…
  - **Note:** . | All of them compare findings; none models the decision.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** Separately, to address measurement-dependent diagnoses, we couple Qwen3-VL-4B-Instruct with native tool-calling capabilities for invoking deterministic measurement tools, while retaining full visual access to the image.
  - **Technical:** We introduce CARE-X, a chest X-ray VLM that narrows this gap by unifying auxiliary discriminative supervision with reward-aligned generation.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R566` · **[SMOPD: Multi-Reward Reinforcement Learning via…](https://arxiv.org/abs/2608.03092)** · Wen Wang et al., 4 Aug 2026 · arXiv 2608.03092 (Aug 2026)
  - *SMOPD: Multi-Reward Reinforcement Learning via Specialize-and-Merge Online Policy Distillation*
  - **What:** We aim to improve model performance in multi-reward reinforcement learning training process. Existing Group reward-Decoupled Normalization Policy Optimization (GDPO) has mitigated the issue of reward signals masking one another during direct scalarization by normalizing each reward dimension separately before aggregation.
  - **Result:** Specifically, in some particular training tasks, the model may receive a dense reward that assigns fine-grained scores ranging from 0.1 to 1.0, together with a sparse reward that provides only binary feedback of either 0 or 1. Stage1-Specialize: SMOPD first employs reward-priority configurations to train multiple…
  - **Note:** `Self-Credit` (2610.28388),
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R567` · **[Citation false reliance](https://arxiv.org/abs/2608.00817)** · Chanda et al., preprint, 2026 · arXiv 2608.00817 (Aug 2026)
  - *Large language models improve physician accuracy but lead to false reliance*
  - **What:** Builds CORA, an agentic retrieval-augmented LLM that shows source links. A physician study then measures how those citations change reliance on correct and incorrect advice.
  - **Result:** 46 physicians → accuracy 70.8% unaided vs 82.6% with CORA. When advice was perceived as supported, adoption of correct advice rose from 34% to 76.9%.
  - **Watch:** The abstract page does not state the clinical domain, so it is not shown to be radiology. Preprint.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R568` · **[UNVERIFIED](https://arxiv.org/abs/2607.04430)** · Sijin Dong et al., 5 Jul 2026 · arXiv 2607.04430 (Jul 2026)
  - *Uncertainty-Aware Abstention in Large Language Models with Provable Alignment Guarantees*
  - **What:** Large language models (LLMs) are increasingly deployed in question answering (QA) systems, yet they may generate hallucinated or misaligned responses without reliable confidence estimates. Uncertainty quantification (UQ) offers a natural basis for selective answering, where a system answers only when its prediction is deemed reliable and abstains otherwise.
  - **Result:** However, existing uncertainty scores for LLMs are often heuristic: a threshold chosen on such scores does not, by itself, provide statistical guarantees on the error rate among accepted answers.
  - **Note:** uncertainty-aware abstention in LLMs with provable alignment guarantees (July 2026).
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R569` · **[Evidence-seeking RL](https://arxiv.org/abs/2607.02983)** · Hua et al., preprint, 2026 (v1, 3 Jul 2026) · arXiv 2607.02983 (Jul 2026)
  - *Reinforcement Learning for Evidence-Seeking Diagnostic Reasoning with Large Language Models*
  - **What:** Frames pathology diagnosis as iterative evidence seeking: the model proposes a differential and requests exams, and a retrieval-based simulator answers. The simulator, RAGES, holds more than 24,000 links between 1,629 diseases and 465 IHC markers, and DeepSeek-R1 writes its results.
  - **Watch:** Pathology (IHC) with Chinese training data, not imaging, and the simulator's plausibility is not evaluated directly. Final-diagnosis accuracy trails larger models.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*
- `R570` · **[Site-conditional federated CRC](https://arxiv.org/abs/2606.20115)** · arXiv 2606.20115 (Jun 2026)
  - **What:** Shows pooled CRC protects the average site, then shrinks per-site risk curves.
  - **Result:** Pooled CRC violates coverage at 40% of institutions, worst by 7.8 points; shrinkage gives 2/20 violations.
  - **Setup:** Leave-one-site-out sensitivity analysis identifies n0=19, achieving 2.7/20 violations at 2.0x stretch.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R571` · **[Learning from Own Solutions: Self-Conditioned Credit Assignment…](https://arxiv.org/abs/2606.18810)** · Yingyu Shan et al., 17 Jun 2026 · arXiv 2606.18810 (Jun 2026)
  - *Learning from Own Solutions: Self-Conditioned Credit Assignment for Reinforcement Learning with Verifiable Rewards*
  - **What:** Reinforcement learning with verifiable rewards (RLVR) has driven substantial progress in training LLMs for reasoning tasks, but representative methods such as GRPO assign uniform credit across all tokens, wasting gradient on routine tokens while under-crediting pivotal reasoning steps. Existing token-level credit assignment methods require resources beyond…
  - **Result:** Across five benchmarks spanning math, code, and agentic tasks, SC-GRPO consistently outperforms 8.1% over GRPO and 5.9% over DAPO with stronger OOD performance.
  - **Note:** `SMOPD` (2608.03092), `Self-Credit` (2610.28388),
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R572` · **[UNVERIFIED](https://arxiv.org/abs/2606.16667)** · Jian Xu et al., 15 Jun 2026 · arXiv 2606.16667 (Jun 2026)
  - *Look Again Before You Abstain:Budgeted Conformal Evidence Acquisition for Reliable Vision-Language Model*
  - **What:** Large vision-language models (LVLMs) hallucinate: they assert visual details that the image does not support. A principled remedy is selective prediction with a distribution-free guarantee-verify each claim and abstain when the claim is not grounded, so that the hallucination rate among asserted claims is provably bounded.
  - **Result:** We show, however, that this guarantee is bought at a brutal price: to keep the hallucination rate below $5%$ on a balanced object-existence benchmark, a state-of-the-art conformal filter must abstain on more than $80%$ of claims.
  - **Note:** Budgeted Conformal Evidence Acquisition for VLMs (v4 July 2026; general-domain object claims).
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 15: rebuilt from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R573` · **[Calibrated triage for medical VLMs](https://arxiv.org/abs/2606.15910)** · arXiv 2606.15910 (Jun 2026)
  - **What:** Split-conformal / Learn-then-Test certification of accepted-answer error for 5 medical VLMs, 9 confidence estimators.
  - **Result:** At a 20% error tolerance the best estimator "defers about a quarter of radiology cases under a distribution-free guarantee".
  - **Watch:** Built from the arXiv abstract on 2026-12-14; the paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** Estimators trained on natural images transfer poorly: the best pooled certificate covers 11.5% of SLAKE answers at a 20% error tolerance and nothing on PATH-VQA.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R574` · **[RadAgent](https://arxiv.org/abs/2604.15231)** · Roschewitz et al., preprint, 2026 · arXiv 2604.15231 (Apr 2026)
  - *A tool-using AI agent for stepwise interpretation of chest computed tomography*
  - **What:** A Qwen3-14B policy orchestrates ten chest-CT tools. The report generator CT-Chat is exposed as `report_generation()`, which takes a CT volume and a prompt and returns one free-text draft.
  - **Result:** CT-RATE test → macro-F1 +5.8 points (35.4% relative) and micro-F1 +5.1 points (18.6% relative) over CT-Chat (abstract). Robustness 83.7% vs 58.9% (Fig. 3 caption). Faithfulness 37.0% vs 0.0% (Fig. 3). External test on 3,632 RadChestCT scans.
  - **Watch:** Chest CT, not CXR, and 14B, above our ≤8B target, with no 24 GB measurement. There is no abstention, and clinician review is proposed in the Discussion but not evaluated.
  - **Setup:** To address this, we introduce RadAgent, a tool-using AI agent that generates CT reports through a stepwise and interpretable process.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R575` · **[ConfGuide](https://arxiv.org/abs/2604.14980)** · arXiv *, * v2, 2026 · arXiv 2604.14980 (Apr 2026)
  - *2604.14980*
  - **What:** Finetuning-free pipeline: an ML model produces multi-label pathology predictions, CRC selects a prediction set with a capped false-negative rate, then a VLM generates arguments for and against each alternative decision, grounded in the risk-controlled set, for a physician to decide.
  - **Watch:** preliminary; the guidance quality is not quantitatively benchmarked in the excerpt read.
  - **Technical:** We demonstrate our approach on a real-world multi-label medical diagnosis task.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
  - *No number in the abstract (checked 2026-12-14).*
- `R576` · **[SCoRE](https://arxiv.org/abs/2603.24704)** · Bai et al., preprint, 2026 · arXiv 2603.24704 (Mar 2026)
  - *Conformal Selective Prediction with General Risk Control*
  - **What:** Selective prediction (trust or abstain) for any trained model and any bounded, continuous, user-defined risk. It builds e-values from exchangeable calibration data and passes them to multiple-testing procedures, giving finite-sample control of risk among the cases the system trusts.
  - **Result:** CXR reports on MIMIC-CXR from G1's ViT–GPT2 model (App. D.2) → risk = #type-I + ½·#type-II CheXbert label mismatches (type-I = a mismatch where the reference label is positive), reward = 4·#non-ambiguous matches + #other matches (§7.3);
  - **Watch:** Preprint, and its CXR results appear only as curves. Its reference labels still come from CheXbert, so G2's proxy problem applies.
  - **Technical:** We propose Selective Conformal Risk control with E-values (SCoRE), a new framework for deriving such decisions for any trained model and any user-defined, bounded and continuously-valued risk.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R577` · **[MARL-Rad](https://arxiv.org/abs/2603.16876)** · Baba et al., v1 17 Feb 2026 · arXiv 2603.16876 (Mar 2026)
  - *Multi-Modal Multi-Agent Reinforcement Learning for Radiology Report …*
  - **What:** Decomposes chest X-ray interpretation into region-specific agents plus a global integrating agent and trains the whole agentic system on-policy with clinically verifiable rewards — the argument being that hand-designed agentic workflows ("post-hoc agentization") are never optimised for their roles.
  - **Result:** Experiments on the MIMIC-CXR and IU X-ray datasets show that MARL-Rad consistently improves clinical efficacy metrics such as RadGraph, CheXbert, and GREEN scores, achieving state-of-the-art clinical efficacy performance.
  - **Cost:** several agents; cost grows with agent count, not reported per-agent.
  - **Watch:** abstract-only; agent count and per-agent reward are not visible from the abstract, so the cost comparison must wait for the PDF.
  - **Technical:** We propose MARL-Rad, a multi-modal multi-agent reinforcement learning framework for radiology report generation that trains the entire agentic system on policy within its deployed radiology workflow.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R578` · **[FDR-controlled medical extraction](https://arxiv.org/abs/2603.00924)** · arXiv 2603.00924 (Mar 2026)
  - **What:** Risk-controlling prediction sets calibrate per-category acceptance thresholds so FDR among accepted outputs is bounded.
  - **Result:** At α=0.10 on RadGraph/MIMIC-CXR: Llama-4-Maverick rejects 19.6%, GPT-4.1 rejects 59.3%; at α=0.05 both reject 100%.
  - **Setup:** Second, we extract radiological entities from MIMIC-CXR reports using the RadGraph schema with GPT-4.1 and Llama-4-Maverick, evaluated against physician annotations (entity F1: 0.81 to 0.84).
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R579` · **[CXReasonAgent](https://arxiv.org/abs/2602.23276)** · Hyungyung Lee et al., 26 Feb 2026 · arXiv 2602.23276 (Feb 2026)
  - *CXReasonAgent: Evidence-Grounded Diagnostic Reasoning Agent for Chest X-rays*
  - **What:** Chest X-ray plays a central role in thoracic diagnosis, and its interpretation inherently requires multi-step, evidence-grounded reasoning. However, large vision-language models (LVLMs) often generate plausible responses that are not faithfully grounded in diagnostic evidence and provide limited visual evidence for verification, while also requiring costly…
  - **Result:** To evaluate these capabilities, we introduce CXReasonDail, a multi-turn dialogue benchmark with 1,946 dialogues across 12 diagnostic tasks, and show that CXReasonAgent produces more faithfully grounded responses than LVLMs.
  - **Note:** tool-grounded CXR dialogue agent with a benchmark of 1,946 dialogues across 12 tasks. The abstract page names no tools or backbone, there is no code (demo only), and it gives no next-step advice.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 15: rebuilt from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R580` · **[Compress the Easy, Explore the Hard: Difficulty-Aware Entropy…](https://arxiv.org/abs/2602.22642)** · Qin-Wen Luo et al., 26 Feb 2026 · arXiv 2602.22642 (Feb 2026)
  - *Compress the Easy, Explore the Hard: Difficulty-Aware Entropy Regularization for Efficient LLM Reasoning*
  - **What:** Chain-of-Thought (CoT) has substantially empowered Large Language Models (LLMs) to tackle complex reasoning tasks, yet the verbose nature of explicit reasoning steps incurs prohibitive inference latency and computational costs, limiting real-world deployment. While existing compression methods - ranging from self-training to Reinforcement Learning (RL) with…
  - **Result:** Although CEEH is not the top performer on some R1-Distill-Qwen2.5-1.5B benchmarks, it consistently reduces response length while preserving accuracy across model scales. *(table checked, 2026-12-14)*
  - **Note:** `SPO` (2505.23564), `TEMPO` (2509.18314), `OPRL` (2509.19199), `FSPO`
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R581` · **[TEA-CXA](https://arxiv.org/abs/2602.21517)** · Zheang Huai et al., 25 Feb 2026 · arXiv 2602.21517 (Feb 2026)
  - *Which Tool Response Should I Trust? Tool-Expertise-Aware Chest X-ray Agent with Multimodal Agentic Learning*
  - **What:** AI agents with tool-use capabilities show promise for integrating the domain expertise of various tools. In the medical field, however, tools are usually AI models that are inherently error-prone and can produce contradictory responses.
  - **Note:** learns which tool to trust when tool outputs conflict, the weakness MedRAX states. The abstract gives no numbers or base model, and code is not yet released.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R582` · **[CONRep](https://arxiv.org/abs/2602.03910)** · Elyassirad et al., Journal of Imaging Informatics in Medicine, 2026 (published 2026-08-10) · arXiv 2602.03910 (Feb 2026)
  - *Uncertainty-Aware Vision-Language Report Drafting Using Conformal Prediction*
  - **What:** Label- and sentence-level conformal calibration of CXR reports into certain / uncertain / highly-uncertain strata.
  - **Result:** Certain strata have significantly higher per-finding AUROC and agreement (P<0.001).
  - **Watch:** It reports group differences (P-values), not a controlled error rate among the "certain" outputs. Only the abstract was read.
  - **Setup:** We propose CONRep, a model-agnostic framework that integrates conformal prediction (CP) to provide statistically grounded uncertainty quantification for VLM-generated radiology reports.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R583` · **[MedAbstain](https://arxiv.org/abs/2601.12471)** · Sravanthi Machcha et al., 18 Jan 2026 · arXiv 2601.12471 (Jan 2026)
  - *Knowing When to Abstain: Medical LLMs Under Clinical Uncertainty*
  - **What:** Current evaluation of large language models (LLMs) overwhelmingly prioritizes accuracy; however, in real-world and safety-critical applications, the ability to abstain when uncertain is equally vital for trustworthy deployment. We introduce MedAbstain, a unified benchmark and evaluation protocol for abstention in medical multiple-choice question answering…
  - **Note:** opened the abstract. It covers abstention in medical multiple-choice QA; LLMs often fail to abstain, and explicit abstain options help.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R584` · **[UNVERIFIED](https://arxiv.org/abs/2601.00908)** · Chorok Lee et al., 1 Jan 2026 · arXiv 2601.00908 (Jan 2026)
  - *Diagnosing Conformal Prediction Failures Under Distribution Shift: A COVID-19 Case Study*
  - **What:** Conformal prediction provides distribution-free coverage guarantees, but these degrade under distribution shift - and practitioners lack tools to anticipate which deployed models will fail before observing test data. We propose SHapley Additive exPlanations (SHAP) concentration - the fraction of feature importance concentrated in the top feature - as a…
  - **Result:** Feature-importance concentration is strongly associated with failure severity across 16 multiclass tasks in 9 domains, while standard distributional shift detectors detect shift uniformly across tasks but cannot distinguish catastrophic from robust outcomes.
  - **Note:** diagnosing CP failures under distribution shift, a COVID-19 case study (tabular data).
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** The diagnostic identifies concentrated-dependence failures characteristic of gradient-boosted models but does not detect global-sensitivity failures observed in neural networks.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R585` · **[Park et al.](https://arxiv.org/abs/2512.05537)** · Namu Park et al., 5 Dec 2025 · arXiv 2512.05537 (Dec 2025)
  - *Automated Identification of Incidentalomas Requiring Follow-Up: A Multi-Anatomy Evaluation of LLM-Based and Supervised Approaches*
  - **What:** Objective: To evaluate large language models (LLMs) against supervised baselines for fine-grained, lesion-level detection of incidentalomas requiring follow-up, addressing the limitations of current document-level classification systems. Methods: We utilized a dataset of 400 annotated radiology reports containing 1,623 verified lesion findings.
  - **Result:** We compared three supervised transformer-based encoders (BioClinicalModernBERT, ModernBERT, Clinical Longformer) against four generative LLM configurations (Llama 3.1-8B, GPT-4o, GPT-OSS-20b). Performance was evaluated using class-specific F1-scores.
  - **Note:** lesion-level, 400 reports and 1,623 lesions; anatomy-aware GPT-OSS-20b macro-F1 0.79 vs inter-annotator agreement 0.76, and a majority-vote ensemble reaches 0.90. Small dataset, and the abstract page does not name the anatomies or guidelines.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** Results: The anatomy-informed GPT-OSS-20b model achieved the highest performance, yielding an incidentaloma-positive macro-F1 of 0.79.
  - **Technical:** We introduced a novel inference strategy using lesion-tagged inputs and anatomy-aware prompting to ground model reasoning.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R586` · **[Park et al.](https://arxiv.org/abs/2511.11867)** · Namu Park et al., 14 Nov 2025 · arXiv 2511.11867 (Nov 2025)
  - *Identifying Imaging Follow-Up in Radiology Reports: A Comparative Analysis of Traditional ML and LLM Approaches*
  - **What:** Large language models (LLMs) have shown considerable promise in clinical natural language processing, yet few domain-specific datasets exist to rigorously evaluate their performance on radiology tasks. In this work, we introduce an annotated corpus of 6,393 radiology reports from 586 patients, each labeled for follow-up imaging status, to support the…
  - **Result:** Performance was assessed using precision, recall, and F1 scores with 95% confidence intervals estimated via non-parametric bootstrapping.
  - **Note:** 6,393 reports; GPT-4o F1 0.832, GPT-OSS-20B 0.828, inter-annotator F1 0.846. It overlaps H5, and the data source and release are not stated.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** A refined prompt for GPT-OSS-20B further improved reasoning accuracy.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R587` · **[DiagGym / DiagAgent](https://arxiv.org/abs/2510.24654)** · Qiu et al., preprint, 2025 (v2, 10 Feb 2026) · arXiv 2510.24654 (Oct 2025)
  - *Evolving Interactive Diagnostic Agents in a Virtual Clinical Environment*
  - **What:** DiagGym is a world model trained on 114,239 MIMIC-IV patient EHRs. Given the patient profile, earlier exam records and a new exam query, it writes that exam's result as free text.
  - **Result:** The benchmark comprises 2.2K physician-validated cases sourced from 4 distinct distributions, alongside 3.3K physician-written rubrics for granular process-oriented evaluation. (iv) Extensive evaluations demonstrate DiagAgent's superior performance across both in-domain and out-of-domain (OOD) settings. DiagAgent…
  - **Watch:** The F1 reward imitates recorded practice in an ED/ICU-heavy cohort (the authors flag this bias). The authors call the simulator "a text-based probabilistic model rather than a clearly verified …
  - **Technical:** Unlike instruction-tuned models trained on static data, our method acquires diagnostic strategies through dynamic exploration and outcome-based feedback, mapping evolving patient states to the next optimal examination and subsequent diagnosis.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R588` · **[ACR-AC GRPO](https://arxiv.org/abs/2510.05194)** · Tziakouri et al., preprint, 2025 · arXiv 2510.05194 (Oct 2025)
  - *Reinforcement Learning for Clinical Reasoning: Aligning LLMs with ACR Imaging Appropriateness Criteria*
  - **What:** Parses the ACR "Narrative and Rating" documents for 30 conditions into about 1,800 (clinical variant, imaging procedure) items. Each item carries the ACR label: Usually Appropriate, May Be Appropriate or Usually Not Appropriate.
  - **Result:** Our lightweight 8B model, MedReason-Embed, improves macro F1 by 18% over baseline, shows stronger reasoning alignment, and outperforms both larger and alternatively trained models, showing that reasoning-based supervision enables efficient, trustworthy clinical AI.
  - **Setup:** Medical imaging has revolutionized diagnosis, yet unnecessary procedures are rising, exposing patients to radiation and stress, limiting equitable access, and straining healthcare systems.
  - **Technical:** Leveraging advances in LLM reasoning, we introduce a Reasoning Agent trained with Reinforcement Learning (RL), specifically Group Relative Policy Optimization (GRPO), to replicate expert clinical reasoning from the ACR Criteria.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R589` · **[ACR-AC multi-agent RAG](https://arxiv.org/abs/2510.04969)** · Pambudi & Menolascina et al. · arXiv 2510.04969 (Oct 2025)
  - *Bridging Clinical Narratives and ACR Appropriateness Guidelines: A Multi-Agent RAG System for Medical Imaging Decisions*
  - **What:** A ColBERT retriever, fine-tuned on 8,840 synthetic scenario–recommendation pairs, retrieves candidate ACR Appropriateness Criteria. LLM agents (GPT-4.1, MedGemma) then select and synthesize the imaging recommendation.
  - **Result:** Test set → retriever recall@10 = 93.9%, exact-match accuracy = 81%, F1 = 0.879, +67 points absolute accuracy over standalone GPT-4.1 (abstract).
  - **Watch:** Synthetic scenarios, and a preprint. ACR AC maps clinical presentations to imaging orders, not CXR findings to follow-up.
  - **Technical:** Our system leverages a novel, domain-adapted dense retrieval model, ColBERT, fine-tuned on a synthetically generated dataset of 8,840 clinical scenario-recommendation pairs to achieve highly accurate information retrieval from the ACR-AC knowledge base.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R590` · **[Doctor-R1](https://arxiv.org/abs/2510.04284)** · Yunghwei Lai et al., 5 Oct 2025 · arXiv 2510.04284 (Oct 2025)
  - *Doctor-R1: Mastering Clinical Inquiry with Experiential Agentic Reinforcement Learning*
  - **What:** The professionalism of a human doctor in outpatient service depends on two core abilities: the ability to make accurate medical decisions and the medical consultation skill to conduct strategic, empathetic patient inquiry. Existing Large Language Models (LLMs) have achieved remarkable accuracy on medical decision-making benchmarks.
  - **Result:** To address this gap, we propose Doctor-R1, an AI doctor agent trained to master both of the capabilities by ask high-yield questions and conduct strategic multi-turn inquiry to guide decision-making.
  - **Note:** UNVERIFIED. It covers clinical inquiry dialogue.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - **Technical:** Our framework introduces three key components: a multi-agent interactive environment, a two-tiered reward architecture that separately optimizes clinical decision-making and communicative inquiry skills, and an experience repository to ground policy learning in high-quality prior trajectories.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R591` · **[Exploiting Tree Structure for Credit Assignment in RL Training of LLMs](https://arxiv.org/abs/2509.18314)** · Hieu Tran et al., 22 Sep 2025 · arXiv 2509.18314 (Sep 2025)
  - *Exploiting Tree Structure for Credit Assignment in RL Training of LLMs*
  - **What:** Reinforcement learning improves LLM reasoning, yet sparse delayed reward over long sequences makes token-level credit assignment the key bottleneck. We study the verifiable-reward setting, where the final answer is checkable and multiple responses can be drawn per prompt.
  - **Result:** On Qwen3-1.7B/4B, TEMPO outperforms PPO and GRPO on in-distribution (MATH, MedQA) and out-of-distribution (GSM-HARD, AMC23, MedMCQA, MMLU-Medical) benchmarks, and reaches higher validation accuracy with roughly the same wall-clock time.
  - **Note:** `OPRL` (2509.19199), `FSPO`
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R592` · **[Liu](https://arxiv.org/abs/2508.11345)** · Shuqi Liu et al., 15 Aug 2025 · arXiv 2508.11345 (Aug 2025)
  - *Conformal Prediction Meets Long-tail Classification*
  - **What:** Conformal Prediction (CP) is a popular method for uncertainty quantification that converts a pretrained model's point prediction into a prediction set, with the set size reflecting the model's confidence. Although existing CP methods are guaranteed to achieve marginal coverage, they often exhibit imbalanced coverage across classes under long-tail label…
  - **Result:** With TOPK as base score on ImageNet LT (rho = 0.6), the CovGap-HT of STANDARD-TOPK is 8.83%, and TACP-TOPK cuts it to 1.02% with only a small rise in AvgSize, from 23.15 to 25.63. *(table checked, 2026-12-14)*
  - **Note:** narrows the head–tail coverage gap. Single-label; G7 covers the same ground with stronger baselines and tables.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Technical:** The proposed framework can be combined with various non-conformity scores, and experiments on multiple long-tail benchmark datasets demonstrate the effectiveness of our methods.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R593` · **[Long-tailed CP](https://arxiv.org/abs/2507.06867)** · Ding et al., ICLR (venue per Semantic Scholar; probably ICLR 2026 given v3 of 2026-02-26, … · arXiv 2507.06867 (Jul 2025)
  - *Conformal Prediction for Long-Tailed Classification*
  - **What:** For very long-tailed label sets, it proposes (i) a prevalence-adjusted softmax (PAS) score that optimizes macro-coverage (average class-conditional coverage), and (ii) Interp-Q, which linearly interpolates between the marginal and classwise thresholds.
  - **Result:** Pl@ntNet-300K, softmax, α = 0.1 → FracBelow50% / MacroCov / avg set size (Table 3): standard 0.389 / 0.525 / 1.57; classwise 0.000 / 0.976 / 780.00; clustered 0.398 / 0.513 / 1.57; standard + PAS 0.167 / 0.755 / 2.57; Interp-Q (τ = 0.99) 0.151 / 0.785 / 3.95.
  - **Watch:** Single-label, with 1,081 to 8,142 classes. Macro-coverage is an average, not a worst-class guarantee.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R594` · **[Just Enough Thinking: Efficient Reasoning with Adaptive Length…](https://arxiv.org/abs/2506.05256)** · Violet Xiang et al., 5 Jun 2025 · arXiv 2506.05256 (Jun 2025)
  - *Just Enough Thinking: Efficient Reasoning with Adaptive Length Penalties Reinforcement Learning*
  - **What:** Large reasoning models (LRMs) achieve higher performance on challenging reasoning tasks by generating more tokens at inference time, but this verbosity often wastes computation on easy problems. Existing solutions, including supervised finetuning on shorter traces, user-controlled budgets, or RL with uniform penalties, either require data curation, manual…
  - **Result:** Posttraining DeepScaleR-1.5B with ALP cuts average token usage by 50% without significantly dropping performance.
  - **Note:** `CEEH` (2602.22642), `SPO` (2505.23564), `TEMPO` (2509.18314), `OPRL` (2509.19199), `FSPO`
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Technical:** We introduce Adaptive Length Penalty (ALP), a reinforcement learning objective tailoring generation length to per-prompt solve rate.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R595` · **[MedAgentGym](https://arxiv.org/abs/2506.04405)** · Ran Xu et al., 4 Jun 2025 · arXiv 2506.04405 (Jun 2025)
  - *MedAgentGym: A Scalable Agentic Training Environment for Code-Centric Reasoning in Biomedical Data Science*
  - **What:** We introduce MedAgentGym, a scalable and interactive training environment designed to enhance coding-based biomedical reasoning capabilities in large language model (LLM) agents. MedAgentGym comprises 72,413 task instances across 129 categories derived from 12 authentic real-world biomedical scenarios.
  - **Result:** Extensive benchmarking of 29 LLMs reveals substantial performance disparities in biomedical data science between commercial and open-source LLMs. Leveraging efficient multi-threaded and multi-turn trajectory sampling in MedAgentGym, Med-Copilot achieves performance gains of +43.02% and +45.28% from offline and online…
  - **Note:** UNVERIFIED. It is a generic environment for code-based EHR reasoning.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 15: rebuilt from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R596` · **[SLM-agents](https://arxiv.org/abs/2506.02153)** · Belcak et al. (NVIDIA Research), preprint (position paper), 2025 · arXiv 2506.02153 (Jun 2025)
  - *Small Language Models are the Future of Agentic AI*
  - **What:** Argues that small LMs are capable enough, better suited and cheaper for the narrow, repetitive calls that make up agentic systems. It recommends mixed systems (small model by default, large model when open conversation is needed) and gives an algorithm for converting LLM agents to small models.
  - **Result:** This Mamba-attention hybrid-head SLM gives the best instruction accuracy and 3.5 times more token throughput than transformer models of similar size. *(paper text, 2026-12-14; number not found in a table)*
  - **Watch:** It is a position paper. The replaceable-query shares are the authors' estimates, not measured outcomes, and the cost ratio is a general claim.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R597` · **[Segment Policy Optimization: Effective Segment-Level Credit…](https://arxiv.org/abs/2505.23564)** · Yiran Guo et al., 29 May 2025 · arXiv 2505.23564 (May 2025)
  - *Segment Policy Optimization: Effective Segment-Level Credit Assignment in RL for Large Language Models*
  - **What:** Enhancing the reasoning capabilities of large language models effectively using reinforcement learning (RL) remains a crucial challenge. Existing approaches primarily adopt two contrasting advantage estimation granularities: token-level methods (e.g., PPO) aim to provide fine-grained advantage signals but suffer from inaccurate estimation due to…
  - **Result:** SPO features three components with novel strategies: (1) flexible segment partition; (2) accurate segment advantage estimation; and (3) policy optimization using segment advantages, including a novel probability-mask strategy.
  - **Note:** `TEMPO` (2509.18314), `OPRL` (2509.19199), `FSPO`
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R598` · **[Risk-sensitive CP for catheters](https://arxiv.org/abs/2505.22496)** · arXiv 2505.22496 (May 2025)
  - **What:** Multi-task CXR model with split CP and a stricter α for critical device findings.
  - **Result:** 90.68% overall coverage, 99.29% for critical conditions, zero high-risk mispredictions; 9.24% empty (abstain) sets.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R599` · **[DoctorAgent-RL](https://arxiv.org/abs/2505.19630)** · Yichun Feng et al., 26 May 2025 · arXiv 2505.19630 (May 2025)
  - *Real-World Doctor Agent with Proactive Consultation through Multi-Agent Reinforcement Learning*
  - **What:** Large language models (LLMs) struggle in real-world clinical consultations. Single-turn consultation systems require patients to describe all symptoms at once, which often leads to unclear complaints and vague diagnoses.
  - **Result:** DoctorAgent-RL outperformed frontier models and achieved a 70% exact diagnostic match rate, confirming its potential as a collaborative tool.
  - **Note:** seen in search results only, UNVERIFIED. It learns doctor–patient questioning dialogue, not the steps after imaging.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** To support this high-fidelity simulation of the real diagnostic process, we constructed MTMedDialog, a novel English multi-turn medical consultation dataset designed for dynamic, interactive training.To validate its real-world effectiveness, rigorous evaluations including blinded human assessments and trials with real patients…
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R600` · **[ReXGradient-160K | B Q4 | https](https://arxiv.org/abs/2505.00228)** · Xiaoman Zhang et al., 1 May 2025 · arXiv 2505.00228 (May 2025)
  - *ReXGradient-160K: A Large-Scale Publicly Available Dataset of Chest Radiographs with Free-text Reports*
  - **What:** We present ReXGradient-160K, representing the largest publicly available chest X-ray dataset to date in terms of the number of patients. This dataset contains 160,000 chest X-ray studies with paired radiological reports from 109,487 unique patients across 3 U.S. health systems (79 medical sites).
  - **Result:** The dataset is divided into training (140,000 studies), validation (10,000 studies), and public test (10,000 studies) sets, with an additional private test set (10,000 studies) reserved for model evaluation on the ReXrank benchmark.
  - **Note:** Training data and private test
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** This comprehensive dataset includes multiple images per study and detailed radiology reports, making it particularly valuable for the development and evaluation of AI systems for medical imaging and automated report generation models.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R601` · **[ToolRL](https://arxiv.org/abs/2504.13958)** · Qian et al., preprint, 2025 · arXiv 2504.13958 (Apr 2025)
  - *Reward is All Tool Learning Needs*
  - **What:** A systematic study of reward design for RL tool use. Models are trained with GRPO straight from the instruct checkpoint, with no SFT ("cold start").
  - **Result:** BFCL V3 overall → Qwen2.5-7B raw 41.97 / SFT-4K 36.53 / GRPO 58.38; Qwen2.5-3B 33.04 → 52.98; Qwen2.5-1.5B 19.41 → 46.20 (Table 1). API-Bank → Qwen2.5-7B 62.48 → 64.66 (Table 2). Bamboogle → Qwen2.5-7B 69.6 → 72.0 (Table 3).
  - **Watch:** Uses general function-calling benchmarks with no medical tools. Runs used 2× 80 GB GPUs, so a 24 GB setup would need LoRA or quantization, which the paper does not test.
  - **Setup:** Yet, reward design for tool use presents unique challenges: multiple tools may be invoked with diverse parameters, and coarse-grained reward signals, such as answer matching, fail to offer the finegrained feedback required for effective learning.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R602` · **[ClinicalGPT-R1](https://arxiv.org/abs/2504.09421)** · Wuyang Lan et al., 13 Apr 2025 · arXiv 2504.09421 (Apr 2025)
  - *ClinicalGPT-R1: Pushing reasoning capability of generalist disease diagnosis with large language model*
  - **What:** Recent advances in reasoning with large language models (LLMs)has shown remarkable reasoning capabilities in domains such as mathematics and coding, yet their application to clinical diagnosis remains underexplored. Here, we introduce ClinicalGPT-R1, a reasoning enhanced generalist large language model for disease diagnosis.
  - **Result:** Trained on a dataset of 20,000 real-world clinical records, ClinicalGPT-R1 leverages diverse training strategies to enhance diagnostic reasoning. Experimental results demonstrate that ClinicalGPT-R1 outperforms GPT-4o in Chinese diagnostic tasks and achieves comparable performance to GPT-4 in English settings.
  - **Note:** UNVERIFIED. It does diagnosis reasoning with no next-step actions.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 15: rebuilt from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R603` · **[Search-R1](https://arxiv.org/abs/2503.09516)** · Bowen Jin et al., 12 Mar 2025 · arXiv 2503.09516 (Mar 2025)
  - *Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning*
  - **What:** Efficiently acquiring external knowledge and up-to-date information is essential for effective reasoning and text generation in large language models (LLMs). Prompting advanced LLMs with reasoning capabilities to use search engines during inference is often suboptimal, as the LLM might not fully possess the capability on how to interact optimally with the…
  - **Result:** This paper introduces Search-R1, an extension of reinforcement learning (RL) for reasoning frameworks where the LLM learns to autonomously generate (multiple) search queries during step-by-step reasoning with real-time retrieval.
  - **Note:** RL for search-engine calls, with +41% (Qwen2.5-7B) and +20% (Qwen2.5-3B) relative gains over RAG baselines on 7 QA sets. It trains a single search tool; ToolRL (H6) covers multi-tool calls and reports compute.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** Experiments on seven question-answering datasets show that Search-R1 improves performance by 41% (Qwen2.5-7B) and 20% (Qwen2.5-3B) over various RAG baselines under the same setting.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R604` · **[ConfLVLM](https://arxiv.org/abs/2502.20560)** · Li et al., EMNLP 2025 (venue per Semantic Scholar) · arXiv 2502.20560 (Feb 2025)
  - *Towards Statistical Factuality Guarantee for Large Vision-Language Models*
  - **What:** Treats each claim in an LVLM output as a hypothesis, scores it with a cheap heuristic uncertainty measure, and filters claims with a conformal hypothesis-testing threshold, so the hallucination risk of the returned claims is controlled at a user-chosen level. Works with any black-box LVLM and any score.
  - **Result:** General domain (not radiology): LLaVA-1.5 scene descriptions → claim error rate falls from 87.8% to 10.0%, while filtering catches erroneous claims at a 95.3% true-positive rate (abstract). Radiology: 500 MIMIC-CXR images from distinct patients;
  - **Watch:** The guarantee is marginal over claims, so claims about rare findings can still be wrong more often. For shift it suggests OOD detection or recalibration, not a guarantee (App. C).
  - **Technical:** In this paper, we introduce a framework to address this challenge, ConfLVLM, which is grounded on conformal prediction to achieve finite-sample distribution-free statistical guarantees on the factuality of LVLM output.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R605` · **[UNVERIFIED](https://arxiv.org/abs/2502.06884)** · Sina Tayebati et al., 8 Feb 2025 · arXiv 2502.06884 (Feb 2025)
  - *Learning Conformal Abstention Policies for Adaptive Risk Management in Large Language and Vision-Language Models*
  - **What:** Large Language and Vision-Language Models (LLMs/VLMs) are increasingly used in safety-critical applications, yet their opaque decision-making complicates risk assessment and reliability. Uncertainty quantification (UQ) helps assess prediction confidence and enables abstention when uncertainty is high.
  - **Result:** Extensive evaluations across diverse LLM/VLM benchmarks show our method outperforms Least Ambiguous Classifiers (LAC) and Adaptive Prediction Sets (APS), improving accuracy by up to 3.2%, boosting AUROC for hallucination detection by 22.19%, enhancing uncertainty-guided selective generation (AUARC) by 21.17%, and…
  - **Note:** learned conformal abstention policies (RL-tuned thresholds; general QA and VLM).
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R606` · **[MedRAX](https://arxiv.org/abs/2502.02673)** · Fallahpour et al., ICML 2025 (venue stated in the official repo README; · arXiv 2502.02673 (Feb 2025)
  - *Medical Reasoning Agent for Chest X-ray*
  - **What:** MedRAX is a training-free ReAct agent built on LangChain/LangGraph. Its reference LLM is GPT-4o with vision, but any LLM can be plugged in.
  - **Result:** ChestAgentBench → overall accuracy: MedRAX 63.1, Llama-3.2-90B 57.9, GPT-4o 56.4, CheXagent 39.5, LLaVA-Med 28.7 (Table 1). CheXbench → MedRAX 68.1, CheXagent 64.7, GPT-4o 63.5 (Table 2).
  - **Watch:** The authors list two open problems: conflicts between tool outputs, and no uncertainty quantification. The benchmark is multiple choice, generated by GPT-4o, and has no next-step-advice items.
- `R607` · **[SCUQ-RRG](https://arxiv.org/abs/2412.04606)** · Wang et al., NAACL 2025, Findings track (venue per Semantic Scholar; · arXiv 2412.04606 (Dec 2024)
  - *Semantic Consistency-Based Uncertainty Quantification for Factuality in Radiology Report Generation*
  - **What:** A plug-and-play, black-box method. It samples several reports, measures their semantic consistency, and outputs uncertainty at report level and sentence level, without access to logits or model internals.
  - **Result:** MIMIC-CXR, Radialog model → factuality scores improve by 10% when the 20% most uncertain reports are rejected; sentence-level uncertainty flags the lowest-precision sentence with 82.9% success (abstract).
  - **Watch:** Not conformal, so it gives no guarantee. Cost grows with the number of samples per study.
  - **Setup:** While recent advancements have improved the quality and coherence of generated reports, ensuring their factual correctness remains a critical challenge.
  - **Technical:** Unlike existing approaches, our method does not require modifications to the underlying model or access to its inner state, such as output token logits, thus serving as a plug-and-play module that can be seamlessly integrated with state-of-the-art models.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R608` · **[conformal risk control for report generation | RadFlag](https://arxiv.org/abs/2411.00299)** · Serena Zhang et al., 1 Nov 2024 · arXiv 2411.00299 (Nov 2024)
  - *RadFlag: A Black-Box Hallucination Detection Method for Medical Vision Language Models*
  - **What:** Generating accurate radiology reports from medical images is a clinically important but challenging task. While current Vision Language Models (VLMs) show promise, they are prone to generating hallucinations, potentially compromising patient care.
  - **Note:** CONRep (2602.03910), SCoRE (2603.24704), a clinical evaluation of conformal prediction (2611.10288): all bound sentences or findings | claim 3
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** We first sample multiple reports at varying temperatures and then use a Large Language Model (LLM) to identify claims that are not consistently supported across samples, indicating that the model has low confidence in those claims.
  - **Technical:** Our method uses a sampling-based flagging technique to find hallucinatory generations that should be removed.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R609` · **[Cherian](https://arxiv.org/abs/2406.09714)** · John J. Cherian et al., 14 Jun 2024 · arXiv 2406.09714 (Jun 2024)
  - *Large language model validity via enhanced conformal prediction methods*
  - **What:** We develop new conformal inference methods for obtaining validity guarantees on the output of large language models (LLMs). Prior work in conformal language modeling identifies a subset of the text that satisfies a high-probability guarantee of correctness.
  - **Result:** First, we generalize the conditional conformal procedure of Gibbs et al. (2023) in order to adaptively issue weaker guarantees when they are required to preserve the utility of the output.
  - **Note:** conditional (group-wise) and level-adaptive claim filtering, the literature's route to per-finding conditional guarantees on report claims. Text-only; dropped to stay within nine papers; experiments not inspected.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R610` · **[Five more papers are UNVERIFIED](https://arxiv.org/abs/2406.07212)** · Joshua Strong et al., 11 Jun 2024 · arXiv 2406.07212 (Jun 2024)
  - *Trustworthy and Practical AI for Healthcare: A Guided Deferral System with Large Language Models*
  - **What:** Large language models (LLMs) offer a valuable technology for various applications in healthcare. However, their tendency to hallucinate and the existing reliance on proprietary systems pose challenges in environments concerning critical decision-making and strict data privacy regulations, such as healthcare, where the trust in such systems is paramount.
  - **Note:** EATS, scaling tool-use experience for medical reasoning agents (arXiv:2611.33897); agentic RL with credit assignment for medical visual reasoning (arXiv:2611.33777); MARL-Rad (arXiv:2603.16876). The November 2026 items deserve a follow-up check.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run. The paper was not read in full, so its scope and its data are unchecked here.
  - **Setup:** This paper presents a novel HAIC guided deferral system that can simultaneously parse medical reports for disorder classification, and defer uncertain predictions with intelligent guidance to humans.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R611` · **[UNVERIFIED](https://arxiv.org/abs/2406.06818)** · Yuanjie Shi et al., 10 Jun 2024 · arXiv 2406.06818 (Jun 2024)
  - *Conformal Prediction for Class-wise Coverage via Augmented Label Rank Calibration*
  - **What:** Conformal prediction (CP) is an emerging uncertainty quantification framework that allows us to construct a prediction set to cover the true label with a pre-specified marginal or conditional probability. Although the valid coverage guarantee has been extensively studied for classification problems, CP often produces large prediction sets which may not be…
  - **Result:** This paper proposes the Rank Calibrated Class-conditional CP (RC3P) algorithm to reduce the prediction set sizes to achieve class-conditional coverage, where the valid coverage holds for each class. In contrast to the standard class-conditional CP (CCP) method that uniformly thresholds the class-wise conformity score…
  - **Note:** RC3P class-wise coverage. G7's results text says it fails for classes with few calibration examples.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 15: rebuilt from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R612` · **[Offline-RL reexamination](https://arxiv.org/abs/2405.18556)** · Luo et al., ICML 2024 (PMLR 235:33432–33465) · arXiv 2405.18556 (May 2024)
  - *Position: Reinforcement Learning in Dynamic Treatment Regimes Needs Critical Reexamination*
  - **What:** A position paper on the offline-RL treatment-policy line that began with the AI Clinician (cited here only as a cautionary origin). It names three problems:
  - **Result:** Sepsis → "more than 17,000 evaluation experiments". RL results "can significantly vary with changes in evaluation metrics", and RL "can be surpassed by random baselines subjected to policy evaluation methods and reward design" (abstract; tables not read).
  - **Watch:** Sepsis treatment, not imaging follow-up. It shows that evaluation is fragile; it does not show a specific harm to patients.
  - **Setup:** Additionally, we discussed potential enhancements toward more reliable development of RL-based dynamic treatment regimes and invited further discussion within the community.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R613` · **[Conformal Alignment](https://arxiv.org/abs/2405.10301)** · Gui et al., NeurIPS 2024 · arXiv 2405.10301 (May 2024)
  - *Knowing When to Trust Foundation Models with Guarantees*
  - **What:** Treats "should this generated report be trusted?" as conformal selection, applied in §5 to deciding which generated CXR reports can be trusted for medical decisions. An alignment predictor is trained on part of a reference set (outputs whose true alignment is known);
  - **Result:** Through applications to question answering and radiology report generation, we demonstrate that our method is able to accurately identify units with trustworthy outputs via lightweight training over a moderate amount of reference data.
  - **Watch:** The guarantee is marginal (an average over approved reports), not per finding. The alignment label is CheXbert agreement, which G2 shows does not track radiologist judgment.
  - **Setup:** For instance, in radiology report generation, reports generated by a vision-language model must align with human evaluations before their use in medical decision-making.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R614` · **[Yadkori et al.](https://arxiv.org/abs/2405.01563)** · Yasin Abbasi Yadkori et al., 4 Apr 2024 · arXiv 2405.01563 (May 2024)
  - *Mitigating LLM Hallucinations via Conformal Abstention*
  - **What:** We develop a principled procedure for determining when a large language model (LLM) should abstain from responding (e.g., by saying "I don't know") in a general domain, instead of resorting to possibly "hallucinating" a non-sensical or incorrect answer. Building on earlier approaches that use self-consistency as a more reliable measure of model confidence…
  - **Result:** Experimentally, our resulting conformal abstention method reliably bounds the hallucination rate on various closed-book, open-domain generative question answering datasets, while also maintaining a significantly less conservative abstention rate on a dataset with long responses (Temporal Sequences) compared to baselines using…
  - **Note:** self-consistency plus conformal abstention bounds the hallucination rate. QA only; G1 and G3 cover the abstention gate with CXR experiments.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R615` · **[MDAgents](https://arxiv.org/abs/2404.15155)** · Kim et al., NeurIPS 2024 (Oral, stated in the official repo README), 2024 · arXiv 2404.15155 (Apr 2024)
  - *An Adaptive Collaboration of LLMs for Medical Decision-Making*
  - **What:** Rates each medical query's complexity, then assigns either a solo LLM or a multi-agent team with moderator review and external medical knowledge. The LLM's complexity ratings are compared with physicians'.
  - **Result:** 10 benchmarks (the repo lists MedQA, PubMedQA, Path-VQA and MIMIC-CXR among them) → best on 7 of 10, up to +4.2% (p < 0.05) over the previous best. Moderator review plus external knowledge → +11.8% average accuracy (abstract).
  - **Watch:** QA benchmarks run with API LLMs. There is no tool use and no evaluation of a report generator used as a tool.
  - **Setup:** Ablation studies reveal that MDAgents effectively determines medical complexity to optimize for efficiency and accuracy across diverse medical tasks.
  - *Round 17: setup and technical lines quoted from the arXiv abstract, 2026-12-14.*
- `R616` · **[Mohri & Hashimoto](https://arxiv.org/abs/2402.10978)** · Christopher Mohri et al., 15 Feb 2024 · arXiv 2402.10978 (Feb 2024)
  - *Language Models with Conformal Factuality Guarantees*
  - **What:** Guaranteeing the correctness and factuality of language model (LM) outputs is a major open problem. In this work, we propose conformal factuality, a framework that can ensure high probability correctness guarantees for LMs by connecting language modeling and conformal prediction.
  - **Result:** Evaluations of our approach on closed book QA (FActScore, NaturalQuestions) and reasoning tasks (MATH) show that our approach can provide 80-90% correctness guarantees while retaining the majority of the LM's original output.
  - **Note:** origin of conformal claim back-off; text-only. G6 carries the idea to images and radiology.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R617` · **[Quach et al.](https://arxiv.org/abs/2306.10193)** · Victor Quach et al., 16 Jun 2023 · arXiv 2306.10193 (Jun 2023)
  - *Conformal Language Modeling*
  - **What:** We propose a novel approach to conformal prediction for generative language models (LMs). Standard conformal prediction produces prediction sets -- in place of single predictions -- that have rigorous, statistical performance guarantees.
  - **Note:** venue from the arXiv comment; code github.com/Varal7/conformal-language-modeling): it has MIMIC-CXR experiments, but it returns a *set* of candidate reports, and G2 shows that on MIMIC-CXR it needs 9.59–9.91 of 10 reports or fails to calibrate.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R618` · **[Clustered CP](https://arxiv.org/abs/2306.09335)** · Ding et al., NeurIPS 2023 · arXiv 2306.09335 (Jun 2023)
  - *Class-Conditional Conformal Prediction with Many Classes*
  - **What:** Clusters classes whose conformal scores are distributed similarly and calibrates one threshold per cluster. It targets class-conditional coverage when each class has few calibration examples, sitting between standard (marginal) CP and classwise (Mondrian) CP.
  - **Result:** ImageNet, softmax score → CovGap / avg set size (Table 2): n_avg = 10 per class: standard 5.2 / 1.9, classwise 7.7 / 354.4, clustered 4.9 / 2.5; n_avg = 50: standard 5.3 / 1.9, classwise 3.4 / 5.1, clustered 3.1 / 2.6.
  - **Watch:** Single-label (softmax) setting. Cluster-level coverage is only approximately class-conditional, and classes with too few examples fall back to the standard threshold (G7 shows this failing in the …
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R619` · **[CRC](https://arxiv.org/abs/2208.02814)** · Angelopoulos et al., ICLR (venue per Semantic Scholar; · arXiv 2208.02814 (Aug 2022)
  - *Conformal Risk Control*
  - **What:** Generalizes split CP from coverage to the expected value of any monotone bounded loss, tight up to an O(1/n) factor. For multilabel classification it picks λ so that the set {k : f(x)_k ≥ 1 − λ} has expected false-negative rate ≤ α.
  - **Result:** Worked examples from computer vision and natural language processing demonstrate the usage of our algorithm to bound the false negative rate, graph distance, and token-level F1-score.
  - **Watch:** It controls the *average* FNR over images, which common findings dominate. On its own it gives no class-conditional or high-probability (PAC) guarantee, which is exactly the gap the author's …
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R620` · **[Lu et al.](https://arxiv.org/abs/2207.05796)** · Charles Lu et al., 12 Jul 2022 · arXiv 2207.05796 (Jul 2022)
  - *Estimating Test Performance for AI Medical Devices under Distribution Shift with Conformal Prediction*
  - **What:** Estimating the test performance of software AI-based medical devices under distribution shifts is crucial for evaluating the safety, efficiency, and usability prior to clinical deployment. Due to the nature of regulated medical device software and the difficulty in acquiring large amounts of labeled medical datasets, we consider the task of predicting the…
  - **Note:** pre-2023 and not the origin of a technique we would use.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 15: rebuilt from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R621` · **[Angelopoulos et al.](https://arxiv.org/abs/2110.01052)** · Anastasios N. Angelopoulos et al., 3 Oct 2021 · arXiv 2110.01052 (Oct 2021)
  - *Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control*
  - **What:** We introduce a framework for calibrating machine learning models so that their predictions satisfy explicit, finite-sample statistical guarantees. Our calibration algorithms work with any underlying model and (unknown) data-generating distribution and do not require model refitting.
  - **Result:** The framework addresses, among other examples, false discovery rate control in multi-label classification, intersection-over-union control in instance segmentation, and the simultaneous control of the type-1 error of outlier detection and confidence set coverage in classification or regression.
  - **Note:** 2021 origin of multi-risk calibration as multiple testing. Used in the table as the dependence-proof fix rather than as an entry.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Technical:** We use the framework to provide new calibration methods for several core machine learning tasks, with detailed worked examples in computer vision and tabular medical data.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R622` · **[Data-Driven Modeling of Geometry-Adaptive Steady Heat Transfer…](https://arxiv.org/abs/2101.03692)** · Jiang-Zhou Peng et al., 11 Jan 2021 · arXiv 2101.03692 (Jan 2021)
  - *Data-Driven Modeling of Geometry-Adaptive Steady Heat Transfer based on Convolutional Neural Networks: Heat Convection*
  - **What:** In this paper, based on neural networks, we develop a data-driven model for extremely fast prediction of steady-state heat convection of a hot object with arbitrary complex geometry in a two-dimensional space. According to the governing equations, the steady-state heat convection is dominated by convection and thermal diffusion terms, thus the distribution…
  - **Note:** Unrelated to v2 (heat transfer); its arXiv ID came from the unreliable reading list of 2026-12-14 (see the warning at the top). Not counted in section B.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*
  - *No number in the abstract (checked 2026-12-14).*

- `R623` · **[The visual lightcurve of comet C/1995 O1 (Hale-Bopp) from 1995-1999](https://arxiv.org/abs/2008.06761)** · M. Womack et al., 15 Aug 2020 · arXiv 2008.06761 (Aug 2020)
  - *The visual lightcurve of comet C/1995 O1 (Hale-Bopp) from 1995-1999*
  - **What:** The long-term brightness evolution of the great comet C/1995 O1 (Hale-Bopp) presented a remarkable opportunity to study the behavior of its coma over four years. We used approximately 2200 total visual magnitudes published in the International Comet Quarterly taken from 17 observers during the period of 1995 July - 1999 September to create a secular…
  - **Result:** To first order, the comet's lightcurve approximately follows a r$^{-4}$ response for both pre- and post-perihelion distances. Interestingly, the pre-perihelion data are better fit with a fifth-order polynomial with inflection points at 4.0, 2.6, 2.1 and 1.1 au.
  - **Note:** Unrelated to v2 (a comet's lightcurve); its arXiv ID came from the unreliable reading list of 2026-12-14 (see the warning at the top). Not counted in section B.
  - **Watch:** Abstract only: this line comes from the arXiv abstract, and no number was re-run.
  - **Setup:** Contrary to other reports, the lightcurve shows no evidence for the comet having been in outburst at discovery.
  - **Technical:** In order to account for observer differences, we present a novel algorithm to reduce scatter and increase precision in a lightcurve compiled from many sources.
  - *Round 17: content from the arXiv abstract on 2026-12-14; the paper was not read in full.*

- `R624` · **Bad ID: not a report paper** · no paper card
  - **What:** arXiv 1805.08680 is "A Parameter Estimation of Fractional Order Grey Model Based on Adaptive Dynamic Cat Swarm Algorithm" (Lin, May 2018). It has no link to radiology or report generation.
  - **Watch:** This ID came from the unreliable reading list of 2026-12-14 (see Warnings). The card that used to sit here held half of an unrelated sentence. Do not cite it.
  - **Use:** None. Keep the number so that no later card takes it.
  - *Round 13: checked against the arXiv API on 2026-12-14.*
  - *No abstract found for this card (arXiv and Crossref checked 2026-12-14), so no number was added.*
- `R625` · **Bad ID: not a report paper** · no paper card
  - **What:** arXiv 1904.10201 is "Graded rings of paramodular forms of levels 5 and 7" (Williams, Apr 2019). It has no link to radiology or report generation.
  - **Watch:** Same bad reading list as R624. The card used to hold a fragment of an unrelated sentence. Do not cite it.
  - **Use:** None. Keep the number so that no later card takes it.
  - *Round 13: checked against the arXiv API on 2026-12-14.*
  - *No abstract found for this card (arXiv and Crossref checked 2026-12-14), so no number was added.*
- `R626` · **[ACTOR](https://aclanthology.org/2026.emnlp-main.2402/)** · EMNLP 2026 main (`2026.emnlp-main.2402`).
  - **What:** Agentic CT reasoning where every intermediate state is a human-readable image matching PACS operations; builds ActiveCTR-Bench (7 tasks, 7,112 vision-verified items), synthesises 108K multi-turn trajectories, and trains a 7B model with SFT + GRPO.
  - **Result:** 73.2% closed-ended accuracy, 44.2 LLM-J. Tool images provide task-critical evidence; RL increases measurement intensity. A radiologist collaboration study found +11.0 LLM-J and −33% reading time. (Size/cost: 7B; 108K synthesised trajectories.)
  - **Watch:** CT, not radiography; the reading-time result is from a small study protocol.
- `R627` · **[CAP](https://proceedings.mlr.press/v304/)** · Tayebati et al., PMLR v304, Apr 2026.
  - *conformalized abstention policy*
  - **What:** Integrates CP with deep RL to learn a per-instance conformal risk level: the policy chooses point prediction, set prediction or full abstention, driven by downstream utility. Introduces Policy-Calibrated Coverage so the learned policy's empirical coverage reliably estimates true expected performance.
  - **Result:** Holds 90% target coverage; hallucination-detection AUROC +22.2%; uncertainty-guided selective-generation AUARC +21.2%; calibration error reduced >70%; extends to free-form generation by learning an optimal risk level per sub-claim.
  - **Watch:** the guarantee is conditional on the learned α — hence their Policy-Calibrated Coverage; any adaptation of our own must report it.
- `R628` · **Cost-aware conformal deferral** · Kwon & Kim, 16, 10016, Feb 2026
  - *Scientific Reports*
  - **What:** Selective prediction for clinical triage: calibrated probabilities, split CP, a Mondrian variant for group-conditional coverage, an importance-weighted variant for shift, and a single deferral threshold chosen to minimise expected clinical cost on held-out calibration data.
  - **Result:** Early sepsis prediction — error on retained cases reduced by 49.6% in-distribution and 46.7% out-of-distribution; 8,401 accesses, 25 citations. (Size/cost: CPU.)
  - **Watch:** single-label binary outcome, not 14 co-occurring findings.
  - *No public link found: searched by title on Crossref, 2026-12-14.*
- `R629` · **[FDA CDS guidance](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/clinical-decision-support-software)** · U.S. FDA, guidance, Jan 2026
  - *Clinical Decision Support Software: Guidance for Industry and Food and Drug Administration Staff*
  - **What:** Sets out the four criteria under which clinician-facing decision support is not a device under section 520(o)(1)(E). The first criterion is that the software must not acquire, process or analyse a medical image, and an x-ray counts as a medical image.
  - **Watch:** US, non-binding, and the empty result line is fixed here. An image-to-advice pipeline fails criterion 1 whatever it outputs, so the paper must not call v2 "non-device CDS".
  - **Use:** The wording of the limitations section; see also R630.
  - *Round 13: result line filled on 2026-12-14.*
  - *No abstract found for this card (arXiv and Crossref checked 2026-12-14), so no number was added.*
- `R630` · **[FDA CDS guidance, January 2026](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/clinical-decision-support-software)** · US FDA guidance on clinical decision support software, Jan 2026
  - **What:** Sets the criteria under which clinician-facing advice software is not a medical device. Software that analyses a medical image fails the first criterion "whatever it outputs"; the non-device examples start from a radiologist's findings.
  - **Watch:** US-only and non-binding; EU MDR Rule 11 classification is UNVERIFIED.
  - *No abstract found for this card (arXiv and Crossref checked 2026-12-14), so no number was added.*
- `R631` · **[Large-Scale Evaluation of Machine Learning Models in Identifying …](https://doi.org/10.1148/radiol.242167)** · Xiao et al., Radiology 317(2):e242167, 2025
  - *Large-Scale Evaluation of Machine Learning Models in Identifying Follow-Up Recommendations in Radiology Reports*
  - **What:** Compares 32 text classifiers, including LLaMA3 and GPT models, at detecting follow-up recommendations in the findings and impression sections. The data are 49,769 reports from 35,509 patients across multiple modalities, from one academic center.
  - **Result:** Internal test (10,045 reports): impression → AttBiLSTM F1 = 0.979 (95% CI 0.976–0.982); findings → hybrid Word2vec model F1 = 0.835. MIMIC-CXR (2,000 CXR reports) → GPT-4 with prefixed prompting F1 = 0.969 (0.961–0.977).
  - **Watch:** It measures whether a recommendation is present, not whether it follows the guideline. The abstract does not say whether the MIMIC-CXR labels are released (unconfirmed).
- `R632` · **Follow-up recommendation detection** · round-1 note H5.
  - **What:** Attention BiLSTM and GPT-4 baselines for detecting whether an impression contains a follow-up recommendation.
  - **Result:** BiLSTM F1 0.979 on impressions; GPT-4 0.969 on 2,000 MIMIC-CXR reports. (Size/cost: tiny (BiLSTM) to API.)
  - **Watch:** retrieval of the labels is unconfirmed.
  - *No link: this card records a round-1 note, not one paper.*
- `R633` · **Guideline retrieval over ACR Appropriateness Criteria** · round-1 note H7.
  - **What:** A fine-tuned ColBERT-style retriever over ACR Appropriateness Criteria, retrieve-then-select.
  - **Result:** recall@10 93.9%, exact-match clause selection 81%. (Size/cost: a small retriever.)
  - **Watch:** US guideline corpus; other health systems need their own.
  - *No link: this card records a round-1 note, not one paper.*
- `R634` · **[Hierarchical Reinforcement Learning with Augmented Step-Level …](https://aclanthology.org/2026.acl-long.318/)** · ACL 2026 long, aclanthology 2026.acl-long.318
  - **What:** Behaviour cloning on demonstrations, then step-level offline RL, with a local progress module so the policy conditions on single-step transitions rather than full history; high/low-level policies share a backbone with separate value networks.
  - **Result:** improves performance and generalisation on ScienceWorld and ALFWorld. (Size/cost: parameter-efficient two-stage pipeline.)
  - **Watch:** needs demonstrations; offline RL is prone to distribution shift on unseen findings.
- `R635` · **[HiPER](https://proceedings.mlr.press/v306/)** · PMLR v306, 2026
  - **What:** Jointly models high-level subgoal planning and low-level execution with Hierarchical Advantage Estimation (two-timescale policy gradient) and explicit subgoal-switch decisions.
  - **Result:** reduces variance relative to flat advantage estimation and improves long-horizon, sparse-reward learning on agent benchmarks. (Size/cost: one backbone, two advantage scales.)
  - **Watch:** agent benchmarks, not radiology; subgoal labelling is manual.
- `R636` · **[IntroConformal](https://aclanthology.org/2026.emnlp-main.2585/)** · EMNLP 2026 main (`2026.emnlp-main.2585`).
  - **What:** Training-free conformal factuality control for large VLMs using introspective signals — layer-wise semantic stability and a verification probability — with CRC on response-level non-factual risk, no external verifier.
  - **Result:** `S_prob` discriminates factual from non-factual better than CLIP-based verification and generation-time confidence, giving lower abstention at valid coverage. (Size/cost: one forward pass.)
  - **Watch:** response-level, not finding-level.
- `R637` · **[LA-CDM](https://arxiv.org/abs/2506.13474)** · ICLR 2026.
  - *language agents for clinical decision making*
  - **What:** Two agents sharing LLM weights — a hypothesis agent trained by SFT for accurate hypotheses and by RL for uncertainty awareness, and a decision agent trained by RL for decision-making. Proves that an optimal policy under their reward design produces perfectly calibrated confidence expressions.
  - **Watch:** no numbers captured; read the tables.
  - *The abstract states no number (checked 2026-12-14).*
- `R638` · **[MIMIC-CDM](https://doi.org/10.1038/s41591-024-03097-1)** · Hager et al., Nature Medicine, 2024
  - *Evaluation and mitigation of the limitations of large language models in clinical decision-making*
  - **What:** The dataset holds 2,400 real MIMIC-IV patients with appendicitis, cholecystitis, diverticulitis or pancreatitis. Each case holds:
  - **Watch:** Abdominal pathologies only, first lab values only, and the models tested date from 2024. The guideline-adherence numbers are in figures that were not read.
  - *The abstract states no number (checked 2026-12-14).*
- `R639` · **[MIMIC-IV-Note](https://physionet.org/content/mimic-iv-note/2.2/)** · Johnson et al., dataset (PhysioNet), v2.2, 2023
  - *MIMIC-IV-Note: Deidentified free-text clinical notes (radiology, radiology_detail), joined with MIMIC-IV hosp.poe*
  - **What:** Three tables together label "what was done next" after each MIMIC-CXR study: later imaging by exam name or CPT code, and Radiology or Consults orders placed after the study time.
  - **Result:** MIMIC-IV-Note → 2,321,355 radiology reports for 237,427 patients (PhysioNet page). MIMIC-CXR-DB → 146,333 of 377,095 radiographs (38.8%) fall inside an inpatient admission window (PhysioNet page, v1.0, 1 Oct 2026).
- `R640` · **[MMedAgent-RL](https://arxiv.org/abs/2506.00555)** · ICLR 2026.
  - **What:** RL framework for multi-agent medical collaboration that mimics a clinical triage-and-referral system: GP → specialist(s) → GP, with curriculum RL (easy → medium → hard) and entropy regulation, training a primary model to handle noisy or conflicting specialist input.
  - **Result:** Strong performance across multiple medical VQA datasets; format and accuracy rewards (0/0.5 and 0/1). (Size/cost: multi-agent; sizes not extracted.)
  - **Watch:** VQA, not generation; "specialists" are simulated agents, not clinicians.
- `R641` · **[Multi-agent AI system for radiology report structuring and quality …](https://doi.org/10.3389/fradi.2026.1961438)** · Frontiers in Radiology, 2026 · plus "A Multimodal Multi-agent Framework for Radiology …"
  - **What:** Locally deployed multi-agent system structuring reports into anatomical sections and flagging Findings↔Impression mismatches, gender–anatomy conflicts and undocumented critical findings; 638 CT reports from 15 radiologists.
  - **Result:** 22,270 sentences structured; 90 reports (14.1%) flagged, mostly section mismatches (12.5%); on a 45-report enriched subset both radiologists agreed 31 (69%) correctly restructured, 3 (7%) incorrect, 11 (24%) disagreed. (Size/cost: regex + local LLMs;
  - **Watch:** CT, and agreement of 69% is a warning about how noisy "report quality" labels are.
- `R642` · **[Philosophical Transactions of the Royal Society A](https://doi.org/10.1098/rsta.2026.0061)** · 384(2327), 20260061, Aug 2026
  - **What:** Surveys conformalised selection methods for LLMs, tabulates FDR-controlling methods, and works through selection, deferral and abstention with an example.
  - **Result:** Conformal Alignment EFDR 0.214 (mean over 2 LLMs × 2 datasets) and 0.234 on MIMIC-CXR, power 0.890 / 0.604; COIN-CP EFDR 0.224, power 0.844. (Size/cost: survey.)
  - **Watch:** a review; the underlying numbers come from the primary papers.
- `R643` · **[Qwen3.5-small](https://huggingface.co/Qwen/Qwen3.5-4B)** · Qwen Team et al.
  - *Qwen3.5: Towards Native Multimodal Agents (model release; 0.8B / 2B / 4B / 9B dense, 35B-A3B MoE)*
  - **What:** A unified vision-language model ("Causal Language Model with Vision Encoder", trained by early fusion on multimodal tokens). The card claims it beats Qwen3-VL.
  - **Result:** From the Qwen3.5-4B card's vision table (self-reported), as Qwen3.5-4B / Qwen3.5-9B / Qwen3-VL-30B-A3B:
  - **Watch:** All numbers are Qwen self-reports and probably in the default thinking mode (not stated per table). Without a technical report, architecture details come only from the card.
- `R644` · **[Scientific Reports](https://doi.org/10.1038/s41598-026-77203-3)** · Oct 2026
  - **What:** QLoRA-tuned small VLM, multi-view, findings section, rule-based entity evaluation.
  - **Result:** 1.99B loaded parameters, 38.1M trainable (1.91%); IU-Xray ROUGE-L 0.3527, METEOR 0.2744; 5.27 s per report on one GPU. Strongest F1 for normal descriptors; measurable agreement for effusion, pneumothorax and mediastinum.
  - **Watch:** its own evaluation is rule-based entity matching, not RadGraph or GREEN; the numbers are not comparable with ReXrank.
- `R645` · **[StratCP](https://doi.org/10.64898/2026.02.23.26346927)** · Moon et al.
  - **What:** Stratified conformal prediction that decides, per patient, whether a foundation-model prediction may directly guide care or the patient should be deferred, controlling FDR at a user-set level.
  - **Watch:** preprint; single-label disease status per patient, not multi-label findings.
  - *The abstract states no number (checked 2026-12-14).*

## Part 6. Added 2026-12-14: ten papers found after round 17

These ten were found by a fresh arXiv search on 2026-12-14, after round 17. Each card comes from the arXiv
abstract only; no paper was read in full.

- `R704` · **[One Order, One Vote](https://arxiv.org/abs/2612.09851)** · arXiv 2612.09851 (Dec 2026) · **in v2: E45**
  - **What:** Shows that GRPO divides each reward by the spread inside its training instance before every update, so every sample gets one vote whatever its size. Made exact in the Almgren-Chriss execution model, where cost, gradient and variance are available in closed form.
  - **Result:** In a noise-free benchmark where one schedule model serves every order, the exact GRPO limit costs the desk 5.0% more than its optimum.
  - **Watch:** A finance setting, not report writing. The lesson is the per-group reward normalisation, which was the open point in the old `rewards.mix`.
  - **Use:** Applied in commit a1e7c6a (the notebook's `mix`): batch-normalise, then skip the group-std division after a multi-term mix.
  - *Round 18: from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R705` · **[Gradient Eligibility Is Not Learning Utility](https://arxiv.org/abs/2612.09666)** · arXiv 2612.09666 (Dec 2026)
  - **What:** With group-relative advantages and binary rewards, only mixed groups carry a signal. Dynamic sampling then gives those queries more updates, so the task mix that trains the model drifts even when the data mix is fixed. Proposes "response demand", the median thinking length from a fixed probe model, to predict which queries persist.
  - **Result:** The abstract states no number.
  - **Watch:** Vision-language reasoning tasks (Qwen3-VL), not report generation. Its advice: log the mix of prompts that actually produce gradient.
  - *Round 18: from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R706` · **[Beyond Chance](https://arxiv.org/abs/2612.11064)** · arXiv 2612.11064 (Dec 2026)
  - **What:** A new measure of within-task forgetting in RLVR that allows for the sampling error of completions, plus a study of a KL penalty and of update noise as causes.
  - **Result:** It finds no forgetting while validation accuracy makes the first 90% of its gain, and most forgetting builds up after accuracy has plateaued. Holding the policy near its plateau weights cuts forgetting, but cuts further learning just as much.
  - **Watch:** Dr. GRPO with verl's default learning rate. Your runs use a different stack, so measure first.
  - **Use:** Supports early stopping and the reward/accuracy curves planned for E22 and E49.
  - *Round 18: from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R707` · **[Debugging Tools for Reward Misalignment](https://arxiv.org/abs/2612.11961)** · arXiv 2612.11961 (Dec 2026)
  - **What:** Discordance-based reward debuggers: given a candidate reward function and the environment code, they propose pairs where the reward prefers one option but the designer is assumed to prefer the other.
  - **Result:** In a survey of 38 RL practitioners, no LM tool was used for 63% of the tasks, yet for only 10% of tasks did they believe no better reward function existed.
  - **Watch:** It needs environment source code. A report generator is not an interactive environment, so adapt it to reward terms, not actions.
  - *Round 18: from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R708` · **[When the Gain Is in the Ruler](https://arxiv.org/abs/2612.16742)** · arXiv 2612.16742 (Dec 2026)
  - **What:** Four measurement failure modes found when a production post-training pipeline audited its own evaluation: scoring criteria, label attribution, observation window and reference labels.
  - **Result:** Relaxing strictness from L0 to L3 on 213 tool-calling items raises base-model hits from 127 to 168 (+32.3%) and reorders the top checkpoints; in a 340-step GRPO run, an unadjusted linear trend gives t = +2.91 over the first 200 steps but t = +0.15 over the full run.
  - **Watch:** An audit agent, not a medical model. The third point applies directly to any early-stop rule on a short RL run.
  - **Use:** Cite when answering reviewer concern C8 (significance tests and measurement).
  - *Round 18: from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R709` · **[The Resolution Blind Spot](https://arxiv.org/abs/2611.37140)** · arXiv 2611.37140 (Nov 2026)
  - **What:** An audit of a 7B QLoRA domain-adaptation pipeline on an 8 GB GPU, with synthetic data, 4-bit QLoRA and an LLM judge. Open-ended proxies and the judge hide forgetting that objective questions expose.
  - **Result:** All six chained r=8 adapters lose 2.43 to 3.75 percentage points against the base model (70.86% to 67.11–68.43%, exact McNemar p ≤ 0.039), and lose up to 14.9 points of format compliance, while the judge scores rise.
  - **Watch:** Chinese computer-science domain, not radiology. The transferable point is that a judge score alone cannot show forgetting.
  - **Use:** A reason to keep a held-out objective check beside the clinical metrics.
  - *Round 18: from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R710` · **[When Retrieval Hurts](https://arxiv.org/abs/2609.31733)** · arXiv 2609.31733 (Sep 2026)
  - **What:** Shows that retrieved prior reports are also a source of clinical error: a frozen LLaVA-1.5 generator with BioMedCLIP retrieval, 100+ MIMIC-CXR studies, and a hallucination rate that counts only findings traceable to the retrieved evidence.
  - **Result:** CheXbert clinical F1 doubles under relevant retrieval (0.201 to 0.402) and collapses to 0.043 under mismatched retrieval, a fifth of the image-only score; the retrieval-induced hallucination rate rises from 0.00 to 0.76 and 0.98.
  - **Watch:** One generator and one retriever. If v2 uses priors, add a mismatch control.
  - *Round 18: from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R711` · **[Rad-Linter](https://arxiv.org/abs/2611.26492)** · arXiv 2611.26492 (Nov 2026)
  - **What:** A pretrained image classifier scores nine pathologies, and a 1.5B language model fine-tuned with LoRA on 1,816 examples checks whether the report agrees with those scores. Tested on counterfactual quads from OpenI where either input alone allows only 50% accuracy.
  - **Result:** On 131 quads, 98.5% pair accuracy against 80.5% for a keyword-and-negation rule baseline.
  - **Watch:** Error detection, not generation; the label comes from automatic report labels and score thresholds, so it inherits their noise.
  - **Use:** A cheap critic design close to the value head in E24.
  - *Round 18: from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R712` · **[Double Dilemma](https://arxiv.org/abs/2605.22635)** · arXiv 2605.22635 (May 2026)
  - **What:** Explains why linear scalarisation of a multi-task report-generation loss fails, using a stochastic-differential-equation view: a drift-term deviation and a diffusion-term decay. Proposes CAME-Grad, a backbone-agnostic optimiser with conflict-averse direction rectification and magnitude-enhanced energy injection.
  - **Result:** The abstract states no number.
  - **Watch:** Multi-task training, not RL. Relevant only if a classification or grounding term is added beside the reward.
  - *Round 18: from the arXiv abstract on 2026-12-14; the paper was not read in full.*
- `R713` · **[ZIP-SR: 4-bit AdamW states](https://arxiv.org/abs/2610.12444)** · arXiv 2610.12444 (Oct 2026)
  - **What:** Redesigns 4-bit quantisation of AdamW's optimizer state in "preconditioner space": rounding is chosen in the coordinate the update actually uses, the second-moment codebook keeps zero, and rounding is stochastic.
  - **Result:** The abstract states no number.
  - **Watch:** Optimizer-state quantisation only; it does not shrink the model. Test it before trusting it on a T4 run.
  - **Use:** A candidate for the quantisation table in Part 4 if T4 memory is tight.
  - *Round 18: from the arXiv abstract on 2026-12-14; the paper was not read in full.*


## Part 7. Added 2026-12-15: on-policy distillation for E61

Found by web search on 2026-12-15, when distillation (E61) was added to the notebook. Each card comes from the
arXiv abstract or search-result snippets; no paper was read in full.

- `R714` · **[KDRL](https://arxiv.org/abs/2506.02208)** · Hongling Xu et al., 2 Jun 2025 · arXiv 2506.02208 (Jun 2025) · **in v2: E61**
  - *KDRL: Post-Training Reasoning LLMs via Unified Knowledge Distillation and Reinforcement Learning*
  - **What:** One objective for the student: a rule-based verifier's reward on its own rollouts (RL) plus a teacher's
    token-level supervision on the same rollouts (on-policy KD with a reverse-KL estimate), combined in one
    policy-gradient update. It also studies the KL approximation, a schedule for the KL weight, and reward-guided
    distillation.
  - **Result:** reported +5.7% over SFT, +2.6% over GRPO and +1.1% over the on-policy KD baseline (KD-RKL), with fewer
    reasoning tokens.
  - **Watch:** Maths reasoning with checkable answers, not report writing; the gains are averages over benchmarks.
  - **Use:** The notebook's `distill` variant is this recipe: task advantage + β · the per-token log-ratio
    (teacher − student) on the student's own samples. `distill_only` is its KD-RKL baseline.
  - *Added 2026-12-15 from a web search of the abstract; the paper was not read in full.*
- `R715` · **[Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)** · Qwen Team, 14 May 2025 · arXiv 2505.09388 (May 2025) · **in v2: E61, E9**
  - **What:** The Qwen3 dense (0.6B–32B) and MoE models. The lightweight ones are trained by strong-to-weak
    distillation: first off-policy, on teacher outputs; then on-policy, where the student samples and its logits are
    matched to a large teacher's (Qwen3-32B or 235B-A22B) by minimising KL.
  - **Result:** AIME'24, as quoted from this report in R063: RL 67.6% for 17,920 GPU-hours, on-policy distillation
    74.4% for 1,800 GPU-hours.
  - **Watch:** Large-scale general training with teachers 20–400× the student. Our teacher (1.7B) is 3× the student
    (0.6B) and sees only the same 2k reports, so it may be barely better: the `teacher_sft` row shows how much.
  - **Use:** Why teacher and student are both Qwen3: one tokenizer, so token-level distillation needs no vocabulary
    mapping (the notebook asserts it).
  - *Added 2026-12-15 from a web search of the report; not read in full.*
- `R716` · **[HDPO](https://arxiv.org/abs/2603.23871)** · Ken Ding (NVIDIA), 25 Mar 2026 · arXiv 2603.23871 (Mar 2026)
  - *HDPO: Hybrid Distillation Policy Optimization via Privileged Self-Distillation*
  - **What:** Adds privileged self-distillation to RL. On "cliff" prompts where every rollout fails, the same model
    acts as the teacher when given the ground-truth answer and as the student when given only the problem; correct
    privileged generations are kept and the teacher's token distribution is distilled into the student. Shared
    weights bound the teacher–student gap.
  - **Result:** Qwen2.5-Math-1.5B-Instruct on OpenMathInstruct-2: better pass@4 and pass@8 coverage with greedy
    accuracy kept. The percentages in the snippet were garbled: check the PDF before quoting any.
  - **Watch:** Maths with checkable answers. Abstract fragments only.
  - **Use:** A teacher-free form of E61 for v2: the writer shown the reference report teaches the writer shown only
    the image. Not in the notebook; the first candidate if the 1.7B teacher is no better than the student.
  - *Added 2026-12-15 from search-result fragments of the abstract.*
- `R717` · **[Weak-to-Strong On-Policy Distillation](https://arxiv.org/abs/2607.26246)** · arXiv 2607.26246 (Jul 2026)
  - **What:** Improves a strong student with no stronger teacher: a proxy teacher is built in logit space from a
    positive and a negative small model; their logit difference is added to the student's base model, and the
    student distils this proxy by per-token reverse KL on its own rollouts.
  - **Result:** Not in the snippet.
  - **Watch:** Abstract only, truncated in the mirror; authors not shown.
  - **Use:** If no larger radiology LM exists (as on MIMIC-scale models), a capability direction from two small models
    could stand in for the teacher. Not in the notebook.
  - *Added 2026-12-15 from a Hugging Face mirror of the abstract.*
- `R718` · **[OPRD](https://arxiv.org/abs/2609.08798)** · Youngrok Park, Sangmin Bae, …, Se-Young Yun (KAIST AI and others), NeurIPS 2026 · arXiv 2609.08798 (Sep 2026)
  - *Eliciting Weak-to-Strong Generalization with On-Policy Reverse Distillation*
  - **What:** Imitating a weak teacher imposes its ceiling. OPRD instead measures the teacher's policy shift from its
    own reference on the student's rollouts and amplifies the component of the student's verifier-driven policy
    gradient along that direction, which keeps the stationary points of policy optimisation.
  - **Result:** Higher performance with fewer student updates than RL and distillation baselines, in successive model
    transfer and multi-teacher settings (the abstract gives no figure).
  - **Watch:** Abstract only.
  - **Use:** A safer E61 when the teacher is weak: it only speeds up what the reward already wants. Candidate.
  - *Added 2026-12-15 from search-result summaries of the abstract.*
- `R719` · **[Prefix Teach, Suffix Fade](https://arxiv.org/abs/2605.13643)** · Kaiyuan Liu, Ziyuan Zhuang, Yang Bai, Bing Wang, Rongxiang Weng, Jieping Ye · arXiv 2605.13643 (May 2026)
  - *Prefix Teach, Suffix Fade: Local Teachability Collapse in Strong-to-Weak On-Policy Distillation*
  - **What:** Studies strong-to-weak on-policy distillation; per its title, the teacher's dense signal teaches on the
    prefix of a student rollout and fades later in it ("local teachability collapse").
  - **Result:** Not read: only the abstract's first sentence was found.
  - **Watch:** The finding is inferred from the title and is unconfirmed. Read before tuning E61.
  - **Use:** If E61 helps the first sentences of a report only, this is the first explanation to check.
  - *Added 2026-12-15 from a listing of the abstract's first sentence.*
- `R720` · **[On-Policy Distillation from Reasoning Prefixes](https://arxiv.org/abs/2602.15260)** · ACL Findings 2026 · arXiv 2602.15260 (Feb 2026)
  - *Fast and Effective On-Policy Distillation from Reasoning Prefixes*
  - **What:** Distils only on prefixes of the student's rollouts instead of the full outputs.
  - **Result:** Matches full on-policy distillation on long reasoning outputs with 2×–40× fewer training FLOPs
    (search snippet).
  - **Watch:** Long reasoning chains; our reports are about 40 words, so the saving would be small.
  - **Use:** If a larger teacher makes the teacher forward pass the bottleneck, distil the first sentences only.
  - *Added 2026-12-15 from a search snippet of the ACL Anthology listing.*

## Part 8. Added 2026-12-15: the papers behind E63, E78 and E79

R721–R725: arXiv abstract pages read on 2026-12-15 (each quote is from the abstract; no paper was read in full).
R726–R729: titles from search results only, kept so that they are read before anyone relies on them.

- `R721` · **[RLSD](https://arxiv.org/abs/2604.03128)** · Chenxu Yang et al., 3 Apr 2026 · arXiv 2604.03128 (Apr 2026) · **in v2: E63**
  - *Self-Distilled RLVR*
  - **What:** On-policy self-distillation (OPSD), with the same model as a privileged teacher, leaks information and
    trains unstably when used alone. RLSD uses self-distillation only for token-level update magnitudes, and the
    verifiable reward for the update's direction.
  - **Result:** No number in the abstract; it claims a "higher convergence ceiling and superior training stability".
  - **Watch:** Abstract only; the page says "Work in progress". Maths-style verifiable rewards, not report writing.
  - **Use:** The notebook's `privileged_weights`: the reward sets each report's sign, the writer given the true
    labels sets each token's share.
- `R722` · **[2-GRPO](https://arxiv.org/abs/2510.00977)** · Yihong Wu et al., 1 Oct 2025 · arXiv 2510.00977 (Oct 2025) · **in v2: E79**
  - *It Takes Two: Your GRPO Is Secretly DPO*
  - **What:** GRPO works through an implicit contrastive objective, a control variate that lowers variance, which
    makes it a relative of DPO; so a group of two rollouts can be enough.
  - **Result:** 2-GRPO "retains 97.6%" of 16-GRPO's performance with "12.5%" of the rollouts and "21%" of the training
    time.
  - **Watch:** Abstract only; reasoning benchmarks. With G = 2, a group whose two rewards tie gives no signal (E29).
  - **Use:** Variant `g2` (G = 2) against `dapo` (G = 4), with minutes in the cost table.
- `R723` · **[VCRL](https://arxiv.org/abs/2509.19803)** · Guochao Jiang et al., 24 Sep 2025 · arXiv 2509.19803 (Sep 2025) · **in v2: E78**
  - *VCRL: Variance-based Curriculum Reinforcement Learning for Large Language Models*
  - **What:** The variance of a group's rewards tracks how hard a sample is (moderately hard samples vary most);
    VCRL sets the difficulty of the training samples from that variance as training goes.
  - **Result:** No number in the abstract; it reports gains over RL baselines on "five mathematical benchmarks and two
    models".
  - **Watch:** Abstract only; maths with binary rewards, where variance and difficulty are tied more simply than for
    a clinical F1.
  - **Use:** `Sampler("variance")`, variant `vcrl`: each study drawn in proportion to its last group's reward spread.
- `R724` · **[Rethinking OPSD for thinking models](https://arxiv.org/abs/2607.05184)** · Simran Kaur et al., 6 Jul 2026 · arXiv 2607.05184 (Jul 2026) · **in v2: E63 (caveat)**
  - *Rethinking On-Policy Self-Distillation for Thinking Models*
  - **What:** An analysis, not a method: privileged-context OPSD on five Qwen3 and OLMo thinking models (AIME24,
    AIME25, HMMT25). The privileged context lowers fork rates and penalises reconsideration tokens.
  - **Result:** "a relative drop of up to 17%" in avg@16 accuracy; the drop grows with the context withheld from the
    student and with the rollout budget.
  - **Watch:** Abstract only. Long reasoning traces; v2's reports are about 40 words, and E63's teacher never sets
    the sign of a step.
  - **Use:** Why E63 keeps the reward in charge of direction, and why its log watches cut-off samples (E71).
- `R725` · **[One Symptom, Three Levers](https://arxiv.org/abs/2608.25936)** · Justin Robert, 26 Aug 2026 · arXiv 2608.25936 (Aug 2026)
  - *One Symptom, Three Levers: A Critical Review of On-Policy Self-Distillation*
  - **What:** A review that treats OPSD's "collapse" (narrowing reasoning paths) as one symptom of three levers: token
    weighting, the nature of the privileged information, and the teacher's dynamics with guidance decay.
  - **Result:** No number in the abstract; the authors "report no new experiments".
  - **Watch:** Abstract only; mathematical reasoning only.
  - **Use:** E63 sets the first lever (token weighting, clipped) and fixes the second (true labels, not reports).
- `R726` · **[PreSO](https://arxiv.org/abs/2610.14001)** · arXiv 2610.14001 (Oct 2026)
  - *PreSO: Privileged Representation Isolation for On-Policy Self-Distillation*
  - **What:** From a search summary: matches the student's hidden states to the privileged teacher's.
  - **Result:** Not read.
  - **Watch:** Title and a search snippet only; unconfirmed.
- `R727` · **[Self-practice for agents](https://arxiv.org/abs/2609.29051)** · arXiv 2609.29051 (Sep 2026)
  - *From Self-Distillation to Self-Practice: Privileged Information for Multi-Turn Agents*
  - **What:** Title only: privileged information for multi-turn agents.
  - **Result:** Not read.
  - **Watch:** Title only; unconfirmed.
- `R728` · **[First-principles derivation of GRPO](https://arxiv.org/abs/2606.16733)** · arXiv 2606.16733 (Jun 2026)
  - *A First-Principles Derivation of LLM Policy Optimization: From Expected Reward to GRPO and Its Structural Extensions*
  - **What:** From a search summary: a survey-style derivation of GRPO and its extensions from the expected reward.
  - **Result:** Not read.
  - **Watch:** Title and a search snippet only; unconfirmed.
- `R729` · **[Beyond Scalar Scores](https://arxiv.org/abs/2606.18797)** · arXiv 2606.18797 (Jun 2026)
  - *Beyond Scalar Scores: Exploring LLM-based Metrics for Clinical Significance Evaluation in Radiology Reports*
  - **What:** Title only: LLM-based metrics of clinical significance for radiology reports.
  - **Result:** Not read.
  - **Watch:** Title only; read it before choosing E43's held-out judge.

## Part 9. Added 2026-12-23: entropy collapse in group RL, and RL report writers of 2026

R730–R736: from web search results only (titles, abstract snippets), 2026-12-23; no paper read in full. Read before
relying on a number.

- `R730` · **[UCPO](https://arxiv.org/abs/2605.00365)** · Lochab, Li, Zhang (Purdue), May 2026 · arXiv 2605.00365 · **in v2: E80**
  - *Uniform-Correct Policy Optimization: Breaking RLVR's Indifference to Diversity*
  - **What:** GRPO's objective is indifferent to how mass spreads over correct answers, so one answer takes over; UCPO
    keeps GRPO's total advantage but moves it toward under-represented correct answers. Says global entropy bonuses
    raise entropy only by putting mass on wrong tokens. Code: github.com/AnamikaLochab/UCPO.
  - **Use:** `ucpo_advantages`, with "correct" read as "above the group mean" (our rewards are continuous).
- `R731` · **[ModeBench, mode replay](https://arxiv.org/abs/2610.11064)** · Oct 2026 · arXiv 2610.11064
  - *Measuring and Mitigating Solution Mode Collapse in RLVR*: one verified exemplar kept per mode and rehearsed
    equally. Deferred: needs a notion of "mode" for reports (e.g. CheXbert label sets).
- `R732` · **[ROAM-GRPO](https://arxiv.org/abs/2611.25926)** · Nov 2026 · arXiv 2611.25926: well-solved prompts routed to
  off-mode self-distillation. Deferred (reasoning-level diversity).
- `R733` · **[ProGRPO](https://arxiv.org/abs/2602.05281)** · Feb 2026 · arXiv 2602.05281: low-probability token length
  normalisation and confidence-aware advantage reweighting against entropy collapse; close to R730, not built.
- `R734` · **[Weak-model guidance](https://arxiv.org/abs/2608.27420)** · Aug 2026 · arXiv 2608.27420: weak-model prefixes keep
  diversity in RLVR; pass@k gains grow with k. Not built.
- `R735` · **[RadoGen](https://arxiv.org/abs/2612.32074)** · Dec 2026 · arXiv 2612.32074: negated RadCliQ-v1 as an SCST reward;
  reports reward hacking (reward up while phrases repeat and a device is dropped; CheXbert and RadGraph fall).
  A warning for single learned rewards; v2's guard and mixed rewards are its answer.
- `R736` · Positive-advantage reweighting, [ACL Findings 2026](https://aclanthology.org/2026.findings-acl.1266.pdf): tokens with
  positive advantages drive entropy collapse. With R177 (NSR) behind **E81**.

Checked against v2's own logs (X47): no group is ever silent (`kept` 1.0 every step: rewards are continuous), so the
fallbacks for all-equal groups (OraPO's oracle step, E29's refill, E31) would never fire; entropy falls 1.28 ->
0.35-0.64 over 150 steps in every variant, which R730-R736 target.

