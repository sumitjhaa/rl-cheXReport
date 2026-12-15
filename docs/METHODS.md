# Methods and maths behind RL-ACRGNet v2

Every method v2 uses, tests, or competes with, with its maths, its settings, its result, and where it enters v2.
One home per fact: the short paper cards are in [LITERATURE.md](LITERATURE.md), the plan and the status of each
enhancement (E-numbers) in [OBJECTIVE.md](OBJECTIVE.md), and the terms in [GLOSSARY.md](GLOSSARY.md) (§6, §8).
v1's own maths is in [papers/3-rl-acrgnet.md](../papers/3-rl-acrgnet.md) §5.

**How sure each formula is.** Each block carries one tag:

| Tag | Meaning |
|---|---|
| **code** | What v2 runs. The file and function are named. Read from the code on 2026-12-14. |
| **paper** | Copied from the paper's own text (arXiv HTML, read 2026-12-14), rewritten in this file's notation. |
| **paper, unverified** | From a machine summary of a part of the paper that was not read word for word. Check the PDF before quoting it. |
| **standard** | The textbook form, from the original paper named. |

> **Found while writing this file (2026-12-14): v2's code departs from the cited paper in four places.**
> One matters. With the GRPO-family objectives, DARA reward mixing has no effect in any group where only one
> reward term varies (§5.5). The other three change the scale or the estimator, not the ranking. All four are
> listed in §12.

## Contents
0. [Notation](#0-notation)
1. [Report writing as reinforcement learning](#1-report-writing-as-reinforcement-learning)
2. [The policy-gradient objectives (E23, E30, E32, E21)](#2-the-policy-gradient-objectives-e23-e30-e32-e21)
3. [Critics and value heads (E24, E25)](#3-critics-and-value-heads-e24-e25)
4. [Credit inside a report (E26, E27)](#4-credit-inside-a-report-e26-e27)
5. [Rewards (E13–E22, E31)](#5-rewards-e13e22-e31)
6. [Which samples to train on (E29, E41)](#6-which-samples-to-train-on-e29-e41)
7. [Decoding and selection (E34–E38)](#7-decoding-and-selection-e34e38)
8. [Cheaper rivals to RL (E33)](#8-cheaper-rivals-to-rl-e33)
9. [Findings first (E12)](#9-findings-first-e12)
10. [Metrics and statistics (E42–E47)](#10-metrics-and-statistics-e42e47)
11. [Round 11: new papers, 2026-12-14](#11-round-11-new-papers-2026-12-14)
12. [Where v2's code departs from the papers](#12-where-v2s-code-departs-from-the-papers)

---

## 0. Notation
```text
x          one study: the RAD-DINO features of its frontal and lateral images, plus the prompt
y          a report, as tokens y_1 … y_T;   y* is the radiologist's report
π_θ        the writer (the policy), with weights θ
π_old      the weights that sampled the batch;   π_ref the supervised (SFT) model
G          reports sampled per study, the group;   v2 default 8    (config GROUP)
B          studies per RL step;                     v2 default 16   (config B_STUDIES)
r_i        reward of report i in a group;   mean(r), std(r) are taken over the group
A_i        advantage of report i;   A_{i,t} the advantage given to its token t
ρ_{i,t}    π_θ(y_{i,t} | x, y_{i,<t}) / π_old(y_{i,t} | x, y_{i,<t}), the importance ratio
|y_i|      length of report i in tokens;   L_max = 96, v2's generation cap (config MAX_NEW)
sg(·)      stop-gradient;   σ(·) the logistic function;   𝟙[·] is 1 when true, else 0
```

## 1. Report writing as reinforcement learning
- **The setup.**
  - The state is the image plus the words written so far.
  - An action is the next token, and the episode ends at end-of-text.
  - The reward arrives once, for the whole report.
  - v1 uses the same framing (papers/3-rl-acrgnet.md §5).
- **The objective and its gradient** (standard: the policy-gradient theorem, REINFORCE):
```text
J(θ)  = E_{x ~ data, y ~ π_θ(·|x)} [ r(x, y) ]
∇J(θ) = E [ (r(x, y) − b(x)) · Σ_t ∇ log π_θ(y_t | x, y_<t) ]
```
- **The baseline b(x).**
  - b(x) may be any quantity that does not depend on the sampled report y.
  - It leaves the gradient unbiased, and the closer it is to E[r | x], the lower the gradient's variance.
  - Most of §2 and §3 is about choosing b.
- **Why this is hard for reports.**
  - One number for a 60-token report does not say which sentence was wrong (§4).
  - Clinical rewards rarely fire for rare findings (§5.5).
  - The test metrics must not be the reward (§5.1).

## 2. The policy-gradient objectives (E23, E30, E32, E21)
v2 implements seven objectives; the random-reward control is a reward term, not an objective. The loss shapes are in
the notebook's `ALGOS` and `policy_loss`, the advantage rules in `advantages` [code; tests in
`scripts/test_notebook.py`]:

| Name | Baseline b | ÷ std(r) | Ratio and clip | Loss averaged over | KL β | Source |
|---|---|---|---|---|---|---|
| `scst` | reward of the greedy report | no | none (on-policy) | sum per report, mean over reports | 0 | Rennie 2017, 1612.00563 |
| `rloo` | mean of the other G − 1 rewards | no | none (on-policy) | sum per report, mean over reports | 0 | Ahmadian 2024, 2402.14740 |
| `grpo` | group mean | yes | per token, [0.8, 1.2] | mean per report, then mean over reports | 0.04 | Shao 2024, 2402.03300 |
| `drgrpo` | group mean | no | per token, [0.8, 1.2] | sum ÷ (reports × L_max) | 0 | Liu 2025, 2503.20783 |
| `dapo` | group mean | yes | per token, [0.8, 1.28] | sum ÷ all tokens in the batch | 0 | Yu 2025, 2503.14476 |
| `gspo` | group mean | yes | per report, [1 − 3e-4, 1 + 4e-4] | mean over reports | 0 | Zheng 2025, 2507.18071 |
| `cispo` | group mean | yes | weight capped at 4, every gradient kept | sum ÷ all tokens | 0 | MiniMax 2025, 2506.13585 |
| `shrink` | group mean pulled toward the batch mean | yes | as `dapo` | as `dapo` | 0 | Zeng 2025, 2511.03710 (simplified, §12; not in the notebook) |
| `random` | as `dapo`, fed a random reward | yes | as `dapo` | as `dapo` | 0 | Shao 2025, 2506.10947 |

- The std is the group's standard deviation plus 1e-4 (`STD_EPS`).
- Groups whose advantages are all zero are dropped from the loss, for every objective (`informative`, §6.1).

### 2.1 REINFORCE with a baseline: SCST and RLOO
[standard; code `advantages`, `policy_loss`]
```text
SCST:  A_i = r(y_i) − r(ŷ),                  ŷ = the greedy (argmax) report for the same study
RLOO:  A_i = r_i − (1/(G−1)) Σ_{j≠i} r_j
loss  = −(1/N) Σ_i A_i · Σ_t log π_θ(y_{i,t} | x, y_{i,<t})          N = number of reports in the batch
```
- **SCST** is the classic captioning method.
  - It costs one extra greedy decode per study.
  - The greedy report is a strong baseline, so few samples get positive credit.
- **RLOO** uses the other samples as the baseline.
  - It needs no extra decode.
  - The baseline does not depend on y_i, so the gradient stays unbiased.
- Both make one gradient step per batch, on-policy, so neither needs a ratio.

### 2.2 The clipped surrogate (PPO), and v1's actor–critic
[standard: Schulman 2017, 1707.06347]
```text
L_clip = −E_t [ min( ρ_t A_t ,  clip(ρ_t, 1 − ε_low, 1 + ε_high) · A_t ) ]
GAE:   δ_t = r_t + γ V(s_{t+1}) − V(s_t),       A_t = Σ_{l≥0} (γλ)^l δ_{t+l}
```
- **The ratio and the clip.**
  - When the same samples serve several updates, ρ corrects for how far the policy has moved since sampling.
  - The clip stops any one token from moving the policy far.
  - `grpo`, `drgrpo` and `dapo` use this shape.
- **Critics.**
  - PPO learns V with a critic and spreads credit with GAE.
  - v1's A2C is the one-step version, A_t = r_t + γ V(s_{t+1}) − V(s_t), with no clip (papers/3-rl-acrgnet.md §5).
  - The critic-free methods of §2.3–2.7 replace V with group statistics.
  - v2 brings back a cheap V in §3.

### 2.3 GRPO
[standard: Shao et al. 2024, 2402.03300; code]
```text
A_i  = (r_i − mean(r)) / (std(r) + 1e-4)                   the same for every token of report i
J    = (1/G) Σ_i (1/|y_i|) Σ_t [ min(ρ_{i,t} A_i, clip(ρ_{i,t}, 0.8, 1.2) A_i) − β · k3_{i,t} ]
k3   = exp(d) − d − 1,    d = log π_ref(y_{i,t} | ·) − log π_θ(y_{i,t} | ·),     β = 0.04
```
- k3 is an always-positive, unbiased sample estimate of KL(π_θ ‖ π_ref).
- It keeps the writer close to the supervised model (E32).

### 2.4 Dr. GRPO
[standard: Liu et al. 2025, 2503.20783; code]
- **What it removes from GRPO.**
  - Dividing by std(r) up-weights studies whose rewards barely differ, those that are too easy or too hard.
  - Dividing by |y_i| makes a long wrong report cheaper per token.
  - Dr. GRPO drops both.
```text
A_i  = r_i − mean(r)
loss = −(1/(N · L_max)) Σ_i Σ_t min( ρ_{i,t} A_i, clip(ρ_{i,t}, 0.8, 1.2) A_i )
```

### 2.5 DAPO
[standard: Yu et al. 2025, 2503.14476; code]
- **Clip-higher.** ε_high = 0.28 is larger than ε_low = 0.2, so unlikely tokens can still grow, which keeps the
  entropy up.
- **Token-level loss.** Every token in the batch weighs the same, so long reports are not down-weighted.
- **Dynamic sampling.**
  - A group whose rewards are all equal has A = 0 and is dropped (`informative`).
  - DAPO refills the batch; v2 does not (§6.1, §12).
- **No KL term.**
- **Overlong shaping.** DAPO's overlong-reward shaping is not used: v2 caps reports at L_max.
```text
loss = −(1 / Σ_i |y_i|) Σ_i Σ_t min( ρ_{i,t} A_i, clip(ρ_{i,t}, 0.8, 1.28) A_i )
```

### 2.6 GSPO
[standard: Zheng et al. 2025, 2507.18071; code]
- GSPO uses one ratio per report, the length-normalised (geometric) mean of the token ratios, and clips it per
  report.
- The reason: token ratios are noisy, and the noise grows with length.
```text
s_i  = exp( (1/|y_i|) Σ_t log ρ_{i,t} )
loss = −(1/N) Σ_i min( s_i A_i , clip(s_i, 1 − 3e-4, 1 + 4e-4) A_i )
```

### 2.7 CISPO
[standard: MiniMax 2025, 2506.13585; code]
- **The problem.**
  - PPO's clip sets a clipped token's gradient to zero.
  - The rare tokens that change the meaning ("however", "no") are the ones clipped most often.
- **The fix.** CISPO clips the token's weight instead, so every token keeps its gradient.
```text
loss = −(1 / Σ_i |y_i|) Σ_i Σ_t sg( min(ρ_{i,t}, 4) ) · A_i · log π_θ(y_{i,t} | ·)
```
- Only the upper bound is used (ε_max = 4, the ScaleRL setting, 2510.13786).

### 2.8 Shrinkage baseline (E30)
[paper: Zeng et al., 2511.03710]
- **The idea.**
  - With few samples per study, the group mean is a noisy baseline.
  - James–Stein shrinkage pulls it toward the mean of the other studies.
  - It pulls harder when the noise within a study is large compared with the spread between studies.
```text
μ̂_i^{−j} = (1/(m−1)) Σ_{j'≠j} r_i^{j'}                        leave-one-out mean of study i (m samples)
μ̄_{−i}   = (1/(n−1)) Σ_{k≠i} μ̂_k                               mean over the other n − 1 studies
v̂_{−i}   = (1/(n−1)) Σ_{k≠i} (1/(m(m−1))) Σ_j (r_k^j − μ̂_k)²     noise of a study's mean
ŝ_{−i}   = (1/(n−1)) Σ_{k≠i} (μ̂_k − μ̄_{−i})²                    spread between studies
λ̂_i      = ((n−1)/n) · v̂_{−i} / (v̂_{−i} + ŝ_{−i})
b_i^j    = (1 − λ̂_i) μ̂_i^{−j} + λ̂_i μ̄_{−i},       A = r − b,  not divided by std
```
- **Cost.** The method adds no hyperparameter.
- **Result** [paper, unverified]:
  - Benchmark: GSM8K with Qwen2.5-0.5B-Instruct.
  - At 2, 4 and 8 samples, Pass@1 was 55.22, 57.33 and 58.93, against RLOO's 54.49, 56.34 and 58.31.
- **v2 is simpler** [code]:
  - The baseline is b = w·mean(r) + (1 − w)·(batch mean), with w = G/(G + 2) fixed.
  - The sample itself is included in the means, and the advantage is divided by std.
  - See §12.

### 2.9 KL penalty (E32), and moving it into the advantage
- **v2** [code]: GRPO's k3 term, with β = 0.04 for `grpo` and 0 for every other objective.
- **FRPO** (Future-KL GRPO, 2601.10201; round 11) [paper]:
  - A KL penalty applied as a loss term misses how a token changes the KL of the tokens after it.
  - FRPO moves that future KL into the advantage instead:
```text
A_{i,t} = sg( A_i − β Σ_{j=t}^{|y_i|} δ_{i,j} ),      δ_{i,j} = log π_θ(y_{i,j} | ·) − log π_ref(y_{i,j} | ·)
```
- **FRPO's result** [paper, unverified]:
  - Setting: β = 0.01, Qwen3-30B-A3B.
  - AIME25 pass@16 rose from 27.45 to 45.23, compared with GRPO without KL.
- **For v2:** a cheap option for E32 if the writer drifts.

### 2.10 Random-reward control (E21)
[paper abstract, 2506.10947; not re-read for this file]
- **The finding** (Shao et al. 2025):
  - Training Qwen2.5-Math-7B with a random reward still gained about 21 points on MATH-500; the true reward gained about 29.
  - The gain came from the clip amplifying behaviour the base model already had.
  - It did not appear for Llama or OLMo.
- **What v2 does.**
  - Every v2 RL gain is reported next to the same run with `REWARD=random`. An equal gain there would mean the
    reward taught nothing.
  - The random term is seeded by the study id, so a re-run reproduces it exactly [code `reward_terms`, salted per seed].

### 2.11 Entropy control: Clip-Cov (E60)
[Cui et al. 2025, R179; code: the notebook's `policy_loss(..., clip_cov=0.02)`]
```text
Cov_t = (log π_θ(y_t) − mean log π) · (A_t − mean A)            over the valid tokens of a micro-batch
paper:     stop the gradient of a small random share of the tokens whose Cov_t lies inside a band
notebook:  stop the gradient of the top 2% of tokens by Cov_t
```
- **Why it works.** The paper derives that a policy-gradient step lowers entropy in proportion to the covariance
  between a token's log-probability and its advantage, so a few high-covariance tokens drive the collapse.
- **Why a top share here.** The paper's random share assumes millions of tokens per batch; at about a thousand it
  rounds to zero tokens (§12).

## 3. Critics and value heads (E24, E25)
- **v1's critic.**
  - v1 trained a separate critic network (papers/3-rl-acrgnet.md §5).
  - It was costly, and it was used before it was trained (concern C1).
- **v2's plan.** A small probe on the writer's own hidden states, used both as the RL baseline and to score beam
  prefixes (§7.2).
- Three papers show how to make such a critic work.

### 3.1 POISE: the writer as its own critic (E24)
[paper: Choi et al., 2605.07579]
```text
φ^(i)  = [ h_p^(i) ; h_r^(i) ; u^(i) ]      mean hidden state over the prompt tokens and over the response tokens
                                            at one layer, plus three token-entropy statistics
target = V̂_{−i}(x) = (1/(K−1)) Σ_{j≠i} r^(j)          with K = 2: the other sample's reward
L_value(f) = E_{x,i} [ ( g_f(φ^(i)) − V̂_{−i}(x) )² ]   g_f = standardise, then ridge regression
b^(1)(x) = g_f(φ^(2)),   b^(2)(x) = g_f(φ^(1))           each sample's baseline uses the OTHER sample's features
A^(i)  = R(x, y^(i)) − b^(i)(x)
```
- **Why the cross-over.**
  - A baseline computed from y_i's own hidden states depends on y_i, which would bias the gradient.
  - Using the other sample's features keeps the baseline independent of the sampled report.
- **Settings.**
  - 2 samples per prompt, where DAPO used 8.
  - The probe reads layer 19, with ridge α from 0.01 (Qwen3-4B) to 100 (OLMo-3-7B).
  - 16 warm-up steps.
  - The probe is refit at every step on the new pairs plus a sliding buffer.
- **Result** [paper, unverified]: on Qwen3-4B, the average was 58.10, against 56.75 for DAPO with 8 samples and
  56.42 for RLOO with 2.
- **For v2.**
  - The probe is cheap: a ridge fit on a few thousand vectors.
  - At G = 2 instead of 8 it would cut the rollout cost to a quarter.

### 3.2 AsyPPO: several mini-critics, and where they disagree (E25)
[paper: Liu et al., 2510.01656]
```text
L_critic = Σ_{m=1}^{M} E_{(s_t, R_t) ~ D_m} [ (V(s_t; φ_m) − R_t)² ]        D_m: disjoint subsets of the prompts
V̄(s_t) = (1/M) Σ_m V_m(s_t),        σ_t = std_m V_m(s_t)
δ_t = r_t + γ V̄(s_{t+1}) − V̄(s_t),   Ā_t = Σ_l (γλ)^l δ_{t+l},   γ = λ = 1
J = E[ (1/|o|) Σ_t ( 𝟙^A_t · min(ρ_t Ā_t, clip(ρ_t) Ā_t) + β · 𝟙^H_t · H[π_θ(·|s_t)] ) ]
𝟙^A_t = 0 when σ_t is in the lowest k%     the critics agree, so the state carries no signal
𝟙^H_t = 0 when σ_t is in the highest h%    the critics disagree, so no entropy bonus there
```
- **Settings** [paper, unverified]: M = 2 critics, 32 responses per prompt, a 20% mask, entropy coefficient 0.01.
- **Result** (abstract): more than 6% over PPO on Qwen3-4B-Base, and about 3% on the 8B and 14B models.
- **For v2.**
  - Use two to four probes trained on disjoint halves of the studies.
  - The masking needs per-token values, so it applies only if the probe scores prefixes.

### 3.3 PAC: a critic trained with cross-entropy and a proximal anchor (E24; round 11)
[paper: Shan et al., 2612.10857]
- **The problem.**
  - Regressing a value with squared error fights the language model's cross-entropy pretraining.
  - Small drifts in the value are lost in the reward noise.
- **The fix.** PAC makes the value a probability, and anchors it to its previous estimate.
```text
v   = σ(z_t)                                        the value as a probability (a reward in [0, 1])
loss = BCE( v_φ(s_t), R(s_T) ) + β · KL( Ber(v_{k−1}(s_t)) ‖ Ber(v_φ(s_t)) )
     = BCE( v_φ(s_t), ỹ_t ),     ỹ_t = (β · v_{k−1}(s_t) + R(s_T)) / (1 + β)        β = 3 (stable from 2 to 8)
A_t = Σ_l λ^l ( r_{t+l} + v(s_{t+l+1}) − v(s_{t+l}) ),   λ = 0.9
```
- **Result** (Qwen3, multi-turn search; GRPO used 8 rollouts per prompt):
  - In-distribution accuracy was 97.2%, against GRPO's 93.9%.
  - It reached GRPO's level with 2.1–3.7× fewer rollouts.
- **For v2 (adopt).**
  - v2's clinical rewards lie in [0, 1], so the E24 probe can train on the same soft target: a blend of the
    observed reward and the probe's previous prediction.
  - This is a one-line change to the probe's loss, and it keeps the probe stable from one RL step to the next.

## 4. Credit inside a report (E26, E27)
- **GRPO's credit is coarse.** It gives every token of a report the same advantage.
- **The analysis** (Mishra, 2606.29238; round 11) [paper]:
```text
A_i = r_i − mean(r)   ⇒   Σ_i A_i = 0,   Var(A_i) = ((G−1)/G) σ_r²,   Cov(A_i, A_j) = −σ_r² / G
g_GRPO = (1/G) Σ_i A_i ψ_i,      ψ_i = Σ_t ∇ log π_θ(y_{i,t} | ·)
```
- **What follows.**
  - A group's gradient is a weighted sum of G per-report directions, so its rank is at most G; measured, its
    effective rank was about 2.
  - A wrong sentence and its correct neighbours receive the same push.
- **The fixes in this section** split the advantage by segment (§4.1), by token (§4.2–4.4), or by step (§4.5–4.6).

### 4.1 SD-GRPO: one advantage per segment (E26)
[paper: Kim et al., 2606.09871]
```text
r_{g,s} = R_seg(o_{g,s}, y*_s)                          reward of segment s of sample g, against reference segment s
Â_{g,s} = (r_{g,s} − μ_{r,s}) / (σ_{r,s} + δ),   μ_{r,s} = (1/G) Σ_g r_{g,s}       normalised per segment, across the group
token t of sample g gets Â_{g,s(t)};   optional blend  Â = α Â_{g,s} + (1 − α) Â_g,   α = 0.5
J = E[ (1/G) Σ_g (1/|o_g|) Σ_t ( min(ρ_{g,t} Â_{g,s(t)}, clip(ρ_{g,t}, 1−ε, 1+ε) Â_{g,s(t)}) − β · D_KL ) ]
```
- **Cost.** No critic, and no extra samples.
- **Settings.** G = 8, ε = 0.2, β = 0.01, learning rate 5e-6.
- **Result** [paper, unverified]: modest; on DOCCI, per-panel BERTScore was 0.383, against 0.370 for whole-output GRPO.
- **The catch for reports.**
  - Segment s of every sample must correspond to segment s of the reference.
  - Free-text findings do not line up sentence by sentence.
- **Two options for v2.**
  - Fixed anatomical sections (lungs, pleura, heart and mediastinum, bones, devices), each scored against the
    reference's sentences on that region.
  - Or score each generated sentence by its similarity to the nearest reference sentence (the set distance of §5.4).
- **Related work in radiology.**
  - FiR-rad (IEEE TMI 2026).
  - KERM (2601.15745; round 11) [paper]:
    - The reward mixes a disease-level F1 with a GPT-3.5 sentence-similarity score: R_t = 0.6 R_dis + 0.4 R_sen.
    - It is trained with plain REINFORCE, with no baseline.

### 4.2 PGPO: weight each token by how much it needs the image (E27)
[paper: Ye et al., 2604.01840]
```text
S_t  = KL( π_θ(· | s_t, image) ‖ π_θ(· | s_t, no image) )        visual dependency of token t
S̃_t  = log(1 + S_t);    I_t = (S̃_t − min S̃) / (max S̃ − min S̃ + ε)        min–max within the report
ω(I_t) = I_t / (τ + ε)                    if I_t < τ
       = 1 + β (I_t − τ) / (1 − τ + ε)     if I_t ≥ τ                          τ = 0.4, β = 2
ω̃_t  = ω(I_t) · |o_i| / Σ_j ω(I_j)         the weights sum to the report's length
Ã_{i,t} = A_i · ω̃_t
```
- **Result** (abstract): +18.7% on average over seven benchmarks, on Qwen2.5-VL.
- **Cost for v2.** One extra forward pass per sampled report, with the image features dropped or zeroed.
- **Why it fits v2.** It rewards seeing over wording, which is exactly what the "seeing" checks test (E46).

### 4.3 OAR: weight each token by its effect on the outcome (round 11)
[paper: Li et al., 2601.07408]
- OAR keeps PGPO's gate and normalisation, but its score asks how much the final answer depends on token t:
```text
OAR-P:  I_t = KL( P_final ‖ P_final^(t) )          P^(t): token t replaced by [PAD]; one extra pass per token
OAR-G:  I_t = | ⟨ g_t , e_t ⟩ |,   g_t = ∇_{e_t} KL(P_0 ‖ P_ε)      Gaussian noise on the embeddings; one backward pass
then    Ī_t = log(1 + I_t), min–max, the gate ω of §4.2 (τ = 0.4, β = 2), renormalise,   A_t = A_i · ω̃_t
```
- **Result.**
  - On Qwen2.5-Math-7B, the average was 59.5 for OAR-P and 59.2 for OAR-G, against GRPO's 57.3.
  - The cost per token was 4.2× for OAR-P and 1.4× for OAR-G.
- **For v2.**
  - A report has no single final answer, so PGPO's image dependence fits better.
  - OAR-G is the fallback if image dependence turns out too flat to separate tokens.

### 4.4 ARG: a softer penalty on the correct parts of a failed report (round 11)
[paper: Zhang et al., 2612.11646]
```text
A_i     = r_i − mean(r)
w_{i,t} = 1 + p_{i,t} − p̄_i     if A_i < 0 and the output is well-formed;   otherwise 1
a_{i,t} = A_i · w_{i,t}
p_{i,t} = a frozen tagger's probability that token t is NOT supported by the input
          (the base model plus a linear head, trained offline, reading [input ‖ output ‖ separator ‖ output])
```
- **How it works.**
  - Only failed samples are reweighted.
  - Tokens the tagger thinks are supported get a smaller penalty; unsupported ones get a larger one.
  - The method adds no hyperparameter.
- **Result** (Qwen2.5-1.5B, 12 paired seeds, compared with Dr. GRPO):
  - All-fact accuracy was 75.29%, against 67.88%.
  - Commission errors fell to 18.83%, from 27.42%.
  - The gain was not significant on Qwen2.5-3B, and Llama-3.2-3B did worse [paper, unverified].
- **For v2.**
  - The tagger would be a sentence-level "is this supported by the image" model, the verifier of §7.4.
  - So ARG waits until such a verifier exists.

### 4.5 GRPO-VPS: credit from progress toward the reference (round 11)
[paper: Wang et al., 2604.20659]
```text
C(z_≤k) = π_θ(y* | x, z_≤k)            probability of the reference answer after the first k segments
ΔC_k    = C(z_≤k) − C(z_≤k−1);     Ã_k = A + α ΔC_k,    α = 1.2;   segments cut at high-entropy tokens
```
- **Result.** On Qwen2.5-Math-1.5B, Pass@1 was 2.6 points above GRPO, with 11% fewer tokens.
- **For v2 (not adopted).**
  - Here y* would be a whole report.
  - The probability of a reference report given a prefix is dominated by wording.

### 4.6 Per-step credit from the value head
[standard: the one-step actor–critic advantage, with γ = 1 and the reward only at the end]
```text
A_s = V(prefix through sentence s) − V(prefix through sentence s − 1),      with V(full report) := r
```
- **Why this route.**
  - Once E24's probe scores prefixes, this gives per-sentence credit directly.
  - It needs no alignment of segments with the reference, so it is the cheapest route to E26.
- GRPO-λ (2510.00194) uses eligibility traces in a critic-free form; it was read from a search snippet only.
- **What the notebook computes** (`sentence_gae`): GAE over sentence starts s_1 … s_K, with V_{K+1} := r,
  ```text
  δ_k = V_{k+1} − V_k,      A_k = Σ_{j ≥ k} λ^{j−k} δ_j
  λ = 0:  A_k = δ_k, the formula above;      λ = 1 (default):  A_k = r − V_k
  ```
  Every token of sentence k gets A_k; the advantages are then normalised over the batch (REINFORCE++, R195).

## 5. Rewards (E13–E22, E31)

### 5.1 The firewall: BLEU, METEOR and ROUGE out of the reward (E13)
- **v1's second reward** (papers/3-rl-acrgnet.md §5) was built from the very metrics it reports:
  r₂ = 0.175·BLEU-1 + 0.075·BLEU-2 + 0.075·BLEU-3 + 0.175·BLEU-4 + 0.2·ROUGE-L + 0.3·METEOR.
- **The cost, in our reproduction** (papers/3-rl-acrgnet.md §11): BLEU rose while CIDEr fell from 0.289 to 0.236.
- **v2's rule.**
  - No language metric goes into the reward.
  - The clinical labels are rewarded and also reported, so the headline clinical metric is RadSEM (§10), which is
    never a reward.

### 5.2 CheXbert label reward (E14)
[code `Scorer.chexbert` → `example_f1`]
```text
ℓ(y) ∈ {0,1}^14     CheXbert labels of a report; "uncertain" counts as positive (f1chexbert's 'rrg' mapping)
r_chexbert(y) = 2 |ℓ(y) ∧ ℓ(y*)| / ( |ℓ(y)| + |ℓ(y*)| ),     and 1 when both label sets are empty
```
- This is a per-report F1 over the 14 labels, "No Finding" included.
- It sees only presence: a finding on the wrong side, of the wrong size, or in the wrong place scores the same.

### 5.3 RadGraph reward (E14)
[code `Scorer.radgraph`; the radgraph package's `partial` reward level]
- **What it scores.**
  - RadGraph extracts entities (anatomy; observation present, absent or uncertain) and their relations from each
    report.
  - The reward is an F1 between the two graphs.
- **v2's model.**
  - v2 loads the base RadGraph model by default.
  - RadGraph-XL, CheXbert and the writer do not fit on a T4 together (the notebook's "Checked facts and traps" cell).
- **Known hacks.**
  - Entity stuffing (2607.10147).
  - In another setting, very short reports when RadGraph is the only reward (2512.10691).
  - Hence the guard (§5.6) and the length-matched reporting (§10).

### 5.4 Set-distance reward (E15)
[paper: Gulluk et al., 2606.00440]
```text
d(u, v) = ½ (1 − uᵀv)                       u, v: unit-length sentence embeddings
D_Ch(Ŷ, Y) = ½ ( (1/n) Σ_{ê∈Ŷ} min_{e∈Y} d(ê, e) + (1/m) Σ_{e∈Y} min_{ê∈Ŷ} d(ê, e) )        Chamfer
D_Ha(Ŷ, Y) = max( max_ê min_e d(ê, e) , max_e min_ê d(ê, e) )                                Hausdorff
R^S_sem = 1 − D(E^S(ŷ), E^S(y)),     R_sem = R^F_sem + R^I_sem        findings and impression
R = λ_fmt R_fmt + λ_sem R_sem,  λ = 1,  and R_sem = 0 if the format check fails
```
- **Why a set.** Sentence order does not matter, a repeated sentence adds nothing, and a paraphrase scores high.
- **Settings.** The embedder is a frozen all-mpnet-base-v2; G = 8.
- **Result.**
  - Compared with SFT and with exact-match GRPO, the average relative gains were +6.80% BERTScore, +7.82%
    RadGraph-F1 and +4.45% CheXbert-F1.
  - Data: MIMIC-CXR and ReXGradient, findings section.
- **v2** [code `set_sim`]:
  - Findings only, with a MiniLM-L6 embedder (22M parameters).
  - score = ½ (mean over ŷ's sentences of the best cosine to y* + the same the other way), clipped to [0, 1].
- **The algebra.**
  - The score equals 2(1 − D_Ch) − 1: the paper's Chamfer reward, rescaled.
  - So the ranking is identical, and after GDPO's per-term z-score (§5.5) so are the advantages.
  - Used alone with an objective that does not divide by std (SCST, RLOO, Dr. GRPO), its advantages are twice the
    paper's.

### 5.5 Mixing several rewards: GDPO and DARA (E17)
[paper: Liu et al., 2601.05242 (GDPO); Zheng et al., 2610.00574 (DARA)]
- **The problem with summing.**
  - If raw rewards are summed before GRPO's normalisation, a high-variance term drowns the others.
  - Different combinations of terms can also collapse to the same advantage.
- **GDPO** normalises each term within the group first:
```text
A_k^(i,j) = ( r_k^(i,j) − mean_j r_k^(i,·) ) / std_j r_k^(i,·)        term k, study i, sample j
A_sum     = Σ_k w_k A_k
Â         = ( A_sum − μ_batch(A_sum) ) / ( σ_batch(A_sum) + ε )        normalised over the whole BATCH, not the group
```
- **DARA** adds a weight for how rarely a term varies, so the reward for a rare finding is not drowned by a term
  that varies in every group:
```text
I_{i,k} = 𝟙[ Σ_j |A_k^(i,j)| > τ ],     π_k = (1/B) Σ_i I_{i,k}            share of groups where term k varies; τ = 1e-8
w_k = min( w_max, √(π_ref / π_k) ) if π_k > 0, else 1;    π_ref = max_k π_k,   w_max = 5
symmetric:  Ã_k = w_k A_k          asymmetric:  Ã_k = A_k + (w_k − 1) [A_k]_+       (boosts only the positive side)
S = Σ_k Ã_k;     Â = ( S − μ_batch(S) ) / ( σ_batch(S) + ε )
```
- **Results** (tool calling with Qwen2.5-1.5B):
  - GDPO raised BFCL-v3 accuracy from 30.18% to 32.81% over GRPO.
  - DARA reached format compliance in up to 26% fewer steps.
- **v2** [code `mix`, then `advantages`]:
  - Each term is z-scored within its group (std with ddof = 1).
  - The DARA weight is 1/√(max(π_k, 1/G)), divided by the mean weight.
  - The terms are summed, and then the objective's own advantage rule runs.
  - For `grpo`, `dapo`, `gspo`, `cispo`, `shrink` and `random`, that rule divides by the group's std of the sum,
    not by the batch's std.
- **The consequence, verified 2026-12-14** with the repo's own functions:
  - The test called `mix`, then `advantages(…, "dapo")`, with G = 4 and three groups. A rare term varied in one
    group only.
  - GDPO and DARA gave identical advantages.
  - In a group where only one term varies, dividing by that group's std cancels the DARA weight. That is exactly the
    group DARA exists to boost.
- **The fix.** Normalise over the batch, as both papers do, and skip the group-std division after a multi-term mix
  (§12).

### 5.6 Stuffing guard (E20)
[code `guard`]
```text
q = (words(ŷ) + 1) / (words(y*) + 1)
penalty = 0                        if q ≤ 1.6
        = max( −1, −(q − 1.6) )    otherwise          (−0.1 for every 10% beyond 1.6 times the reference length)
```
- The penalty enters the mix as its own term (`guard`).

### 5.7 Three-way evidence term: found, missed, invented (E19)
[paper: Zhou et al., 2604.13598 (ESC-RL; the term is called GEAR)]
```text
G_TP = {k : Y*_k = 1, Y_k = 1},   G_FN = {k : Y*_k = 1, Y_k = 0},   G_FP = {k : Y*_k = 0, Y_k = 1}
       Y*, Y: CheXbert labels of the reference and the generated report
M^pred_k, M^gt_k: H×W disease response maps from a frozen MAVL model, for the generated and the reference report
L_TP = 1 − (1/|G_TP|) Σ_{k∈G_TP} (2 Σ M^pred M^gt + ε) / (Σ (M^pred)² + Σ (M^gt)² + ε)      found, and in the right place (Dice)
L_FN = −(1/|G_FN|) Σ_{k∈G_FN} (1/HW) Σ (M^pred − M^gt)²                                    missed (sign as printed)
L_FP = (1/|G_FP|) Σ_{k∈G_FP} (1/HW) Σ (M^pred)²                                            invented
L = L_task + γ (L_TP + L_FN + L_FP) + L_P,     γ = 0.5
```
- **Result** (MIMIC-CXR): CheXbert-F1 0.608 and GREEN 0.394, against 0.592 and 0.344 for the runner-up.
- **For v2.**
  - The label partition alone (TP, FN and FP counts from CheXbert, without the maps) is a cheap reward that
    separates omissions from inventions.
  - The maps need a grounding model that v2 does not have.

### 5.8 OraPO: a DPO step when a whole group fails (E31)
[paper: Chen et al., 2509.18600]
```text
Δ± = log π_θ(y± | x) − log π_ref(y± | x),      y+ = y* (the radiologist's report),  y− = a sampled report
L_DPO = −E[ log σ( τ (Δ+ − Δ−) ) ]
z_i = (1/K) Σ_j 𝟙[r_{i,j} = 0],      z̃_i = its moving average (decay 0.5)
w_i = clip( w_min + (w_max − w_min) · z̃_i^γ ,  w_min, w_max ),      w_min = 0.05, w_max = 0.15, γ = 2
L = (1/B) Σ_i [ (1 − w_i) L_GRPO(x_i) + w_i L_DPO(x_i) ]
```
- **Why.**
  - A group in which every sample scores 0 gives GRPO nothing to learn from.
  - OraPO still learns from it, pulling toward the reference and away from the failures.
- **Result.**
  - CheXpert Plus macro-F1 was 0.341 with 1K training studies (Qwen2.5-VL-3B, K = 8).
  - That beat MambaXray-L's 0.335, which was trained on 1.27M studies.

### 5.9 Reward-hacking monitor (E22)
- **What v2 logs.** At every step: the training reward, a held-out judge, the length and the entity count (the audit
  curves).
- **Two documented hacks** (2609.31911):
  - A spatial-only reward gives duplicated findings.
  - A factual-only reward gives correct findings in the wrong region.
  - That paper's fix is to gate the factual reward on correct localisation.
- **The other half of the defence** is the random-reward control (§2.10).

### 5.10 Label dropout (E76)
[2608.11669, R213, abstract only; code `label_mask`, variant `labeldrop`]
```text
keep_j ~ Bernoulli(1 − p) for each label j, once per step (the same for every report of the step); one label always kept
r_CheXbert = example-F1( h[keep], r[keep] )        p = LABEL_DROP = 0.25;  validation and test use all 14 labels
```
- **Why.** The writer cannot fit the exact label set of the training judge. R213 reports that dropout narrowed the
  gap between a training judge and a held-out one.
- **Caveat.** Its benefit shows against a held-out judge (E43), which the T4 run lacks; `labeldrop` is therefore not
  in the default run.

## 6. Which samples to train on (E29, E41)

### 6.1 Dropping groups whose rewards are all equal (E29)
- **The rule.**
  - DAPO drops each group whose rewards are all equal, since every advantage in it is 0, and refills the batch.
  - v2 drops without refilling [code `informative`].
- **What such rules optimise** (Zhang, 2612.14065; round 11) [paper]. The question is which objective a
  reward-dependent sampling rule actually climbs, where p is a study's success rate:
```text
∇p = E[ (r(τ) − b) ∇ log π_θ(τ) ],      b fixed before sampling
Wald's identity:  E[ Σ_{i=1}^{N} (r_i − b) ∇ log π(τ_i) ] = E[N | p] · ∇p
sampling until both outcomes appear (no cap):  E[N | p] = 1/(p(1−p)) − 1   ⇒   the objective is logit(p) − p
```
- **The implied objectives** [paper, unverified]:
  - GRPO without ÷std climbs (G − 1)p.
  - DAPO's refill keeps the prompts' relative weights and changes only a global scale.
  - Stopping at the first success climbs log p.
- **For v2.**
  - Dropping without refilling keeps the relative weights but shrinks the batch, so the effective step size varies
    from batch to batch.
  - Log the share of groups kept, and refill if it falls below half.

### 6.2 Spending samples where they teach most (E41; round 11)
[paper: Nguyen et al., 2612.05757 (Carat)]
```text
C(n, k) = k (n − k) / n            effective contrast of a group with k successes in n samples
U(C)    = C / (C + τ),   τ = 1.2
ρ_i(m)  = ΔU_i(m) / (m · l̂_i)       utility gained per expected token by m more samples;  l̂_i = predicted length
the success rate of each prompt is tracked as Beta(α_0 + k_i, β_0 + n_i − k_i)
```
- **How it allocates.** Samples are spent in waves (W = 4, at most 16 per prompt), each wave going to the prompts
  with the highest ρ.
- **Result.** +5.0 to +6.1 points over GRPO across six math benchmarks, and 2.4–3.0× faster to reach GRPO's
  accuracy.
- **For v2.**
  - Rewards are continuous rather than pass/fail, so k(n − k)/n becomes the group's variance.
  - Worth it only if E41's compute limits bite.

### 6.3 The reference report in the group (E62; LUFFY, R053)
[code: the notebook's `add_references`]
```text
group for study x:   {y_1 … y_G ~ π_old(·|x)}  ∪  {y* = the reference report}
advantages:          the same rule as the run (GDPO mix, or r − mean over G + 1 members)
loss on y*:          the same clipped ratio π_θ(y*_t)/π_old(y*_t) as for any member      (LUFFY's "naive" mixing)
```
- **Why.** On-policy RL only reinforces what the writer already samples; y* puts a high-reward report in every group.
- **LUFFY's own version** shapes the importance weight on off-policy tokens so that low-probability tokens still get
  a gradient. The notebook does not, so the `ref` row measures the plain idea.

## 7. Decoding and selection (E34–E38)

### 7.1 Beam search, and v1's lookahead
- Beam search keeps the B best prefixes, ranked by Σ log p.
- v1 adds its critic to the ranking: score = λ log π + (1 − λ) V (papers/3-rl-acrgnet.md §5.6).
- The paper gives neither B nor λ.

### 7.2 Value-guided decoding (E34, E38)
[paper: Liu et al., 2503.02368 (EGD; the method is called IVR in the paper); Carleton et al., 2508.13415 (MAVIS)]
```text
IVR:    π_V(y_{t+1} | x, y_≤t) ∝ π_ref(y_{t+1} | x, y_≤t) · exp( β V_θ(x, y_≤t+1) )
        the value is trained by regression:  L = E[ ½ Σ_t ( V_θ(x, ŷ_≤t) − R(x, ŷ) )² ]
        (every prefix of a sampled report is regressed to that report's final reward)
        iterate: sample K = 4 per prompt from π_V, refit V, repeat (2 rounds; β = 2)
MAVIS:  π(a_t | s_t; λ) ∝ π_ref(a_t | s_t) · exp( β Σ_m λ_m V_m(s_t ⊕ a_t) )
        one value model per objective m;  λ on the simplex, chosen at test time;
        computed over π_ref's top-k tokens only
```
- **IVR's beam is blockwise.** Keep B candidates, extend each by a block, rank the B² continuations by V, and keep B.
- **Results.**
  - IVR won 77.52% of GPT-4-judged comparisons with the base model on HH dialogue (DPO: 72.45%), at half DPO's
    training FLOPs.
  - MAVIS scored a helpfulness reward of 2.311 against PPO's 2.104 on Llama-2-7B [paper, unverified].
- **For v2 (E34).**
  - The value head of §3 must be trained on prefixes too, using IVR's loss.
  - With one head per reward term, MAVIS's λ becomes the precision/recall dial of E38. Example: weight CheXbert
    recall against RadGraph precision, chosen by the user at test time.

### 7.3 Best-of-N by clinical consensus (E35)
[paper: Zhang et al., 2605.30131 (CCS)]
```text
y_i ~ p_θ(y | x; τ),   i = 1..N,      N = 8, τ = 0.5
U(y_i, y_j) = m(y_i, y_j)  (a report metric)    or    cos( f(y_i), f(y_j) )  (f: an image–report embedder adapted on pairs)
s_i = (1/(N−1)) Σ_{j≠i} U(y_i, y_j);      choose argmax_i s_i       the report that agrees most with the others
```
- **Cost.** CCS needs no reference and no reward model at test time.
- **Result** (MIMIC-CXR, N = 8, at 2.0× the decoding time):
  - CheXbert-F1(14) rose from 0.4519 to 0.4714.
  - RadGraph-F1 rose from 0.1989 to 0.2134.
- **For v2.** This is the fair rival to E34: it uses the same compute and needs no value head. v2 reports the two at
  matched decoding cost.

### 7.4 Sentence-level verifier (E35)
- **The model.** A 0.5B process reward model scores each sentence for factual correctness, given the clinical context
  and the sentences before it (2510.23217).
- **Results.**
  - Discarding the worst 10% of reports raised CheXbert-F1 by 4.5%.
  - Weighted best-of-N raised it by 7.4% (relative).
- Known from its card and abstract only; the paper was not read in full.

### 7.5 Contrastive decoding (E36)
[paper, unverified: Zhang et al., 2509.23379 (CCD); the equations come from a summary]
```text
z̃_o = log-softmax of the writer's logits
z̃_c = log-softmax with an "anchor" prompt built from an expert classifier's labels (those with s_i > 0.5)
SCD:   z = (1 − α) z̃_o + α z̃_c,                                         α = 0.5
ECD:   z_ECD = z_SCD + bias,   bias(ℓ_i) = log( s_i / (1 − s_i) ), clipped to ± log γ,     γ = 10
final: (1 − β) z̃_SCD + β z_ECD,                                          β = 0.5
```
- **What is contrasted.** The writer's own logits against an expert-label prompt, not against a pass without the
  image (OBJECTIVE E36's wording was corrected to match).
- **Result** (MAIRA-2 on MIMIC-CXR, at 1.45× greedy time):
  - CheXbert-F1(5) rose from 16.14 to 27.05.
  - RadGraph-F1 rose from 16.23 to 19.01.
- **For v2.** The expert would be E12's 14-label head, so E36 depends on E12.

### 7.6 Post-hoc verification and correction (round 11)
[abstract only: Guo et al., 2611.00785 (CheXPoT)]
- **The method.**
  - Split the report into claims, using RadGraph and an LLM.
  - Check each claim against a DenseNet-121 classifier and its Grad-CAM map.
  - Delete the unsupported claims and rewrite the report.
- **Result.** On MedGemma-4B, micro-precision rose from 19.2% to 46.8%.
- **For v2.** It needs no training, so it is a candidate filter on top of any v2 writer, judged with the same metrics.

## 8. Cheaper rivals to RL (E33)
[standard; code `train_rft`]
```text
RFT:  sample n reports per study, keep the best half by reward, fine-tune on them with the SFT loss
DPO:  L = −E log σ( β [ log π_θ(y_w|x)/π_ref(y_w|x) − log π_θ(y_l|x)/π_ref(y_l|x) ] )        Rafailov 2023
KTO:  r_θ = log π_θ(y|x)/π_ref(y|x),    z_0 ≈ KL(π_θ ‖ π_ref), estimated over the batch
      v(x, y) = λ_D σ( β (r_θ − z_0) )  for a good report,    λ_U σ( β (z_0 − r_θ) )  for a bad one
      L = E[ λ_y − v(x, y) ]                                                                  Ethayarajh 2024
```
- **Continued SFT (E72)** [R012, R559; code `train_sft_more`, variant `sft_more`]: the SFT loss, continued from the
  SFT model for `SFT_MORE_EPOCHS` epochs (about one RL run's GPU time), the epoch chosen by the validation clinical
  reward that also picks RL's checkpoint. It separates "RL helped" from "more training, chosen on the same
  criterion, helped". On Qwen3-0.6B, SFT scored 85.6, GRPO 79.2 and SFT→GRPO 81.1 (R559, Table 2).
- **What each needs.**
  - DPO needs pairs, a better and a worse report.
  - KTO needs only a good/bad flag per report, which a threshold on the clinical reward provides.
- **Evidence that the comparison matters.**
  - RL beat a tuned RFT by 10.9 points (2610.25812).
  - Sikora (2612.00364; round 11) found that RFT recovers at most a third of GRPO's gain on GSM8K.
  - The same paper found GRPO's gain sits at the base model's uncertain tokens: letting GRPO change only the 20% of
    positions with the highest entropy kept 67–85% of its gain.

### 8.1 On-policy distillation (E61)
[GKD and the Thinking Machines post, R063; KDRL, R714; Qwen3 report, R715; code: the notebook's `train_rl` with
`distill`]
```text
y ~ π_S(·|x)                                                       the student samples, as in RL
d_t = log π_T(y_t | x, y_<t) − log π_S(y_t | x, y_<t)              teacher minus student, per token
E_{y~π_S} [ −Σ_t d_t ] = Σ_t KL(π_S ‖ π_T) at each position          reverse KL: the student is pulled toward
                                                                   the teacher's modes on its own samples
distill_only:   A_t = norm(clip(d_t, −3, 3))                       on-policy distillation; each token only its
                                                                   own d_t (discount 0, as in the post)
distill:        A_t = A_task + β · norm(clip(d_t, −3, 3)),  β = 0.5    RL and distillation in one update (KDRL)
norm(·):        mean and std over every valid token of the batch
```
- **Teacher.** Qwen3-1.7B-Base after the same SFT as the student (Qwen3-0.6B-Base). Both use the Qwen3 tokenizer, so
  d_t is defined token by token; the notebook asserts that the vocabularies are identical.
- **Why it can beat RL per GPU-hour.** The reward is one number per report; d_t is one number per token. The Qwen3
  report (as quoted in R063) reached a higher AIME score with on-policy distillation at about a tenth of RL's
  GPU-hours.
- **When it cannot help.** A teacher no better than the student gives d_t ≈ noise; read the `teacher_sft` row first.

## 9. Findings first (E12)
- **CheXTR** (Seibold et al., 2611.40339) [paper] predicts the findings as a set, then writes:
```text
p(R | I) = Σ_F p_ψ(R | F) p_θ(F | I) ≈ p_ψ(R | F̂),      F̂ = argmax_F p_θ(F | I)
matching cost (Hungarian, DETR-style):   M(i, f) = −log g_i − log p_i(n_f) + w_L ℓ_loc(λ_i, L_f)
```
  - g_i is the probability that query i holds a finding, and p_i(n_f) its probability of the finding's name.
  - ℓ_loc is the binary cross-entropy over 187 anatomical regions.
  - **Result.** A template writer (110M parameters, 0.17M training pairs) beat generators up to 85× larger on
    CheXbert micro- and macro-F1. On MIMIC-CXR these were 0.626 and 0.409 [paper, unverified].
- **Decision-first CT** (Lee et al., 2611.36668; round 11) [paper]:
  - The decoder first answers yes or no for each of 18 findings, then writes the report.
  - The yes-answers carry a cost-weighted loss whose optimum sits at a chosen threshold:
```text
L_ℓ(q) = −c_ℓ η log q − (1 − η) log(1 − q),     q* = c_ℓ η / (c_ℓ η + 1 − η),     c_ℓ = (1 − τ_ℓ) / τ_ℓ
```
  - η is the true probability of a positive, q the model's yes-probability, and τ_ℓ the target threshold.
  - **Result** (CT-RATE): report-label macro-F1 was 0.625, against 0.391 when writing directly. Text-overlap metrics
    fell: RadGraph-F1 was 0.191, against 0.237.
- **For v2.**
  - A 14-label head on RAD-DINO (the group's O-ELM head, [papers/2-cnn-o-elmnet.md](../papers/2-cnn-o-elmnet.md))
    writes its labels as a prefix, and the writer conditions on them.
  - The cost-weighted loss sets each label's operating point.

## 10. Metrics and statistics (E42–E47)
[standard; code `evaluate`, `nlg`]
```text
BLEU-n  = BP · exp( Σ_{k=1}^{n} (1/n) log p_k ),   p_k = clipped k-gram precision,   BP = min(1, e^{1 − |ref|/|hyp|})
ROUGE-L = (1 + β²) P R / (R + β² P),   P = LCS/|hyp|,  R = LCS/|ref|,   β = 1.2 (pycocoevalcap)
METEOR  = F_mean · (1 − Pen),   F_mean = P R / (α P + (1 − α) R),   Pen = γ (chunks / matches)^θ;   α 0.9, θ 3, γ 0.5
CIDEr-D = Σ_{n=1}^{4} ¼ · (10/m) Σ_j e^{−(l_c − l_j)²/(2·6²)} · min(g^n(c), g^n(s_j)) · g^n(s_j) / (‖g^n(c)‖ ‖g^n(s_j)‖)
          g^n: TF-IDF vectors of n-grams;  c: the candidate;  s_j: the m references;  l: lengths
CheXbert-F1  micro and macro over the 14 labels, and micro over 5 (cardiomegaly, edema, consolidation,
             atelectasis, pleural effusion); "uncertain" counts as positive
RadGraph-F1  entity and relation F1 between the two reports' graphs
```
- **METEOR.** Official METEOR 1.5 uses tuned parameters and also matches stems, synonyms and paraphrases. v1's
  METEOR was the simple one (papers/3-rl-acrgnet.md §11).
- **RadSEM (E43)** [paper, unverified: Yang et al., 2606.17062]:
  - An LLM rewrites both reports into atomic finding sentences.
  - The sentences are matched many-to-many, with a rule against matching contradictions.
  - The score itself involves no LLM:
```text
F1_c   = 2 M_c / (2 M_c + U_c^Ref + U_c^Gen)       M_c: weighted matches;  U: unmatched sentences;  c ∈ {abnormal, normal}
RadSEM = 0.9 F1_abn + 0.1 F1_norm                   renormalised over the classes present
match weight  w_p = (1/3)^{k_p} · c_det,   c_det ∈ {1.0, 0.75, 0.5}       k_p: part–whole labels;  c_det: level of detail
```
  - **Agreement.** Against a five-level severity ordering of corrupted reports, Kendall τ_b was 0.957 (RaTEScore:
    0.597). There was no radiologist study.
  - **For v2.** The rewrite uses GPT-5, so v2 runs RadSEM off the T4, and only on the final test reports.
- **Statistics** [standard; code `evaluate`, `paired`; `N_BOOT = 1000`]:
```text
95% CI       resample the test studies with replacement 1,000 times; report the 2.5th and 97.5th percentiles
paired test  resample the SAME studies for both systems; p = 2 · min(share of differences ≤ 0, share ≥ 0)   (E45)
Holm         sort the m p-values of one measure; p_(i) · (m − i + 1), made non-decreasing, capped at 1
controls     every row against SFT, and each variant against its matched control, control(name)   (E77)
seed table   mean ± s.d. over 3 seeds
best of k    E[max of k of n samples] = Σ_{i=1}^{n} C(i−1, k−1) / C(n, k) · s_(i),   s_(1) ≤ … ≤ s_(n)   (E74; exact)
Kendall τ    (concordant − discordant pairs of rows) / C(m, 2), between two measures' rankings of m rows   (E73)
```
- **Matched length (E47).** v2 also reports every metric at matched length, because longer reports raise
  recall-type scores (2609.31450).
- **Strata (E67).** Every comparison with SFT again on four subsets of the test studies: abnormal reference (any of
  the 12 pathologies) or normal, and reference text seen verbatim in training or not (R351, R340).
- **Metric check (E70)** [R354, R338; code `perturb`, `metric_check`]. Each reward term and BLEU-4 score the
  references made wrong in one known way against the originals, over the studies the change touches: laterality
  swapped, negations removed (`no`, `not`, `without`, `negative for`), the first sentence dropped, "There is a large
  right pneumothorax." appended; and reordered (sentences reversed), which changes no finding. A term that stays near
  1 after an error cannot see that error; after reordering, every clinical term should stay near 1.

## 11. Round 11: new papers, 2026-12-14
- **How they were found.**
  - arXiv's API (export.arxiv.org), sorted by submission date, up to 2026-12-11.
  - Three queries: "report generation" with RL terms; GRPO with credit, value or baseline terms; radiology or chest
    X-ray with RL.
  - Plus web search.
- **What came back.**
  - 22 candidates were new to LITERATURE.md.
  - 15 were read: in full from the arXiv HTML, or from the abstract where marked.
  - Their cards are in [LITERATURE.md](LITERATURE.md), marked "Round 11"; the serial number of each is given in brackets.

| Paper | What it adds | E | Verdict |
|---|---|---|---|
| PAC, 2612.10857 (R091) | critic trained with cross-entropy and a proximal anchor | E24 | **adopt** the probe's loss (§3.3) |
| Reward-dependent sampling, 2612.14065 (R096) | the objective that dropping or refilling groups optimises | E29 | **adopt**: log the share kept (§6.1) |
| Decision-first CT, 2611.36668 (R255) | yes/no per finding before writing; a cost-weighted loss | E12 | **adopt** the loss (§9) |
| Policy-gradient foundations of GRPO, 2606.29238 (R092) | GRPO's credit is one number per report; gradient rank about 2 | E26 | cite: the motivation for §4 |
| Base vs RL contributions, 2612.00364 (R097) | RFT recovers at most a third of GRPO's gain; RL acts at uncertain tokens | E33, E21 | cite (§8) |
| KERM, 2601.15745 (R015) | disease-level plus sentence-level reward, REINFORCE | E26 | cite (§4.1) |
| ARIVE, 2611.14018 (R017) | region-by-region reasoning, four rewards, GRPO; about 4.85B parameters (unverified) | E26 | cite: too large for the T4 |
| ARG, 2612.11646 (R093) | reweights the tokens of failed samples with a support tagger | E27 | later: needs a verifier (§4.4) |
| OAR, 2601.07408 (R094) | token weights from their effect on the outcome | E27 | fallback to PGPO (§4.3) |
| FRPO, 2601.10201 (R095) | the KL penalty moved into the advantage | E32 | option if the writer drifts (§2.9) |
| Carat, 2612.05757 (R098) | samples allocated by contrast per token | E41 | only if compute bites (§6.2) |
| CheXPoT, 2611.00785 (R235) | post-hoc claim checking and rewriting | E35 | evaluate as a filter (§7.6) |
| GRPO-VPS, 2604.20659 (R100) | step credit from the likelihood of the reference answer | E26 | no: needs a short answer (§4.5) |
| LOCAL, 2612.04462 (R099) | policy-mirror-descent logit regression | none | no: on LLMs it only matches PPO and GRPO |
| RadXAI, 2612.14150 (R016) | GRPO decides when to retrieve evidence | none | no: the retrieval rate collapsed to 0 (unverified) |

- **Found by search only, not read:**
  - GRPO-λ (2510.00194 (R105))
  - Distribution-Guided Policy Optimization (2605.03327 (R102))
  - GRPO in classical RL (2511.03527 (R104))
  - Execution-grounded credit (2603.16158 (R103))
  - CSPO (2610.25092 (R101))
  - G-CARL (2608.20331 (R018))
  - Better baselines for CT report generation (2612.18892 (R345))

## 12. Where v2's code departs from the papers
| Where | The paper | v2's code | Effect | Action |
|---|---|---|---|---|
| Reward mixing, then the advantage (E17) | GDPO Eq. 6 and DARA Eq. 8 normalise the summed per-term advantages over the **batch** | Before a1e7c6a, `rewards.mix` summed the terms and `algos.advantages` then divided by the **group's** std for `grpo`, `dapo`, `gspo`, `cispo`, `shrink` and `random` | The DARA weight cancels in every group where only one term varies (verified: advantages identical to GDPO's); GDPO's scale across groups is lost | **Fixed 2026-12-15** (a1e7c6a): `mix` batch-normalises, the advantage step skips the group std after a multi-term mix, and a check asserts that DARA keeps a rare term |
| Shrinkage baseline (E30) | Leave-one-out means; λ̂ estimated from the batch's noise and spread; no ÷std | Fixed w = G/(G + 2); the sample itself included; ÷std | A different, untuned estimator | Dropped from the notebook on 2026-12-15 (a *could* item); the code is in commit a1e7c6a |
| Set distance (E15) | 1 − Chamfer with d = ½(1 − cos); mpnet; findings and impression | ½(mean best cosine, both ways) = 2(1 − D_Ch) − 1; MiniLM; findings only | Same ranking; advantages twice as large without z-scoring | Document only |
| Dynamic sampling (E29) | DAPO refills the dropped groups | Drops them only | The step size varies from batch to batch | Log the share kept; refill below 50% |
| Clip-Cov (E60) | A small random share of the tokens whose covariance lies in a band | The top 2% by covariance, per micro-batch | More tokens detached, deterministically | Document; compare the entropy curves with `dapo` |
| Reference in the group (E62) | LUFFY shapes the importance weight of off-policy tokens; its guidance comes from a stronger model | The radiologist's report, with the plain clipped ratio | It can pull the writer back toward copying | Watch the copy rate and the KL curve |
| Sentence credit (E24, E26, E75) | PAC: token-level GAE, λ = 0.9 | Sentence-level GAE, λ = 0.9 (`GAE_LAMBDA`, since 2026-12-15); `value_mc` keeps λ = 1 | Sentence- rather than token-level steps | Compare `value_sentence` with `value_mc`; watch the head's calibration (`v_mae_*`) |
| Dynamic sampling, truncated samples (E29, E71) | DAPO also masks samples cut off at the length limit ("overlong filtering") | Not masked: a cut-off report here is usually a repetition loop, which the guard (E20) must still penalise | Loops keep their negative advantage | Log the cut-off share (`truncated`); revisit if it rises |
| Value-guided beam (E34) | Log-probability + λ · value, λ chosen on validation | Value only (λ = ∞); k = 2 prefixes, m = 4 sampled sentences, temperature 0.7 | Can favour odd text where the head is wrong | Add the log-probability term and tune λ on validation |
| Distillation (E61) | KDRL schedules the KL weight; Qwen3 distils from teachers 20–400× the student | Clipped (±3), batch-normalised log-ratio, fixed β = 0.5; a 1.7B teacher after the same SFT | A weak teacher gives a weak signal | Read `teacher_sft` first; HDPO's self-distillation (R716) if the teacher is weak |

When a paper enters v2, its maths goes here, its card goes in LITERATURE.md, and its E-row goes in OBJECTIVE.md
([WORKFLOW.md](WORKFLOW.md) §7).
