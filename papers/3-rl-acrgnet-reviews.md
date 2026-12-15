# RL-ACRGNet v1: the journal's reviews, and our review of the authors' notebook

> Public since 2026-12-15, by the user's decision; the authors' notebook is beside it
> (`3-rl-acrgnet-notebook.ipynb`). OBJECTIVE §2 maps each review concern to a v2 enhancement. The reading list in Part B is
> unreliable: see LITERATURE.md, Warnings.

## Part A. Our review of the authors' notebook

`code/xray_report_reinforcement.ipynb` was added on 2026-12-14, and we reviewed it the same day. The notebook and
this review are kept out of git (`.gitignore`): the notebook is unpublished, and the repository's remote is public. The notebook does not say where it
came from. It is a COCO-captioning notebook (cs231n-style helpers such as `load_coco_data` and
`coco2014_vocab.json`) adapted to X-ray reports.

**We do not know whether it produced the paper's numbers.** If it did, D1–D3 bear on the paper's RL result and on
reviewer 1's doubts about it. That is why every v2 number must come from corrected code, with its logs kept
(OBJECTIVE E58). Cell numbers count from 0.

| # | Defect | Cell | How checked |
|---|---|---|---|
| D1 | **The advantage has the wrong sign**: `advantage = values - rewards`, and the actor loss is `-log_prob * advantage`. This makes worse-than-expected words more likely. | 48 | Read: gradient descent on this loss raises the log-probability when V > r |
| D2 | **The critic gets no gradient** in the actor–critic phase: `torch.FloatTensor(values)` copies the values out of the graph | 48 | Tested in torch: `requires_grad = False` |
| D3 | **The reward and value RNNs run along the batch, not along the words**. `embedding(captions[:, t]).view(B, 1, -1)` feeds a length-B sequence, so one report's score depends on the other reports in the batch. The hidden state also carries over between calls. | 16, 18 | Tested in torch: caption 2's output changes when only caption 0 changes |
| D4 | Beam search ranks words by the log of the **raw logits**, not of probabilities | 24, 26 | Read: `topk` on the `Linear` output, then `torch.log` |
| D5 | The value net is trained on prefixes of 1–16 tokens only, but scores prefixes of up to 80 at test time | 42, 27 | Read: `random.randint(1, 17)` |
| D6 | The RL reward is r1 only. The paper's r2 (BLEU/METEOR/ROUGE) term is absent. | 40, 48 | Read: `GetRewards` |
| D7 | The writer is one 1,024-unit LSTM without attention, not the paper's two LSTMs + multi-head attention | 11 | Read |
| D8 | No validation or test split and no metric code. Checkpoints are kept by the lowest *single-minibatch training* loss. | 4, 34, 39, 42 | Read |
| D9 | Every sample in a batch uses the first caption's length | 34, 48 | Read: `len(np.nonzero(captions[0])[0])` |

Our reproduction ([`reproduce/rl_acrgnet.py`](../reproduce/rl_acrgnet.py)) was written from the paper, before
this notebook arrived, and does not share these defects. It is v2's baseline row (ladder rung L0 in
[WORKFLOW](../docs/WORKFLOW.md#3-the-run-ladder)).

D5 is why OBJECTIVE E34 trains the value head on the prefixes the beam actually scores and plots its calibration.

**Decided 2026-12-14:** this review is not sent to the authors for now.

---

## Part B. The journal's reviews (verbatim)

### Note before the reviews: a suggested PRISMA 2020 systematic review

While I am editing the CNN-OELM paper, I would suggest you do a systematic review of the automatic medical image report generation of medical images using deep learning techniques.


This process should consider the proper systematic review and meta-analysis. I suggest you follow the PRISMA 2020 protocol for systematic review and meta-analysis see below papers and guidelines in detail. 
Matthew J Page, Joanne E McKenzie, Patrick M Bossuyt, Isabelle Boutron, Tammy C Hoff-mann, Cynthia D Mulrow, Larissa Shamseer, Jennifer M Tetzlaff, Elie A Akl, Sue E Brennan, et al. The prisma 2020 statement: an updated guideline for reporting systematic reviews. International journal of surgery, 88:105906, 2021.
Matthew J Page, David Moher, Patrick M Bossuyt, Isabelle Boutron, Tammy C Hoffmann, Cynthia D Mulrow, Larissa Shamseer, Jennifer M Tetzlaff, Elie A Akl, Sue E Brennan, et al. Prisma 2020 explanation and elaboration: updated guidance and exemplars for reporting systematic reviews. bmj, 372, 2021
Also, there are some key research papers and resources related to automatic medical image report generation using deep learning techniques, which could potentially help direct your research on the CNN-OELM work. 
Van der Velden, B. H., Kuijf, H. J., Gilhuijs, K. G., & Viergever, M. A. (2022). Explainable artificial intelligence (XAI) in deep learning-based medical image analysis. Medical Image Analysis, 102470.
Salahuddin, Z., Woodruff, H. C., Chatterjee, A., & Lambin, P. (2022). Transparency of deep neural networks for medical image analysis: A review of interpretability methods. Computers in biology and medicine, 140, 105111.
Automated Radiology Reports using Natural Language Processing and Deep Learning" by Wang et al. (2017): This paper discusses the use of deep learning techniques for automatically generating radiology reports from medical images. Link: https://arxiv.org/abs/1711.08195
DeepMRMP: A Deep Learning Framework for Medical Report Generation from Magnetic Resonance Images" by Li et al. (2019): This paper presents a deep learning framework called DeepMRMP for generating medical reports from MRI images. Link: https://arxiv.org/abs/1904.10201
Automated Chest Radiography Report Generation using Deep Learning" by Yao et al. (2018): The paper proposes a deep learning-based approach for automatically generating radiology reports for chest X-ray images. Link: https://arxiv.org/abs/1805.08680
Multimodal Transformer for Multimodal Medical Image Reports" by Zhang et al. (2021): This paper introduces a multimodal transformer model that generates medical image reports by integrating visual and textual information from different modalities. Link: https://arxiv.org/abs/2101.03692
Generating Radiology Reports via Memory-driven Transformer" by Xue et al. (2020): The paper presents a memory-driven transformer model for generating radiology reports from medical images, which incorporates memory mechanism to capture long-range dependencies. Link: https://arxiv.org/abs/2008.06761
Additionally, you can explore the following resources for further information on automatic medical image report generation using deep learning techniques:
The ImageCLEF Medical Task: It is an annual challenge that focuses on developing algorithms for automatic generation of radiology reports from medical images Link: https://www.imageclef.org/2021/medical
The Medical Imaging with Deep Learning (MIDL) conference proceedings: MIDL is a leading conference that publishes research on deep learning applied to medical imaging, including papers related to medical report generation.Link: https://openreview.net/group?id=MIDL.io/2021
I have delved into this information to ensure the research for the second contribution (CNN-OELM work).
















































### Associate editor

Associate Editor Comments:


Associate Editor
Comments to the Author:
The manuscript presents RL-ACRGNet, a reinforcement learning–based automatic chest X-ray report generation framework combining a pretrained DenseNet encoder with a multilevel LSTM decoder under an off-policy actor–critic architecture. The manuscript was reviewed by four experts in the field. The reviewer’s comments were plentiful, detailed and with general agreement between them, with three reviewers recommending reject and one reviewer recommending reject with recommendation to submit to another journal. Although the topic of the work is interesting to the community, they identified a few negatives or concerns over the paper, including a) limited methodological novelty as the present method largely follows existing report generation literature; b) limited experimental validation. It is recommended that the proposed method should be benchmarked against more state-of-the-art methods; c) limited ablation study. More comprehensive ablation studies are required to understand hyperparameter sensitivity; and d) low presentation quality, as reflected by various careless writing errors. Based on these reviews and my own reading, I recommend a rejection primarily on the consideration that the submission suffers from limited methodological novelty, insufficient validation, limited ablation study as well as low presentation quality.


Reviewers' Comments:



### Reviewer 1

Reviewer: 1


Comments to the Author
Summary:
This paper proposes RL-ACRGNet. It is a chest X-ray report generation network based on off-policy reinforcement learning (RL). To build this model, the method combines a pre-trained DenseNet encoder with a multilayer LSTM decoder. Specifically, it generates reports through the interaction of policy, value, and reward networks. Finally, the authors evaluate the model on the IU-Xray and MIMIC-CXR datasets. They also report the performance results using natural language generation (NLG) metrics.
Strengths:
The authors evaluate the model using two standard benchmark datasets. These datasets are IU-Xray and MIMIC-CXR. Furthermore, they conduct an ablation study. This experiment explores how the RL components and the attention mechanism affect the base architecture.  Weaknesses:
The paper claims that its method directly optimizes clinical accuracy. However, the experimental section only relies on NLG metrics such as BLEU and ROUGE-L. These metrics are sensitive to text styles. In addition, the paper lacks CE metrics to reflect the diagnostic value directly. These metrics include precision, recall, and F1 scores based on CheXpert. Therefore, the core claim of this paper lacks supporting evidence.
The current submission year is 2026. However, the newest baselines are from 2023. These baselines include METransformer and KiUT. The authors cited similar methods from 2024 and 2026 in the references. These methods are based on RL. For example, they mentioned Lhr-rfl and Fir-rad. Yet, they completely exclude these methods in the experimental comparison.
The authors state in Section IV.B that their model improves several metrics on the IU-Xray dataset. They compare it with the baseline model. They claim the improvements for BLEU-1 to BLEU-4 and METEOR are 0.27%, 0.35%, 0.48%, 0.47% and 0.17%. However, we calculate the results based on the raw data in Table I. For instance, the BLEU-4 score is 0.276 versus 0.151. The METEOR score is 0.384 versus 0.322. The actual relative improvement rates are 82.78% and 19.25%. Furthermore, the absolute differences do not match at all. The listed improvement data in the text has no mathematical connection to the raw scores in the table. This problem shows a careless writing attitude. It also raises suspicions of academic misconduct. The authors perhaps copied experimental data from other places. In addition, the abstract wrongly describes the absolute ROUGE-L score of 0.518 in Table I as an improvement.
Equation (8) defines the reward function. It lists variables from e1 to e6. However, the text below wrongly describes them as e1 to e7. Furthermore, the formula multiplies by 1/6 on the outside. Later, the paper gives specific weight values. These values include 0.175 and 0.3. Their sum is exactly 1. Under this condition, the 1/6 coefficient scales down the total NLG reward without any reason. Therefore, the logic of this formula does not make sense.
The model scores 0.274 on the ROUGE-L metric for the MIMIC-CXR dataset. This score is clearly lower than the METransformer from 2023. The METransformer achieved a score of 0.291. The authors briefly mention this fact in the results section. Ironically, when making this admission, they even misspell the metric as “ROUGH-L”. However, the overall text and conclusion still create a false impression. They imply that their model completely surpasses all state-of-the-art methods. Therefore, this work lacks academic honesty.
Previous studies established the RL mechanism as a mature paradigm in radiology report generation. The architecture proposed in this paper combines DenseNet and LSTM with the Actor-Critic algorithm. However, this design follows an early approach. It does not present substantial theoretical breakthroughs in RL formulation or visual-language cross-modal alignment.
Key Questions For Authors:
Please provide the Clinical Efficacy (CE) metrics evaluation results on the MIMIC-CXR dataset. Specifically, you need to provide the precision, recall, and F1 scores. These scores are for the 14 common chest abnormalities based on CheXpert labels. These results can prove your claim of optimizing clinical accuracy in the introduction. Reporting the CE scores of your own model alone is not enough. You must quantitatively compare your CE metrics with the latest methods. These new methods should focus on clinical accuracy. Furthermore, you must add comparisons with the latest reinforcement learning works from your references. Examples include Fir-rad [5] in TMI 2026 and Lhr-rfl [18] in TMI 2024. In addition, you need to compare your model with top works from 2025. These previous works optimized disease feature extraction and clinical trustworthiness. One example is the CVPR 2025 paper “DART Disease-aware Image-Text Alignment and Self-correcting Re-alignment for Trustworthy Radiology Report Generation”. This previous paper emphasized disease-aware alignment. Without these comparisons, you cannot prove a significant advantage in real clinical diagnosis. Therefore, the core claim of optimizing clinical accuracy in this paper will not stand.
Why do the state-of-the-art experimental baselines stop in 2023? In the fast-growing field of medical image report generation, this experimental design is clearly unacceptable. You must add quantitative comparisons with the latest research from 2024 to 2026. First, you need to compare your model with the latest reinforcement learning works. You listed these works in your references. Examples include Fir-rad [5] from TMI 2026 and Lhr-rfl [18] from TMI 2024. Second, you must step outside the limits of reinforcement learning. You need to compare your model with current advanced optimization paradigms and other mainstream architectures. Specifically, you need to benchmark against top papers from 2025 and 2026. You must directly compare the NLG metrics with them on the MIMIC-CXR dataset. One example is the CVPR 2025 paper “Enhanced Contrastive Learning with Multi-view Longitudinal Data for Chest X-ray Report Generation”. This previous study proposed multi-view longitudinal contrastive learning. Another example is the AAAI 2025 paper “Radiology Report Generation via Multi-objective Preference Optimization”. This previous work used a multi-objective preference optimization mechanism. Without these comparisons on NLG metrics, the architectural superiority of this work will lack persuasiveness.
Please show the specific calculation process for the improvement data in Section IV.B. The text reports improvement values for BLEU-1 to BLEU-4 as 0.27%, 0.35%, 0.48% and 0.47%. It also reports a 0.17% improvement for METEOR. However, these numbers completely contradict the raw scores in Table I. They do not match the absolute differences. They also do not match the relative percentages. Please explain the real source of these numbers. Furthermore, please explain why the abstract describes the absolute ROUGE-L score of 0.518 as an improvement.
Please correct the inconsistent number of variables in Equation (8) and the text below it. The equation uses variables up to e6. However, the text mentions e7. In addition, please explain the 1/6 coefficient outside the formula. The sum of the weight parameters from e1 to e6 is 1. Under this condition, does this coefficient cause a logical error?



### Reviewer 2

Reviewer: 2


Comments to the Author
Strengths


The authors present a reinforcement learning-based framework (RL-ACRGNet) that integrates a DenseNet encoder, a multi-level LSTM decoder, and an off-policy actor–critic optimization strategy. The proposed architecture is well motivated and addresses the important challenge of improving semantic consistency and report coherence in automatic chest radiology report generation


Weaknesses


The authors compare the proposed method primarily against relatively old CNN-RNN and early Transformer-based approaches, while the literature review itself acknowledges several recent radiology report generation methods published in 2024–2026. The experimental section lacks comparison with stronger and more recent vision-language foundation models and large-scale Transformer-based report generation systems, making it difficult to assess the true state-of-the-art competitiveness of the proposed method.


2. The authors claim substantial improvements over existing methods; however, the reported gains are inconsistent with the numerical values presented in Table I. For example, the manuscript states improvements of only 0.47% in BLEU-4 and 0.17% in METEOR over the baseline RL method, whereas the actual differences in the table appear considerably larger. Such discrepancies raise concerns regarding result interpretation and reporting accuracy.


3. The authors provide insufficient methodological details for reproducibility. Important implementation aspects, including the exact DenseNet variant, attention formulation, reward-weight selection strategy, curriculum learning schedule, beam-search configuration, and reinforcement learning hyperparameter tuning, are either briefly described or omitted. Reproducing the reported performance would therefore be challenging.


4. The authors rely almost exclusively on standard natural language generation metrics (BLEU, METEOR, ROUGE-L) for evaluation. These metrics are known to correlate poorly with clinical correctness in radiology report generation. No clinically oriented evaluation, such as disease-label accuracy, RadGraph-based metrics, CheXbert/CheXpert evaluation, factual consistency assessment, or expert radiologist review, is provided to validate the clinical utility of the generated reports.


5. The authors employ an architecture centered on DenseNet and LSTM modules, which appears relatively conventional compared with current Transformer-based multimodal architectures. The novelty of the technical contribution is therefore limited, as the reinforcement learning formulation and actor–critic framework largely follow existing report generation literature, while the manuscript does not provide sufficient theoretical or empirical evidence demonstrating why the proposed design offers a fundamental advantage over modern Transformer-based alternatives.





### Reviewer 3

Reviewer: 3


Comments to the Author
This work proposes RL-ACRGNet, a reinforcement learning–based automatic chest X-ray report generation framework that combines a pretrained DenseNet encoder with a multilevel LSTM decoder under an off-policy actor–critic architecture. The method employs policy, value, and reward networks to optimize both local word generation and global report coherence through a composite metric-based reward function.


Experiments on the IU-Xray and MIMIC-CXR datasets show marginal improvements over existing methods in standard natural language generation metrics, aiming to enhance clinically relevant and semantically coherent radiology report generation.


Some shortcomings are listed as follows.


I. INTRODUCTION
1). The work mainly integrates existing DenseNet, LSTM, and actor-critic reinforcement learning components and lacks a clear exposition of how this integration provides novel methodological contributions over prior work in automatic chest X-ray report generation.
2). The introduction discusses the clinical importance of chest X-ray report generation, but it does not clearly establish the transition from task importance to the specific technical challenges of report generation.
3). Why does the introduction is largely organized by model categories (CNN, RNN, RL), but lacks a critical analysis of their limitations and how these limitations motivate the proposed framework.
4). The work provides limited in-depth analysis of why the proposed reinforcement learning strategy improves semantic consistency and clinical coherence.
5). What specific limitations of traditional sequence-to-sequence models are being referred to in the statement “By addressing the limitations of traditional sequence-to-sequence models…”? The introduction does not clearly define these limitations or explain how the proposed hybrid framework addresses them.
III. PROPOSED METHOD
6).  The work does not clearly describe how image features are encoded, how the actor-critic modules interact during training, and how the generated reports are produced during inference.
7). The method section describes individual network components in isolation, but does not explain how each module contributes to addressing the stated challenges in the introduction.
IV. RESULTS AND DISCUSSION
8). The experimental evaluation is insufficiently comprehensive, as the work does not compare against several recent state-of-the-art methods.
9) Statistical significance testing and computational complexity analysis are missing.





### Reviewer 4

Reviewer: 4


Comments to the Author
This manuscript investigates the task of automatic chest X-ray report generation by presenting a network named RL-ACRGNet. The proposed method integrates a pre-trained DenseNet image encoder, a multi-level LSTM text decoder with multi-head attention, and an off-policy actor-critic reinforcement learning framework trained via curriculum learning. To provide disease localization and tags, the model utilizes Grad-CAM to divide the chest image into 6 anatomical regions. The approach is evaluated on two baseline datasets: IU-Xray and MIMIC-CXR. The experimental results show that the model achieves performance improvements over several baseline methods in text-matching metrics (such as BLEU), though it does not outperform all compared models in every metric (e.g., ROUGE-L on MIMIC-CXR).




Strengths
Compared to conventional cross-entropy-based models, the reinforcement learning framework optimizes the generated text for global coherence and visual-semantic alignment through its value and reward networks.  
The inclusion of curriculum learning, which trains the model from easier to more difficult sequences, effectively mitigates the convergence issues in reinforcement learning typically caused by the large vocabulary action space in medical text generation.


Weaknesses
The manuscript contains only 2 tables in the experimental section (Table I for SOTA comparison and Table II for ablation studies). It lacks quantitative tracking for hyperparameter sensitivity (e.g., the tuning of weights $e_1$ to $e_6$ in Eq. 8), computational complexity, or inference execution time.
Out of the 5 figures provided, Figures 1 to 4 are solely architectural diagrams. The actual experimental visualization is restricted to a single qualitative figure (Fig. 5) presenting only two cases, lacking a broader statistical error analysis or discussion on failure cases.
The evaluated state-of-the-art baselines (e.g., AdaAttn, R2Gen, PPKED) primarily rely on traditional CNN-RNN or standard Transformer frameworks.
 Given the current paradigm, benchmarking against fine-tuned medical LLMs or vision-language models for report generation is highly expected, yet missing in this study.
Technically, the model adheres to a somewhat legacy "DenseNet + LSTM" setup without incorporating advanced modern alignment paradigms.
Although an off-policy actor-critic mechanism with curriculum learning is implemented, the text lacks a deep quantitative analysis of the RL dynamics. Crucial evaluations, such as reward convergence curves, advantage function trajectories, or a targeted linguistic analysis of how RL modifies medical phrasing compared to cross-entropy baselines, are omitted.
