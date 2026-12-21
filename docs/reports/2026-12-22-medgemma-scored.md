# Run report: full, 2026-12-21 18:43:41

Kaggle kernel: `sumitjhaa/chexreport-v2-full-part3-ext` (second account): session 3's rows kept by RESUME (its own SFT, X41), plus MedGemma's 590 reports scored as `ext_medgemma` (X42). Times in the report are UTC.

- **Run:** full
- **Started (UTC):** 2026-12-21 18:43:41
- **Commit:** 03d9e82
- **Device:** Tesla T4
- **Python:** 3.13.16
- **Packages:** torch 2.11.0+cu130, transformers 4.57.6, peft 0.18.1, numpy 2.1.3, f1chexbert 0.0.2, radgraph 0.1.18
- **Finished (UTC):** 2026-12-21 18:47:23
- **Session hours:** 0.07

## Settings

- `MAX_STUDIES` = 0
- `SFT_EPOCHS` = 8
- `RL_STEPS` = 150
- `B` = 8
- `G` = 4
- `REWARDS` = setdist+chexbert+radgraph
- `SEEDS` = 0
- `VARIANTS` = distill_only,privileged,g2,vcrl,abnormal

## Rows

|  | BLEU-4 | CheXbert-F1-micro-14 | CheXbert-F1-micro-5 | CheXbert-example-F1 | RadGraph-F1-partial | mean_words | distinct_reports | repeat_4gram_rate | hedge_rate | minutes | peak GB | finished |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| floor_most_common | 0.047 | 0.540 | 0.000 | 0.538 | 0.269 | 14.000 | 1 | 0.000 | 0.000 | – | – | 2026-12-16 12:31:04 |
| floor_nearest | 0.092 | 0.364 | 0.129 | 0.375 | 0.283 | 29.644 | 385 | 0.020 | 0.069 | – | – | 2026-12-16 12:33:02 |
| floor_wrong_patient | 0.070 | 0.341 | 0.089 | 0.359 | 0.264 | 28.225 | 398 | 0.019 | 0.049 | – | – | 2026-12-16 12:34:58 |
| template | 0.066 | 0.402 | 0.318 | 0.425 | 0.255 | 29.271 | 20 | 0.000 | 0.227 | – | – | 2026-12-16 12:39:05 |
| sft | 0.048 | 0.578 | 0.322 | 0.562 | 0.263 | 14.192 | 7 | 0.000 | 0.000 | – | – | 2026-12-16 13:46:44 |
| teacher_sft | 0.051 | 0.588 | 0.379 | 0.569 | 0.268 | 14.646 | 15 | 0.002 | 0.000 | – | – | 2026-12-16 15:07:07 |
| distill_only_s0 | 0.046 | 0.583 | 0.321 | 0.563 | 0.263 | 13.836 | 6 | 0.000 | 0.000 | 93.410 | 8.040 | 2026-12-16 16:57:36 |
| privileged_s0 | 0.048 | 0.540 | 0.000 | 0.538 | 0.353 | 14.685 | 2 | 0.000 | 0.000 | 72.923 | 4.750 | 2026-12-16 18:24:56 |
| g2_s0 | 0.062 | 0.580 | 0.300 | 0.564 | 0.314 | 15.385 | 13 | 0.000 | 0.000 | 43.217 | 4.730 | 2026-12-16 19:25:15 |
| vcrl_s0 | 0.041 | 0.579 | 0.314 | 0.562 | 0.354 | 13.083 | 4 | 0.000 | 0.000 | 72.612 | 4.750 | 2026-12-16 20:52:39 |
| abnormal_s0 | 0.083 | 0.583 | 0.314 | 0.562 | 0.367 | 17.846 | 8 | 0.002 | 0.000 | 80.485 | 4.750 | 2026-12-16 22:30:08 |
| ext_medgemma | 0.084 | 0.582 | 0.269 | 0.566 | 0.371 | 31.532 | 117 | 0.014 | 0.007 | – | – | 2026-12-21 18:47:13 |

## Observations (fixed rules)

- 1 of 5 trained rows score the most-common-report floor (0.538 CheXbert example F1), so they show no learning signal: privileged_s0.
- CheXbert micro-F1 over the 5 main findings is 0 for privileged_s0: their 14-label score is No Finding credit.
- Rows where 20% or more of the reports hedge: template 23%.
- Probe used: plain, validation AUROC 0.783; the other 0.708.
- Reordering sentences (589 studies), which keeps the meaning, drops these below 0.9: BLEU-4.
- Planted error 'laterality' (130 studies) leaves these at 0.9 or more: setdist, chexbert, radgraph, BLEU-4.
- Planted error 'negate' (507 studies) leaves these at 0.9 or more: setdist.
- Planted error 'drop' (589 studies) leaves these at 0.9 or more: setdist.
- Planted error 'insert' (590 studies) leaves these at 0.9 or more: setdist.
- Slowest trained row: distill_only_s0, 93.4 min. Peak memory: 8.04 GB.

## Test results on IU-Xray (R2Gen split); training minutes and peak GB on one Tesla T4

|  | BLEU-4 | METEOR | ROUGE-L | CIDEr | CheXbert-F1-micro-14 | CheXbert-F1-macro-14 | CheXbert-F1-micro-5 | CheXbert-P-micro-14 | CheXbert-R-micro-14 | CheXbert-example-F1 | RadGraph-F1-partial | setdist | mean_words | copied_train_report_rate | repeat_4gram_rate | hedge_rate | train_min | peak_gb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| floor_most_common | 0.047 | 0.092 | 0.229 | 0.318 | 0.540 | 0.050 | 0.000 | 0.539 | 0.542 | 0.538 | 0.269 | 0.557 | 14.000 | 1.000 | 0.000 | 0.000 | – | – |
| floor_nearest | 0.092 | 0.141 | 0.249 | 0.359 | 0.364 | 0.109 | 0.129 | 0.402 | 0.332 | 0.375 | 0.283 | 0.587 | 29.644 | 1.000 | 0.020 | 0.069 | – | – |
| floor_wrong_patient | 0.070 | 0.126 | 0.226 | 0.255 | 0.341 | 0.078 | 0.089 | 0.341 | 0.341 | 0.359 | 0.264 | 0.574 | 28.225 | 0.464 | 0.019 | 0.049 | – | – |
| template | 0.066 | 0.116 | 0.217 | 0.271 | 0.402 | 0.203 | 0.318 | 0.340 | 0.491 | 0.425 | 0.255 | 0.562 | 29.271 | 1.000 | 0.000 | 0.227 | – | – |
| sft | 0.048 | 0.092 | 0.229 | 0.318 | 0.578 | 0.099 | 0.322 | 0.570 | 0.586 | 0.562 | 0.263 | 0.555 | 14.192 | 0.895 | 0.000 | 0.000 | – | – |
| teacher_sft | 0.051 | 0.096 | 0.234 | 0.321 | 0.588 | 0.141 | 0.379 | 0.573 | 0.605 | 0.569 | 0.268 | 0.563 | 14.646 | 0.885 | 0.002 | 0.000 | – | – |
| distill_only_s0 | 0.046 | 0.091 | 0.228 | 0.318 | 0.583 | 0.113 | 0.321 | 0.579 | 0.588 | 0.563 | 0.263 | 0.555 | 13.836 | 0.892 | 0.000 | 0.000 | 93.410 | 8.040 |
| privileged_s0 | 0.048 | 0.118 | 0.269 | 0.251 | 0.540 | 0.050 | 0.000 | 0.539 | 0.542 | 0.538 | 0.353 | 0.681 | 14.685 | 0.105 | 0.000 | 0.000 | 72.923 | 4.750 |
| g2_s0 | 0.062 | 0.112 | 0.250 | 0.313 | 0.580 | 0.086 | 0.300 | 0.579 | 0.581 | 0.564 | 0.314 | 0.615 | 15.385 | 0.739 | 0.000 | 0.000 | 43.217 | 4.730 |
| vcrl_s0 | 0.041 | 0.113 | 0.262 | 0.239 | 0.579 | 0.086 | 0.314 | 0.578 | 0.581 | 0.562 | 0.354 | 0.670 | 13.083 | 0.534 | 0.000 | 0.000 | 72.612 | 4.750 |
| abnormal_s0 | 0.083 | 0.129 | 0.302 | 0.358 | 0.583 | 0.087 | 0.314 | 0.585 | 0.581 | 0.562 | 0.367 | 0.668 | 17.846 | 0.000 | 0.002 | 0.000 | 80.485 | 4.750 |
| ext_medgemma | 0.084 | 0.156 | 0.276 | 0.253 | 0.582 | 0.190 | 0.269 | 0.569 | 0.596 | 0.566 | 0.371 | 0.600 | 31.532 | 0.000 | 0.014 | 0.007 | – | – |

## Does the writer use the image? (E46, E68, E69)

|  | visual_benefit_nll | label_flip_rate | blank_distinct | label_follow_rate | image_only_flip_rate |
| --- | --- | --- | --- | --- | --- |
| sft | 0.021 | 0.212 | 1.000 | 0.555 | 0.036 |
| distill_only_s0 | 0.020 | 0.205 | 1.000 | 0.557 | 0.020 |
| privileged_s0 | 0.017 | 0.000 | 1.000 | 0.500 | 0.000 |
| g2_s0 | 0.023 | 0.186 | 1.000 | 0.553 | 0.020 |
| vcrl_s0 | 0.026 | 0.193 | 1.000 | 0.556 | 0.000 |
| abnormal_s0 | 0.026 | 0.210 | 1.000 | 0.558 | 0.007 |

## Each row against SFT: per-study mean difference [95% CI], p (Holm-adjusted p) (E45)

|  | example_f1 | setdist | radgraph |
| --- | --- | --- | --- |
| distill_only_s0 vs sft | +0.0015 [-0.0037, +0.0058] p=0.492 (1.000) | -0.0002 [-0.0013, +0.0010] p=0.774 (0.774) | -0.0001 [-0.0018, +0.0017] p=0.996 (0.996) |
| privileged_s0 vs sft | -0.0241 [-0.0396, -0.0095] p=0.002 (0.012) | +0.1252 [+0.1171, +0.1326] p=0.000 (0.000) | +0.0900 [+0.0749, +0.1049] p=0.000 (0.000) |
| g2_s0 vs sft | +0.0018 [-0.0064, +0.0093] p=0.700 (1.000) | +0.0601 [+0.0521, +0.0684] p=0.000 (0.000) | +0.0515 [+0.0379, +0.0647] p=0.000 (0.000) |
| vcrl_s0 vs sft | -0.0004 [-0.0036, +0.0028] p=0.860 (1.000) | +0.1144 [+0.1065, +0.1217] p=0.000 (0.000) | +0.0908 [+0.0756, +0.1061] p=0.000 (0.000) |
| abnormal_s0 vs sft | -0.0004 [-0.0036, +0.0028] p=0.860 (1.000) | +0.1124 [+0.1053, +0.1190] p=0.000 (0.000) | +0.1044 [+0.0929, +0.1149] p=0.000 (0.000) |
| teacher_sft vs sft | +0.0066 [-0.0001, +0.0139] p=0.052 (0.260) | +0.0074 [+0.0046, +0.0105] p=0.000 (0.000) | +0.0047 [+0.0011, +0.0085] p=0.012 (0.036) |
| template vs sft | -0.1370 [-0.1728, -0.1009] p=0.000 (0.000) | +0.0069 [+0.0001, +0.0138] p=0.050 (0.100) | -0.0080 [-0.0196, +0.0037] p=0.170 (0.340) |

## Each variant against its matched control, the run it differs from in one thing (E77)

|  |
| --- |

## Example F1, row minus SFT, by kind of test study [95% CI] (E67)

|  | abnormal (n=171) | normal (n=419) | unseen (n=316) | seen (n=274) |
| --- | --- | --- | --- | --- |
| distill_only_s0 | +0.0051 [-0.0107, +0.0207] | +0.0000 [+0.0000, +0.0000] | +0.0027 [-0.0074, +0.0104] | +0.0000 [+0.0000, +0.0000] |
| privileged_s0 | -0.1181 [-0.1610, -0.0793] | +0.0143 [+0.0048, +0.0263] | -0.0513 [-0.0761, -0.0302] | +0.0073 [-0.0109, +0.0255] |
| g2_s0 | -0.0115 [-0.0314, +0.0045] | +0.0072 [+0.0000, +0.0167] | -0.0031 [-0.0151, +0.0082] | +0.0073 [+0.0000, +0.0182] |
| vcrl_s0 | -0.0014 [-0.0125, +0.0084] | +0.0000 [+0.0000, +0.0000] | -0.0007 [-0.0074, +0.0049] | +0.0000 [+0.0000, +0.0000] |
| abnormal_s0 | -0.0014 [-0.0125, +0.0084] | +0.0000 [+0.0000, +0.0000] | -0.0007 [-0.0074, +0.0049] | +0.0000 [+0.0000, +0.0000] |
| teacher_sft | +0.0228 [+0.0010, +0.0496] | +0.0000 [+0.0000, +0.0000] | +0.0124 [+0.0000, +0.0259] | +0.0000 [+0.0000, +0.0000] |
| template | +0.0673 [+0.0303, +0.1068] | -0.2204 [-0.2665, -0.1782] | -0.0311 [-0.0775, +0.0110] | -0.2591 [-0.3127, -0.2056] |

## Each measure on perturbed references against the originals; near 1 means the error went unnoticed (E70)

|  | n | setdist | chexbert | radgraph | BLEU-4 |
| --- | --- | --- | --- | --- | --- |
| shuffle | 589.000 | 0.999 | 0.931 | 0.929 | 0.813 |
| laterality | 130.000 | 0.996 | 0.998 | 0.953 | 0.913 |
| negate | 507.000 | 0.938 | 0.322 | 0.867 | 0.849 |
| drop | 589.000 | 0.917 | 0.850 | 0.765 | 0.710 |
| insert | 590.000 | 0.957 | 0.266 | 0.871 | 0.817 |

## Expected best example F1 among k samples, first 100 test studies (E74)

|  | best_of_1 | best_of_2 | best_of_4 | best_of_8 |
| --- | --- | --- | --- | --- |
| sft | 0.404 | 0.568 | 0.695 | 0.789 |
| distill_only_s0 | 0.379 | 0.530 | 0.657 | 0.745 |
| privileged_s0 | 0.505 | 0.522 | 0.524 | 0.524 |
| g2_s0 | 0.450 | 0.555 | 0.628 | 0.697 |
| vcrl_s0 | 0.519 | 0.552 | 0.574 | 0.595 |
| abnormal_s0 | 0.485 | 0.555 | 0.608 | 0.672 |

## Label metrics with every report cut to the SFT report's length (E47)

|  | CheXbert-P-micro-14 | CheXbert-R-micro-14 | CheXbert-F1-micro-14 | CheXbert-example-F1 | mean_words |
| --- | --- | --- | --- | --- | --- |
| sft | 0.570 | 0.586 | 0.578 | 0.562 | 14.192 |
| distill_only_s0 | 0.578 | 0.584 | 0.581 | 0.562 | 13.786 |
| privileged_s0 | 0.539 | 0.542 | 0.540 | 0.538 | 10.210 |
| g2_s0 | 0.577 | 0.581 | 0.579 | 0.562 | 12.371 |
| vcrl_s0 | 0.578 | 0.581 | 0.579 | 0.562 | 11.278 |
| abnormal_s0 | 0.578 | 0.581 | 0.579 | 0.562 | 9.993 |
| teacher_sft | 0.578 | 0.584 | 0.581 | 0.563 | 13.617 |
| template | 0.468 | 0.441 | 0.454 | 0.461 | 12.903 |

## Cost per row (SFT: 48.4 min, 0.233 s per report) (E48)

|  | trainable params (M) | G | train min | peak GB | RL tokens (M) | s / report |
| --- | --- | --- | --- | --- | --- | --- |
| distill_only_s0 | 10.093 | 4.000 | 93.410 | 8.040 | 0.207 | 0.184 |
| privileged_s0 | 10.093 | 4.000 | 72.923 | 4.750 | 0.159 | 0.196 |
| g2_s0 | 10.093 | 2.000 | 43.217 | 4.730 | 0.100 | 0.213 |
| vcrl_s0 | 10.093 | 4.000 | 72.612 | 4.750 | 0.173 | 0.195 |
| abnormal_s0 | 10.093 | 4.000 | 80.485 | 4.750 | 0.199 | 0.228 |

## The SFT writer with every probe threshold shifted, in logits; + means more findings (E38)

|  | CheXbert-P-micro-14 | CheXbert-R-micro-14 | CheXbert-F1-micro-14 | CheXbert-example-F1 | mean_words |
| --- | --- | --- | --- | --- | --- |
| -1 | 0.559 | 0.569 | 0.564 | 0.551 | 14.154 |
| +0 | 0.570 | 0.586 | 0.578 | 0.562 | 14.192 |
| +1 | 0.536 | 0.545 | 0.541 | 0.520 | 13.869 |

## The findings probe as used and as the ablation; the one with the higher validation AUROC is used (E3, E65)

|  | omission | epochs | auroc_train | auroc_val | auroc_test | f1_micro_test | ece | brier | temperature | ece_scaled | brier_scaled |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| used | False | 11 | 0.855 | 0.783 | 0.791 | 0.382 | 0.205 | 0.117 | 0.861 | 0.193 | 0.115 |
| ablation | True | 9 | 0.753 | 0.708 | 0.713 | 0.220 | 0.536 | 0.463 | 4.482 | 0.496 | 0.337 |

## Do the measures rank the rows alike? Kendall tau between the rankings (E73)

|  | CheXbert-F1-micro-14 | CheXbert-F1-micro-5 | CheXbert-F1-macro-14 | CheXbert-example-F1 | RadGraph-F1-partial | setdist | BLEU-4 | example F1, abnormal studies |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CheXbert-F1-micro-14 | 1.000 | 0.327 | 0.214 | 0.691 | 0.143 | -0.214 | -0.071 | 0.182 |
| CheXbert-F1-micro-5 | 0.327 | 1.000 | 0.691 | 0.333 | -0.255 | -0.546 | -0.036 | 0.704 |
| CheXbert-F1-macro-14 | 0.214 | 0.691 | 1.000 | 0.182 | -0.500 | -0.571 | 0.143 | 0.982 |
| CheXbert-example-F1 | 0.691 | 0.333 | 0.182 | 1.000 | -0.036 | -0.327 | -0.109 | 0.185 |
| RadGraph-F1-partial | 0.143 | -0.255 | -0.500 | -0.036 | 1.000 | 0.643 | 0.071 | -0.546 |
| setdist | -0.214 | -0.546 | -0.571 | -0.327 | 0.643 | 1.000 | 0.143 | -0.546 |
| BLEU-4 | -0.071 | -0.036 | 0.143 | -0.109 | 0.071 | 0.143 | 1.000 | 0.109 |
| example F1, abnormal studies | 0.182 | 0.704 | 0.982 | 0.185 | -0.546 | -0.546 | 0.109 | 1.000 |

## F1 per finding: template, SFT and abnormal_s0

|  | template | sft | abnormal_s0 | n_ref |
| --- | --- | --- | --- | --- |
| Enlarged Cardiomediastinum | 0.139 | 0.129 | 0.000 | 28 |
| Cardiomegaly | 0.384 | 0.492 | 0.472 | 61 |
| Lung Opacity | 0.355 | 0.028 | 0.000 | 57 |
| Lung Lesion | 0.111 | 0.000 | 0.000 | 17 |
| Edema | 0.000 | 0.000 | 0.000 | 7 |
| Consolidation | 0.222 | 0.000 | 0.000 | 3 |
| Pneumonia | 0.000 | 0.000 | 0.000 | 1 |
| Atelectasis | 0.233 | 0.000 | 0.000 | 37 |
| Pneumothorax | 0.000 | 0.000 | 0.000 | 5 |
| Pleural Effusion | 0.400 | 0.000 | 0.000 | 15 |
| Pleural Other | 0.047 | 0.000 | 0.000 | 7 |
| Fracture | 0.118 | 0.000 | 0.000 | 15 |
| Support Devices | 0.121 | 0.000 | 0.000 | 16 |
| No Finding | 0.715 | 0.740 | 0.744 | 318 |

## Found, missed and invented, per finding, on test (E50)

|  | sft found | sft missed | sft invented | abnormal_s0 found | abnormal_s0 missed | abnormal_s0 invented |
| --- | --- | --- | --- | --- | --- | --- |
| Enlarged Cardiomediastinum | 2 | 26 | 1 | 0 | 28 | 0 |
| Cardiomegaly | 29 | 32 | 28 | 29 | 32 | 33 |
| Lung Opacity | 1 | 56 | 14 | 0 | 57 | 0 |
| Lung Lesion | 0 | 17 | 0 | 0 | 17 | 0 |
| Edema | 0 | 7 | 0 | 0 | 7 | 0 |
| Consolidation | 0 | 3 | 0 | 0 | 3 | 0 |
| Pneumonia | 0 | 1 | 0 | 0 | 1 | 0 |
| Atelectasis | 0 | 37 | 0 | 0 | 37 | 0 |
| Pneumothorax | 0 | 5 | 3 | 0 | 5 | 0 |
| Pleural Effusion | 0 | 15 | 0 | 0 | 15 | 0 |
| Pleural Other | 0 | 7 | 0 | 0 | 7 | 0 |
| Fracture | 0 | 15 | 0 | 0 | 15 | 0 |
| Support Devices | 0 | 16 | 0 | 0 | 16 | 0 |
| No Finding | 312 | 6 | 213 | 312 | 6 | 209 |
