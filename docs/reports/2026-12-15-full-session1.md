# Run report: full, 2026-12-15 05:37:36

- **Run:** full
- **Started (UTC):** 2026-12-15 05:37:36
- **Commit:** 8fc5332
- **Device:** Tesla T4
- **Python:** 3.13.16
- **Packages:** torch 2.11.0+cu130, transformers 4.57.6, peft 0.18.1, numpy 2.1.3, f1chexbert 0.0.2, radgraph 0.1.18
- **Finished (UTC):** 2026-12-15 16:55:51
- **Session hours:** 11.30
- **Kernel:** sumitjha57/chexreport-v2-full
- **Session minutes (Kaggle log):** 679

## Settings

- `MAX_STUDIES` = 0
- `SFT_EPOCHS` = 8
- `RL_STEPS` = 150
- `B` = 8
- `G` = 4
- `REWARDS` = setdist+chexbert+radgraph
- `SEEDS` = 0
- `VARIANTS` = dapo,sum,dara,value,value_sentence,align_sentence,ref,clipcov,random,rft,sft_more,distill,distill_only,privileged,g2,vcrl,abnormal

## Rows

|  | BLEU-4 | CheXbert-F1-micro-14 | CheXbert-F1-micro-5 | CheXbert-example-F1 | RadGraph-F1-partial | mean_words | distinct_reports | repeat_4gram_rate | hedge_rate | minutes | peak GB | finished |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| floor_most_common | 0.047 | 0.540 | 0.000 | 0.538 | 0.269 | 14.000 | 1 | 0.000 | 0.000 | – | – | 2026-12-15 05:51:17 |
| floor_nearest | 0.092 | 0.364 | 0.129 | 0.375 | 0.283 | 29.644 | 385 | 0.020 | 0.069 | – | – | 2026-12-15 05:53:18 |
| floor_wrong_patient | 0.070 | 0.341 | 0.089 | 0.359 | 0.264 | 28.225 | 398 | 0.019 | 0.049 | – | – | 2026-12-15 05:55:18 |
| template | 0.066 | 0.402 | 0.318 | 0.425 | 0.255 | 29.271 | 20 | 0.000 | 0.227 | – | – | 2026-12-15 05:59:32 |
| sft | 0.064 | 0.176 | 0.138 | 0.161 | 0.248 | 20.239 | 14 | 0.014 | 0.063 | – | – | 2026-12-15 07:02:33 |
| teacher_sft | 0.051 | 0.565 | 0.352 | 0.565 | 0.267 | 14.953 | 22 | 0.007 | 0.000 | – | – | 2026-12-15 08:28:08 |
| dapo_s0 | 0.049 | 0.574 | 0.277 | 0.558 | 0.354 | 14.103 | 7 | 0.000 | 0.000 | 75.770 | 4.750 | 2026-12-15 09:59:50 |
| sum_s0 | 0.053 | 0.589 | 0.312 | 0.569 | 0.336 | 21.669 | 12 | 0.000 | 0.000 | 77.116 | 4.750 | 2026-12-15 11:34:22 |
| dara_s0 | 0.052 | 0.547 | 0.061 | 0.541 | 0.357 | 14.685 | 3 | 0.000 | 0.000 | 70.060 | 4.750 | 2026-12-15 12:58:50 |
| value_s0 | 0.106 | 0.540 | 0.000 | 0.538 | 0.364 | 21.185 | 7 | 0.000 | 0.000 | 74.475 | 4.760 | 2026-12-15 14:57:18 |
| value_sentence_s0 | 0.091 | 0.579 | 0.309 | 0.562 | 0.351 | 23.161 | 9 | 0.000 | 0.000 | 73.555 | 4.760 | 2026-12-15 16:55:31 |

## Observations (fixed rules)

- 2 of 5 trained rows score the most-common-report floor (0.538 CheXbert example F1), so they show no learning signal: dara_s0, value_s0.
- CheXbert micro-F1 over the 5 main findings is 0 for value_s0: their 14-label score is No Finding credit.
- Rows where 20% or more of the reports hedge: template 23%.
- Probe used: plain, validation AUROC 0.783; the other 0.708.
- Reordering sentences (589 studies), which keeps the meaning, drops these below 0.9: BLEU-4.
- Planted error 'laterality' (130 studies) leaves these at 0.9 or more: setdist, chexbert, radgraph, BLEU-4.
- Planted error 'negate' (507 studies) leaves these at 0.9 or more: setdist.
- Planted error 'drop' (589 studies) leaves these at 0.9 or more: setdist.
- Planted error 'insert' (590 studies) leaves these at 0.9 or more: setdist.
- Slowest trained row: sum_s0, 77.1 min. Peak memory: 4.76 GB.
- Rows not done (time budget, or not reached): abnormal_s0, align_sentence_s0, clipcov_s0, distill_only_s0, distill_s0, g2_s0, privileged_s0, random_s0, ref_s0, rft_s0, sft_more_s0, vcrl_s0.

## Test results on IU-Xray (R2Gen split); training minutes and peak GB on one T4

|  | BLEU-4 | METEOR | ROUGE-L | CIDEr | CheXbert-F1-micro-14 | CheXbert-F1-macro-14 | CheXbert-F1-micro-5 | CheXbert-P-micro-14 | CheXbert-R-micro-14 | CheXbert-example-F1 | RadGraph-F1-partial | setdist | mean_words | copied_train_report_rate | repeat_4gram_rate | hedge_rate | train_min | peak_gb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| floor_most_common | 0.047 | 0.092 | 0.229 | 0.318 | 0.540 | 0.050 | 0.000 | 0.539 | 0.542 | 0.538 | 0.269 | 0.557 | 14.000 | 1.000 | 0.000 | 0.000 | – | – |
| floor_nearest | 0.092 | 0.141 | 0.249 | 0.359 | 0.364 | 0.109 | 0.129 | 0.402 | 0.332 | 0.375 | 0.283 | 0.587 | 29.644 | 1.000 | 0.020 | 0.069 | – | – |
| floor_wrong_patient | 0.070 | 0.126 | 0.226 | 0.255 | 0.341 | 0.078 | 0.089 | 0.341 | 0.341 | 0.359 | 0.264 | 0.574 | 28.225 | 0.464 | 0.019 | 0.049 | – | – |
| template | 0.066 | 0.116 | 0.217 | 0.271 | 0.402 | 0.203 | 0.318 | 0.340 | 0.491 | 0.425 | 0.255 | 0.562 | 29.271 | 1.000 | 0.000 | 0.227 | – | – |
| sft | 0.064 | 0.100 | 0.220 | 0.317 | 0.176 | 0.038 | 0.138 | 0.175 | 0.177 | 0.161 | 0.248 | 0.554 | 20.239 | 0.885 | 0.014 | 0.063 | – | – |
| teacher_sft | 0.051 | 0.094 | 0.232 | 0.322 | 0.565 | 0.149 | 0.352 | 0.515 | 0.627 | 0.565 | 0.267 | 0.554 | 14.953 | 0.888 | 0.007 | 0.000 | – | – |
| dapo_s0 | 0.049 | 0.116 | 0.269 | 0.312 | 0.574 | 0.083 | 0.277 | 0.573 | 0.576 | 0.558 | 0.354 | 0.673 | 14.103 | 0.327 | 0.000 | 0.000 | 75.770 | 4.750 |
| sum_s0 | 0.053 | 0.131 | 0.214 | 0.200 | 0.589 | 0.109 | 0.312 | 0.575 | 0.603 | 0.569 | 0.336 | 0.609 | 21.669 | 0.892 | 0.000 | 0.000 | 77.116 | 4.750 |
| dara_s0 | 0.052 | 0.118 | 0.273 | 0.338 | 0.547 | 0.059 | 0.061 | 0.546 | 0.549 | 0.541 | 0.357 | 0.680 | 14.685 | 0.092 | 0.000 | 0.000 | 70.060 | 4.750 |
| value_s0 | 0.106 | 0.147 | 0.286 | 0.417 | 0.540 | 0.050 | 0.000 | 0.539 | 0.542 | 0.538 | 0.364 | 0.653 | 21.185 | 0.173 | 0.000 | 0.000 | 74.475 | 4.760 |
| value_sentence_s0 | 0.091 | 0.162 | 0.276 | 0.352 | 0.579 | 0.086 | 0.309 | 0.578 | 0.581 | 0.562 | 0.351 | 0.613 | 23.161 | 0.858 | 0.000 | 0.000 | 73.555 | 4.760 |

## Does the writer use the image? (E46, E68, E69)

|  | visual_benefit_nll | label_flip_rate | blank_distinct | label_follow_rate | image_only_flip_rate | value_auc | value_gap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sft | 0.015 | 0.486 | 1.000 | 0.448 | 0.046 | – | – |
| dapo_s0 | 0.019 | 0.159 | 1.000 | 0.547 | 0.029 | – | – |
| sum_s0 | 0.020 | 0.195 | 1.000 | 0.575 | 0.005 | – | – |
| dara_s0 | 0.019 | 0.027 | 1.000 | 0.508 | 0.003 | – | – |
| value_s0 | 0.020 | 0.000 | 1.000 | 0.505 | 0.010 | 0.510 | 0.004 |
| value_sentence_s0 | 0.020 | 0.186 | 1.000 | 0.555 | 0.014 | 0.492 | 0.004 |

## Each row against SFT: per-study mean difference [95% CI], p (Holm-adjusted p) (E45)

|  | example_f1 | setdist | radgraph |
| --- | --- | --- | --- |
| dapo_s0 vs sft | +0.3972 [+0.3537, +0.4423] p=0.000 (0.000) | +0.1196 [+0.1109, +0.1282] p=0.000 (0.000) | +0.1061 [+0.0896, +0.1219] p=0.000 (0.000) |
| sum_s0 vs sft | +0.4082 [+0.3652, +0.4541] p=0.000 (0.000) | +0.0549 [+0.0427, +0.0675] p=0.000 (0.000) | +0.0881 [+0.0680, +0.1089] p=0.000 (0.000) |
| dara_s0 vs sft | +0.3806 [+0.3357, +0.4265] p=0.000 (0.000) | +0.1264 [+0.1181, +0.1346] p=0.000 (0.000) | +0.1090 [+0.0928, +0.1245] p=0.000 (0.000) |
| value_s0 vs sft | +0.3772 [+0.3327, +0.4229] p=0.000 (0.000) | +0.0995 [+0.0902, +0.1085] p=0.000 (0.000) | +0.1160 [+0.0999, +0.1307] p=0.000 (0.000) |
| value_sentence_s0 vs sft | +0.4009 [+0.3580, +0.4474] p=0.000 (0.000) | +0.0592 [+0.0467, +0.0704] p=0.000 (0.000) | +0.1025 [+0.0819, +0.1219] p=0.000 (0.000) |
| teacher_sft vs sft | +0.4044 [+0.3625, +0.4493] p=0.000 (0.000) | +0.0002 [-0.0074, +0.0077] p=0.948 (0.948) | +0.0190 [+0.0095, +0.0281] p=0.000 (0.000) |
| template vs sft | +0.2643 [+0.2116, +0.3246] p=0.000 (0.000) | +0.0085 [-0.0008, +0.0183] p=0.074 (0.148) | +0.0068 [-0.0075, +0.0217] p=0.354 (0.354) |

## Each variant against its matched control, the run it differs from in one thing (E77)

|  | example_f1 | setdist | radgraph |
| --- | --- | --- | --- |
| dapo_s0 vs sft | +0.3972 [+0.3537, +0.4423] p=0.000 (0.000) | +0.1196 [+0.1109, +0.1282] p=0.000 (0.000) | +0.1061 [+0.0896, +0.1219] p=0.000 (0.000) |
| sum_s0 vs dapo_s0 | +0.0109 [+0.0021, +0.0217] p=0.012 (0.024) | -0.0647 [-0.0724, -0.0572] p=0.000 (0.000) | -0.0180 [-0.0283, -0.0070] p=0.000 (0.000) |
| dara_s0 vs dapo_s0 | -0.0167 [-0.0294, -0.0045] p=0.014 (0.024) | +0.0068 [+0.0042, +0.0090] p=0.000 (0.000) | +0.0029 [+0.0000, +0.0059] p=0.046 (0.092) |
| value_s0 vs sum_s0 | -0.0309 [-0.0480, -0.0150] p=0.000 (0.000) | +0.0446 [+0.0347, +0.0536] p=0.000 (0.000) | +0.0278 [+0.0131, +0.0412] p=0.000 (0.000) |
| value_sentence_s0 vs value_s0 | +0.0237 [+0.0095, +0.0387] p=0.002 (0.006) | -0.0403 [-0.0503, -0.0312] p=0.000 (0.000) | -0.0134 [-0.0283, +0.0019] p=0.084 (0.092) |

## Example F1, row minus SFT, by kind of test study [95% CI] (E67)

|  | abnormal (n=171) | normal (n=419) | unseen (n=316) | seen (n=274) |
| --- | --- | --- | --- | --- |
| dapo_s0 | -0.0719 [-0.1207, -0.0242] | +0.5887 [+0.5394, +0.6325] | +0.1752 [+0.1320, +0.2239] | +0.6533 [+0.5876, +0.7226] |
| sum_s0 | -0.0225 [-0.0736, +0.0321] | +0.5839 [+0.5338, +0.6285] | +0.1956 [+0.1522, +0.2434] | +0.6533 [+0.5876, +0.7263] |
| dara_s0 | -0.1528 [-0.2025, -0.1053] | +0.5982 [+0.5513, +0.6389] | +0.1378 [+0.0890, +0.1905] | +0.6606 [+0.5985, +0.7264] |
| value_s0 | -0.1643 [-0.2142, -0.1183] | +0.5982 [+0.5513, +0.6389] | +0.1315 [+0.0832, +0.1848] | +0.6606 [+0.5985, +0.7264] |
| value_sentence_s0 | -0.0534 [-0.1021, -0.0041] | +0.5863 [+0.5370, +0.6301] | +0.1821 [+0.1392, +0.2301] | +0.6533 [+0.5876, +0.7226] |
| teacher_sft | -0.0354 [-0.0878, +0.0157] | +0.5839 [+0.5338, +0.6285] | +0.1913 [+0.1470, +0.2381] | +0.6502 [+0.5846, +0.7214] |
| template | +0.0211 [-0.0386, +0.0796] | +0.3636 [+0.2888, +0.4272] | +0.1517 [+0.0999, +0.2055] | +0.3942 [+0.2993, +0.4867] |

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
| sft | 0.323 | 0.495 | 0.660 | 0.767 |
| dapo_s0 | 0.517 | 0.555 | 0.588 | 0.636 |
| sum_s0 | 0.491 | 0.553 | 0.596 | 0.655 |
| dara_s0 | 0.516 | 0.531 | 0.541 | 0.556 |
| value_s0 | 0.488 | 0.545 | 0.582 | 0.635 |
| value_sentence_s0 | 0.496 | 0.544 | 0.568 | 0.600 |

## Test-time search with the value head of value_s0, first 100 test studies; tokens per study {'bon': 264.04, 'beam': 234.0} (E34, E35)

|  | mean_words | CheXbert-F1-micro-14 | CheXbert-example-F1 | setdist | RadGraph-F1-partial |
| --- | --- | --- | --- | --- | --- |
| bon_value | 18.840 | 0.515 | 0.504 | 0.629 | 0.326 |
| bon_consensus | 18.850 | 0.523 | 0.514 | 0.633 | 0.341 |
| bon_logp | 22.760 | 0.523 | 0.520 | 0.631 | 0.337 |
| beam_value | 17.050 | 0.530 | 0.523 | 0.642 | 0.331 |
| greedy | 20.600 | 0.523 | 0.520 | 0.651 | 0.362 |

## Test-time search with the value head of value_sentence_s0, first 100 test studies; tokens per study {'bon': 261.8, 'beam': 232.78} (E34, E35)

|  | mean_words | CheXbert-F1-micro-14 | CheXbert-example-F1 | setdist | RadGraph-F1-partial |
| --- | --- | --- | --- | --- | --- |
| bon_value | 23.800 | 0.533 | 0.530 | 0.610 | 0.344 |
| bon_consensus | 21.310 | 0.535 | 0.530 | 0.619 | 0.351 |
| bon_logp | 22.860 | 0.523 | 0.520 | 0.608 | 0.349 |
| beam_value | 21.020 | 0.523 | 0.514 | 0.616 | 0.333 |
| greedy | 23.250 | 0.533 | 0.518 | 0.614 | 0.355 |

## Label metrics with every report cut to the SFT report's length (E47)

|  | CheXbert-P-micro-14 | CheXbert-R-micro-14 | CheXbert-F1-micro-14 | CheXbert-example-F1 | mean_words |
| --- | --- | --- | --- | --- | --- |
| sft | 0.175 | 0.177 | 0.176 | 0.161 | 20.239 |
| dapo_s0 | 0.573 | 0.576 | 0.574 | 0.558 | 14.037 |
| sum_s0 | 0.575 | 0.603 | 0.589 | 0.569 | 18.117 |
| dara_s0 | 0.546 | 0.549 | 0.547 | 0.541 | 13.397 |
| value_s0 | 0.539 | 0.542 | 0.540 | 0.538 | 14.264 |
| value_sentence_s0 | 0.578 | 0.581 | 0.579 | 0.562 | 15.090 |
| teacher_sft | 0.525 | 0.627 | 0.571 | 0.566 | 14.492 |
| template | 0.440 | 0.491 | 0.464 | 0.472 | 16.141 |

## Cost per row (SFT: 38.9 min, 0.348 s per report) (E48)

|  | trainable params (M) | G | train min | peak GB | RL tokens (M) | s / report |
| --- | --- | --- | --- | --- | --- | --- |
| dapo_s0 | 10.093 | 4.000 | 75.770 | 4.750 | 0.202 | 0.217 |
| sum_s0 | 10.093 | 4.000 | 77.116 | 4.750 | 0.210 | 0.240 |
| dara_s0 | 10.093 | 4.000 | 70.060 | 4.750 | 0.184 | 0.194 |
| value_s0 | 10.093 | 4.000 | 74.475 | 4.760 | 0.196 | 0.280 |
| value_sentence_s0 | 10.093 | 4.000 | 73.555 | 4.760 | 0.193 | 0.275 |

## The SFT writer with every probe threshold shifted, in logits; + means more findings (E38)

|  | CheXbert-P-micro-14 | CheXbert-R-micro-14 | CheXbert-F1-micro-14 | CheXbert-example-F1 | mean_words |
| --- | --- | --- | --- | --- | --- |
| -1 | 0.095 | 0.095 | 0.095 | 0.080 | 20.224 |
| +0 | 0.175 | 0.177 | 0.176 | 0.161 | 20.239 |
| +1 | 0.403 | 0.407 | 0.405 | 0.386 | 21.268 |

## The findings probe as used and as the ablation; the one with the higher validation AUROC is used (E3, E65)

|  | omission | epochs | auroc_train | auroc_val | auroc_test | f1_micro_test | ece | brier | temperature | ece_scaled | brier_scaled |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| used | False | 11 | 0.855 | 0.783 | 0.791 | 0.382 | 0.205 | 0.117 | 0.861 | 0.193 | 0.115 |
| ablation | True | 9 | 0.753 | 0.708 | 0.713 | 0.220 | 0.536 | 0.463 | 4.482 | 0.496 | 0.337 |

## Do the measures rank the rows alike? Kendall tau between the rankings (E73)

|  | CheXbert-F1-micro-14 | CheXbert-F1-micro-5 | CheXbert-F1-macro-14 | CheXbert-example-F1 | RadGraph-F1-partial | setdist | BLEU-4 | example F1, abnormal studies |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CheXbert-F1-micro-14 | 1.000 | 0.286 | 0.357 | 0.857 | 0.143 | 0.214 | -0.214 | 0.000 |
| CheXbert-F1-micro-5 | 0.286 | 1.000 | 0.786 | 0.429 | -0.571 | -0.500 | -0.214 | 0.571 |
| CheXbert-F1-macro-14 | 0.357 | 0.786 | 1.000 | 0.500 | -0.500 | -0.286 | -0.143 | 0.500 |
| CheXbert-example-F1 | 0.857 | 0.429 | 0.500 | 1.000 | 0.000 | 0.071 | -0.214 | 0.143 |
| RadGraph-F1-partial | 0.143 | -0.571 | -0.500 | 0.000 | 1.000 | 0.786 | 0.071 | -0.857 |
| setdist | 0.214 | -0.500 | -0.286 | 0.071 | 0.786 | 1.000 | 0.000 | -0.643 |
| BLEU-4 | -0.214 | -0.214 | -0.143 | -0.214 | 0.071 | 0.000 | 1.000 | 0.071 |
| example F1, abnormal studies | 0.000 | 0.571 | 0.500 | 0.143 | -0.857 | -0.643 | 0.071 | 1.000 |

## F1 per finding: template, SFT and dapo_s0

|  | template | sft | dapo_s0 | n_ref |
| --- | --- | --- | --- | --- |
| Enlarged Cardiomediastinum | 0.139 | 0.057 | 0.000 | 28 |
| Cardiomegaly | 0.384 | 0.157 | 0.432 | 61 |
| Lung Opacity | 0.355 | 0.000 | 0.000 | 57 |
| Lung Lesion | 0.111 | 0.045 | 0.000 | 17 |
| Edema | 0.000 | 0.000 | 0.000 | 7 |
| Consolidation | 0.222 | 0.000 | 0.000 | 3 |
| Pneumonia | 0.000 | 0.000 | 0.000 | 1 |
| Atelectasis | 0.233 | 0.000 | 0.000 | 37 |
| Pneumothorax | 0.000 | 0.000 | 0.000 | 5 |
| Pleural Effusion | 0.400 | 0.000 | 0.000 | 15 |
| Pleural Other | 0.047 | 0.000 | 0.000 | 7 |
| Fracture | 0.118 | 0.000 | 0.000 | 15 |
| Support Devices | 0.121 | 0.000 | 0.000 | 16 |
| No Finding | 0.715 | 0.272 | 0.732 | 318 |

## Found, missed and invented, per finding, on test (E50)

|  | sft found | sft missed | sft invented | dapo_s0 found | dapo_s0 missed | dapo_s0 invented |
| --- | --- | --- | --- | --- | --- | --- |
| Enlarged Cardiomediastinum | 1 | 27 | 6 | 0 | 28 | 0 |
| Cardiomegaly | 35 | 26 | 351 | 24 | 37 | 26 |
| Lung Opacity | 0 | 57 | 0 | 0 | 57 | 0 |
| Lung Lesion | 1 | 16 | 26 | 0 | 17 | 0 |
| Edema | 0 | 7 | 0 | 0 | 7 | 0 |
| Consolidation | 0 | 3 | 0 | 0 | 3 | 0 |
| Pneumonia | 0 | 1 | 0 | 0 | 1 | 0 |
| Atelectasis | 0 | 37 | 0 | 0 | 37 | 0 |
| Pneumothorax | 0 | 5 | 0 | 0 | 5 | 0 |
| Pleural Effusion | 0 | 15 | 0 | 0 | 15 | 0 |
| Pleural Other | 0 | 7 | 0 | 0 | 7 | 0 |
| Fracture | 0 | 15 | 0 | 0 | 15 | 0 |
| Support Devices | 0 | 16 | 0 | 0 | 16 | 0 |
| No Finding | 67 | 251 | 107 | 314 | 4 | 226 |
