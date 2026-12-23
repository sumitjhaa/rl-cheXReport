# Comparison table (E51)

Measured: `runs/kaggle-full-part4/v2/results.json`, `runs/kaggle-seeds-d/v2/results.json`, `runs/kaggle-seeds-e/v2/results.json`, `ext:runs/kaggle-full-part3-ext/v2/results.json`. Quoted: `data/quoted_iu_xray.json` (2026-12-15: each row found, in this order, in the table named, in the paper's arXiv HTML text; splits and sections from the papers' dataset paragraphs). `ext:` before a file: only its `ext_` rows.

## Measured on v2's test split, one scorer; abnormal: the 171 studies whose reference has any of the 12 pathologies

|  | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | CheXbert-F1-micro-14 | CheXbert-F1-micro-5 | CheXbert-example-F1-abnormal | RadGraph-F1-partial |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| floor_most_common | 0.152 | 0.047 | 0.092 | 0.229 | 0.318 | 0.540 | 0.000 | 0.000 | 0.269 |
| floor_nearest | 0.314 | 0.092 | 0.141 | 0.249 | 0.359 | 0.364 | 0.129 | 0.083 | 0.283 |
| floor_wrong_patient | 0.293 | 0.070 | 0.126 | 0.226 | 0.255 | 0.341 | 0.089 | 0.073 | 0.264 |
| template | 0.270 | 0.066 | 0.116 | 0.217 | 0.271 | 0.402 | 0.318 | 0.185 | 0.255 |
| sft | 0.212 | 0.064 | 0.100 | 0.220 | 0.317 | 0.176 | 0.138 | 0.164 | 0.248 |
| teacher_sft | 0.169 | 0.051 | 0.094 | 0.232 | 0.322 | 0.565 | 0.352 | 0.129 | 0.267 |
| dapo_s0 | 0.178 | 0.049 | 0.116 | 0.269 | 0.312 | 0.574 | 0.277 | 0.092 | 0.354 |
| sum_s0 | 0.228 | 0.053 | 0.131 | 0.214 | 0.200 | 0.589 | 0.312 | 0.142 | 0.336 |
| dara_s0 | 0.190 | 0.052 | 0.118 | 0.273 | 0.338 | 0.547 | 0.061 | 0.012 | 0.357 |
| value_s0 | 0.318 | 0.106 | 0.147 | 0.286 | 0.417 | 0.540 | 0.000 | 0.000 | 0.364 |
| value_sentence_s0 | 0.333 | 0.091 | 0.162 | 0.276 | 0.352 | 0.579 | 0.309 | 0.111 | 0.351 |
| align_sentence_s0 | 0.192 | 0.052 | 0.124 | 0.249 | 0.219 | 0.540 | 0.000 | 0.000 | 0.386 |
| ref_s0 | 0.183 | 0.055 | 0.099 | 0.234 | 0.329 | 0.578 | 0.117 | 0.113 | 0.276 |
| clipcov_s0 | 0.275 | 0.080 | 0.142 | 0.268 | 0.365 | 0.545 | 0.046 | 0.008 | 0.339 |
| random_s0 | 0.210 | 0.064 | 0.101 | 0.219 | 0.317 | 0.182 | 0.135 | 0.165 | 0.250 |
| rft_s0 | 0.384 | 0.103 | 0.159 | 0.292 | 0.286 | 0.583 | 0.321 | 0.150 | 0.335 |
| sft_more_s0 | 0.272 | 0.076 | 0.122 | 0.256 | 0.315 | 0.500 | 0.016 | 0.065 | 0.316 |
| distill_s0 | 0.160 | 0.049 | 0.094 | 0.230 | 0.320 | 0.547 | 0.016 | 0.024 | 0.271 |
| ext_v1_base | 0.220 | 0.076 | 0.114 | 0.254 | 0.409 | 0.529 | 0.000 | 0.000 | 0.300 |
| ext_v1 | 0.387 | 0.113 | 0.177 | 0.321 | 0.222 | 0.309 | 0.042 | 0.011 | 0.385 |
| ext_v1_rl_no_attention | 0.284 | 0.086 | 0.169 | 0.280 | 0.085 | 0.466 | 0.140 | 0.060 | 0.382 |
| ext_chexagent | 0.315 | 0.086 | 0.127 | 0.233 | 0.203 | 0.593 | 0.378 | 0.332 | 0.283 |
| distill_only_s0 | 0.164 | 0.051 | 0.094 | 0.231 | 0.323 | 0.535 | 0.000 | 0.002 | 0.272 |
| privileged_s0 | 0.136 | 0.036 | 0.109 | 0.260 | 0.223 | 0.540 | 0.000 | 0.000 | 0.359 |
| g2_s0 | 0.362 | 0.098 | 0.169 | 0.273 | 0.296 | 0.569 | 0.229 | 0.063 | 0.340 |
| vcrl_s0 | 0.137 | 0.036 | 0.109 | 0.260 | 0.223 | 0.545 | 0.046 | 0.008 | 0.359 |
| abnormal_s0 | 0.226 | 0.063 | 0.130 | 0.247 | 0.243 | 0.579 | 0.314 | 0.117 | 0.335 |
| dapo_s1 | 0.189 | 0.049 | 0.124 | 0.264 | 0.181 | 0.540 | 0.000 | 0.000 | 0.369 |
| sum_s1 | 0.278 | 0.079 | 0.149 | 0.265 | 0.305 | 0.579 | 0.314 | 0.117 | 0.351 |
| dara_s1 | 0.235 | 0.070 | 0.144 | 0.285 | 0.327 | 0.568 | 0.219 | 0.060 | 0.359 |
| value_s1 | 0.340 | 0.092 | 0.162 | 0.276 | 0.352 | 0.579 | 0.314 | 0.117 | 0.346 |
| value_sentence_s1 | 0.265 | 0.076 | 0.147 | 0.248 | 0.240 | 0.584 | 0.314 | 0.130 | 0.344 |
| align_sentence_s1 | 0.168 | 0.047 | 0.120 | 0.263 | 0.233 | 0.540 | 0.000 | 0.000 | 0.386 |
| ref_s1 | 0.167 | 0.051 | 0.094 | 0.230 | 0.319 | 0.543 | 0.045 | 0.029 | 0.270 |
| clipcov_s1 | 0.239 | 0.068 | 0.136 | 0.237 | 0.220 | 0.559 | 0.166 | 0.046 | 0.343 |
| random_s1 | 0.165 | 0.052 | 0.094 | 0.231 | 0.327 | 0.498 | 0.013 | 0.006 | 0.270 |
| rft_s1 | 0.195 | 0.059 | 0.100 | 0.235 | 0.325 | 0.578 | 0.137 | 0.139 | 0.281 |
| sft_more_s1 | 0.280 | 0.081 | 0.125 | 0.258 | 0.333 | 0.568 | 0.126 | 0.101 | 0.314 |
| distill_s1 | 0.157 | 0.049 | 0.093 | 0.230 | 0.320 | 0.551 | 0.000 | 0.026 | 0.272 |
| distill_only_s1 | 0.170 | 0.052 | 0.095 | 0.231 | 0.325 | 0.539 | 0.016 | 0.019 | 0.274 |
| ext_r2gencmn | 0.395 | 0.138 | 0.174 | 0.305 | 0.530 | 0.543 | 0.061 | 0.035 | 0.359 |
| privileged_s1 | 0.156 | 0.045 | 0.113 | 0.272 | 0.252 | 0.540 | 0.000 | 0.000 | 0.380 |
| g2_s1 | 0.275 | 0.078 | 0.148 | 0.266 | 0.305 | 0.582 | 0.314 | 0.125 | 0.350 |
| vcrl_s1 | 0.112 | 0.026 | 0.103 | 0.244 | 0.169 | 0.540 | 0.000 | 0.000 | 0.359 |
| abnormal_s1 | 0.188 | 0.049 | 0.132 | 0.275 | 0.225 | 0.579 | 0.314 | 0.117 | 0.367 |
| vcrl_s2 | 0.246 | 0.074 | 0.146 | 0.298 | 0.336 | 0.566 | 0.208 | 0.056 | 0.344 |
| abnormal_s2 | 0.133 | 0.037 | 0.108 | 0.256 | 0.216 | 0.571 | 0.239 | 0.067 | 0.358 |
| dapo_s2 | 0.161 | 0.044 | 0.130 | 0.280 | 0.215 | 0.576 | 0.291 | 0.101 | 0.373 |
| sum_s2 | 0.382 | 0.113 | 0.171 | 0.280 | 0.294 | 0.585 | 0.314 | 0.130 | 0.351 |
| dara_s2 | 0.190 | 0.044 | 0.116 | 0.245 | 0.121 | 0.580 | 0.312 | 0.118 | 0.339 |
| value_s2 | 0.272 | 0.074 | 0.143 | 0.266 | 0.312 | 0.590 | 0.314 | 0.142 | 0.346 |
| align_sentence_s2 | 0.205 | 0.054 | 0.127 | 0.244 | 0.209 | 0.540 | 0.000 | 0.000 | 0.386 |
| ref_s2 | 0.181 | 0.055 | 0.098 | 0.234 | 0.325 | 0.564 | 0.078 | 0.096 | 0.276 |
| clipcov_s2 | 0.267 | 0.073 | 0.142 | 0.266 | 0.318 | 0.576 | 0.292 | 0.102 | 0.348 |
| random_s2 | 0.214 | 0.063 | 0.100 | 0.223 | 0.319 | 0.211 | 0.160 | 0.190 | 0.250 |
| rft_s2 | 0.389 | 0.104 | 0.157 | 0.291 | 0.295 | 0.577 | 0.265 | 0.084 | 0.347 |
| sft_more_s2 | 0.237 | 0.073 | 0.120 | 0.256 | 0.386 | 0.553 | 0.085 | 0.026 | 0.312 |
| distill_s2 | 0.175 | 0.053 | 0.097 | 0.231 | 0.324 | 0.561 | 0.016 | 0.069 | 0.274 |
| ext_medgemma | 0.342 | 0.084 | 0.156 | 0.276 | 0.253 | 0.582 | 0.269 | 0.102 | 0.371 |

## Quoted, R2Gen's 7:1:2 split

|  | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | also reported | setting | source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| METransformer | 0.483 | 0.172 | 0.192 | 0.380 | 0.435 |  | R2Gen's partition (its ref [5]), 7:1:2 | Wang et al., CVPR 2023, arXiv 2304.02211, Table 1, IU-Xray block |
| KiUT | 0.525 | 0.185 | 0.242 | 0.409 | – |  | studies without findings removed, then the 'widely-used' 70/10/20 split | Huang et al., CVPR 2023, arXiv 2306.11345, Table 1, IU-Xray block |
| DART | 0.486 | 0.208 | 0.205 | 0.411 | – |  | 7:1:2 following its refs [4, 39] | Park et al., CVPR 2025, arXiv 2504.11786, Table 1, IU X-ray (lower) section |

## Quoted, another setting: not comparable

|  | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | also reported | setting | source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RL-ACRGNet (v1, published) | 0.592 | 0.276 | 0.384 | 0.518 | – |  | Nguyen et al.'s split; v1 re-run on R2Gen's split is a measured row (ext_v1) | Meena, Agarwal & Arya, arXiv 2606.02035, Table I |
| MPO | 0.548 | 0.209 | 0.224 | 0.415 | – |  | findings and impression, a random 7:1:2 split; its BLEU and ROUGE-L come from different preference vectors (its Table 1) | Xiao et al., AAAI 2025, arXiv 2412.08901, Table 3 |
| MRG-R1 | – | – | – | – | – | CheXbert, 14 observations, averaging not stated: P 50.86, R 52.98, F1 51.88 | 70/10/20 following R2Gen (its ref [6]), but a multi-view study counts as several instances | Wang et al., arXiv 2512.16145, Table I |
| RA-RRG | 0.363 | 0.067 | – | 0.272 | – | CheXbert micro-F1 36.5, macro-F1 26.6, example-F1 24.4; RadGraph F1 30.8 | PromptMRG's IU subset: single views, normal studies cut to 10% | arXiv 2504.07415, Table 2 |

## Not quoted

- **MLRG (arXiv 2502.20056):** no IU X-Ray results: MIMIC-CXR, MIMIC-ABN and Two-view CXR
- **OraPO (arXiv 2509.18600):** no IU X-Ray results: CheXpert Plus and MIMIC-CXR
- **CXRMate-RRG24 (arXiv 2408.03500):** no IU X-Ray row: RRG24's pooled test sets
- **CXRMate-ED:** not checked
- **LHR-RFL (IEEE TMI 2025):** full text not readable here (IEEE Xplore); no arXiv version found
- **FiR-rad (IEEE TMI 2026):** full text not readable here (PubMed, IEEE); no arXiv version found
