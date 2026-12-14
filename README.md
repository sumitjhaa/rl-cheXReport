# CheXReport

Chest X-ray report generation with reinforcement learning. The repository holds one project, **RL-ACRGNet v2**,
and the three papers it builds on.

**RL-ACRGNet v2** is a revised and extended version of RL-ACRGNet ([arXiv 2606.02035](https://arxiv.org/abs/2606.02035)).
- It keeps v1's three ideas: a report writer, a critic that predicts how good the report will be, and a reward.
- It rebuilds each one with 2025–26 methods.
- It is trained on free Kaggle GPUs and measured with clinical metrics.

There are no v2 results yet.

## Where to start

| Read | For |
|---|---|
| [OBJECTIVE.md](OBJECTIVE.md) | What v2 is and why: the reviewer concerns, every enhancement (E1–E59), the claims, the risks, the decisions |
| [WORKFLOW.md](WORKFLOW.md) | How the work is done: the loop, the run ladder, the commands, the rules, restoring removed files |
| [PROGRESS.md](PROGRESS.md) | Where things stand, and what is next |
| [METHODS.md](METHODS.md) | The methodology and maths of every method v2 uses or competes with, and where the code departs from the papers |
| [LITERATURE.md](LITERATURE.md) | Every paper read, as cards numbered R001–R713, in six parts. 613 cards carry a number, 615 a caveat, 309 a setup line and 120 a technical line. Section A is the newest work as one line per paper; section B is what the library still lacks; Part 4 opens with the quantized against full-precision table. Read section A first; BibTeX in [refs.bib](refs.bib) |

**Reading order for a new reader:**
1. [GLOSSARY.md](GLOSSARY.md), §6 and §8 for RL.
2. [papers/3-rl-acrgnet.md](papers/3-rl-acrgnet.md): v1, and our reproduction of it.
3. OBJECTIVE, then METHODS, then WORKFLOW.
4. [smallrl/README.md](smallrl/README.md): the training engine.

## The three source papers

By **Saurabh Agarwal, K. V. Arya and Yogesh Kumar Meena**, explained from zero, with intuition and pictures. Each
explanation is one file in `papers/`, with the PDF next to it when its licence allows.

1. **[MultiFusionNet](papers/1-multifusionnet.md)** (Soft Computing 2024): *which disease?*
   - It fuses features of two CNNs from several depths.
2. **[CNN-O-ELMNet](papers/2-cnn-o-elmnet.md)** (IEEE TMI 2024): *which disease, cheaply, and how severe?*
   - A frozen CNN plus a classifier solved by linear algebra and tuned by evolutionary search.
3. **[RL-ACRGNet](papers/3-rl-acrgnet.md)** (arXiv 2026): *describe it in words.*
   - A CNN-LSTM report writer fine-tuned with reinforcement learning.
   - Our reproduction is its §11.

Each explanation's §9 says where the paper's code is and how it differs from the paper.

## Code files (numbered)

Every code and data file, with its serial number. The engine's design is explained in
[smallrl/README.md](smallrl/README.md), and the maths in [METHODS.md](METHODS.md). Run everything from `smallrl/`
(commands: WORKFLOW §4).

| No. | File | Job |
|---|---|---|
| **C01** | `smallrl/smallrl.py` | The tested core: data, frozen encoder, writer, SFT and RL (`ALGOS`, `policy_loss`, `Writer`, `train_rl`), `Scorer`, metrics, floors, seeing checks |
| **C02** | `smallrl/v2/__init__.py` | The v2 package; its docstring lists the run commands |
| **C03** | `smallrl/v2/config.py` | Every setting, read once from environment variables into one frozen dataclass |
| **C04** | `smallrl/v2/rewards.py` | Reward terms (`chexbert`, `radgraph`, `setdist`, `unigram`, `random`), mixing (`sum`, `gdpo`, `dara`), the stuffing guard |
| **C05** | `smallrl/v2/algos.py` | The advantage rule and loss shape of each of the nine objectives |
| **C06** | `smallrl/v2/drivers.py` | The SFT, rejection-sampling (RFT) and group-RL loops, with per-step audit logs |
| **C07** | `smallrl/v2/scorers.py` | The clinical scorers; base RadGraph by default, so everything fits on a T4 |
| **C08** | `smallrl/v2/evals.py` | Clinical and text metrics, floors, seeing checks, the seed table |
| **C09** | `smallrl/v2/checks.py` | Six assertions that need no data and no GPU (`STAGE=checks`) |
| **C10** | `smallrl/v2/entry.py` | The single entry point: one stage per run (`checks`, `canary`, `sft`, `rft`, `rl`, `seeds`), one JSON out |
| **C11** | `smallrl/kaggle_job.py` | Builds a Kaggle job folder for one `smallrl.py` run |
| **C12** | `smallrl/kaggle_v2.py` | Builds a Kaggle job folder for one v2 stage |
| **C13** | `smallrl/kaggle_watch.sh` | Watches a Kaggle kernel until it stops, printing only changes |
| **C14** | `smallrl/m0_spike.py` | The feasibility spike: encoder speed, then a short SFT per decoder on a T4 |
| **C15** | `smallrl/fp16_probe.py` | Probes whether each decoder trains in fp16 on a T4 |
| **C16** | `smallrl/iu_r2gen_split.json` | IU-Xray on the R2Gen split (2,069 / 296 / 590), with its source and checksum |
| **C17** | `smallrl/tests/conftest.py` | Test setup for the engine |
| **C18** | `smallrl/tests/test_pipeline.py` | Data, reward and floor helpers (CPU, seconds) |
| **C19** | `smallrl/tests/test_rl_objectives.py` | The RL objectives against hand-computed values |
| **C20** | `reproduce/multifusionnet.py` | Paper 1 rebuilt (Keras) |
| **C21** | `reproduce/cnn_o_elmnet.py` | Paper 2 rebuilt: frozen CNN features, ELM, ICA search |
| **C22** | `reproduce/rl_acrgnet.py` | Paper 3 rebuilt; v2's baseline (ladder rung L0) |
| **C23** | `reproduce/rl_acrgnet_results_iu_xray_2026-12-08.json` | Our v1 reproduction's numbers (papers/3-rl-acrgnet.md §11) |
| **C24** | `reproduce/tests/conftest.py` | Test setup for the reproductions |
| **C25** | `reproduce/tests/test_multifusionnet.py` | Tests for C20 (need `keras`) |
| **C26** | `reproduce/tests/test_cnn_o_elmnet.py` | Tests for C21 |
| **C27** | `reproduce/tests/test_rl_acrgnet.py` | Tests for C22, including v1's reward r₂ computed by hand |

- **Adding a file.** A new file takes the next free number, C28 onward. A number never changes.
- **Why the files are not renamed with numbers.** Python cannot import a module whose name starts with a digit.

## Map

| Path | What it holds |
|---|---|
| `OBJECTIVE.md`, `WORKFLOW.md`, `PROGRESS.md` | The plan, the process, the status |
| `METHODS.md`, `LITERATURE.md`, `refs.bib` | The maths, the paper cards, the BibTeX |
| `GLOSSARY.md`, `DATASETS.md` | Every term; every dataset, its licence and where it may be processed |
| `papers/` | The three source papers: `<n>-<name>.md` (the explanation) and `<n>-<name>.pdf`. `papers/private/` is local only |
| `figures/` | Every picture: `p1-…`, `p2-…`, `p3-…` belong to the papers; the rest to the glossary |
| `smallrl/` | The training engine (C01–C19) |
| `reproduce/` | Our rebuilds of the three papers, with tests (C20–C27) |
| `LITERATURE.md` section A | The cheap index: newest work and the short list for v2, one line per paper |

## Quick find

| I want... | Go to |
|---|---|
| Which enhancement answers a reviewer concern | OBJECTIVE §2 |
| The maths of a method | METHODS (contents at the top) |
| The papers behind an enhancement | `grep -n "in v2: E24" LITERATURE.md` |
| A paper, by serial number, arXiv ID or name | `grep -n "R123" LITERATURE.md`, or the ID, or the name |
| A code file, by number | the table above |
| How to run something | WORKFLOW §4 |
| The rules (test split, firewall, privacy, compute) | WORKFLOW §5 |
| A removed or moved file | WORKFLOW §8 |
| Why a package is pinned, or why fp16 fails on the T4 | smallrl/README.md §11 |
