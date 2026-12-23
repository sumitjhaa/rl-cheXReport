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
| [OBJECTIVE.md](docs/OBJECTIVE.md) | What v2 is and why: the reviewer concerns, every enhancement (E1–E79), the claims, the risks, the decisions |
| [WORKFLOW.md](docs/WORKFLOW.md) | How the work is done: the loop, the run ladder, the commands, the rules, restoring removed files |
| [PROGRESS.md](PROGRESS.md) | Where things stand, and what is next |
| [EXPERIMENTS.md](docs/EXPERIMENTS.md) | Every run, probe and check so far (numbered X01, X02, ...): what was tried, the numbers, what worked and what did not, and what changed; the source for the paper's implementation details and negative results |
| [METHOD_LOG.md](docs/METHOD_LOG.md) | Every method, numbered M0–M31, with what, why, how, who, when, where and its check; the status of each; the methods that failed or were dropped (F1–F12) and those deferred |
| [TODO.md](docs/TODO.md) | Everything still to do, in one list: runs in progress, decisions and access still needed, code not built (by OBJECTIVE's priority), checks owed, the paper |
| [hpc/](docs/hpc/) | The IITGN cluster: PLAN.md (how I use it: copying, setup, the job script), ROADMAP.md (what runs there, hours, ETA), LOG.md (every step taken) |
| [reports/](docs/reports/) | One dated report per run, written by the notebook (or `scripts/run_report.py` for older runs): settings, every row's scores and cost, observations by fixed rules, every results table |
| [METHODS.md](docs/METHODS.md) | The methodology and maths of every method v2 uses or competes with, and where the code departs from the papers |
| [LITERATURE.md](docs/LITERATURE.md) | Every paper read, as cards numbered R001–R729, in eight parts. 618 cards carry a number, 631 a caveat, 309 a setup line and 120 a technical line. Section A is the newest work as one line per paper; section B is what the library still lacks; Part 4 opens with the quantized against full-precision table. Read section A first; BibTeX in [refs.bib](data/refs.bib) |

**Reading order for a new reader:**
1. [GLOSSARY.md](docs/GLOSSARY.md), §6 and §8 for RL.
2. [papers/3-rl-acrgnet.md](papers/3-rl-acrgnet.md): v1, and our reproduction of it.
3. OBJECTIVE, then METHODS, then WORKFLOW.
4. [smallrl/chexreport_v2.ipynb](smallrl/chexreport_v2.ipynb): the whole of v2, run top to bottom; METHOD_LOG explains each technique in it.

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

Every code and data file, with its serial number. v2 is one notebook (C28); each technique in it is explained in
METHOD_LOG and its maths in [METHODS.md](docs/METHODS.md). How to run it: WORKFLOW §4.

| No. | File | Job |
|---|---|---|
| C01–C19 | *(removed 2026-12-15)* | The first engine: `smallrl/smallrl.py`, the `smallrl/v2/` package, the Kaggle helpers, the T4 probes, the tests and the split file. The code was folded into C28; the watch script and the split came back as C30 and C32, and the tests as C31. Git history keeps the rest (last in commit 8b87097). The numbers are not reused |
| **C20** | `reproduce/multifusionnet.py` | Paper 1 rebuilt (Keras) |
| **C21** | `reproduce/cnn_o_elmnet.py` | Paper 2 rebuilt: frozen CNN features, ELM, ICA search |
| **C22** | `reproduce/rl_acrgnet.py` | Paper 3 rebuilt; v2's baseline (ladder rung L0). With `SPLIT_JSON`, on v2's split, writing `external.json` for C28 to score (E51) |
| **C23** | `reproduce/rl_acrgnet_results_iu_xray_2026-12-08.json` | Our v1 reproduction's numbers (papers/3-rl-acrgnet.md §11) |
| **C24** | `reproduce/tests/conftest.py` | Test setup for the reproductions |
| **C25** | `reproduce/tests/test_multifusionnet.py` | Tests for C20 (need `keras`) |
| **C26** | `reproduce/tests/test_cnn_o_elmnet.py` | Tests for C21 |
| **C27** | `reproduce/tests/test_rl_acrgnet.py` | Tests for C22, including v1's reward r₂ computed by hand |
| **C28** | `smallrl/chexreport_v2.ipynb` | **The whole of v2, and the only file in `smallrl/`**: data (IU-Xray or any R2Gen-style annotation file), RAD-DINO features, findings probe, SFT, every RL variant (critic, sentence credit, reference in group, Clip-Cov, distillation, the RFT rival), test-time search, evaluation, the report, and the checked facts behind its settings |
| **C29** | `scripts/kaggle_push.py` | Pushes C28 to Kaggle as a private T4 kernel: `canary` or `full`; `script` pushes a reproduction (C22). `RESUME_FROM` and `EXTERNAL_FROM` attach earlier kernels' outputs |
| **C30** | `scripts/kaggle_watch.sh` | Watches a Kaggle kernel and prints only status changes |
| **C31** | `scripts/test_notebook.py` | `pytest scripts/`: the RL maths, the loaders, the floors and the evaluation in C28 against hand-computed values (63 tests, seconds, CPU) |
| **C32** | `data/iu_r2gen_split.json` | IU-Xray's R2Gen split, 2,069 / 296 / 590 studies (C28 embeds the same split; C31 checks they match) |
| **C33** | `data/refs.bib` | The BibTeX of every cited paper |
| **C34** | `gate.sh` | The checks every change passes: ruff on C28 and `scripts/`, then C31. `PYTHON=` picks the interpreter |
| **C35** | `.github/workflows/check.yml` | Runs C34 on GitHub for every push and pull request (CPU, no data, no secrets) |
| **C36** | `scripts/run_report.py` | Writes C28's run report for a finished run, from its `results.json` and Kaggle log (`docs/reports/`) |
| **C37** | `reproduce/baselines.py` | Released models on v2's test split: R2Gen and R2GenCMN (the authors' code at pinned commits, their IU X-Ray models), and CheXagent-2-3b and MedGemma 1.5 4B zero-shot; writes `external_*.json` for C28 to score (E51) |
| **C38** | `scripts/comparison_table.py` | The comparison table: a run's measured rows, then the rows quoted from papers in `data/quoted_iu_xray.json` (each with its table), split by setting (E51) |
| **C39** | `scripts/method_figures.py` | The pictures in `docs/METHOD_LOG.md`: one SVG per method, `figures/m<nn>-<name>.svg` (standard library only) |
| **C40** | `scripts/kaggle_inputs_probe.py` | Pushed by C29 on a CPU before a session that resumes: prints where Kaggle mounted the kernels `RESUME` and `EXTERNAL` name (X31) |
| **C41** | `scripts/hpc_setup.sh` | One-time setup on the IITGN cluster's login node: torch (checked for the P100 and V100), the notebook's pins, jupyter, kaggle, then IU X-Ray (`docs/hpc/PLAN.md` §3) |

- **Adding a file.** A new file takes the next free number, C41 onward. A number never changes.
- **Why the files are not renamed with numbers.** Python cannot import a module whose name starts with a digit.

## Map

| Path | What it holds |
|---|---|
| `PROGRESS.md` | The status (the only document left at the top, next to this README) |
| `docs/` | Every other document: `OBJECTIVE.md` (the plan), `TODO.md` (what is left), `WORKFLOW.md` (the process), `METHODS.md` (the maths), `LITERATURE.md` (the paper cards), `GLOSSARY.md` (every term), `DATASETS.md` (every dataset, its licence and where it may be processed) |
| `scripts/` | Helpers around the notebook: Kaggle push and watch, the tests (C29–C31) |
| `data/` | Small files the code and the papers read: the split, the BibTeX (C32–C33). Datasets themselves stay out of git |
| `papers/` | The three source papers: `<n>-<name>.md` (the explanation) and `<n>-<name>.pdf`. Also v1's journal reviews with our review of the authors' notebook (`3-rl-acrgnet-reviews.md`), and that notebook (`3-rl-acrgnet-notebook.ipynb`) |
| `figures/` | Every picture: `p1-…`, `p2-…`, `p3-…` belong to the papers; `m00-…` to `m31-…` to the method log (drawn by C39); the rest to the glossary |
| `smallrl/` | One notebook, the whole of v2 (C28) |
| `reproduce/` | Our rebuilds of the three papers, with tests (C20–C27) |
| `docs/LITERATURE.md` section A | The cheap index: newest work and the short list for v2, one line per paper |

## Quick find

| I want... | Go to |
|---|---|
| Which enhancement answers a reviewer concern | OBJECTIVE §2 |
| The maths of a method | METHODS (contents at the top) |
| The papers behind an enhancement | `grep -n "in v2: E24" docs/LITERATURE.md` |
| A paper, by serial number, arXiv ID or name | `grep -n "R123" docs/LITERATURE.md`, or the ID, or the name |
| A code file, by number | the table above |
| How to run something | WORKFLOW §4 |
| The rules (test split, firewall, privacy, compute) | WORKFLOW §5 |
| A removed or moved file | WORKFLOW §8 |
| Why a package is pinned, or which precision the T4 runs | the notebook's last cell, "Checked facts and traps" |
