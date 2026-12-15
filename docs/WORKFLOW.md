# Workflow

How the work in [OBJECTIVE.md](OBJECTIVE.md) gets done: one loop for every enhancement, the order of the runs, the
commands, and the rules that keep the numbers honest. Status lives in [PROGRESS.md](../PROGRESS.md).

Last updated: 2026-12-14.

```
   OBJECTIVE.md (what: E1–E59)
        │ pick the next item in §2's order
        ▼
   1. spec ──► 2. code + check ──► 3. canary on Kaggle ──► 4. full runs ──► 5. evaluate ──► 6. write
        ▲                                                                                   │
        └──────────── 7. literature upkeep every ~2 weeks (LITERATURE.md, OBJECTIVE §4) ◄─────┘
```

## 1. The loop, for one enhancement

| Step | Do | Done when |
|---|---|---|
| 1. Spec | Write the goal, the cell it changes, edge cases and the check (a scratch file; not committed). | The spec names its check. |
| 2. Code + check | Add the code to the notebook (`smallrl/chexreport_v2.ipynb`), as a switch in the CONFIG cell. Add one assert to its `self_checks` cell (no data, no GPU). | `pytest scripts/` passes; the smoke run passes (§4). |
| 3. Canary | `RUN="canary"` on Kaggle: 64 studies per split, every variant, a few RL steps. | It finishes; the losses are finite; `results.json` has every row. |
| 4. Full runs | `RUN="full"` with the variants that need it (§3), 3 seeds (`SEEDS`). | The kernel output (`results.json`, `results.csv`, `rl_curves.png`) is downloaded to `runs/` (ignored). |
| 5. Evaluate | The notebook's last cells: main table, intervals, paired bootstrap, seeds, curves. | The numbers come from a script. |
| 6. Write | Update the paper text and tables (§6). Tick the item in OBJECTIVE §4 (set its Code cell to *exists*). | PROGRESS updated. |

A change that fails its check twice goes back to step 1: the spec was wrong.

## 2. Order of work

1. **Decoder and precision.** Done: Qwen3-0.6B-Base in fp16 (the notebook's "Checked facts and traps" cell). The
   canary re-checks it and measures the run budget.
2. **L0 and L2** (§3): v1 re-run on the R2Gen split with clinical metrics; supervised training of the LM writer.
3. **L3**: the RL objectives that already exist (E23), with the random-reward control (E21).
4. **The three new pieces**, each through the loop: value head (E24), per-sentence advantages (E26), value-guided
   beam (E34). Then L4, L5, L7.
5. **Baselines**: classifier + template (E12), RFT and DPO (E33), the grounding reward (E16, L6), the comparison
   rows (E51), the sensitivity sweeps (E45).
6. **Final comparison**: the two best variants with 10 seeds; RadSEM off the T4 (E43); MIMIC-CXR if access comes (E2).
7. **Write** the paper (§6).

## 3. The run ladder

Each rung adds one change, so each row of the ablation table isolates one cause (concern C5). GPU-hours are
estimates (supervised < 1 h; an RL run 1–2 h on a T4), with 3 seeds per rung.

| Rung | Change | Isolates | Est. GPU-h | Code |
|---|---|---|---|---|
| L0 | v1 as reproduced, re-run on the R2Gen split with clinical metrics | the starting point | 1.5 | exists |
| L1 | L0 on RAD-DINO features (E8) | the encoder | 1.5 | small switch |
| L2 | small LM writer, supervised only (E9) | the writer | 3 | exists |
| L3 | + critic-free RL with the clinical reward (E13–E17, E23) | modern RL | 6 | exists |
| L4 | + value-head baseline (E24) | v1's critic, made cheap | 6 | new |
| L5 | + per-sentence advantages (E26) | credit assignment | 6 | new |
| L6 | + grounding reward (E16) | v1's reward network, made sound | 6 | new |
| L7 | + value-guided beam at test time, against best-of-N at the same compute (E34, E35) | v1's lookahead | 1 | new (evaluation only) |
| B | classifier + template; RFT; random-reward control | the cheap rivals | 3 | template new; rest exists |

Sensitivity sweeps, one seed each: reward-mix weights ×3, G ×2, KL weight ×2 (about 10 GPU-h). λ is swept on
validation at decode time, with no training. **Total ≈ 44 GPU-h**, about a week and a half of Kaggle quota. The two
best variants get 10 seeds at the end, because method rankings at this scale sit inside seed noise (round 8).

**If time runs short**, drop in this order: L1, the mini-critic ensemble (E25), the G sweep.

## 4. Commands

v2 is one notebook, `smallrl/chexreport_v2.ipynb`. Its CONFIG cell holds every setting; `RUN` picks the size, and
any setting can be overridden by an environment variable of the same name.

```bash
./gate.sh                                                           # ruff + pytest scripts/: the maths, seconds (CI runs it too)
RUN=smoke jupyter nbconvert --to notebook --execute smallrl/chexreport_v2.ipynb --output /tmp/smoke.ipynb
                                                                    # whole pipeline: tiny models, fake images, ~10 min
                                                                    # (needs jupyter, torch, transformers 4.57.6, peft)
python scripts/kaggle_push.py canary                                # a private T4 kernel, 64 studies, ~1 h
python scripts/kaggle_push.py full                                  # all of IU-Xray: ~1.5 h per variant, so the
                                                                    # default list needs 3 sessions (~28 GPU-h)
python scripts/kaggle_push.py full part2 RESUME_FROM=chexreport-v2-full  # the next session keeps the finished rows
python scripts/kaggle_push.py full part3 RESUME_FROM=chexreport-v2-full-part2 EXTERNAL_FROM=rl-acrgnet-r2gen
                                                                    # ...and scores other kernels' reports (E51)
python scripts/kaggle_push.py script reproduce/rl_acrgnet.py rl-acrgnet-r2gen SPLIT_JSON=@data/iu_r2gen_split.json
                                                                    # v1 on v2's split; writes external.json
python scripts/kaggle_push.py script reproduce/baselines.py baselines-r2gen SPLIT_JSON=@data/iu_r2gen_split.json \
    ONLY=r2gen,r2gencmn GPU=0                                       # R2Gen and R2GenCMN, released models, on a CPU (E51)
python scripts/kaggle_push.py script reproduce/baselines.py baselines-chexagent SPLIT_JSON=@data/iu_r2gen_split.json \
    ONLY=chexagent                                                  # CheXagent-2-3b zero-shot: a GPU (LIMIT=3 GPU=0: a CPU canary)
python scripts/comparison_table.py runs/full/results.json docs/reports/comparison.md   # measured rows, then quoted rows
scripts/kaggle_watch.sh sumitjha57/chexreport-v2-canary 120         # prints status changes only
kaggle quota                                                        # hours left this week
kaggle kernels output sumitjha57/chexreport-v2-canary -p runs/canary  # results.json, results.csv, rl_curves.png
```

`kaggle_push.py` copies the notebook with `RUN` set, writes `kernel-metadata.json` (private, GPU, internet, the
IU-Xray dataset) and pushes with `--accelerator NvidiaTeslaT4`; without that flag, jobs sit queued.

Bigger data: `DATA="annotation"`, `ANNOTATION=<R2Gen annotation.json or CSV>`, `IMAGE_ROOT=<folder>`. MIMIC-CXR only
on approved hardware (DATASETS.md), never on Kaggle.

The v1 baseline: `reproduce/rl_acrgnet.py` (its options are at the top of the file). Its local output goes to
`rl_acrgnet_out/`, which is ignored. Copy the results worth keeping to `reproduce/` (as `rl_acrgnet_results_*.json`).

Package versions for Kaggle are pinned in the notebook's first code cell (why: its "Checked facts and traps" cell).

## 5. Rules

1. **Test split once.** Tune on validation. Each final model sees the test split once.
2. **Firewall.** A metric used in the reward is never a headline metric.
3. **Every number from a script.** The paper's tables are filled from the run JSONs. Nothing is typed by hand
   (concern C6).
4. **Every quoted number names its source**: the paper, the table, the split, the metric version. Mark second-hand
   numbers.
5. **Controls go with claims** (OBJECTIVE §5). Report a negative result as a result.
6. **Private files stay out of git**: images, radiology reports from the datasets, and MIMIC-CXR. The remote is
   public. (v1's reviews and the authors' notebook were made public on 2026-12-15, by the user's decision.) Check `git status` before each
   commit. No history rewrite: all commits are by Sumit Jha.
7. **Compute:** Kaggle T4s, 30 GPU-hours a week. MIMIC-CXR runs only on this Mac (DATASETS.md).
8. **Local models** (LM Studio) may draft code and summaries. Claude checks their output against the spec and runs
   the checks. Unload the models after use.

## 6. Writing the paper

- The v1 text is `papers/3-rl-acrgnet.pdf`, explained in [papers/3-rl-acrgnet.md](../papers/3-rl-acrgnet.md).
- The new paper follows OBJECTIVE §2: each reviewer concern gets a table, figure or section, and the response
  letter quotes it.
- The introduction follows E57: task → v1's three limits → v2.
- Citations: [refs.bib](../data/refs.bib). Add a paper there when it is cited, after checking its
  abstract or PDF. Write every description of another paper from its abstract or its card: five descriptions
  written from memory were wrong in the old draft (REVA-PO, CLARIFID, UniRG, the GPT-4o follow-up study, RS-GRPO).
- LaTeX traps (found 2026-12-08 on the old IEEEtran draft):
  - IEEEtran.bst prints every `note` field and ignores `eprint`. Keep annotations in `annote`, and give arXiv-only
    entries `howpublished = {arXiv:ID}` (`refs.bib` already does). A bare `_` in a note crashed XeTeX.
  - Tectonic runs XeTeX, where IEEEtran's Times (`ptm`) does not exist: bold silently falls back to Latin Modern.
    Load TeX Gyre Termes by file name inside `\ifXeTeX`. pdfLaTeX (Overleaf) is unaffected.
  - Author lists written as `"Zhang, and others"` make IEEEtran fail. Some ICLR entries still lack authors.
  - CXRMate-RRG24 is arXiv 2408.03500; CXRMate-ED is 2406.13181. An old note had swapped them.

## 7. Literature upkeep

Every two weeks, or before writing a section:

1. Search arXiv for the newest RL report-generation work. Terms that found most of the library:
   arXiv's API sorted by date finds the newest papers best (round 11):
   `https://export.arxiv.org/api/query?search_query=<terms>&sortBy=submittedDate&sortOrder=descending`.
   `radiology report generation reinforcement learning`, `chest X-ray report GRPO`, `report generation reward
   clinical`, `value model policy optimization LLM`, `value-guided decoding`, `credit assignment sentence-level
   GRPO`, `reward hacking medical`, `small vision language model radiology`.
2. For each new paper, read the abstract (not a search snippet) and add a card to the matching section of
   LITERATURE.md, in its card format, with the next free serial number (after R670). If v2 uses the paper, put its
   method and maths in METHODS.md as well.
3. Add one line for it to **section A** of LITERATURE.md, which is what the next session reads first: the arXiv
   ID, the date, and the one thing the paper does. Section A is the cheap index; the card holds the numbers. Put
   the line in the area group that matches the paper, and if it opens a new area, add a group heading.
4. If it changes the plan, add or edit a row in OBJECTIVE §4, with its arXiv ID in the Evidence column.
5. Update the counts at the top of LITERATURE.md, and re-measure **section B** (what is still missing) with the
   script in this section.

**Check the card against the API, not the notes.** On 2026-12-14, seven cards named a different paper from the one
whose ID they carried (R009, R025, R037, R046, R048, R061, R065). One `curl` of
`https://export.arxiv.org/api/query?id_list=<ids>` returns the title, the first author and the date for every card
at once. Compare, then fix. Do this for any block of cards that came from a search snippet.

## 8. Removed files, and how to get one back

The cleanup on 2026-12-14 removed or merged these. Every tracked file is still in git history; the files marked
*never committed* are not, and survive only as the content listed.

| Removed | Its content now lives in |
|---|---|
| `docs/enhancements/` (rounds 7–9, plans, roadmap, architecture, technique matrix) | OBJECTIVE, WORKFLOW, LITERATURE.md |
| Round 10 log and the draft v2 plan `ENHANCEMENT.md` (*never committed*) | LITERATURE.md cards; OBJECTIVE; WORKFLOW; GLOSSARY §8; `papers/3-rl-acrgnet-reviews.md` |
| `research/research_notes/` (105 write-ups), `PAPERS.md` (152 papers), `research/PAPER-INDEX.md`, the wiki inventories, `scripts/build_kb.py` | LITERATURE.md cards |
| `docs/crrgn/` (the dropped CRRGN thesis: memo, plan, 149-paper log, 95 PDFs, conformal code), `research/crrgn/`, `research/reports/`, `research/paper/` (its LaTeX draft) | LITERATURE.md cards and `refs.bib`; the LaTeX traps in §6 |
| `INDEX.md`, `CITATIONS.bib` | README.md; `refs.bib` |
| `research/smallrl/DESIGN.md`, `PAPER-OUTLINE.md`, `v2/README.md`, `tasks/` (completed specs), `reproduce/tasks/` | `smallrl/README.md` (removed 2026-12-15, see below); OBJECTIVE §5–§6; this file; the code and tests |
| `papers/*/code/` (copies of the authors' and a third party's repositories, and `SOURCE.md`) | links pinned to the same commits in each paper explanation, §9 |
| Wiki notes (thesis, rounds, competitors, baselines, base algorithms, LaTeX, study, compute rules) | `smallrl/README.md` §11 (now the notebook's "Checked facts and traps" cell), DATASETS.md, OBJECTIVE §8, LITERATURE.md, §6 above |
| **2026-12-15:** everything in `smallrl/` but the notebook: `smallrl.py`, `v2/` (nine modules), `kaggle_job.py`, `kaggle_v2.py`, `m0_spike.py`, `fp16_probe.py`, `tests/`, `README.md` (C01–C19) | `smallrl/chexreport_v2.ipynb` (C28): the code, the self-checks, the split (embedded), the run instructions (first cell) and the engine README's §11 facts (last cell); `scripts/kaggle_push.py` (C29) replaces the two job builders; `scripts/test_notebook.py` (C31) holds the ported tests. The engine's explanation is OBJECTIVE §9 |

Moved on 2026-12-14, first pass: `docs/wiki/` → `knowledge/`; `research/smallrl/` → `smallrl/`;
`scripts/kaggle_watch.sh` → `smallrl/`. Third pass, also 2026-12-14: `knowledge/` was removed, because the method
notes there repeated the cards without their numbers. Its index became LITERATURE.md section A, and its method
lists became Parts 1–5 of the same file.

Moved on 2026-12-14, second pass (fewer folders, one file per subject):

| Was | Now |
|---|---|
| `papers/<n>-<name>/EXPLAINED.md` | `papers/<n>-<name>.md` |
| `papers/<n>-<name>/paper.pdf` | `papers/<n>-<name>.pdf` |
| `papers/<n>-<name>/figures/<f>` | `figures/p<n>-<f>` |
| `papers/3-rl-acrgnet/REPRODUCED.md` | `papers/3-rl-acrgnet.md` §11 |
| `papers/3-rl-acrgnet/reproduced/results_iu_xray_2026-12-08.json` | `reproduce/rl_acrgnet_results_iu_xray_2026-12-08.json` |
| `papers/3-rl-acrgnet/private/` (REVIEWS, CODE-REVIEW, notebook) | `papers/3-rl-acrgnet-reviews.md` (Parts A and B) and `papers/3-rl-acrgnet-notebook.ipynb` (public since 2026-12-15) |
| `literature/*.md` (README and five topic files) | `LITERATURE.md`, Parts 1–5 |
| `literature/refs.bib` | `refs.bib` |
| `smallrl/EXPLAINED.md` (and the old `knowledge/nodes/engine-facts.md`) | `smallrl/README.md` (§11 holds the facts); since 2026-12-15 the notebook's last cell |
| `smallrl/data/iu_r2gen_split.json` | `smallrl/iu_r2gen_split.json` |

Moved on 2026-12-15 (folders by kind: documents, scripts, data):

| Was | Now |
|---|---|
| `OBJECTIVE.md`, `WORKFLOW.md`, `METHODS.md`, `LITERATURE.md`, `GLOSSARY.md`, `DATASETS.md` | `docs/` (same names) |
| `refs.bib` | `data/refs.bib` |
| `smallrl/iu_r2gen_split.json` | `data/iu_r2gen_split.json` (also embedded in the notebook) |
| `smallrl/kaggle_watch.sh` | `scripts/kaggle_watch.sh` |
| `smallrl/tests/test_rl_objectives.py` | `scripts/test_notebook.py` (run against the notebook's functions) |

```bash
git log --oneline --diff-filter=D --name-only -- <path>     # find the commit that deleted it
git show <commit>^:<path>                                   # read it
git checkout <commit>^ -- <path>                            # restore it
```
