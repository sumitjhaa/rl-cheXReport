# Failsafe: what can go wrong in a cluster run, and what catches it

Updated 2026-12-21. Two GPU jobs have been lost so far, each after a wait of days in the queue: **289249** (the
notebook's kernel needed more than 60 s to start on the slow shared disk) and **290037** (matplotlib was not
installed: found after 63 min, in the last cell; its results were saved, in the wrong folder). This file lists every
failure point I know of in the data, training and inference pipelines, and the guard for each. The rules behind the
guards: find a problem before the GPU job starts; inside a job, repair and resume rather than die; never lose
finished work; never change an experiment's settings silently to get past an error.

The pieces: `scripts/hpc_requirements.txt` (every package, pinned), `scripts/hpc_check.py` (`pre [--fix]`, `post`),
`scripts/hpc_run.sbatch` (the job), `scripts/hpc_setup.sh` (the installer, also the repair script), and small guards in
`smallrl/chexreport_v2.ipynb`. Steps and results are logged in `docs/hpc/LOG.md`.

## How one run is protected, in order

1. **Login node, before `sbatch`**: `hpc_check.py pre --fix` with the run's settings. It installs what is missing,
   fetches models, and fails in minutes on anything it cannot fix (data, space, an `OUT` holding another run's rows),
   while no queue place is at stake. Then `hpc_submit.sh` submits the job with a guard job: one that SLURM fails at
   launch, before step 2 can run, goes in again 5 minutes later (at most 3 launches).
2. **Job start**: no other job using the same `OUT`; free quota of at least 20 GB; Hugging Face reachable (otherwise models from the cache only); the same
   `pre --fix` again; the GPU must work and be one this torch build supports.
3. **During**: a watchdog for hangs; every result and checkpoint written whole or not at all; finished rows kept.
4. **After a failure**: errors a retry cannot fix (a bug, a failed check, fp16 overflow, out of GPU memory) stop the
   job with the reason in the log. Anything else is repaired (`pre --fix`), and the notebook gets one more try, which
   resumes from the rows already saved.
5. **Ten minutes before the time limit**: the job stops the notebook and requeues itself under the same job id, at
   most 3 times; the next session resumes. `--requeue` also covers a node that fails. A requeued job queues again:
   SLURM holds it 2 minutes and resets its submit time (job 290696); whether FIFO still puts it ahead of jobs
   submitted after its first start is unconfirmed (other users' jobs are hidden).
6. **After**: `hpc_check.py post`: every row the config asks for is in `results.json`, the main metrics are finite;
   it warns on empty, looping or identical reports.

## Failure points and guards

"Seen" means it happened in this project.

### Data pipeline (done: FORA and CheXpert Plus shrunk, annotation CSVs made)

| What can fail | Seen | Guard | Where |
|---|---|---|---|
| A download cut by the network or the cluster | yes (FORA `IncompleteRead`) | range reads retried for ~34 min with backoff; the jobs resubmit themselves (≤ 4 rounds); `.done` markers skip finished archives | `hpc_dl/shrink_remote.py`, `shrink_*.sbatch` |
| The originals (~1.4 TB) do not fit the 200 GB quota | yes | streamed and shrunk in memory; only 1024 px JPEGs are written | PLAN §5 |
| Images of one study carry different reports (CheXpert Plus, 1,699 folders) | yes | a study keeps only the images written up in its first report | `make_annotations.py` |
| A patient in two splits | no | splits by patient; asserted | `make_annotations.py` |
| A half-written annotation CSV | no | written to `.part`, then renamed | `make_annotations.py` |
| An image missing or not decodable | no | `pre` checks every image of the run's studies (all of them up to 10,000; else 2,000 sampled) and decodes 100; the notebook checks 20 a split | `hpc_check.py`, notebook |
| A study without a report, which pandas reads as the report "nan" | no | `pre` fails on it | `hpc_check.py` |

### Environment

| What can fail | Seen | Guard | Where |
|---|---|---|---|
| A package missing or at another version | yes (matplotlib, 290037) | 22 pins; `pre --fix` reinstalls what differs; `pre` fails if the notebook imports a package that is not pinned | `hpc_requirements.txt`, `hpc_check.py` |
| A package listed as installed but its files gone | no | `--force-reinstall --no-deps` at its pin | `hpc_check.py` |
| The kernel starts a different Python | no | `pre` checks what the `python3` kernelspec runs | `hpc_check.py` |
| The kernel takes minutes to start on the slow disk | yes (289249) | `startup_timeout` 30 min | `hpc_run.sbatch` |
| No Java, so no METEOR | yes (not on PATH) | the openjdk module; `pre` warns; the notebook records `METEOR_error` and goes on | `hpc_run.sbatch`, notebook |
| A torch build without the P100/V100 | no (avoided) | setup and job assert the GPU's `sm_` in the build | `hpc_setup.sh`, `hpc_run.sbatch` |
| A test of the network that is itself broken | yes (curl under the anaconda module) | tested with the env's Python | `hpc_run.sbatch` |

### Models and caches

| What can fail | Seen | Guard | Where |
|---|---|---|---|
| A model not cached, or Hugging Face down on the compute node | no | all 7 repos in the shared cache (6 GB); `pre --fix` fetches missing files; cache-only mode if huggingface.co does not answer | `hpc_check.py`, `hpc_run.sbatch` |
| f1chexbert 0.0.2's own download fails | yes (Kaggle) | the weights linked from the Hugging Face cache; size checked (1.3 GB) | notebook, `hpc_check.py` |
| RadGraph half-extracted: it re-downloads only into an empty folder | no | a broken folder is set aside (not deleted) and re-extracted | `hpc_check.py` |

### The job

| What can fail | Seen | Guard | Where |
|---|---|---|---|
| A relative `OUT`: the outputs land in `smallrl/` | yes (290037) | the job makes `OUT` absolute; `pre` fails on a relative one | `hpc_run.sbatch`, `hpc_check.py` |
| The quota fills mid-run (full-FORA features ~127 GB) | no | the job refuses with < 20 GB free; `pre` adds up the feature cache (0.42 MB a study) + 10 GB and fails if it does not fit | both |
| The GPU missing or broken: the notebook would run on the CPU for days | no | the job asserts torch sees the GPU and supports it | `hpc_run.sbatch` |
| A hang (a stalled download, Java, the disk) holding the GPU until the time limit | no | watchdog: nothing written to `OUT` and the GPU idle for 180 min, then stop; the retry resumes | `hpc_run.sbatch` |
| A transient failure (network, a dead kernel) | no | `pre --fix`, then one more try, which resumes | `hpc_run.sbatch` |
| A failure that would repeat (a bug, an assert, fp16 overflow, out of memory) | no | not retried; the reason is in the log | `hpc_run.sbatch` |
| A crashed run's kernel still holding GPU memory | no | the process tree and anything left on the job's GPU are killed before a retry | `hpc_run.sbatch` |
| The time limit | no | requeue 10 min before it, same job id, ≤ 3 times; the log appends | `hpc_run.sbatch` |
| A node takes the job before it is ready: SLURM fails it in 0 s, before `hpc_run.sbatch` runs, so neither `--requeue` nor the job's own guards see it | yes (290992: gpu02, 3 s after its reboot) | `hpc_submit.sh` adds a 1-core guard job (`afternotok`): a FAILED job that ran ≤ 5 s goes in again 5 min later, ≤ 3 launches; a longer failure is left for me; the guard of a job that ends well is cancelled by SLURM. Tested on the cluster with stub jobs (2026-12-22) | `hpc_submit.sh`, `runs/hpc_guard.log` |
| A job held after a failed launch ("launch failed requeued held") waits for ever | no | the watcher says why a job waits, so a hold reaches me | `hpc_watch.sh` |
| A compute node's `/tmp` full, so bash here-strings fail | yes (cn02, the guard test) | the guard writes no temp files; `hpc_run.sbatch` and `hpc_check.py` write none | `hpc_submit.sh` |
| Two jobs writing one `OUT` (a resubmit while a requeued job waits) | no | `OUT/.job` names the job using it; a second job refuses while that one is queued or running | `hpc_run.sbatch` |

### Training (the notebook)

| What can fail | Seen | Guard | Where |
|---|---|---|---|
| Killed while writing `results.json`, so the resume cannot read it | no | written whole or not at all (temp file, then rename), like `probe.pt`, `proj.pt`, `critic.pt`; the feature cache already was | notebook `atomic()`, test in `scripts/test_notebook.py` |
| A half-saved checkpoint taken as whole | no | `proj.pt` is written last and marks a checkpoint whole | notebook |
| Work lost when a job stops | yes (both jobs) | resume: finished rows are kept and skipped; features, probe, SFT and teacher are reused | notebook |
| A resume into a folder made with other settings: its rows kept as this run's | no | `pre` compares the settings saved in `results.json` with the run's (all but `OUT`, `RESUME`, `VARIANTS`, `SEEDS`, the data folders, `HOURS`, `GIT_COMMIT`, `EXTERNAL`); a difference or an unreadable file fails | `hpc_check.py` |
| fp16 overflow | no (T4 probe) | the validation-NLL check stops with the fp32 advice; not retried, because rows must not mix precisions: fp32 means a new `OUT` | notebook, `hpc_run.sbatch` |
| NaN or infinite gradients | no | GradScaler skips that step; RL clips gradients at 1.0 | notebook |
| A misspelt variant or option | no | the CONFIG cell asserts every variant before anything runs; `pre` runs that cell on the login node | notebook, `hpc_check.py` |
| Out of GPU memory with longer reports (FORA, CheXpert Plus: `MAX_NEW` 160-256) | no | not automatic: a smaller batch changes the experiment. The FORA and CheXpert Plus canaries measure peak GB per row on these GPUs first | ROADMAP H2b |

### Inference: writing reports and scoring them

| What can fail | Seen | Guard | Where |
|---|---|---|---|
| A runaway report | no | `max_new_tokens = MAX_NEW` caps every report | notebook |
| Empty reports | no | RadGraph skips empty texts; `post` warns when a row averages under 3 words | notebook, `hpc_check.py` |
| Repetition loops | no | `repeat_4gram_rate` per row; `post` warns above 0.3 | both |
| One report for every study (collapse) | yes (canaries: no learning signal at 64 studies) | `distinct_reports` per row; the report flags rows equal to the most-common floor; `post` warns | both |
| METEOR (Java) failing | yes (macOS) | recorded as `METEOR_error`, the lock released, the run goes on | notebook |
| Non-finite metrics | no | `post` fails | `hpc_check.py` |
| A report labelled with the wrong dataset or GPU | yes (cluster canary: "IU-Xray … one T4") | the title names the dataset and the GPUs from the run's provenance | notebook |
| Numbers that look good but mean nothing | (the method's own guardrails) | floors (most common, nearest, wrong patient), the template row, `metric_check`, bootstrap intervals, the no-learning-signal flag | notebook |

### Not covered, and why

- **The queue wait**, also after a requeue (step 5): no script can shorten it. Asking the helpdesk about gpu03 (down since 2026-12-08) could.
- **A cluster outage**: a killed job requeues; a down cluster only delays.
- **Out of GPU memory and fp16 overflow**: stopped with the reason, on purpose (above).
- **The ReXrank inference script** (`inference.py`, not written yet): it gets the same pins, cache-only mode and
  `max_new_tokens` cap when it is written.

## Commands

```bash
# on the login node, from ~/CheXReport, with the run's settings
RUN=canary OUT=$PWD/runs/canary-iu IU_DIR=$HOME/data/iu ~/.conda/envs/chex/bin/python hpc_check.py pre --fix
sbatch -J chex-canary-iu -t 06:00:00 --export=ALL,RUN=canary,OUT=runs/canary-iu,IU_DIR=$HOME/data/iu hpc_run.sbatch
# several annotation CSVs one after another in one job (one wait in the queue): OUT=<OUT>-<dataset> each
RUN=canary MAX_STUDIES=2000 DATASETS="fora chexpert_plus" OUT=$PWD/runs/canary sbatch -J chex-canaries -t 1-12:00:00 hpc_run.sbatch
# after, or during (rows so far)
RUN=canary OUT=$PWD/runs/canary-iu ~/.conda/envs/chex/bin/python hpc_check.py post
# on the Mac, in the background: report as soon as the job starts, ends, is requeued, or logs a failure or WARN, or (while it waits) a GPU node goes down or comes back
bash scripts/hpc_watch.sh <job id> runs/slurm-<job name>-<job id>.out
# the environment from nothing, or repaired
nohup bash hpc_setup.sh > ~/setup_logs/setup.log 2>&1 &
```

Knobs of `hpc_run.sbatch` (environment): `MIN_FREE_GB` (20), `TRIES` (2), `HANG_MIN` (180), `MAX_REQUEUE` (3),
`NB` (the notebook).

Its exit codes: 0 done and `post` passed; 1 a check before the notebook failed, or the notebook failed; 3 the notebook
ended but `post` failed; 4 stopped at the time limit, unfinished, not requeued; 143 the watchdog stopped a hang on the
last try. Requeued sessions append to the same log.

## Tests (2026-12-21)

| Test | Result |
|---|---|
| `./gate.sh` (lint, 67 notebook tests; new: a write stopped midway keeps the old file) | pass |
| `pre` on the cluster, before the repair | caught matplotlib (2 FAILs), all else ok, exit 1, 139 s |
| `pre --fix` | installed matplotlib 3.11.2 (numpy untouched), all checks passed, exit 0, 126 s |
| Job script on the login node, T1: a notebook that fails once with `ModuleNotFoundError` | try 1 failed, `pre --fix`, try 2 passed; `post` then failed the job (exit 3): a test notebook writes no `results.json` |
| T2: a failed `assert` | not retried ("this error would come back"), exit 1 |
| T3: a hang, `HANG_MIN=2` | the watchdog stopped try 1 (13:54:52) and try 2 (13:57:29), exit 143 |
| T4: the time-limit signal (`USR1`) during a run | notebook and kernel stopped, "not a SLURM job: nothing to requeue", exit 0. Its watchdog outlived it: `stop()` now ends the watchdog too |
| T5: the time limit in a real SLURM job (290696 on `small`: 10 min, signal 4 min before, `MAX_REQUEUE=1`, a hanging notebook) | signal 14:03:59, notebook stopped, requeued; SLURM held it 2 min, then it restarted 14:06:41 on another node, same job id, log appended second signal 14:12:29: "requeued 1 times already: resubmit with the same OUT to go on". SLURM showed COMPLETED (exit 0) for an unfinished run: that case now exits 4 |
| `pre` on the FORA and CheXpert Plus canary settings (`MAX_STUDIES=2000`) | all images of 5,001 and 5,000 studies present, 100 each decoded, 0 broken; space and `OUT` ok; 850 s and 614 s, checking one file at a time (now 32 at a time: same answer) |
| `post` on the cluster canary (`runs/canary-iu`) | 18 of 18 rows, all finite; WARN on every row for repeated 4-grams (31-98 %): looping reports, expected after 64 studies and 4 RL steps |
| T6: a second job on an `OUT` that job 290696 holds | refused before anything ran: "FAIL: job 290696 is using …", exit 1 |
| Resume check (Mac, the canary's `results.json`): same settings / `MAX_STUDIES` 64 → 128 / a truncated file / an empty folder | ok / FAIL naming `MAX_STUDIES 64 -> 128` / FAIL (JSONDecodeError) / nothing to check |
| T7: the exit-4 change, login node, `USR1` during a hanging notebook | "not a SLURM job: nothing to requeue", exit 4; no kernel, notebook or watchdog `sleep` left behind |
| W1: `DATASETS="fora chexpert_plus"`, a notebook that fails at once | FORA ran (`pre` 282 s with the disk cache cold, 850 s before the 32-at-a-time image check), then CheXpert Plus by itself; nothing left behind |
| W2: the same, `USR1` to the outer script during FORA | passed on to the FORA run, which stopped; CheXpert Plus not started; exit 4 |
