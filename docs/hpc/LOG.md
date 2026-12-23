# IITGN HPC: log

Every step I take on the IITGN cluster (`sumitjha@10.0.138.33`), in order: time (IST), the command, why, the result.
I run nothing on the login node but light checks and installs; real work goes through `sbatch`. How: [PLAN.md](PLAN.md);
what runs when: [ROADMAP.md](ROADMAP.md).

**Cluster facts (2026-12-16, from the login banner and `sinfo`):** SLURM. GPU partitions `v100gpu` (gpu03-06, 1×
V100 32 GB each, max 7 days; gpu03 down) and `p100gpu` (gpu01-02, 1× P100 16 GB, max 5 days). One GPU per user at
a time (helpdesk). Home on a shared 50 TB disk (34 TB free), no scratch area, no quota shown. Modules: `anaconda/2024.10`,
`cuda/12.8`. System `python3` is 3.6.8. Internet works from the login node; the helpdesk says compute nodes have it
too. V100 and P100 have no bfloat16.

## 2026-12-16

| Time | Command | Why | Result |
| --- | --- | --- | --- |
| ~21:20 | `sinfo`, `scontrol show partition`, `module avail`, `df -h ~` | look around | facts above |
| ~21:22 | `sbatch test.sh` (job 288756, `-p v100gpu`, 10 min: nvidia-smi, python, torch, curl) | first GPU test | pending (Priority) |
| ~21:25 | `scancel 288756 && sbatch -p v100gpu,p100gpu test.sh` | either GPU type, to wait less | job 288757, pending (Priority) |
| ~21:26 | `python3 --version`; `import torch`; `curl -sI` HF, Kaggle (login node) | software and internet | 3.6.8; no torch; HF 200; Kaggle 404 (answers HEAD with 404: reachable) |
| ~21:28 | `ssh-copy-id -i ~/.ssh/id_ed25519.pub` | log in by key from my Mac, without a password | 1 key added (undo: delete its line in `~/.ssh/authorized_keys`) |
| 21:29 | `ssh -o BatchMode=yes ... 'squeue -u $USER'` | test the key login | login OK; 288757 still pending |
| 21:30 | `module load anaconda/2024.10 && conda create -y -q -n chex python=3.11` (login node, log `/tmp/conda_sumitjha.log` there) | Python 3.11 env for the project | running |
| 21:34 | `scancel 288757` | not needed: my canary job will print nvidia-smi, driver, python and curl first instead | queue empty |
| 21:45 | (on my Mac) made `docs/hpc/`: PLAN.md, ROADMAP.md, this log moved in from `docs/HPC_LOG.md` | one place for the cluster | done |
| 21:41 | `mkdir -p ~/.kaggle && chmod 700`; `scp ~/.kaggle/access_token` (sumitjhaa's) from my Mac; `chmod 600` | Kaggle CLI on the cluster, for the IU X-Ray download (PLAN §3 step 4) | folder `drwx------`, file `-rw-------`: only I can read it (the admins can) |
| 21:42 | (on my Mac) a monitor polls the cluster every 60 s: the conda install and `squeue` | catch each change at once | running |
| 21:41 | `rsync -a --delete --exclude __pycache__ smallrl reproduce data` → `~/CheXReport/` | the code a run needs (PLAN §2, §3 step 5) | 20 files, 418 KB; counts match my Mac |
| 21:43 | `scp scripts/hpc_setup.sh` → `~/CheXReport/setup_chex.sh`; `setsid nohup ... > ~/setup_logs/setup.log &` | the notebook pip-installs its pins only on Kaggle/Colab, so I install them; detached so it runs on after I log out | started; it waits for conda, then: torch cu126 (fails unless it lists sm_60 and sm_70), the pins + jupyter + kaggle, `pip freeze` to `~/setup_logs/pip_freeze.txt`, IU X-Ray into `~/data/iu`; "ALL DONE" or "FAIL: ..." in the log |
| 21:44 | conda create finished | | env `chex` at `~/.conda/envs/chex`, Python 3.11.18 |
| 21:46 | (on my Mac) the monitor now follows `~/setup_logs/setup.log` | | running until my session ends; the script does not need it |
| 21:51 | (script) torch check | P100/V100 support | torch 2.14.1+cu126, CUDA 12.6, arch list sm_50…sm_90 includes sm_60 and sm_70: the CUDA 12.6 build runs on both |
| 22:04 | (script) pins + jupyter + kaggle installed; `kaggle datasets download raddar/chest-xrays-indiana-university` | IU X-Ray | the `access_token` file works; 13.2 GB zip, ~10 MB/s at the start (CC BY-NC-ND 4.0) |
| 22:21 | (script) download and unzip finished; "ALL DONE" | | `~/data/iu`: 7472 files, 14 GB (`images/`, `indiana_reports.csv`, `indiana_projections.csv`); the zip is gone |
| 22:59 | `tail ~/setup_logs/setup.log; ls ~/data/iu` | check before I log out | setup complete (PLAN §3 all done); next the canary job (PLAN §4), not submitted |

## 2026-12-17

| Time | Command | Why | Result |
| --- | --- | --- | --- |
| – | `mkdir ~/.secrets`; `read -rs TOKEN`; `printf ... > ~/.secrets/redivis_token` | Redivis read token for the CheXpert Plus download, kept out of `.bashrc` and shell history | saved; `chmod 700`/`600` to confirm |
| – | `curl ... -H @<(printf 'Authorization: Bearer ...') https://redivis.com/api/v1/organizations/demo/datasets` | test the token without printing it | 200: token valid, login node reaches Redivis |
| – | (applied on the web) ReXGradient-160K on Hugging Face, CheXpert Plus on Redivis | training data beyond IU X-Ray (dataset doc: claude.ai/artifact/8TswiW7EqpJQ611Kq7Peh5) | both granted by 14:57 (below) |
| 14:52 | (on my Mac) `scp ~/.cache/huggingface/token` → cluster `~/.cache/huggingface/token`; `chmod 700` folder, `600` file | Hugging Face login on the cluster for ReXGradient-160K, same way as the Kaggle token | `-rw-------`, 861 bytes; `hf auth whoami` check below |
| ~14:55 | `hf auth whoami` (chex env) | test the copied HF token | user `sumitjhaa`: works |
| ~14:56 | `HfApi().dataset_info("rajpurkarlab/ReXGradient-160K")`; fetched LICENSE, README | is access granted, how big | granted; 10 × 15.5 GB `deid_png.partNN` (one split tar: `cat part* > tar`, so no image comes out without all 10) + 0.7 GB metadata. LICENSE §5: download only what the project needs, "the entire Repository" is prohibited |
| ~14:57 | Redivis API: `organizations/aimi/datasets`, `datasets/aimi.chexpert_plus:5yyj/tables`, `tables/.../png_compressed/rows` | is CheXpert Plus access granted, how big | `accessLevel: data` (granted); whole dataset 6.76 TB; PNGs = 5 zips `png_chexpert_plus_chunk_0..4.zip`, 4 × 155.7 GB + 97.4 GB = **720 GB**; CheXthought (0.5 GB csv) and CheXmultimodal (324 studies, 0.5 GB) also readable |
| 14:58 | `scp dl_small.sh`; `setsid nohup ~/CheXReport/dl_small.sh > ~/setup_logs/dl_small.log &` | small files only (~2 GB): ReX metadata, CheXpert Plus reports csv + 3 label JSONs, CheXthought csv | running; "ALL DONE" or "FAIL ..." in the log. Images not started: waiting for my OK on 876 GB |
| 15:00 | (script) `dl_small.sh` finished: "ALL DONE" | | `~/data/rexgradient/metadata` 337 MB (+LICENSE, README); `~/data/chexpert_plus/` reports csv + `labels/` 3 JSONs (632 MB); `~/data/chexthought/chexthoughtdataset.csv` 477 MB; sizes match Redivis listings. Speed 9–24 MB/s |
| 15:05 | pandas on the csvs | how many reports have Findings | CheXpert Plus: 223,462 rows (train 223,228, valid 234), **Findings only 59,469**, Impression 223,317. ReXGradient: Findings in all 140,000 / 10,000 / 10,000. CheXthought columns: image_id (CheXpert names), chain_of_thought_reasoning, spatial_annotations, report |
| 15:08 | Redivis API on 4 more AIMI datasets | what else is open to me | all `accessLevel: data`: CheXmultimodal 0.49 GB (324 studies), CheXlocalize 3.89 GB (2,349 files), CheXphoto 56.4 GB (not taken: phone photos), RadGraph CheXpert results (3 files) |
| 15:08 | `setsid nohup ~/CheXReport/dl_more.sh > ~/setup_logs/dl_more.log &` | CheXmultimodal, RadGraph results, CheXlocalize (~4.4 GB) | running; Redivis single-file download takes ~3–4 s per file (latency, not bandwidth): CheXlocalize ≈ 2–3 h |
| ~15:17 | `hf_hub_download` one small file each | did my gate clicks work | access OK: Forithmus/FORA, rajpurkarlab/ReXVQA, dnamodel/xraydar-multimodal (open) |
| ~15:19 | `curl -r 0-299999999` from login node, 300 MB each | real download speed for the ETA | HF ReXGradient 31.7 MB/s; HF FORA 27.5 MB/s; Redivis CheXpert Plus zip 11.1 MB/s (single stream each) |
| ~15:20 | `setsid nohup ~/CheXReport/dl_hf_small.sh > ~/setup_logs/dl_hf_small.log &` | small HF sets: ReXVQA (all), X-Raydar multimodal (all), FORA text (reports, labels, metadata, splits) | running; writes expected sizes to `~/setup_logs/expected.tsv` |
| ~15:22 | (on my Mac) `python3 scripts/dl_monitor.py` → http://localhost:8765 | live view: size of each `~/data/<name>` vs expected, speed, ETA, log tails, processes; one SSH poll every 10 s | ReXVQA done (1.58 GB); X-Raydar 12 MB/s |
| 15:24 | (script) `dl_hf_small.sh`: "ALL DONE" | | `~/data/rexvqa` 1.58 GB, `~/data/xraydar` 2.81 GB (979 exams), `~/data/fora` text 0.34 GB apparent (`du -sh` says 97M: disk usage < file size here) |
| 15:30–16:09 | (script) `dl_more.sh`, CheXlocalize part | | CheXmultimodal (325 files) and RadGraph (3) done; CheXlocalize failed after 9 files: its files sit in sub-folders (`gradcam_maps_val/...`) that the script never created |
| 16:09 | `kill` the dl_more.sh PIDs, `pkill -x curl` | stop the failing job (a first `pkill -f "redivis.com/api/v1"` matched its own command line and killed itself) | stopped; "STOPPED" line added to `dl_more.log` |
| 16:10 | `scripts/hpc_dl/dl_redivis.sh aimi.chexlocalize:efx9.chexlocalize ~/data/chexlocalize 8` (setsid nohup, log `dl_chexlocalize.log`) | Redivis downloader: makes sub-folders, skips complete files, `.part` + size check, 8 at a time | 2349 files listed; ~4.7 MB/s, ~12 min (one stray f-string run at 16:09 listed 0 files: Python 3.11, fixed) |

## 2026-12-17 (evening): image data plan

| Time | Command | Why | Result |
|---|---|---|---|
| ~16:45 | `lfs quota -u $USER /iitgn` | room for 1.4 TB of images? | **200 GB quota**, 32.58 GB used; disk itself 34 TB free (shared) |
| ~16:50 | 200 IU PNGs shrunk in memory (login node, `nice`) | size per image | 1024 q95 178 KB, 1024 q90 113 KB, 768 q95 101 KB, 518 q95 48 KB |
| 16:55 | `curl -r <last 64 KB>` on CheXpert Plus chunk_4 (Redivis rawFiles) | can a zip be read without saving it? | HTTP 206, zip64 end record found: yes |
| 16:57 | `srun -p small` job 288972: `curl` to HF and Redivis | do compute nodes reach the internet? | yes (cn03) |
| 17:00 | `scripts/hpc_dl/shrink_remote.py` written; self-test 16-bit and 8-bit PNG | | I;16 → L 1024×853; L → L 819×1024 |
| 17:02 | `srun -p small -c 4`: 40 CheXpert Plus images, `--limit 40` → `~/data/_test_cxp` | real test | 40 written, 0 errors, 163 KB each |
| 17:03 | same for FORA | | 0 images: FORA zips hold `.jls` (JPEG-LS), not PNG |
| 17:05 | `pip install imagecodecs` in env `chex` (FORA README names it) | JPEG-LS decoder | 2026.3.6, JPEGLS available |
| 17:10 | `srun -p small -c 4`: 40 FORA images with `--windows metadata/batch00_metadata.csv` | | 40 written, 0 errors, 127 KB each, 14 MB/s; pictures checked by eye: fine |
| 17:20 | `du -sb` of home and `~/data`; `lfs quota` | storage check | 34.3 GB used: data 25.1, .conda 8.2, .cache 1.45 (pip cache 1.4) |
| 17:25 | pandas on CheXpert Plus CSV and FORA reports/metadata | what the paper needs | CheXpert Plus: 223,462 images, 191,071 frontal, 59,441 of studies with Findings. FORA: 286,561 studies, all with Findings; 302,772 images (PA 219,940, AP 37,398, frontal-? 30,339, lateral 14,672) |
| 17:40 | `shrink_remote.py --keep`; `~/setup_logs/cxp_keep.txt` (59,441 paths) | read only Findings studies | dry check on chunk_4: 29,998 images, 9,253 kept; CSV paths match zip names |
| 17:13 | `sbatch shrink_fora.sbatch` → **288975**; `sbatch shrink_cxp.sbatch` → **288976** | FORA all, CheXpert Plus Findings studies, 1024 px q90 | both RUNNING on cn03; plan §5 has the jobs and the budget (~129 of 200 GB) |
| 17:20 | `shrink_remote.py`: retries 8 → 15, wait capped at 5 min (~40 min in all); copied over (atomic `mv`) | ride out a long internet outage; jobs pick it up from their next zip | FORA 1 zip + 1,297 images, CheXpert Plus 783 images, 0 errors |

## 2026-12-18

| Time | Command | Why | Result |
|---|---|---|---|
| 09:08 | (job 288975) | | 1 error: `IncompleteRead` on one FORA image (batch94_part1); not retried in place (not caught as a network error) |
| 09:41 | (job 288975, end of round 0) | | 391 of 392 zips; resubmitted itself as **289099** (round 1): the self-resubmit worked for real |
| 09:43 | (job 289099) | | batch94_part1 redone; **FORA ALL DONE: 392 zips, 302,772 images, 41 GB** |
| ~23:00 (17th) | (job 288976) | | **CheXpert Plus ALL DONE: 5 zips, 59,441 images, 11 GB**, 0 errors |
| 17:45 | `lfs quota` | | **87.2 of 200 GB used** |
| 17:50 | `shrink_remote.py`: `http.client.HTTPException` (IncompleteRead) now retried in place too | the 09:08 error | copied to the cluster |
| 17:50–18:20 | pandas + PIL on the login node (`nice`): joins, splits, patients, 1,000-image samples; `sinfo -N` | data checks before any training | all images found and readable; 0 patients across splits; FORA train/val only, CheXpert Plus train + 62 valid studies only (PLAN §5 table); GPU nodes: TMP_DISK 0, 191-192 GB RAM |
| 18:20 | notebook read: cache `features_<DATA>_p12.npy` = 2 × 144 × 768 fp16 = 442 KB a study; checkpoints are LoRA adapters | storage plan | FORA full cache ~127 GB (does not fit); CheXpert Plus 21.3 GB; earlier "~40 GB checkpoints" corrected in PLAN |
| 18:50 | `squeue -u $USER` | one GPU job at a time (PLAN §1) | 0 jobs |
| 18:51 | `rsync -a --delete smallrl reproduce data` → `~/CheXReport/` (PLAN §2) | the canary runs today's code | 5 files, 89 KB |
| 18:53 | `scripts/hpc_run.sbatch` written (PLAN §4 template + quota guard: refuses with < `MIN_FREE_GB` (20) free; prints GPU, driver, torch, HF reachability); copied | one job script for every run | quota parse on the login node: 116 GB free |
| 18:54 | `sbatch -J chex-canary-iu -t 06:00:00 --export=ALL,RUN=canary,OUT=runs/canary-iu,IU_DIR=$HOME/data/iu hpc_run.sbatch` | **H2: the IU canary** (ROADMAP) | job **289249**, PENDING (Priority); log `~/CheXReport/runs/slurm-chex-canary-iu-289249.out` |
| ~18:57 | `srun -p small -c 4` job 289250: `make_annotations.py` | annotation CSVs (X37) | stalled: after 25 min, 5 s of CPU and 50 MB read (`sstat`), no output (Python buffered it) |
| ~19:25 | `ps` on the login node | why so slow? | **my own monitor**: the controller on my Mac (`server.py`, left running since 2026-12-17) ran `du -sb` on every `~/data/*/` folder each 10 s poll, including the new `fora_1024` (302k files) and `chexpert_plus_1024` (59k) that are not in its catalog, so never marked done: a full metadata sweep of 360k files every poll for a day, on the shared disk |
| ~19:27 | `kill` the controller (Mac PID 70112) and its running `du` (cluster PID 3582478); `scancel 289250` | stop the load | 0 `du` left |
| ~19:30 | `dl_monitor.py`: `du` only on datasets in `catalog.tsv` or `expected.tsv` | never sweep folders it does not track | list: chexlocalize chexmultimodal chexpert_plus chexthought fora iu radgraph_chexpert rexgradient rexvqa xraydar |
| ~19:35 | `srun -w cnXX curl https://huggingface.co` on cn01-cn05 | was the stall a network one? | all HTTP 200, DNS ok: not the network |
| ~19:40 | rerun `make_annotations.py`, `python -u` (unbuffered) with import timings | | (below) |
| ~19:45 | (job of 19:40) and a timing test on the login node | | `pandas` 0.5 s, `huggingface_hub` 1 s, `torch` **81 s**, `transformers` > 4 min: imports of torch-sized packages crawl on this disk; not hung |
| ~19:50 | `make_annotations.py` uses `tokenizers` (no torch); `sbatch -p small --wrap` job 289259 | | done in 69 s; asserts passed |
| ~19:55 | check: 1,699 CheXpert Plus study folders whose images carry different reports (`patient_report_date_order` differs, often only de-identified dates) | | rule: a study keeps its first image's report and only the images written up in it |
| ~19:58 | rerun, job 289260 | | **done**: FORA 256,595 / 1,001 / 2,000 (+26,965 held out); CheXpert Plus 45,148 / 1,000 / 2,000; 1,801 images left out; reports over 96 tokens: FORA 26%, CheXpert Plus 39% (X37) |
| ~20:05 | `squeue --start -j 289249`; `scontrol show node gpu01..06` | when does the canary start? | estimated **2026-12-21 10:20**: every working GPU node has its 1 GPU allocated (gpu01, 02, 04, 05, 06 MIXED with `gres/gpu=1`), gpu03 DOWN+NOT_RESPONDING; CPU and memory are free, so my request (8 cores, 48 GB) is not what blocks it |
| ~20:06 | restarted the controller on my Mac (`server.py --no-open`) with the `du` fix | the monitor, without the sweeps | first poll measures the tracked datasets once, then caches them |
| ~20:10 | restarted controller: polls piled up (4 at once): a poll slower than its 120 s timeout kept running on the cluster while the next one started | | stopped the controller and the remote polls |
| ~20:15 | `dl_monitor.py`: the remote script takes `flock -n ~/.dlmon.lock` or prints `---BUSY` and exits; the page keeps the last numbers | one poll at a time | tested: a second poll gets BUSY; over 3 min, one `du` at a time. The first poll's `du` of `~/data/iu` (7,470 files) took minutes: the disk is slow today. Controller stopped again: no downloads to watch |
| 12-18 23:41 | `squeue --start`, `sprio`, `scontrol show config` | when will the canary start? | `PriorityType=priority/basic` (first come, first served), `PrivateData=jobs` (other users' jobs hidden). Reason `Priority`: an earlier job waits ahead of mine |
| 12-19 12:35 | same | | estimate moved earlier, to 2026-12-21 06:21; gpu04 changed hands overnight |

## 2026-12-20

| Time | Command | Why | Result |
|---|---|---|---|
| 20:04 | check | | **canary 289249 ran and failed**: started 17:03:42 on gpu04 (V100-PCIE-32GB, driver 575.57.08, torch 2.14.1+cu126 sees it), exit 1 at 17:20:26, before the notebook's first cell: `RuntimeError: Kernel didn't respond in 60 seconds`. `runs/canary-iu/` empty. Its queue place is lost (submitted 12-18 18:21, waited 46 h) |
| 20:10 | read the log's times | where did 17 min go? | `conda activate` 3 min (17:03→17:06:50); `import torch` and the curl check ~7 min (`mkdir $OUT` at 17:14); nbconvert's own start plus the 60 s kernel wait ~6 min. The shared disk was slow: the kernel's imports alone took over 60 s, nbconvert's default `startup_timeout` |
| 20:12 | the log's `huggingface.co: HTTP` line was blank; tested curl on the login node | does gpu04 lack internet? | no: my check was broken. The anaconda module puts `anaconda/2024.10/lib` first in `LD_LIBRARY_PATH`; the system curl then fails with error 43 and prints nothing (outside the env: `[000]` on failure, `[200]` to huggingface.co). The model cache is 17 MB: the job would download every model on the GPU node |
| 20:15 | Java | METEOR runs in Java | not on the default PATH; module `openjdk/21.0.3_9-gcc-12.3.0-wnceitb` (its deps gcc-runtime and glibc change no library paths). With it, pycocoevalcap METEOR scores in the `chex` env (0.37 on a test pair) |
| 20:20 | `hpc_run.sbatch`: `--ExecutePreprocessor.startup_timeout=1800`; reachability tested with the env's Python (cache only, `HF_HUB_OFFLINE=1`, if unreachable); loads openjdk; prints the time the notebook starts | fix the failure; METEOR as on Kaggle | next: copy, dry-run, resubmit |
| 20:14 | copied `hpc_run.sbatch`; `bash -n`; notebook md5 same on both sides (6772c734…); `sbatch --test-only` for the canary and for a CPU test on `small` (`--gres=none`) | | both accepted: canary would start 2026-12-21 10:35 on gpu06; a CPU job would start at once |
| 20:16 | `sbatch -J chex-canary-iu -t 06:00:00 --export=ALL,RUN=canary,OUT=runs/canary-iu,IU_DIR=$HOME/data/iu hpc_run.sbatch` | the canary again, fixed | job **290037**, pending (Priority); SLURM's estimate 2026-12-21 11:20 |

## 2026-12-21

| Time | Command | Why | Result |
|---|---|---|---|
| 12:30 | check | | **canary 290037 ran** 10:32-11:48 on gpu06 (V100): features, probe, SFT (0.8 min), teacher (0.3 min), all 17 RL variants (1.0-1.3 min each, 4 steps), scoring with METEOR, tables and the report. **Failed in the last cell**: `ModuleNotFoundError: No module named 'matplotlib'` (the RL-curve figure). Outputs landed in `~/CheXReport/smallrl/runs/canary-iu/`, not `runs/canary-iu/`: OUT was relative and the kernel runs in `smallrl/`. HF cache now 6.0 GB (every model the run loads); quota 91.1 of 200 GB |
| 12:40 | package census in `chex` | what else could be missing? | of the 13 packages the notebook imports, only matplotlib missing; versions recorded for pinning. RadGraph re-downloads only into a missing or empty folder (`radgraph.py` 93): a half-extracted one would break every later run |
| 13:00 | wrote `scripts/hpc_requirements.txt` (22 pins: the canary's versions + matplotlib 3.11.2), `scripts/hpc_check.py` (`pre [--fix]`, `post`), new `hpc_run.sbatch` (absolute OUT, check before the notebook, GPU must work, watchdog, one retry that resumes, requeue 10 min before the time limit), `hpc_setup.sh` (idempotent installer from the pins); notebook: `atomic()` writes for results.json, probe.pt, proj.pt, critic.pt; the report title names the real dataset and GPU | the user: a failsafe for every failure point, so a queue place is not lost again | `./gate.sh` with the `chexrepro` env: lint clean, 67 tests pass (new: a write stopped midway keeps the old file). Two old lint errors fixed on the way (`shrink_remote.py`, `server.py`) |
| 13:32 | moved `smallrl/runs/canary-iu` to `runs/canary-iu`; copied the new scripts and notebook | | 26 entries moved |
| 13:35 | `hpc_check.py pre` (no repair), IU canary settings | does it catch what failed 290037? | FAIL on matplotlib (package and import), every other check ok, exit 1, 139 s |
| 13:38 | `hpc_check.py pre --fix` | does the repair work? | installed matplotlib 3.11.2, numpy untouched (2.4.6); all checks passed, exit 0, 126 s |
| 13:51 | job script on the login node with test notebooks (`NB=`), T1-T4 at once | the retry, no-retry, watchdog and time-limit paths, without a queue | T1 (fails once with `ModuleNotFoundError`): try 2 after `pre --fix` passed; `post` failed it (no results.json, expected), exit 3. T2 (`assert`): not retried, exit 1. T3 (hang, `HANG_MIN=2`): watchdog stopped both tries (13:54:52, 13:57:29), exit 143. T4 (`kill -USR1`): notebook and kernel stopped, "not a SLURM job", exit 0; its watchdog lived on (stopped it by PID): `stop()` now ends it. `pre` took 5 s once the disk had the files cached |
| 13:56 | `hpc_check.py`: image lookups and test decodes 32 at a time | the FORA check spent ~10 min on one-at-a-time lookups | copied with rsync (a renamed new file: safe even for a running script; scp rewrites in place, which breaks a bash script being read) |
| 13:38 | `hpc_check.py pre` on FORA and CheXpert Plus (`MAX_STUDIES=2000`, `DATA=annotation`), then `post` on `runs/canary-iu` | will the H2b canaries find their data? does `post` read a real run? | FORA: train/val/test 2000/1001/2000, images of all 5,001 studies there, 100 decoded, 0 broken, 850 s. CheXpert Plus: 2000/1000/2000, 5,000 studies, 0 missing, 0 broken, 614 s. `post`: 18 of 18 rows, all finite; WARN on every row, repeated 4-grams 31-98 % (looping reports: expected after 64 studies and 4 RL steps) |
| 13:58 | requeue test: job 290696 on `small` (CPU), 10 min limit, signal 4 min before it, `MAX_REQUEUE=1`, a notebook that hangs | does the time-limit path requeue in a real SLURM job? | 14:03:59 signal, notebook stopped, `scontrol requeue`, Restarts=1; SLURM held it 2 min (BeginTime 14:06:21); restarted 14:06:41 on cn03, same job id, log appended |
| 14:01 | T6: a second run on an `OUT` whose `.job` names 290696 (running) | does the one-run-per-folder guard work? | refused before anything ran, exit 1 |
| 14:05 | three `sleep 1080` left by the tests' watchdogs, stopped by PID | | they had kept the SSH session of the test launch open; `hpc_run.sbatch` now ends the watchdog's whole process tree |
| 14:06 | the threaded image check on CheXpert Plus | does it give the same answer? | same: 5,955 images of 5,000 studies, 0 missing, 0 broken; 4 s (the disk cache was warm: not a fair timing) |
| 14:12 | requeue test, second signal (job 290696, restart 1, `MAX_REQUEUE=1`) | does the limit on requeues hold? | 14:12:29 "requeued 1 times already: resubmit with the same OUT to go on"; COMPLETED, exit 0, although unfinished: the script now exits 4 there (SLURM shows FAILED). The requeue had reset SubmitTime to 14:04:20: whether a requeued job keeps its FIFO place is unconfirmed |
| 14:14 | T7: `USR1` during a hanging notebook, login node, the fixed script | exit 4? anything left behind? | exit 4; no kernel, notebook or `sleep` left; the SSH session returned at once |
| 17:36 | status | | no job of mine; all 5 working GPUs allocated (gpu03 down); quota 91.6 of 200 GB |
| 17:40 | the user: submit the FORA and CheXpert Plus canaries (ROADMAP H2b), the recommended way | | plan: both in **one** job, one after the other (one wait in the queue, not two; still one GPU job at a time): `hpc_run.sbatch` with `DATASETS="fora chexpert_plus"` runs itself once per CSV with `OUT=<OUT>-<d>`, and passes the time-limit signal on |
| 17:41 | W1, login node: `DATASETS="fora chexpert_plus"`, a notebook that fails at once, `TRIES=1` | does it run both, one after the other? | FORA: `pre --fix` passed in 282 s (850 s before the 32-at-a-time image check; disk cache cold), notebook exit 1, not retried; then CheXpert Plus by itself: `pre` 44 s, exit 1; nothing left behind |
| 17:45 | Kaggle: `kernels status` for session 3 and MedGemma (second account); session 3's results downloaded to `runs/kaggle-full-part3/` | how did seed 0 end? (before H3) | both COMPLETE. Session 3 (10.2 h) did the 5 variants left, so seed 0 has all 17 across 3 sessions. Its rows still write few distinct reports (2-15 for 590 test studies); CheXbert example F1 0.54-0.56 (most-common floor 0.54); RadGraph 0.35-0.37 for privileged, vcrl, abnormal (floors 0.26-0.28) |
| 17:50 | W2, login node: `DATASETS="fora chexpert_plus"`, a hanging notebook, `USR1` to the outer script | does the time-limit signal reach the run, and stop the job before the next dataset? | passed on to the FORA run, which stopped ("not a SLURM job"), exit 4; CheXpert Plus not started; outer exit 4; nothing left behind |
| 17:51 | `hpc_check.py pre --fix` with the real settings, both datasets (`OUT=runs/canary-fora`, `runs/canary-chexpert_plus`) | the check before every submit (FAILSAFE.md) | all passed (7 s, 6 s: disk cache warm); both `OUT` folders empty |
| 17:51 | `RUN=canary MAX_STUDIES=2000 DATASETS="fora chexpert_plus" OUT=$HOME/CheXReport/runs/canary sbatch -J chex-canaries -t 1-12:00:00 hpc_run.sbatch` (my queue empty before) | **H2b: the FORA and CheXpert Plus canaries, one job** | job **290992**, PENDING (Priority), `p100gpu,v100gpu`, limit 36 h (my guess: 5-8 h a dataset on a V100, slower on a P100; past the limit it requeues and resumes); no start estimate yet. Log: `runs/slurm-chex-canaries-290992.out` |
| 17:52 | `squeue --start -u $USER` | when does 290992 start? | SLURM's estimate **2026-12-23 01:43** (from the running jobs' limits; earlier if they end early) |
| 18:45 | `scripts/hpc_watch.sh` (new), in the background on the Mac: `bash scripts/hpc_watch.sh 290992 runs/slurm-chex-canaries-290992.out` | the user: a monitor that reports to me and prompts Claude | checks every 5 min over SSH; exits with the lines when the job starts, is requeued or ends, when a notebook starts or ends, on FAIL, error, watchdog, time-limit or WARN lines, or under 20 GB free; then Claude logs, notifies, acts, restarts it. Tested on job 290696's log (every key line, then nothing repeated). First check 18:45: PENDING, no log yet |
| 23:50 | status: `ssh` to the cluster | the user: status | connection timed out: the Mac has not reached the cluster since 23:01 (the watcher's last check: 290992 still PENDING, no log yet); the watcher keeps trying every 5 min and reads the log from the start when it gets through |
| 23:55 | `squeue --start -j 290992`, `sinfo -R`, `scontrol show res` | the user: is it in the queue? | 290992 PENDING (Priority), start N/A. **No GPU node responds**: gpu01-02 and gpu04-06 "Not responding" since 20:08:04-06 today, with cn16 and cn18-28 (`large`) in the same seconds; gpu03 since 12-08; no reservation (no maintenance announced); `small` and `medium` up; the login node up 399 days. Nothing can start on a GPU until they are back |
| 23:57 | `hpc_watch.sh`: while the job is PENDING it also reports when the set of working GPU nodes changes (`sinfo`; "*" = not responding; no line when `sinfo` fails). Tested with a scratch state: gpu04 -> none reported; the same state silent for 30 s; a state file without the nodes learns them silently. Watcher restarted (old task stopped) | the monitor missed the outage: the job stayed PENDING | watching 290992 again |

## 2026-12-22

| Time | Command | Why | Result |
|---|---|---|---|
| 12:23 | `sacct -j 290992`, `scontrol show node gpu01`-`gpu06`, `sinfo -R`, `ls runs/` | the watcher: 290992 left the queue, FAILED, ExitCode 0:53 | **290992 failed at launch**: started on gpu02 at 12:11:43 and ended the same second (batch step CANCELLED 0:53); no output file, though `runs/` exists, so my script never started. All six GPU nodes rebooted 12:10:30-12:12:47 (the admins, after the 20:08 outage); gpu02's slurmd started 12:11:40, 3 s before the job, so the node took it before it was ready. All idle since; `sinfo -R` lists only cn17. Not resubmitted: I ask the user first. The watcher ended (END); not re-armed |
| 12:58 | `runs/gputest.sbatch`: a 10-min GPU job (conda, `nvidia-smi`, a 4096x4096 matmul in torch, the annotation CSVs) | the user: test before resubmitting | job 293126 started at once on gpu03 (V100 32 GB): torch 2.14.1+cu126, matmul finite, `/iitgn` mounted; COMPLETED in 77 s |
| 13:01 | `hpc_check.py pre --fix` for both datasets, then the same `sbatch` as 290992 | the user: resubmit | pre: all passed (21 s, 12 s); `hpc_run.sbatch` and `hpc_check.py` md5 as in the repo; job **293127** RUNNING on gpu03 within 20 s; the watcher's first report: FORA's notebook started 13:01:53 |
| 13:06 | `hpc_submit.sh` (new: sbatch + a guard job) on stub jobs on `small`: one exits 1 at once, one exits 0 | the user: make the pipeline strong | the failing job's guard logged "ended unknown": cn02's `/tmp` is full, so bash here-strings failed, and `sacct` was still empty seconds after the job ended. The other guard was cancelled by SLURM (DependencyNeverSatisfied) |
| 13:09 | the same test after the fix (`scontrol` first, bash regex, no temp files), `LAUNCH_TRIES=2 RETRY_DELAY=5` | | passed: 293132 failed at launch, its guard submitted 293135, which failed, and that guard stopped ("launch 2 of 2: no more"); gt-ok's guard 293139 CANCELLED. Test folder deleted, no job left |
| 13:12 | copied `hpc_submit.sh`, and `hpc_run.sbatch` (its usage comment only) | | md5 as in the repo; 293127 unaffected (SLURM runs its own copy of the script). From now on I submit with `hpc_submit.sh` |
| 18:59 | looked at 293127: `squeue`, and the rows in FORA's canary `results.json` (read-only) | the ETA in TODO | running 5:58 on gpu03; FORA has 22 rows, its 7th variant (ref_s0) done 18:41 IST (the notebook stamps UTC), ~34 min a variant on the V100: FORA ~2026-12-23 00:30, CheXpert Plus ~12:00 (my guess was 00:00-05:00 for both) |
| 00:30 (12-23) | watcher: FORA `notebook exit 0`, `dataset fora: exit 0`; copied `canary-fora/{results.json,results.csv,report_canary_*.md,rl_curves.png}` to `runs/hpc-canary-fora/`; re-armed the watcher | X40 | FORA 11.4 h, 18 of 18 rows; CheXpert Plus started 00:27 in 293127, ~12:30 |
| 11:37 (12-23) | watcher: 293127 FAILED, ExitCode 3; grep of the job log and `nbconvert.err`; copied `canary-chexpert_plus/{results.json,results.csv,report_canary_20261223-0606.md,rl_curves.png}` to `runs/hpc-canary-chexpert_plus/` | X40 | notebook exit 0 at 11:36 after 11.1 h; post check: 17 of 18 rows, `abnormal_s0` skipped by the notebook's time budget ("time budget reached"), not a crash. GPU free. Watcher not re-armed: no job left |
| 15:37 (12-23) | md5 of notebook, sbatch, check, submit = repo; `RUN=canary DATA=annotation ANNOTATION=~/data/annotations/chexpert_plus.csv IMAGE_ROOT=~/data OUT=runs/canary-chexpert_plus MAX_STUDIES=2000 VARIANTS=abnormal SEEDS=0`: `hpc_check.py pre --fix`, then `hpc_submit.sh chex-cp-abnormal 02:00:00` | the user: finish the CheXpert Plus canary (X40) | pre: all passed (28 s), "same settings: the run resumes"; job **296452**; watcher armed |
| 15:55 (12-23) | rsync notebook 5f8e45e (atomic mv; md5 = repo); `hpc_check.py pre --fix` twice; `RUN=full DATA=iu IU_DIR=~/data/iu CLEAN_XXXX=1|0 OUT=runs/iu-clean1|0 VARIANTS=dapo,sum,findings,abnormal SEEDS=0 HOURS=20 hpc_submit.sh chex-iu-clean1|0 1-00:00:00`; `scontrol update Partition=p100gpu` for both | X45: does cleaning IU-Xray's XXXX sentences lift SFT and RL | pre: passed (Java WARN on the login node only); jobs **296457**, **296459** (guards 296458, 296460) pending, QOSMaxGRESPerUser: one GPU per user. SBATCH_PARTITION did not override the script's `-p`, hence scontrol |
| 15:58 (12-23) | notebook with MAX_EVAL (md5 = repo); `hpc_check.py pre --fix`; a full image check of the 33,001 studies; `RUN=full DATA=annotation ANNOTATION=~/data/annotations/fora.csv IMAGE_ROOT=~/data OUT=runs/fora-30k MAX_STUDIES=30000 MAX_EVAL=2000 SFT_EPOCHS=4 VARIANTS=dapo,sum,value_sentence,rft,abnormal,findings,sft_more SEEDS=0 HOURS=44 hpc_submit.sh chex-fora-30k 2-00:00:00` | X46 | pre passed; 34,823 images, 0 missing; job **296462** (guard 296463) pending behind 296457 and 296459 |
| 16:00 (12-23) | rsync + mv `hpc_check.py` (every image looked up, MAX_EVAL caps, a resume refused when a new setting is on); `hpc_check.py pre` (no --fix) on X46's settings, and on canary-chexpert_plus with CLEAN_XXXX=1 | the pre check sampled 2000 studies past 10,000; a new key was skipped in the resume comparison | X46: 34,823 images of 33,001 studies, 0 missing, 5 s; the resume test FAILs as it should ("CLEAN_XXXX (new setting) -> 1"). Read-only: no folder changed |
| 16:20 (12-23) | watcher: 296452 `job exit 0`, post check 18 of 18; copied `canary-chexpert_plus/results.{json,csv}` to `runs/hpc-canary-chexpert_plus/` | X40 | abnormal_s0 done (micro-14 0.333); CheXpert Plus canary complete. 296457 (X45, CLEAN_XXXX=1) started on gpu01 (P100) |
