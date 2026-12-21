# IITGN HPC: plan

How I use the IITGN cluster for v2. What runs when, with hours and ETA: [ROADMAP.md](ROADMAP.md). Every step taken:
[LOG.md](LOG.md). Cluster facts (partitions, limits, modules): top of LOG.md.

## 1. Rules

- **The repo stays on my Mac.** It is the main copy: git, `docs/`, Kaggle pushes. The cluster has no backup (its
  banner says so), so nothing lives only there.
- **The cluster gets a copy of only what a run needs**: `smallrl/` (the notebook), `reproduce/`, `data/`, about 0.5 MB,
  in `~/CheXReport/` there. I never edit code on the cluster, so the two copies cannot disagree.
- **One GPU at a time** (helpdesk, 2026-12-16): one job in the queue, `-p v100gpu,p100gpu` so it takes whichever
  frees first. Nothing runs on the login node but checks and installs.
- **Every step goes in LOG.md** before the next one: time, command, why, result. Every run also gets its X## entry
  in `docs/EXPERIMENTS.md` and its report in `docs/reports/`, like the Kaggle runs.
- **Kaggle keeps seed 0** (session 3, ending ~2026-12-17 05:00). The cluster takes seeds 1 and 2 onward.

## 2. Copying

Mac → cluster, again after every code change (rsync copies only what changed):

```bash
rsync -av --delete smallrl reproduce data sumitjha@10.0.138.33:CheXReport/
```

Cluster → Mac, when a run finishes (results into the repo, then committed):

```bash
rsync -av sumitjha@10.0.138.33:CheXReport/runs/<run>/ runs_hpc/<run>/
```

## 3. Setup (once)

`scripts/hpc_setup.sh` does it all from nothing, or repairs: each step skips what is already right; the packages
and their versions are in `scripts/hpc_requirements.txt` (2026-12-21).

| # | Step | Status |
| --- | --- | --- |
| 1 | SSH key login from my Mac | done 2026-12-16 |
| 2 | Conda env `chex`, Python 3.11 (`module load anaconda/2024.10`) | done 2026-12-16 21:44 (3.11.18) |
| 3 | PyTorch in `chex`, a CUDA 12.6 build (PyTorch's 12.8 builds dropped the P100 and V100, 2.14.1+cu126 lists sm_60 and sm_70, checked 2026-12-16), plus the notebook's pins (its own install runs only on Kaggle/Colab), `jupyter`, `nbconvert`, `kaggle`; by `scripts/hpc_setup.sh` | done 2026-12-16 22:04 (torch 2.14.1+cu126; `~/setup_logs/pip_freeze.txt`) |
| 4 | Kaggle token to `~/.kaggle/` on the cluster, mode 600 | done 2026-12-16 21:41 |
| 5 | Copy the code (§2) | done 2026-12-16 21:41 |
| 6 | IU X-Ray: `kaggle datasets download raddar/chest-xrays-indiana-university` into `~/data/iu/`; same script | done 2026-12-16 22:21 (7472 files, 14 GB) |

The notebook's own `pip install` of its pins runs only on Kaggle or Colab, so step 3 installs them here. It downloads
its models from Hugging Face, which works from the cluster.

## 4. A run

The job is `scripts/hpc_run.sbatch`; before submitting, `hpc_check.py pre --fix` with the run's settings on the
login node. Every failure point and its guard: `docs/hpc/FAILSAFE.md` (2026-12-21). The template below is the core of it.

The notebook takes every setting from the environment (`KEY=value` overrides `CFG`), so the job script only sets them
and executes the notebook:

```bash
#!/bin/bash
#SBATCH -J chex-<run>
#SBATCH -p v100gpu,p100gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 3-00:00:00
#SBATCH -o runs/<run>/slurm_%j.out
module load anaconda/2024.10 && eval "$(conda shell.bash hook)" && conda activate chex
module load openjdk/21.0.3_9-gcc-12.3.0-wnceitb   # METEOR runs in Java
nvidia-smi; python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
cd ~/CheXReport
export IU_DIR=~/data/iu OUT=runs/<run> RUN=<canary|full> SEEDS=<...> PRECISION=fp16
jupyter nbconvert --to notebook --execute smallrl/chexreport_v2.ipynb --output-dir runs/<run> \
  --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.startup_timeout=1800
```

- Precision **fp16 only**: the P100 and V100 have no bfloat16.
- The kernel can need minutes to start on the slow shared disk: `startup_timeout=1800` (job 289249 failed at the 60 s default).
- A stopped job resumes: the notebook skips every row already in `results.json`, so I resubmit with the same `OUT`.
- `-t 3-00:00:00` (3 days) is under both limits (P100 5 days, V100 7) and leaves room for a slow P100.

## 5. Image data: download in parts, shrink, keep only the shrunk copy

Decided 2026-12-17 (talk with Claude; the log has each step in `LOG.md`).

- **Why in parts:** my account may use **200 GB** of the shared 50 TB `/iitgn` disk (`lfs quota -u $USER /iitgn`).
  The originals are ~1.4 TB, so they never sit there whole. Extra space: ISTF lists ₹50 per 250 GB a month, paid
  in advance (search snippet, unconfirmed; ask anantasupport@iitgn.ac.in or Yogesh sir about lab space first).
- **How:** `scripts/hpc_dl/shrink_remote.py` reads each zip straight from Hugging Face or Redivis in 16 MB byte ranges
  (both answer HTTP 206), shrinks every image in memory to **1024 px longest side, grey JPEG quality 90**, and writes
  only the JPEG under the zip's own paths (`PNG/train/patientX/studyY/view1_frontal.jpg` matches CheXpert's CSV).
  No original touches the disk, so a 156 GB CheXpert zip needs no room. Resumable; one SLURM CPU job (`small`;
  compute nodes reach both sites, job 288972).
- **FORA images are JPEG-LS (`.jls`, 16-bit):** decoded with `imagecodecs` and the per-image display window from
  `metadata/batchNN_metadata.csv`, as FORA's README does.
- **Why 1024 px q90:** measured on 200 IU images (2026-12-17): 1024 q95 178 KB, **1024 q90 113 KB**, 768 q95 101 KB,
  518 q95 48 KB a picture. The model reads 518 px; 1024 leaves room to try bigger inputs. q95 would not fit (+55 GB).
- **Training reads the shrunk copy from disk**, as many epochs as needed; nothing is downloaded again.
- **Order and licence gate:**
  1. FORA (CC BY-NC-SA 4.0): go.
  2. CheXpert Plus (Stanford AIMI DUA): go; read in ranges, so the 156 GB zips need no room.
  3. ReXGradient-160K: **held.** LICENSE §5: "only use and download that portion of the Data that is necessary
     for use in YOUR research project; downloading of the entire ReXGradient-160K Data Repository or portions beyond
     what is needed ... is strictly prohibited." All PNGs sit in one split tar (`deid_png.part00-09`, 156 GB), so
     even one split means reading every part. Splits: train 140,000 studies / 238,968 images; val 10,000 / 17,007;
     public test 10,000 / 17,029 (README). Question drafted 2026-12-18 for the dataset contact in its README,
     xiaoman_zhang@hms.harvard.edu (subject must contain "ReXGradient-160K"), CC Yogesh sir: (1) all ten parts for
     train + public test? (2) if not, public test only, and how to get just those images? Keep the written reply
     (privately, not in this public repo). Licence reports go to MAIDA_Support@hms.harvard.edu (§9).
- **Originals (optional):** my 2 TB drive can hold the full-size originals as an archive (~35 h at home speed);
  check each licence allows a personal copy; keep the drive encrypted.

### What we keep (fits the paper, stays inside the licences)

- **FORA: every image** (302,772). Every one of its 286,561 studies has a Findings section (checked 2026-12-17).
- **CheXpert Plus: only studies with a Findings section**: 59,441 of 223,462 images (27%), all their views.
  The paper writes Findings, and method E7 uses frontal and lateral views together, so laterals stay.
  Generating Findings only is the usual setup in report-generation papers. `--keep ~/setup_logs/cxp_keep.txt`.
- **ReXGradient: held** for the §5 answer (all 160k studies have Findings, so no cut helps there).
- **Not in any public place:** the shrunk copies stay on the cluster. Never upload them to a public Kaggle or HF
  dataset (CheXpert DUA, FORA CC BY-NC-SA, ReX licence). Cite each dataset as its card asks.

### Storage budget on my account (200 GB), checked 2026-12-17

Measured: `lfs quota` 34.3 GB used; `du`: data 25.1 GB (iu 14.2, chexlocalize 3.9, xraydar 2.8, rexvqa 1.6, rest 2.7),
`.conda` 8.2 GB (env 7.5, package cache 0.47), `.cache` 1.45 GB (pip cache 1.4).
Shrunk size per image measured on 40 each (1024 px, q90): FORA 127 KB, CheXpert Plus 163 KB.

| What | Images | GB |
|---|---|---|
| Used now | | 34.3 |
| FORA, all | 302,772 | ~39 |
| CheXpert Plus, Findings studies | 59,441 | ~10 |
| Model weights (HF cache) | | ~6 |
| Checkpoints: LoRA adapters (r=16) + `proj.pt`, one per SFT, teacher and RL variant (`save_writer`) | | <1 per run |
| **RAD-DINO feature cache** (`features_<DATA>_p12.npy`, fp16, 2 views × 144 tokens × 768 = 442 KB a study) | | see below |
| **Images + weights + checkpoints, without ReX** | | **~94 of 200** (87 used on 2026-12-18) |
| ReXGradient at 1024 px, if its licence allows | 273,004 | ~41 |

Correction (2026-12-18): the earlier "~40 GB of checkpoints" was wrong. The notebook trains LoRA adapters and saves
only them (`get_peft_model` + `save_pretrained`), tens of MB each; checked in the notebook, not yet on disk.

**The feature cache is the real space risk**: 442 KB a study, written to the run's `OUT`.

| Cache for | Studies | GB |
|---|---|---|
| IU-Xray | 2,955 | 1.3 |
| CheXpert Plus, Findings studies | 48,148 | 21.3 |
| FORA, all | 286,561 | **~127: does not fit with the images** |
| FORA, 100k studies | 100,000 | ~44 |

So: cap the studies a run caches (train cap, val ~1k, test a fixed set) and delete a dataset's cache when its runs
are done. The GPU nodes report no local scratch disk (`sinfo` TMP_DISK 0) but have 191-192 GB of RAM each, so a
capped cache could also live in `/dev/shm` for one job (size of `/dev/shm` not checked).

### Data checks (2026-12-18, cluster, pandas + PIL)

| | FORA | CheXpert Plus (Findings studies) |
|---|---|---|
| Images / studies | 302,772 / 286,561 | 59,441 / 48,148 |
| Images per study | 1: 270,829; 2: 15,402; 3+: 330 | 1: 37,519; 2: 9,965; 3: 664 |
| Official splits (studies) | train 257,596, val 28,965; **no test** | train 48,086, valid 62; **no test** |
| Patients in more than one split | 0 of 193,667 | 0 of 27,361 |
| Findings words, median / 95th pct | 60 / 84 | 54 / 132 |
| 1,000 random images: missing / 150 decoded: bad | 0 / 0, all 1024 px, greyscale | 0 / 0, all 1024 px, greyscale |

Test sets to decide (step 5): FORA's val (28,965) can be its test, with my own val cut from train by patient.
CheXpert Plus's valid has only 62 studies with Findings: too small; test and val cut from train by patient.

Can be freed if needed (not done; ask first): pip cache 1.4 GB (`pip cache purge`), conda package cache 0.47 GB
(`conda clean -a`), IU shrunk to 1024 px PNG with the same names (~10 GB; cluster runs then differ slightly from
Kaggle's), and chexlocalize 3.9 GB / rexvqa 1.6 GB / xraydar 2.8 GB if the paper does not use them.

### Jobs (submitted 2026-12-17 17:13)

| Job | Script | Reads | Writes | Log |
|---|---|---|---|---|
| 288975 | `scripts/hpc_dl/shrink_fora.sbatch` | 392 HF zips, ~1.8 TB | `~/data/fora_1024/` | `~/setup_logs/dl_shrink_fora.log` |
| 288976 | `scripts/hpc_dl/shrink_cxp.sbatch` | 5 Redivis zips, only kept images | `~/data/chexpert_plus_1024/` | `~/setup_logs/dl_shrink_cxp.log` |

- Run on compute nodes (`small`, 8 cores, 16 GB, 2 d 23 h): the Mac can disconnect or sleep.
- A dropped download retries for ~40 min (15 tries, waits up to 5 min). A failed zip is retried in the next round. Finished images are
  skipped; `<out>/.done/<zip>.ok` marks a finished zip.
- 15 min before the time limit (`--signal=B:USR1@900`) or at the end with zips left, the job resubmits itself
  (at most 4 times). Check: `squeue -u $USER`, `tail ~/setup_logs/dl_shrink_*.log`.
- Each finished zip prints `ok <zip>`; the whole set ends in `ALL DONE` or `FAIL`.

### Training input: annotation CSVs (the loader)

`scripts/make_annotations.py` (run on the cluster, a `small` CPU job) writes `~/data/annotations/{fora,chexpert_plus}.csv`
and a `.json` summary beside each: `uid, split, report, images, patient`, the format the notebook already reads with
`DATA=annotation` (no notebook change). Rules: Findings only (as IU); views as the IU loader picks them (a frontal
first, then a lateral, else another view); splits by whole patients, seed 0: FORA test = patients of its official
val up to >= 2,000 studies (the rest of its val is `holdout`, ignored), val = train patients up to >= 1,000;
CheXpert Plus test = its 62 official valid studies + train patients up to >= 2,000, val likewise; rows shuffled so
`MAX_STUDIES=N` takes a random N. The script asserts: no patient in two splits, no official val in our train/val,
1-2 images a study, 500 random images exist; and it counts report tokens (Qwen3), since `MAX_NEW=96` caps both the
training target and the generation. **The CSVs hold report text: cluster only, never the repo.**

Made 2026-12-18 (X37): FORA 256,595 / 1,001 / 2,000 studies (train / val / test; 26,965 held out), CheXpert Plus
45,148 / 1,000 / 2,000. Reports longer than `MAX_NEW` = 96 tokens: FORA 26%, CheXpert Plus 39%; so these runs need
`MAX_NEW` about 160 (FORA) and 224-256 (CheXpert Plus). CheXpert Plus images whose own report differs from their
study's first report are left out (1,801).

A canary on one of them (one `OUT` per dataset: the cache is named `features_annotation_p12.npy` for both):

```bash
sbatch -J chex-canary-fora -t 08:00:00 --export=ALL,RUN=canary,MAX_STUDIES=2000,DATA=annotation,\
ANNOTATION=$HOME/data/annotations/fora.csv,IMAGE_ROOT=$HOME/data,OUT=runs/canary-fora hpc_run.sbatch
```

## 6. Open

- Queue wait: unknown. My first test job waited behind others ("Priority") and I cancelled it.
- V100 and P100 speed against a T4: not measured; the canary measures it (ROADMAP §1).
- The GPU nodes' driver version: not seen yet; the canary's first line prints it.
