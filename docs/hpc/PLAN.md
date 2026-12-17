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
nvidia-smi; python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
cd ~/CheXReport
export IU_DIR=~/data/iu OUT=runs/<run> RUN=<canary|full> SEEDS=<...> PRECISION=fp16
jupyter nbconvert --to notebook --execute smallrl/chexreport_v2.ipynb --output-dir runs/<run> \
  --ExecutePreprocessor.timeout=-1
```

- Precision **fp16 only**: the P100 and V100 have no bfloat16.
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
  3. ReXGradient-160K: **held.** LICENSE §5: download only what is needed, never the entire repository.
     Waits for an answer from the dataset team or Yogesh sir.
- **Originals (optional):** my 2 TB drive can hold the full-size originals as an archive (~35 h at home speed);
  check each licence allows a personal copy; keep the drive encrypted.

### Storage budget on my account (200 GB)

Measured 2026-12-17 on 40 shrunk images each (1024 px, q90): FORA 127 KB, CheXpert Plus 163 KB; IU 113 KB.

| What | Images | Size on my account |
|---|---|---|
| Used now: text data 21 GB, conda env, code | | 33 GB |
| FORA, 1024 px q90 | 302,772 | ~39 GB |
| CheXpert Plus, 1024 px q90 | 223,228 | ~37 GB |
| ReXGradient, 1024 px q90 (held; not measured, between the two above) | 273,004 | ~40 GB |
| Model weights (rad-dino, Qwen3 0.6B and 1.7B, SmolLM 135M and 360M) | | ~6 GB |
| Checkpoints, last and best (full 1.7B with optimiser ~20 GB each; unconfirmed) | | ~40 GB |
| **FORA + CheXpert Plus** | | **~155 GB of 200** |
| **All three at 1024 px** | | **~195 GB: too tight** |
| All three, ReX at 768 px (~0.57 of the size) | | ~178 GB |

Choice for ReX waits for its licence answer.

## 6. Open

- Queue wait: unknown. My first test job waited behind others ("Priority") and I cancelled it.
- V100 and P100 speed against a T4: not measured; the canary measures it (ROADMAP §1).
- The GPU nodes' driver version: not seen yet; the canary's first line prints it.
