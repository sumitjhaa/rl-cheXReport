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

## 5. Open

- Queue wait: unknown. My first test job waited behind others ("Priority") and I cancelled it.
- V100 and P100 speed against a T4: not measured; the canary measures it (ROADMAP §1).
- The GPU nodes' driver version: not seen yet; the canary's first line prints it.
