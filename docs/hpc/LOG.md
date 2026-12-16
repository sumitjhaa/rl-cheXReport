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
