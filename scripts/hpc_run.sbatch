#!/bin/bash
#SBATCH -J chex
#SBATCH -p v100gpu,p100gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 3-00:00:00
#SBATCH -o /iitgn/homedirs/sumitjha/CheXReport/runs/slurm-%x-%j.out
# One notebook run on one GPU (docs/hpc/PLAN.md §4). The notebook takes its settings from the environment
# (KEY=value overrides CFG), so this only checks the node and executes it. From ~/CheXReport on the cluster:
#   sbatch -J chex-canary-iu -t 06:00:00 --export=ALL,RUN=canary,OUT=runs/canary-iu,IU_DIR=$HOME/data/iu hpc_run.sbatch
# Refuses to start with less than MIN_FREE_GB (default 20) free in my 200 GB quota: a run must not fill it halfway.
module load anaconda/2024.10 && eval "$(conda shell.bash hook)" && conda activate chex || exit 1
module load openjdk/21.0.3_9-gcc-12.3.0-wnceitb   # METEOR runs in Java; without it the notebook records METEOR_error
cd ~/CheXReport || exit 1
: "${RUN:?set RUN}" "${OUT:?set OUT}"
echo "$(date '+%F %T') job $SLURM_JOB_ID on $(hostname): RUN=$RUN OUT=$OUT"

read -r used limit < <(lfs quota -u "$USER" /iitgn | awk 'NR == 3 {gsub(/\*/, ""); print $2, $3}')
free_gb=$(( (limit - used) / 1048576 ))
echo "quota: $(( used / 1048576 )) GB used, $free_gb GB free"
[ "$free_gb" -ge "${MIN_FREE_GB:-20}" ] || { echo "FAIL: $free_gb GB free, need ${MIN_FREE_GB:-20}"; exit 1; }

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
python -c "import torch; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
# Python, not curl: the anaconda module puts its lib/ first in LD_LIBRARY_PATH and the system curl then fails (error 43)
if python -c "import urllib.request as u; u.urlopen('https://huggingface.co', timeout=20)"; then echo "huggingface.co: reachable"
else echo "huggingface.co: NOT reachable, models from the cache only"; export HF_HUB_OFFLINE=1; fi

export PRECISION=${PRECISION:-fp16}   # the P100 and V100 have no bfloat16
mkdir -p "$OUT"
echo "$(date '+%F %T') notebook starts"
# startup_timeout: on the slow shared disk the kernel needed over 60 s (the default) to start (job 289249)
jupyter nbconvert --to notebook --execute smallrl/chexreport_v2.ipynb --output-dir "$OUT" \
  --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.startup_timeout=1800
rc=$?
echo "$(date '+%F %T') notebook exit $rc"
exit $rc
