#!/bin/bash
# Setup on the IITGN login node, from nothing or over an existing env (docs/hpc/PLAN.md §3). Each step skips what is
# already right, so this is also the repair script. From ~/CheXReport, log in ~/setup_logs/:
#   nohup bash hpc_setup.sh > ~/setup_logs/setup.log 2>&1 &
set -u
cd "$(dirname "$0")" || exit 1
PY=~/.conda/envs/chex/bin/python
say() { echo "$(date '+%F %H:%M') $*"; }
module load anaconda/2024.10 && eval "$(conda shell.bash hook)" || { say "FAIL: no anaconda module"; exit 1; }

say "step 1: the conda env chex"
while pgrep -u "$USER" -f "conda create" >/dev/null; do sleep 20; done   # one started by hand: let it finish
[ -x "$PY" ] || conda create -y -q -n chex python=3.11 || { say "FAIL: conda create"; exit 1; }
say "env ready: $($PY --version 2>&1)"

say "step 2: every package at its pin (hpc_requirements.txt; pip leaves the ones already right)"
$PY -m pip install -q -r hpc_requirements.txt || { say "FAIL: pip"; exit 1; }
# P100 = sm_60, V100 = sm_70; the build must list both, or it cannot run on these GPUs
$PY -c "import torch; a=torch.cuda.get_arch_list(); print('torch', torch.__version__, 'cuda', torch.version.cuda, a); assert 'sm_60' in a and 'sm_70' in a, 'no sm_60/sm_70'" \
  || { say "FAIL: this torch build lacks the P100/V100"; exit 1; }
$PY -m pip freeze > ~/setup_logs/pip_freeze.txt

say "step 3: IU X-Ray into ~/data/iu"
if [ -z "$(find ~/data/iu -name indiana_reports.csv 2>/dev/null)" ]; then
  mkdir -p ~/data/iu
  ~/.conda/envs/chex/bin/kaggle datasets download raddar/chest-xrays-indiana-university -p ~/data/iu --unzip \
    || { say "FAIL: kaggle download"; exit 1; }
fi
say "iu: $(find ~/data/iu -type f | wc -l) files, $(du -sh --apparent-size ~/data/iu | cut -f1)"

say "step 4: models, scorer caches, Java, data and space for an IU run (hpc_check.py pre --fix)"
module load openjdk/21.0.3_9-gcc-12.3.0-wnceitb
RUN=canary IU_DIR=$HOME/data/iu OUT=$PWD/runs/setup-check $PY hpc_check.py pre --fix || { say "FAIL: hpc_check (above)"; exit 1; }
say "ALL DONE"
