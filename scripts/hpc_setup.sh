#!/bin/bash
# One-time setup on the IITGN login node (docs/hpc/PLAN.md §3, steps 3 and 6). Run with nohup; log in ~/setup_logs/.
set -u
PY=~/.conda/envs/chex/bin/python
say() { echo "$(date '+%F %H:%M') $*"; }

say "waiting for conda create"
while pgrep -u "$USER" -f "conda create" >/dev/null; do sleep 20; done
[ -x "$PY" ] || { say "FAIL: no $PY (conda create did not finish)"; exit 1; }
say "env ready: $($PY --version 2>&1)"

say "step 3a: torch (CUDA 12.6 build)"
$PY -m pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu126 || { say "FAIL: torch"; exit 1; }
# P100 = sm_60, V100 = sm_70; the build must list both, or it cannot run on these GPUs
$PY -c "import torch; a=torch.cuda.get_arch_list(); print('torch', torch.__version__, 'cuda', torch.version.cuda, a); assert 'sm_60' in a and 'sm_70' in a, 'no sm_60/sm_70'" \
  || { say "FAIL: this torch build lacks the P100/V100"; exit 1; }

say "step 3b: the notebook's pins (its own install runs only on Kaggle/Colab) + jupyter + kaggle"
$PY -m pip install -q "transformers==4.57.6" "peft==0.18.1" "huggingface_hub<1.0" "f1chexbert==0.0.2" \
  "radgraph==0.1.18" pycocoevalcap jupyter nbconvert ipykernel kaggle || { say "FAIL: pins"; exit 1; }
$PY -m pip freeze > ~/setup_logs/pip_freeze.txt

say "step 6: IU X-Ray into ~/data/iu"
mkdir -p ~/data/iu
~/.conda/envs/chex/bin/kaggle datasets download raddar/chest-xrays-indiana-university -p ~/data/iu --unzip \
  || { say "FAIL: kaggle download"; exit 1; }
say "iu: $(find ~/data/iu -type f | wc -l) files, $(du -sh --apparent-size ~/data/iu | cut -f1); $(find ~/data/iu -name indiana_reports.csv)"
say "ALL DONE"
