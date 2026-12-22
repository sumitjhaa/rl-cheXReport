#!/bin/bash
#SBATCH -J chex
#SBATCH -p v100gpu,p100gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 3-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append
#SBATCH -o /iitgn/homedirs/sumitjha/CheXReport/runs/slurm-%x-%j.out
# One notebook run on one GPU (docs/hpc/PLAN.md §4). docs/hpc/FAILSAFE.md lists every guard below and what it
# catches. The notebook takes its settings from the environment (KEY=value overrides CFG). From ~/CheXReport on the
# cluster, check on the login node first, then submit with the same settings:
#   RUN=canary OUT=$PWD/runs/canary-iu IU_DIR=$HOME/data/iu python hpc_check.py pre --fix
#   RUN=canary OUT=$PWD/runs/canary-iu IU_DIR=$HOME/data/iu bash hpc_submit.sh chex-canary-iu 06:00:00   # sbatch + a guard
# Knobs: MIN_FREE_GB (20), TRIES (2), HANG_MIN (180), MAX_REQUEUE (3), NB (the notebook to run).
# Several annotation CSVs one after another in one job (one wait in the queue, not one each): DATASETS="fora
# chexpert_plus" OUT=$PWD/runs/canary runs each with ANNOTATION=~/data/annotations/<d>.csv and OUT=<OUT>-<d>.
if [ -n "${DATASETS:-}" ]; then
  : "${OUT:?set OUT}"
  trap 'limit=1; kill -USR1 "$child" 2>/dev/null' USR1   # the time-limit signal comes to this shell: pass it on
  rc=0
  for d in $DATASETS; do
    [ -n "${limit:-}" ] && break
    DATASETS="" DATA=annotation ANNOTATION=$HOME/data/annotations/$d.csv IMAGE_ROOT=$HOME/data OUT=$OUT-$d bash "$0" &
    child=$!
    wait "$child"; r=$?
    while kill -0 "$child" 2>/dev/null; do wait "$child"; r=$?; done   # a signal ends wait early: wait for the exit
    [ "$r" = 0 ] || rc=$r
    echo "$(date '+%F %T') dataset $d: exit $r"
    [ -n "${limit:-}" ] && break   # stopped at the time limit (requeued, or exit 4): no next dataset now
  done
  echo "$(date '+%F %T') datasets ($DATASETS): exit $rc"; exit $rc
fi
module load anaconda/2024.10 && eval "$(conda shell.bash hook)" && conda activate chex || exit 1
module load openjdk/21.0.3_9-gcc-12.3.0-wnceitb   # METEOR runs in Java; without it the notebook records METEOR_error
cd ~/CheXReport || exit 1
: "${RUN:?set RUN}" "${OUT:?set OUT}"
OUT=$(realpath -m "$OUT"); export OUT   # absolute: the kernel runs in smallrl/, where a relative OUT landed (job 290037)
NB=${NB:-smallrl/chexreport_v2.ipynb}
echo "$(date '+%F %T') job $SLURM_JOB_ID (restart ${SLURM_RESTART_COUNT:-0}) on $(hostname): RUN=$RUN OUT=$OUT"
mkdir -p "$OUT" || exit 1
other=$(cat "$OUT/.job" 2>/dev/null)   # one run per OUT: two would overwrite each other's rows (a resubmit while a requeue waits)
if [ -n "$other" ] && [ "$other" != "${SLURM_JOB_ID:-}" ] && squeue -h -j "$other" -t PD,R,CF,S,CG 2>/dev/null | grep -q .; then
  echo "FAIL: job $other is using $OUT"; exit 1
fi
echo "${SLURM_JOB_ID:-}" > "$OUT/.job"

read -r used limit < <(lfs quota -u "$USER" /iitgn | awk 'NR == 3 {gsub(/\*/, ""); print $2, $3}')
free_gb=$(( (limit - used) / 1048576 ))
echo "quota: $(( used / 1048576 )) GB used, $free_gb GB free"
[ "$free_gb" -ge "${MIN_FREE_GB:-20}" ] || { echo "FAIL: $free_gb GB free, need ${MIN_FREE_GB:-20}"; exit 1; }

# Python, not curl: the anaconda module puts its lib/ first in LD_LIBRARY_PATH and the system curl then fails (error 43)
if python -c "import urllib.request as u; u.urlopen('https://huggingface.co', timeout=20)"; then echo "huggingface.co: reachable"
else echo "huggingface.co: NOT reachable, models from the cache only"; export HF_HUB_OFFLINE=1; fi
python -u hpc_check.py pre --fix || { echo "FAIL: hpc_check.py pre (above); the notebook was not started"; exit 1; }
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then   # a GPU job whose GPU does not work would run the notebook on the CPU for days
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || exit 1
  python -c "import torch; assert torch.cuda.is_available(), 'torch sees no GPU'; c = 'sm_%d%d' % torch.cuda.get_device_capability(0); assert c in torch.cuda.get_arch_list(), c + ' is not in this torch build'; print('torch', torch.__version__, torch.cuda.get_device_name(0), c)" || exit 1
fi

export PRECISION=${PRECISION:-fp16}   # the P100 and V100 have no bfloat16
tree() { local c; for c in $(pgrep -P "$1"); do tree "$c"; done; echo "$1"; }   # a process and all its descendants
stop() {   # the watchdog, the notebook, its kernel and their children; then whatever is still on this job's GPU
  [ -n "${wd:-}" ] && kill $(tree "$wd") 2>/dev/null   # its sleep too, or it lingers up to HANG_MIN*6 s
  [ -n "${nb:-}" ] && kill -TERM $(tree "$nb") 2>/dev/null
  sleep 20
  nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | xargs -r kill -KILL 2>/dev/null
}
on_limit() {   # 10 min before the time limit: requeue under the same job id; the next session resumes
  echo "$(date '+%F %T') time limit in 10 min: stopping the notebook (the rows it saved stay)"
  stop
  if [ -z "${SLURM_JOB_ID:-}" ]; then echo "not a SLURM job: nothing to requeue"
  elif [ "${SLURM_RESTART_COUNT:-0}" -lt "${MAX_REQUEUE:-3}" ]; then echo "requeueing job $SLURM_JOB_ID"; scontrol requeue "$SLURM_JOB_ID" && exit 0
  else echo "requeued ${SLURM_RESTART_COUNT} times already: resubmit with the same OUT to go on"; fi
  exit 4   # unfinished: SLURM shows FAILED, not COMPLETED (job 290696)
}
trap on_limit USR1
watchdog() {   # a hang (a stalled download, Java, the disk): nothing new in OUT and an idle GPU for HANG_MIN minutes
  local h=${HANG_MIN:-180}
  while sleep $(( h * 6 )); do
    [ -n "$(find "$OUT" -mmin -"$h" -print -quit 2>/dev/null)" ] && continue
    [ "$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1)" -gt 0 ] 2>/dev/null && continue
    echo "$(date '+%F %T') watchdog: nothing written to OUT for $h min and the GPU idle: stopping the notebook"
    kill -TERM $(tree "$1") 2>/dev/null
    return
  done
}
# A bug, a failed check or a setting to change (fp16 overflow, out of GPU memory) repeats on a retry: no retry. Anything
# else (a missing package, the network, a hang, a dead kernel) gets a repair and one more try, which resumes.
NO_RETRY="FloatingPointError|AssertionError|OutOfMemoryError|NameError|TypeError|KeyError|AttributeError|IndexError|ValueError|SyntaxError|ZeroDivisionError"
for try in $(seq "${TRIES:-2}"); do
  echo "$(date '+%F %T') notebook starts (try $try of ${TRIES:-2})"
  # startup_timeout: on the slow shared disk the kernel needed over 60 s (the default) to start (job 289249)
  jupyter nbconvert --to notebook --execute "$NB" --output-dir "$OUT" \
    --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.startup_timeout=1800 2> >(tee "$OUT/nbconvert.err" >&2) &
  nb=$!
  watchdog "$nb" & wd=$!
  wait "$nb"; rc=$?
  kill $(tree "$wd") 2>/dev/null
  echo "$(date '+%F %T') notebook exit $rc"
  [ "$rc" = 0 ] && break
  if tail -n 60 "$OUT/nbconvert.err" | sed 's/\x1b\[[0-9;]*m//g' | grep -qE "(^|[^A-Za-z])($NO_RETRY): "; then
    echo "not retried: this error would come back (see above)"; break
  fi
  [ "$try" -lt "${TRIES:-2}" ] || break
  stop
  python -u hpc_check.py pre --fix || break
done
[ "$rc" = 0 ] && { python -u hpc_check.py post || rc=3; }
echo "$(date '+%F %T') job exit $rc"
exit $rc
