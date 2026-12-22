#!/bin/bash
# Submits hpc_run.sbatch with a guard: a 1-core job on `small` that runs only if the job fails (afternotok). A job
# that failed at launch, within 5 s, so before hpc_run.sbatch could run (job 290992: a GPU node that had just
# rebooted took it and failed it in 0 s), is submitted again RETRY_DELAY (300) s later with a new guard, LAUNCH_TRIES (3)
# launches in all. A job that started and then failed is left for me. runs/hpc_guard.log says what each guard did.
# From ~/CheXReport on the cluster, after hpc_check.py pre --fix, with the same settings (sbatch passes them on):
#   RUN=canary MAX_STUDIES=2000 DATASETS="fora chexpert_plus" OUT=$PWD/runs/canary bash hpc_submit.sh chex-canaries 1-12:00:00
# To stop a run, cancel its guard too: scancel -n chex-canaries,chex-canaries-guard
set -u
cd "${REPO:-$HOME/CheXReport}" || exit 1
name=${1:?job name} limit=${2:?time limit} try=${3:-1} failed=${4:-}
say() { echo "$(date '+%F %T') $name: $*" | tee -a runs/hpc_guard.log; }
if [ -n "$failed" ]; then   # the guard of launch $try: job $failed did not end well
  # The controller keeps an ended job a few minutes, sacct catches up later (empty seconds after, 2026-12-22). No
  # here-strings: bash writes them to /tmp, and cn02's /tmp was full (the guard test, 2026-12-22).
  c=$(scontrol show job "$failed" 2>/dev/null)
  if [[ $c =~ JobState=([A-Z_]+) ]]; then
    st=${BASH_REMATCH[1]}
    [[ $c =~ RunTime=(([0-9]+)-)?([0-9]+):([0-9]+):([0-9]+) ]] &&
      secs=$(( ${BASH_REMATCH[2]:-0} * 86400 + 10#${BASH_REMATCH[3]} * 3600 + 10#${BASH_REMATCH[4]} * 60 + 10#${BASH_REMATCH[5]} ))
  else
    read -r st secs < <(sacct -j "$failed" -X -n -P -o State,ElapsedRaw 2>/dev/null | head -1 | tr '|' ' ')
  fi
  [ "${st:-}" = FAILED ] || { say "job $failed ended ${st:-unknown}: nothing to do"; exit 0; }
  [ -n "${secs:-}" ] && [ "$secs" -le 5 ] || { say "job $failed FAILED after ${secs:-?} s, so it ran: left for me"; exit 0; }
  [ "$try" -lt "${LAUNCH_TRIES:-3}" ] || { say "job $failed failed at launch $try of ${LAUNCH_TRIES:-3}: no more"; exit 0; }
  try=$((try + 1)) begin=--begin=now+${RETRY_DELAY:-300}   # seconds; a node that just booted gets time
fi
unset $(compgen -e | grep -E '^(SLURM|SBATCH)_' | grep -v '^SLURM_CONF$')   # the guard's own job settings stay out
id=$(sbatch --parsable ${begin:-} -J "$name" -t "$limit" hpc_run.sbatch) || { say "sbatch failed"; exit 1; }
say "job $id submitted, launch $try${failed:+ (job $failed failed at launch)}"
sbatch --parsable -p small -c 1 --mem=1G -t 00:05:00 -J "$name-guard" -o "runs/slurm-%x-%j.out" \
  --dependency=afternotok:"$id" --kill-on-invalid-dep=yes --wrap "bash hpc_submit.sh $name $limit $try $id" > /dev/null \
  || say "no guard for job $id"
echo "$id"
