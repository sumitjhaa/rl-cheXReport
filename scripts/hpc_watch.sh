#!/bin/bash
# Watches one SLURM job on the IITGN cluster from this Mac, and exits with a short report as soon as there is
# something to act on: the job starts, is requeued or leaves the queue; a notebook starts or ends; a FAIL, error,
# watchdog, time-limit or WARN line reaches its log; free quota drops under 20 GB; while the job waits, a GPU node
# goes down or comes back (nothing starts while none works). A state change says why the job waits (a hold, too);
# the END report adds what hpc_submit.sh's guard logged about the job. Silent otherwise. Off campus the
# cluster is unreachable: it keeps trying, and catches up on the log when it can. Run it in the background, and again
# after each report: its state file remembers what was reported. The last report starts with "END".
#   bash scripts/hpc_watch.sh 290992 runs/slurm-chex-canaries-290992.out   # FETCH=0: do not copy the results each report
J=${1:?job id}; LOG=${2:?the job log, relative to ~/CheXReport on the cluster}
EVERY=${EVERY:-300}; HOST=${HOST:-sumitjha@10.0.138.33}
STATE=${STATE:-$(cd "$(dirname "$0")/.." && pwd)/runs/hpc_watch/$J.state}
PAT='\(restart [0-9]+\) on|notebook (starts|exit)|dataset|job exit|^FAIL|FAILED|not retried|watchdog|time limit|requeue|Traceback|[Ee]rror|ERROR|CUDA|Killed|out of memory|^WARN'
mkdir -p "$(dirname "$STATE")"
seen=0; last=""; low=""; ups=""
[ -f "$STATE" ] && . "$STATE"
while true; do
  out=$(ssh -o BatchMode=yes -o ConnectTimeout=15 -o ControlPath=none "$HOST" \
        "J=$J LOG='$LOG' FROM=$((seen + 1)) PAT='$PAT' bash -s" 2>/dev/null <<'REMOTE'
cd ~/CheXReport || exit 1
s=$(squeue -h -j "$J" -o '%T %R' 2>/dev/null); echo "STATE ${s:-GONE}"   # %R: the nodes, or why it waits (a hold)
grep -F "job $J " runs/hpc_guard.log 2>/dev/null | tail -2 | sed 's/^/GUARD /'   # hpc_submit.sh's guard on this job
echo "CTRL $(scontrol show job "$J" 2>/dev/null | grep -oE 'JobState=\S+|ExitCode=\S+|Restarts=\S+' | tr '\n' ' ')"
n=$(wc -l < "$LOG" 2>/dev/null || echo 0); echo "LINES $n"
lfs quota -u "$USER" /iitgn 2>/dev/null | awk 'NR==3{printf "FREE %.0f\n", ($3-$2)/1048576}'
# GPU nodes that can take a job ("*": not responding); no line when sinfo fails, so a SLURM hiccup is not "none"
g=$(sinfo -p v100gpu,p100gpu -N -h -o '%N %T' 2>/dev/null) && { u=$(sort -u <<<"$g" | grep -vE 'down|drain|fail|\*' | cut -d' ' -f1 | paste -sd' ' -); echo "GPUS ${u:-none}"; }
[ "$n" -ge "$FROM" ] && sed -n "${FROM},${n}p" "$LOG" | sed 's/\x1b\[[0-9;]*m//g' | grep -E "$PAT" | cut -c1-180 | sed 's/^/LOG /'
exit 0
REMOTE
  )
  n=$(sed -n 's/^LINES //p' <<<"$out")
  [ -n "$n" ] || { sleep "$EVERY"; continue; }      # unreachable, or a partial answer: try again later
  state=$(sed -n 's/^STATE //p' <<<"$out"); ctrl=$(sed -n 's/^CTRL //p' <<<"$out")
  free=$(sed -n 's/^FREE //p' <<<"$out"); logs=$(sed -n 's/^LOG //p' <<<"$out")
  st=${state%% *}; restarts=$(grep -oE 'Restarts=[0-9]+' <<<"$ctrl" | cut -d= -f2)
  key="$st/${restarts:-0}"; ev=""
  [ -n "$last" ] && [ "$key" != "$last" ] && ev+="job $J: ${last%/*} -> $state${restarts:+, restarts $restarts}"$'\n'
  [ -n "$logs" ] && ev+="$(head -30 <<<"$logs")"$'\n'
  [ "$(wc -l <<<"$logs")" -gt 30 ] && ev+="(+$(( $(wc -l <<<"$logs") - 30 )) more lines in $LOG)"$'\n'
  if [ -n "$free" ] && [ "$free" -lt 20 ] && [ -z "$low" ]; then ev+="quota: only $free GB free"$'\n'; low=1; fi
  gpus=$(sed -n 's/^GPUS //p' <<<"$out")
  [ "$st" = PENDING ] && [ -n "$ups" ] && [ -n "$gpus" ] && [ "$gpus" != "$ups" ] && ev+="GPU nodes working: $ups -> $gpus"$'\n'
  ups=${gpus:-$ups}
  printf 'seen=%s\nlast=%q\nlow=%s\nups=%q\n' "$n" "$key" "$low" "$ups" > "$STATE"
  seen=$n
  guard=$(sed -n 's/^GUARD /guard: /p' <<<"$out")   # it may log a few seconds after the job ends: runs/hpc_guard.log
  # every report brings the run's light files to this Mac (runs/hpc-<OUT>/, runs/hpc-logs/): rows saved so far, too
  fetch() { FETCH=${FETCH:-1}; [ "$FETCH" = 1 ] && bash "$(dirname "$0")/fetch_results.sh" hpc "$LOG" 2>&1 | tail -4; }
  if [ "$st" = GONE ]; then printf 'END %s job %s left the queue: %s\n%s%s' "$(date '+%F %T')" "$J" "${ctrl:-gone}" "$ev" "${guard:+$guard$'\n'}"; fetch; exit 0; fi
  [ -n "$ev" ] && { printf '%s job %s (%s):\n%s' "$(date '+%F %T')" "$J" "$state" "$ev"; fetch; exit 0; }
  last=$key
  sleep "$EVERY"
done
