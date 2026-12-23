#!/bin/bash
# Copy a run's light files to this Mac, so every run can be compared later (results, tables, reports, curves, the
# executed notebook, logs). Model weights, feature caches and probe checkpoints stay where they are (GBs).
#   bash scripts/fetch_results.sh hpc <job log, relative to ~/CheXReport>     # every OUT= the log names -> runs/hpc-<OUT name>/
#   bash scripts/fetch_results.sh kaggle <owner/slug>                         # -> runs/kaggle-<slug>/ (KAGGLE_API_TOKEN set; DIR= another folder)
# Safe to run again and again: it only brings files up to date. The hpc and Kaggle watchers call it on every report.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); HOST=${HOST:-sumitjha@10.0.138.33}
LIGHT='results\.(json|csv)$|external.*\.json$|_reports\.json$|status\.json$|report_.*\.md$|rl_curves\.(png|pdf)$|chexreport_v2\.ipynb$|nbconvert\.err$|\.log$|/tables/'

case "${1:?hpc or kaggle}" in
hpc)
  LOG=${2:?job log}
  outs=$(ssh -o BatchMode=yes -o ConnectTimeout=15 "$HOST" "cd ~/CheXReport && grep -ohE 'OUT=[^ ]+' '$LOG' 2>/dev/null | sort -u | cut -d= -f2") || exit 1
  mkdir -p "$ROOT/runs/hpc-logs"
  rsync -aq -e "ssh -o BatchMode=yes -o ConnectTimeout=15" "$HOST:CheXReport/$LOG" "$HOST:CheXReport/runs/hpc_guard.log" "$ROOT/runs/hpc-logs/" || true
  # setup, download and shrink logs, pip freeze (~5 MB; rsync sends only what changed)
  rsync -aq -e "ssh -o BatchMode=yes -o ConnectTimeout=15" "$HOST:setup_logs/" "$ROOT/runs/hpc-setup-logs/" || true
  for o in $outs; do
    d="$ROOT/runs/hpc-$(basename "$o")"; mkdir -p "$d"
    # only the light files: the top level and tables/, never rl_*/, sft/, teacher/, features or checkpoints
    rsync -aq -e "ssh -o BatchMode=yes -o ConnectTimeout=15" --include='tables/***' \
      --include='results.json' --include='results.csv' --include='report_*.md' --include='rl_curves.*' \
      --include='chexreport_v2.ipynb' --include='nbconvert.err' --include='external*.json' --include='*_reports.json' --include='status.json' --exclude='*' "$HOST:$o/" "$d/" \
      && echo "fetched $o -> runs/$(basename "$d")"
  done ;;
kaggle)
  K=${2:?owner/slug}; s=${K#*/}; d=${DIR:-"$ROOT/runs/kaggle-${s#chexreport-v2-}"}; mkdir -p "$d"   # DIR=: the same name on both accounts
  KAGGLE=${KAGGLE:-$HOME/.venvs/kaggle/bin/kaggle}
  # Kaggle's pattern is a regex on the output path; the session log comes with every download
  "$KAGGLE" kernels output "$K" -p "$d" -o -q --file-pattern "$LIGHT" >/dev/null 2>&1 \
    && echo "fetched $K -> runs/$(basename "$d") ($(find "$d" -type f | wc -l | tr -d ' ') files)" || { echo "fetch of $K failed"; exit 1; } ;;
*) echo "usage: fetch_results.sh hpc LOG | kaggle owner/slug"; exit 2 ;;
esac
# the ledger of every run on this Mac, rebuilt after each fetch (docs/reports/runs-index.md)
PY=${PY:-$HOME/miniforge3/envs/chexrepro/bin/python}
[ -x "$PY" ] && "$PY" "$ROOT/scripts/runs_index.py" >/dev/null 2>&1 || true
