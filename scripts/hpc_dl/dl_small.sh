#!/bin/bash
# Small downloads only: metadata, reports, labels, reasoning traces (~2 GB). No images.
set -uo pipefail
H() { printf 'Authorization: Bearer %s' "$(cat ~/.secrets/redivis_token)"; }
API=https://redivis.com/api/v1
log() { echo "$(date +%H:%M:%S) $*"; }

# file_id -> out path; checks the byte count against Redivis's listing
rawfile() {  # $1 file_id  $2 out  $3 expected size
  curl -sf -L --retry 3 -H @<(H) "$API/rawFiles/$1" -o "$2" || { log "FAIL download $2"; return 1; }
  local got; got=$(stat -c %s "$2")
  [ "$got" = "$3" ] && log "ok $2 ($got bytes)" || log "FAIL size $2: got $got want $3"
}
# every file listed in a file-index table
table_files() {  # $1 table ref  $2 out dir
  mkdir -p "$2"
  curl -sf -H @<(H) "$API/tables/$1/rows?format=jsonl" | ~/.conda/envs/chex/bin/python -c '
import sys, json
for l in sys.stdin:
    r = json.loads(l); print(r["file_id"], r["file_name"], r["size"])' |
  while read -r id name size; do rawfile "$id" "$2/$name" "$size"; done
}

log "== ReXGradient-160K metadata"
cd ~/data/rexgradient && ~/.conda/envs/chex/bin/python -c '
from huggingface_hub import snapshot_download
snapshot_download("rajpurkarlab/ReXGradient-160K", repo_type="dataset", local_dir=".", allow_patterns=["metadata/*", "LICENSE", "README.md"])
print("rex metadata done")' && du -sh ~/data/rexgradient/metadata

log "== CheXpert Plus reports table"
mkdir -p ~/data/chexpert_plus && cd ~/data/chexpert_plus
curl -sf -H @<(H) "$API/tables/aimi.chexpert_plus:5yyj.df_chexpert_plus_240401/rows?format=csv" -o df_chexpert_plus_240401.csv \
  && log "ok reports csv: $(wc -l < df_chexpert_plus_240401.csv) lines (want 223463)" || log "FAIL reports csv"

log "== CheXpert Plus labels"
table_files aimi.chexpert_plus:5yyj.chexpert_labels ~/data/chexpert_plus/labels

log "== CheXthought"
table_files aimi.chexthought:ds7j.files ~/data/chexthought

du -sh ~/data/*
log "ALL DONE"
