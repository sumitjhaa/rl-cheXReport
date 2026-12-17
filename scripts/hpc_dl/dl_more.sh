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
csv_table() {  # $1 table ref  $2 out file
  curl -sf -H @<(H) "$API/tables/$1/rows?format=csv" -o "$2" && log "ok $2 ($(wc -l < "$2") lines)" || log "FAIL $2"
}
log "== CheXmultimodal (324 studies, X-ray + clinical history)"
table_files aimi.chexmultimodal:76zc.chexmultimodal ~/data/chexmultimodal/images
csv_table aimi.chexmultimodal:76zc.new_indications ~/data/chexmultimodal/new_indications.csv
log "== RadGraph: CheXpert Results"
table_files aimi.radgraph_chexpert_results:0te8.radgraph ~/data/radgraph_chexpert
log "== CheXlocalize (2,349 files, 3.9 GB)"
table_files aimi.chexlocalize:efx9.chexlocalize ~/data/chexlocalize
du -sh ~/data/*
log "ALL DONE"
