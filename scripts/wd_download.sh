#!/bin/bash
# Full-size originals to the WD drive (on the Mac, not the cluster): CheXpert Plus (all 5 PNG zips, 720 GB),
# its reports and labels, IU X-Ray, CheXlocalize, CheXmultimodal, RadGraph, CheXthought, ReXVQA, Xraydar.
# Not FORA (1.8 TB, does not fit) and not ReXGradient images (licence §5).
# Resumable: rerun the same command; finished files are skipped, broken ones continue where they stopped.
# Usage: caffeinate -is nohup scripts/wd_download.sh > /Volumes/sumitjha/download.log 2>&1 &
set -uo pipefail
D=/Volumes/sumitjha
API=https://redivis.com/api/v1
RV=$(cat ~/.secrets/redivis_token) KG=$(cat ~/.kaggle/access_token)
log() { echo "$(date '+%m-%d %H:%M:%S') $*"; }
[ -d "$D" ] || { log "FAIL: $D not mounted"; exit 1; }
bad=0

get() {  # $1 url  $2 out  $3 expected bytes (or "")  $4 token; resumes, retries for ~1 h
  local url=$1 f=$2 want=$3 tok=$4 have
  have=$(stat -f %z "$f" 2>/dev/null || echo 0)
  [ -n "$want" ] && [ "$have" = "$want" ] && { log "have $f"; return 0; }
  mkdir -p "$(dirname "$f")"
  for try in $(seq 1 30); do
    curl -sfL -C - --retry 5 --retry-all-errors --speed-limit 10000 --speed-time 120 \
      -H "Authorization: Bearer $tok" "$url" -o "$f" && break
    log "retry $try $f ($(stat -f %z "$f" 2>/dev/null) bytes so far)"; sleep 120
  done
  have=$(stat -f %z "$f" 2>/dev/null || echo 0)
  if [ -z "$want" ] || [ "$have" = "$want" ]; then log "ok $f ($have bytes)"; else log "FAIL $f: $have of $want bytes"; return 1; fi
}
export -f get log; export API RV

rv_table() {  # every file of a Redivis file-index table  $1 table ref  $2 out dir
  curl -sf -H "Authorization: Bearer $RV" "$API/tables/$1/rows?format=jsonl" |
    python3 -c 'import sys,json; [print(r["file_id"], r["size"], r["file_name"]) for r in map(json.loads, sys.stdin)]' > /tmp/wd_list.$$ \
    || { log "FAIL listing $1"; bad=$((bad+1)); return; }
  log "$1: $(wc -l < /tmp/wd_list.$$) files"
  # 8 at a time: Redivis spends ~3 s starting each file. shortcut: file names must have no spaces (true for these tables)
  xargs -P 8 -n 3 bash -c 'get "$API/rawFiles/$0" "'"$2"'/$2" "$1" "$RV"' < /tmp/wd_list.$$ || bad=$((bad+1))
  rm -f /tmp/wd_list.$$
}

rv_csv() {  # $1 table ref  $2 out file
  [ -s "$2" ] && { log "have $2"; return; }
  mkdir -p "$(dirname "$2")"
  curl -sf -H "Authorization: Bearer $RV" "$API/tables/$1/rows?format=csv" -o "$2" && log "ok $2 ($(wc -l < "$2") lines)" \
    || { log "FAIL $2"; bad=$((bad+1)); }
}

hf_get() {  # $1 repo  $2 out dir
  ~/.local/bin/hf download "$1" --repo-type dataset --local-dir "$2" > /dev/null && log "ok $1 ($(du -sh "$2" | cut -f1))" \
    || { log "FAIL $1"; bad=$((bad+1)); }
}

log "== small datasets first"
C=$D/chexpert_plus
rv_csv aimi.chexpert_plus:5yyj.df_chexpert_plus_240401 $C/df_chexpert_plus_240401.csv
rv_table aimi.chexpert_plus:5yyj.chexpert_labels $C/labels
rv_table aimi.chexthought:ds7j.files $D/chexthought
rv_table aimi.chexmultimodal:76zc.chexmultimodal $D/chexmultimodal/images
rv_csv aimi.chexmultimodal:76zc.new_indications $D/chexmultimodal/new_indications.csv
rv_table aimi.radgraph_chexpert_results:0te8.radgraph $D/radgraph_chexpert
rv_table aimi.chexlocalize:efx9.chexlocalize $D/chexlocalize
hf_get rajpurkarlab/ReXVQA $D/rexvqa
hf_get dnamodel/xraydar-multimodal $D/xraydar
get https://www.kaggle.com/api/v1/datasets/download/raddar/chest-xrays-indiana-university $D/iu/chest-xrays-indiana-university.zip 14134513955 "$KG" || bad=$((bad+1))

log "== CheXpert Plus PNG zips (720 GB), all 5 at once: one connection gets ~11 MB/s, four ~26 MB/s (measured 2026-12-17)"
pids=()
while read -r id name size; do get "$API/rawFiles/$id" "$C/$name" "$size" "$RV" & pids+=($!); done <<'EOF'
wsd7-dfmfh1htc.6iFHhK3khkSh1aIOkefnQw png_chexpert_plus_chunk_0.zip 155699119457
wsd7-dfmfh1htc.nqfhiG5m28sEfo9kDuqc_A png_chexpert_plus_chunk_1.zip 155699656670
wsd7-dfmfh1htc.pT5vmLasVc8A4aWanyw_Gg png_chexpert_plus_chunk_2.zip 155700992293
wsd7-dfmfh1htc.rydOGoqVW3UPS_vKHY8wcA png_chexpert_plus_chunk_3.zip 155700998783
wsd7-dfmfh1htc.YqqQ3nfiIU0Ju8oYzJdwPQ png_chexpert_plus_chunk_4.zip 97353226496
EOF
for p in "${pids[@]}"; do wait "$p" || bad=$((bad+1)); done

df -h "$D" | tail -1
[ "$bad" -eq 0 ] && log "ALL DONE" || log "FAIL: $bad items failed; rerun the same command to retry them"
