#!/bin/bash
# Full-size originals to the WD drive (on the Mac, not the cluster): CheXpert Plus (all 5 PNG zips, 720 GB),
# its reports and labels, IU X-Ray, CheXlocalize, CheXmultimodal, RadGraph, CheXthought, ReXVQA, Xraydar.
# Not FORA (1.8 TB, does not fit) and not ReXGradient images (licence §5).
# Resumable: finished files are skipped, broken ones continue where they stopped. Network failsafe: each file waits out
# an outage of up to 3 h, then the whole script reruns itself up to 5 rounds.
# Usage: nohup caffeinate -is scripts/wd_download.sh >> /Volumes/sumitjha/download.log 2>&1 &
# Watch: python3 scripts/wd_monitor.py -> http://localhost:8767 (shows scripts/wd_check.py results too)
set -uo pipefail
D=/Volumes/sumitjha
API=https://redivis.com/api/v1
RV=$(cat ~/.secrets/redivis_token) KG=$(cat ~/.kaggle/access_token)
ROUND=${ROUND:-0}
CONN=${CONN:-1}  # connections per zip: each extra one makes exFAT zero-fill gaps (measured: 8 -> 7 MB/s in, 20 MB/s written; 1 per zip, 2 zips -> ~20 MB/s in = written)
ZP=${ZP:-3}  # zips at once (asked for all three remaining)
P=2   # downloads at once (asked for 2); small Redivis files are latency-bound (~3 s each), so a rerun of them is slow
log() { echo "$(date '+%m-%d %H:%M:%S') $*"; }
[ -d "$D" ] || { log "FAIL: $D not mounted"; exit 1; }
bad=0

wait_net() {  # blocks until Redivis answers; gives up after 3 h (a 45 min outage is covered 4 times over)
  local t0=$SECONDS said=
  until curl -sf -o /dev/null --max-time 20 -H "Authorization: Bearer $RV" "$API/datasets/aimi.chexpert_plus:5yyj"; do
    [ -z "$said" ] && { log "network down, waiting"; said=1; }
    [ $((SECONDS - t0)) -gt 10800 ] && { log "network down for 3 h"; return 1; }
    sleep 30
  done
  [ -n "$said" ] && log "network back after $(( (SECONDS - t0) / 60 )) min"
  return 0
}

get() {  # $1 url  $2 out  $3 expected bytes  $4 token; resumes, waits out outages, gives up after 12 tries without progress
  local url=$1 f=$2 want=$3 tok=$4 have before try=0 slow=0
  have=$(stat -f %z "$f" 2>/dev/null || echo 0)
  [ "$have" = "$want" ] && { log "have $f"; return 0; }
  [ "$have" -gt "$want" ] && rm -f "$f"  # bigger than Redivis says: corrupt, start over
  mkdir -p "$(dirname "$f")"
  while [ $try -lt 12 ]; do
    before=$(stat -f %z "$f" 2>/dev/null || echo 0)
    # under 1 MB/s for 60 s: drop the connection and reopen it at the same byte; a fresh one is usually fast again
    curl -sfL -C - --retry 5 --retry-all-errors --speed-limit 1000000 --speed-time 60 \
      -H "Authorization: Bearer $tok" "$url" -o "$f" && break
    have=$(stat -f %z "$f" 2>/dev/null || echo 0)
    [ "$have" = "$want" ] && break
    if [ "$have" -gt "$before" ]; then  # it moved, so only slow: reconnect at once, not a failed try
      slow=$((slow+1)); [ $((slow % 10)) -eq 1 ] && log "slow, reconnected ($slow times) $f ($have bytes)"
      continue
    fi
    try=$((try+1)); log "retry $try $f ($have bytes so far)"
    wait_net || break; sleep 10
  done
  have=$(stat -f %z "$f" 2>/dev/null || echo 0)
  if [ "$have" = "$want" ]; then log "ok $f ($have bytes)"; else log "FAIL $f: $have of $want bytes"; return 1; fi
}

rv_table() {  # every file of a Redivis file-index table, $P at a time
  local list=/tmp/wd_list.$$ fails=/tmp/wd_fails.$$ id size name
  wait_net && curl -sf -H "Authorization: Bearer $RV" "$API/tables/$1/rows?format=jsonl" |
    python3 -c 'import sys,json; [print(r["file_id"], r["size"], r["file_name"], sep="\t") for r in map(json.loads, sys.stdin)]' > $list \
    && [ -s $list ] || { log "FAIL listing $1"; bad=$((bad+1)); return; }
  log "$1: $(wc -l < $list | tr -d ' ') files"
  mkdir -p $D/.lists; awk -F'\t' -v d="${2#$D/}" '{print $2 "\t" d "/" $3}' $list > "$D/.lists/$(echo "$1" | tr ':/' '__').tsv"
  : > $fails
  local pids=() alive p
  while IFS=$'\t' read -r id size name; do  # tabs: 1,170 CheXlocalize names have spaces
    [ "$(stat -f %z "$2/$name" 2>/dev/null)" = "$size" ] && continue  # have it: no job, no wait
    { get "$API/rawFiles/$id" "$2/$name" "$size" "$RV" || echo x >> $fails; } &
    pids+=($!)
    while :; do  # at most $P at once; /bin/bash 3.2 has no wait -n and its `jobs` is empty in a pipe
      alive=(); for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive+=("$p"); done
      pids=("${alive[@]+"${alive[@]}"}"); [ "${#pids[@]}" -lt "$P" ] && break; sleep 0.3
    done
  done < $list
  for p in "${pids[@]+"${pids[@]}"}"; do wait "$p"; done
  [ -s $fails ] && { log "$1: $(wc -l < $fails | tr -d ' ') files failed"; bad=$((bad+1)); }
  rm -f $list $fails
}

rv_csv() {  # $1 table ref  $2 out file; .part until complete, so a cut-off csv is never taken as done
  [ -s "$2" ] && { log "have $2"; return; }
  mkdir -p "$(dirname "$2")"
  wait_net && curl -sf -H "Authorization: Bearer $RV" "$API/tables/$1/rows?format=csv" -o "$2.part" && mv "$2.part" "$2" \
    && log "ok $2 ($(wc -l < "$2") lines)" || { log "FAIL $2"; bad=$((bad+1)); }
}

hf_get() {  # $1 repo  $2 out dir
  wait_net && ~/.local/bin/hf download "$1" --repo-type dataset --local-dir "$2" > /dev/null && log "ok $1 ($(du -sh "$2" | cut -f1))" \
    || { log "FAIL $1"; return 1; }
}

CHECK="$(dirname "$0")/wd_check.py"
( while sleep 900; do python3 "$CHECK" > /dev/null 2>&1; done ) & CHKPID=$!   # inconsistency check every 15 min
trap 'kill $CHKPID 2>/dev/null' EXIT

C=$D/chexpert_plus
mkdir -p $D/.lists
cat > $D/.lists/zips.tsv <<'EOF'
155699119457	chexpert_plus/png_chexpert_plus_chunk_0.zip
155699656670	chexpert_plus/png_chexpert_plus_chunk_1.zip
155700992293	chexpert_plus/png_chexpert_plus_chunk_2.zip
155700998783	chexpert_plus/png_chexpert_plus_chunk_3.zip
97353226496	chexpert_plus/png_chexpert_plus_chunk_4.zip
14134513955	iu/chest-xrays-indiana-university.zip
EOF

log "== 1. small datasets first ($P files at a time)"
side() { n=0
  hf_get rajpurkarlab/ReXVQA $D/rexvqa || n=1
  hf_get dnamodel/xraydar-multimodal $D/xraydar || n=$((n+1))
  get https://www.kaggle.com/api/v1/datasets/download/raddar/chest-xrays-indiana-university $D/iu/chest-xrays-indiana-university.zip 14134513955 "$KG" || n=$((n+1))
  return $n; }
rv_csv aimi.chexpert_plus:5yyj.df_chexpert_plus_240401 $C/df_chexpert_plus_240401.csv
rv_table aimi.chexpert_plus:5yyj.chexpert_labels $C/labels
rv_table aimi.chexthought:ds7j.files $D/chexthought
rv_table aimi.chexmultimodal:76zc.chexmultimodal $D/chexmultimodal/images
rv_csv aimi.chexmultimodal:76zc.new_indications $D/chexmultimodal/new_indications.csv
rv_table aimi.radgraph_chexpert_results:0te8.radgraph $D/radgraph_chexpert
rv_table aimi.chexlocalize:efx9.chexlocalize $D/chexlocalize
side; z=$?; [ $z -ne 0 ] && bad=$((bad+z))
log "== small datasets finished ($bad failed)"
python3 "$CHECK" > /dev/null 2>&1; log "check: $(head -1 $D/check.txt 2>/dev/null)"

log "== 2. CheXpert Plus PNG zips (720 GB): $ZP at a time, $CONN connection(s) each (aria2c)"
# measured 2026-12-17: one curl connection 11 MB/s; 2 files x 8 connections 26.4 MB/s = the home line's top (~25-28)
zip_done() { [ "$(stat -f %z "$1" 2>/dev/null)" = "$2" ] && [ ! -e "$1.aria2" ]; }

zip_one() {  # $1 file id  $2 name  $3 bytes. aria2c in 12-min rounds: Redivis's Google link expires after 15 min
  # (X-Goog-Expires=900), and aria2 keeps reusing an expired link (400 errors), so each round asks for a fresh one.
  # The .aria2 control file makes each round continue at the same byte.
  # inorder: pieces from the front, so writes stay near the end of the file (exFAT has no sparse files; a piece
  # written 100 GB in would make the drive zero-fill everything before it).
  local f=$C/$2 before stuck=0
  zip_done "$f" "$3" && { log "have $f"; return 0; }
  log "start $f"
  while ! zip_done "$f" "$3"; do
    wait_net || return 1
    before=$(stat -f %z "$f" 2>/dev/null || echo 0)
    aria2c "$API/rawFiles/$1" -o "$2" -d "$C" --stop=720 -x $CONN -s $CONN -k 32M --stream-piece-selector=inorder \
      --file-allocation=none -c --max-tries=0 --retry-wait=10 --connect-timeout=30 --timeout=60 --disk-cache=128M \
      --auto-file-renaming=false --summary-interval=0 --console-log-level=error --download-result=hide \
      --header="Authorization: Bearer $RV" 2>&1 | grep -v '^$' | sed -u "s/^/$(date '+%m-%d') aria2 $2: /"
    if [ "$(stat -f %z "$f" 2>/dev/null || echo 0)" -gt "$before" ]; then stuck=0
    else stuck=$((stuck+1)); log "no progress on $f (round $stuck of 12)"; [ $stuck -ge 12 ] && return 1; sleep 30; fi
  done
  log "ok $f ($3 bytes)"
}

pids=()
while read -r id name size; do  # a queue: at most $ZP zips at once
  zip_one "$id" "$name" "$size" & pids+=($!)
  while :; do
    alive=(); for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive+=("$p"); done
    pids=("${alive[@]+"${alive[@]}"}"); [ "${#pids[@]}" -lt "$ZP" ] && break; sleep 5
  done
done <<'EOF'
wsd7-dfmfh1htc.6iFHhK3khkSh1aIOkefnQw png_chexpert_plus_chunk_0.zip 155699119457
wsd7-dfmfh1htc.nqfhiG5m28sEfo9kDuqc_A png_chexpert_plus_chunk_1.zip 155699656670
wsd7-dfmfh1htc.YqqQ3nfiIU0Ju8oYzJdwPQ png_chexpert_plus_chunk_4.zip 97353226496
wsd7-dfmfh1htc.pT5vmLasVc8A4aWanyw_Gg png_chexpert_plus_chunk_2.zip 155700992293
wsd7-dfmfh1htc.rydOGoqVW3UPS_vKHY8wcA png_chexpert_plus_chunk_3.zip 155700998783
EOF
for p in "${pids[@]+"${pids[@]}"}"; do wait "$p"; done
while read -r size rel; do  # done = right size and no aria2 control file left
  f=$D/$rel
  zip_done "$f" "$size" || { log "FAIL $f: not complete"; bad=$((bad+1)); }
done < <(grep chexpert_plus $D/.lists/zips.tsv)
python3 "$CHECK" > /dev/null 2>&1; log "check: $(head -1 $D/check.txt 2>/dev/null)"
df -h "$D" | tail -1
[ "$bad" -eq 0 ] && { log "ALL DONE"; exit 0; }
if [ "$ROUND" -lt 5 ] && [ -d "$D" ]; then  # failsafe: whole script again (skips finished files) once the network is back
  log "$bad items failed; round $((ROUND + 1)) of 5 starts when the network is up"
  wait_net; ROUND=$((ROUND + 1)) exec "$0"
fi
log "FAIL: $bad items still failed after 5 rounds; rerun scripts/wd_download.sh to retry them"
