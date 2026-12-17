#!/bin/bash
# Download every file of one Redivis file-index table, N at a time (Redivis takes ~3 s per file, so parallel).
# Skips files already complete; writes to .part and keeps it only if the byte count matches Redivis's listing.
# Usage (on the cluster): dl_redivis.sh <table ref> <out dir> [parallel=8]
#   e.g. dl_redivis.sh aimi.chexlocalize:efx9.chexlocalize ~/data/chexlocalize 8
set -uo pipefail
TABLE=$1; OUT=$2; P=${3:-8}
export API=https://redivis.com/api/v1 OUT TOKF=~/.secrets/redivis_token
log() { echo "$(date +%H:%M:%S) $*"; }

one() {  # one line: id<TAB>size<TAB>name
  IFS=$'\t' read -r id size name <<< "$1"
  local f="$OUT/$name"
  [ -f "$f" ] && [ "$(stat -c %s "$f")" = "$size" ] && { echo "$(date +%H:%M:%S) have $name"; return 0; }
  mkdir -p "$(dirname "$f")"
  if curl -sf -L --retry 3 -H @<(printf 'Authorization: Bearer %s' "$(cat "$TOKF")") "$API/rawFiles/$id" -o "$f.part" \
     && [ "$(stat -c %s "$f.part")" = "$size" ]; then
    mv "$f.part" "$f"; echo "$(date +%H:%M:%S) ok $name"
  else
    rm -f "$f.part"; echo "$(date +%H:%M:%S) error $name"
  fi
}
export -f one

log "== $TABLE -> $OUT ($P at a time)"
LIST=$(mktemp)
curl -sf -H @<(printf 'Authorization: Bearer %s' "$(cat "$TOKF")") "$API/tables/$TABLE/rows?format=jsonl" |
  ~/.conda/envs/chex/bin/python -c '
import sys, json
for l in sys.stdin:
    r = json.loads(l); print("\t".join(str(r[k]) for k in ("file_id", "size", "file_name")))' > "$LIST"
N=$(wc -l < "$LIST"); log "$N files listed"
[ "$N" -gt 0 ] || { log "FAIL: no files listed (token? table name?)"; exit 1; }
xargs -a "$LIST" -d '\n' -P "$P" -I{} bash -c 'one "$1"' _ {} | tee "$LIST.out"   # live in the log
ok=$(grep -cE ' (ok|have) ' "$LIST.out"); bad=$(grep -c ' error ' "$LIST.out")
rm -f "$LIST" "$LIST.out"
[ "$bad" -eq 0 ] && log "ALL DONE: $ok files" || log "FAIL: $bad files failed, $ok fine; rerun the same command to retry them"
