#!/bin/bash
# Small Hugging Face sets, no big images: ReXVQA (all), X-Raydar multimodal (all), FORA text only.
set -uo pipefail
log() { echo "$(date +%H:%M:%S) $*"; }
PY=~/.conda/envs/chex/bin/python
EXP=~/setup_logs/expected.tsv   # name<TAB>bytes, read by the Mac monitor

# expected sizes from the Hub, so the monitor can show %
$PY - >> "$EXP" <<'EOF'
from huggingface_hub import HfApi
import fnmatch
api = HfApi()
jobs = {"rexvqa": ("rajpurkarlab/ReXVQA", ["*"]),
        "xraydar": ("dnamodel/xraydar-multimodal", ["*"]),
        "fora": ("Forithmus/FORA", ["reports/*", "labels/*", "metadata/*", "splits.csv", "README.md"])}
for name, (repo, pats) in jobs.items():
    s = api.dataset_info(repo, files_metadata=True).siblings
    print(f"{name}\t{sum(x.size or 0 for x in s if any(fnmatch.fnmatch(x.rfilename, p) for p in pats))}")
EOF

get() {  # $1 name  $2 repo  $3.. patterns
  local name=$1 repo=$2; shift 2
  log "== $name ($repo)"
  mkdir -p ~/data/$name
  $PY -c '
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], repo_type="dataset", local_dir=sys.argv[2], allow_patterns=sys.argv[3:], max_workers=8)
' "$repo" ~/data/$name "$@" && log "ok $name: $(du -sh ~/data/$name | cut -f1)" || log "FAIL $name"
}

get rexvqa  rajpurkarlab/ReXVQA '*'
get xraydar dnamodel/xraydar-multimodal '*'
get fora    Forithmus/FORA 'reports/*' 'labels/*' 'metadata/*' 'splits.csv' 'README.md'
log "ALL DONE"
