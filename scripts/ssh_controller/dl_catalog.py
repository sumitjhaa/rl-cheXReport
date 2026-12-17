"""Run on the cluster: list every file each dataset has upstream, with its size and where it lands locally.

Writes ~/setup_logs/catalog.tsv (dataset, local path under ~/data, bytes, group, source) for the Mac monitor
(dl_monitor.py in this folder; copy this file to ~/CheXReport/ on the cluster). Rerun when a new dataset or download is added.

    ~/.conda/envs/chex/bin/python ~/CheXReport/dl_catalog.py
"""
import json, os, urllib.request
from huggingface_hub import HfApi

OUT = os.path.expanduser("~/setup_logs/catalog.tsv")
API = "https://redivis.com/api/v1"
TOKEN = open(os.path.expanduser("~/.secrets/redivis_token")).read().strip()

HF = {  # dataset dir -> repo; local path = repo path (snapshot_download local_dir)
    "rexgradient": "rajpurkarlab/ReXGradient-160K",
    "fora": "Forithmus/FORA",
    "rexvqa": "rajpurkarlab/ReXVQA",
    "xraydar": "dnamodel/xraydar-multimodal",
}
REDIVIS = [  # (dataset dir, table, local subdir) -- same layout as dl_small.sh / dl_more.sh
    ("chexpert_plus", "aimi.chexpert_plus:5yyj.png_compressed", "png"),
    ("chexpert_plus", "aimi.chexpert_plus:5yyj.chexpert_labels", "labels"),
    ("chexthought", "aimi.chexthought:ds7j.files", ""),
    ("chexmultimodal", "aimi.chexmultimodal:76zc.chexmultimodal", "images"),
    ("chexlocalize", "aimi.chexlocalize:efx9.chexlocalize", ""),
    ("radgraph_chexpert", "aimi.radgraph_chexpert_results:0te8.radgraph", ""),
]
EXPORTS = [  # tabular exports: size unknown upstream (0)
    ("chexpert_plus", "df_chexpert_plus_240401.csv"),
    ("chexmultimodal", "new_indications.csv"),
]


def group(path):
    parts = path.split("/")
    if len(parts) >= 3 and parts[0] == "images":  # images/batch07/...
        return "/".join(parts[:2])
    return parts[0] if len(parts) > 1 else "(top level)"


rows = []
api = HfApi()
for d, repo in HF.items():
    for s in api.dataset_info(repo, files_metadata=True).siblings:
        if s.rfilename.startswith("."):
            continue
        rows.append((d, f"{d}/{s.rfilename}", s.size or 0, group(s.rfilename), "Hugging Face"))
for d, table, sub in REDIVIS:
    req = urllib.request.Request(f"{API}/tables/{table}/rows?format=jsonl", headers={"Authorization": f"Bearer {TOKEN}"})
    for line in urllib.request.urlopen(req, timeout=120).read().decode().splitlines():
        r = json.loads(line)
        rel = f"{sub}/{r['file_name']}" if sub else r["file_name"]
        rows.append((d, f"{d}/{rel}", int(r["size"]), sub or "(top level)", "Redivis"))
for d, name in EXPORTS:
    rows.append((d, f"{d}/{name}", 0, "(top level)", "Redivis export"))

with open(OUT, "w") as f:
    for r in rows:
        f.write("\t".join(map(str, r)) + "\n")
by = {}
for d, _, b, _, _ in rows:
    n, t = by.get(d, (0, 0)); by[d] = (n + 1, t + b)
for d, (n, t) in by.items():
    print(f"{d:20} {n:6} files {t / 1e9:9.2f} GB")
assert len(rows) > 1000, "catalog looks too small"
