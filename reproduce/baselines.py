# %% [markdown]
# # Released baselines on v2's split (E51)
#
# R2Gen (Chen et al., EMNLP 2020, arXiv 2010.16056) and R2GenCMN (Chen et al., ACL-IJCNLP 2021, arXiv 2204.13258), with
# the authors' code and their released IU X-Ray models, write reports for v2's test studies. The v2 notebook then scores
# them as rows `ext_r2gen` and `ext_r2gencmn` (its `EXTERNAL` setting), with the scorers it uses for its own rows.
#
# - **Code:** the authors' repositories, cloned at pinned commits and not modified.
# - **Models:** the IU X-Ray checkpoints linked from their `data/r2gen.md` and `data/r2gencmn.md` (Google Drive).
# - **Data:** their annotation format, built from the Kaggle IU-Xray data and v2's split (`SPLIT_JSON`, the text of
#   `data/iu_r2gen_split.json`). Each study gets its findings section, a frontal view first and a lateral second, as
#   the notebook's `load_iu` picks them. Their tokenizer rebuilds the vocabulary from the training reports. These are
#   the split and text their models were trained on (checked 2026-12-08), so a vocabulary that differs fails at load.
# - **Decoding:** the flags of their `test_iu_xray.sh` (beam 3, at most 60 tokens), run by their own parser, tokenizer,
#   data loader and model. Their scoring is skipped (its METEOR needs Java); only the reports are kept.
# - **Deviation:** they trained with the study's two images in Open-i order; here the frontal view comes first.
# - **Kaggle:** `python scripts/kaggle_push.py script reproduce/baselines.py baselines-r2gen
#   SPLIT_JSON=@data/iu_r2gen_split.json`. Internet must be on (code, checkpoints, torchvision's ImageNet weights).
#   Their checkpoints are read with torch's safe loader only (`weights_only=True`: tensors and plain values, never
#   code). A checkpoint that needs more fails, and `status.json` says so.

# %%
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

SPLIT_JSON = os.environ.get("SPLIT_JSON", "")
OUT = Path(os.environ.get("OUT_DIR") or ("/kaggle/working" if Path("/kaggle/working").exists() else "baselines_out"))
BASELINES = {   # name: repository, commit, Google Drive id of the IU X-Ray model, the flags of their test_iu_xray.sh
    "r2gen": ("https://github.com/zhjohnchan/R2Gen", "e8cd3cfd08acb819311ecb0d68be16d485cbf64c",
              "1fQXpf4vz5t2QYQ89iRXv0U_OVA0MNCtJ",
              "--dataset_name iu_xray --max_seq_length 60 --threshold 3 --batch_size 16 --epochs 100 --step_size 50 "
              "--gamma 0.1 --seed 9223"),
    "r2gencmn": ("https://github.com/zhjohnchan/R2GenCMN", "df4aac9b8875fd1a78ac4a33925739d7f62aa4b3",
                 "1TR7VlnTGYrFose2JvCYB7qrEA0fAq6Rv",
                 "--dataset_name iu_xray --max_seq_length 60 --threshold 3 --epochs 100 --batch_size 16 --lr_ve 1e-4 "
                 "--lr_ed 5e-4 --step_size 10 --gamma 0.8 --num_layers 3 --topk 32 --cmm_size 2048 --cmm_dim 512 "
                 "--seed 7580 --beam_size 3 --log_period 50"),
}
RUNNER = '''"""Their parser, tokenizer, data loader, model and decoding for the IU X-Ray test, as their tester runs them. It
stops before their scoring and writes {study id: report}."""
import json, sys
import numpy as np, torch
flags, dest = json.loads(sys.argv[1]), sys.argv[2]
sys.argv = ["main_test.py", *flags]
import main_test as m
args = m.parse_agrs()
torch.manual_seed(args.seed)
np.random.seed(args.seed)
torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
tok = m.Tokenizer(args)
loader = m.R2DataLoader(args, tok, split="test", shuffle=False)
model = (getattr(m, "R2GenModel", None) or m.BaseCMNModel)(args, tok)
ck = torch.load(args.load, map_location="cpu", weights_only=True)    # tensors and plain values only, never code
model.load_state_dict(ck["state_dict"])
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(dev).eval()
out = {}
with torch.no_grad():
    for ids, images, _, _ in loader:
        o = model(images.to(dev), mode="sample")
        out.update(zip(ids, tok.decode_batch((o[0] if isinstance(o, tuple) else o).cpu().numpy())))
json.dump(out, open(dest, "w"))
print(len(out), "reports; vocabulary", tok.get_vocab_size())
'''


def annotation(root: Path, split: dict) -> dict:
    """Their annotation format for v2's split: the findings, and the views as the notebook's load_iu picks them."""
    import pandas as pd
    rep = pd.read_csv(root / "indiana_reports.csv").set_index("uid")
    proj = pd.read_csv(root / "indiana_projections.csv")
    files, views = {p.name: p for p in root.glob("**/*.png")}, dict(tuple(proj.groupby("uid")))
    ann = {}
    for name in ("train", "val", "test"):
        ann[name] = []
        for uid in split[name]:
            g, text = views.get(uid), rep["findings"].get(uid)
            if g is None or not isinstance(text, str) or not text.strip():
                raise ValueError(f"split study {uid} has no projections or no findings")
            pick = lambda kind: [files[f] for f in g[g.projection == kind].filename if f in files]  # noqa: E731
            fr, la, anyv = pick("Frontal"), pick("Lateral"), [files[f] for f in g.filename if f in files]
            if not anyv:
                raise ValueError(f"split study {uid}: no image file found")
            first = (fr or la or anyv)[0]
            second = next((q for q in la + fr + anyv if q != first), first)
            ann[name].append({"id": str(uid), "report": " ".join(text.split()), "split": name,
                              "image_path": [str(first), str(second)]})     # absolute: their image_dir is "/"
    return ann


def checkpoint(download: Path) -> Path:
    """The .pth file: the download itself, or the one inside it when it is a zip."""
    if not zipfile.is_zipfile(download):
        return download
    folder = download.with_suffix(".unzipped")
    zipfile.ZipFile(download).extractall(folder)
    return next(folder.glob("**/*.pth"))


# %% [markdown]
# ## Run

# %%
if not SPLIT_JSON:
    sys.exit("set SPLIT_JSON to the text of data/iu_r2gen_split.json (kaggle_push.py: SPLIT_JSON=@data/iu_r2gen_split.json)")
root = Path(os.environ.get("IU_XRAY_DIR") or next(Path("/kaggle/input").glob("**/indiana_reports.csv")).parent)
OUT.mkdir(parents=True, exist_ok=True)
ann_path = OUT / "iu_xray_annotation.json"
ann_path.write_text(json.dumps(annotation(root, json.loads(SPLIT_JSON))))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
import gdown  # noqa: E402

status = {}
for name, (repo, commit, drive_id, flags) in BASELINES.items():
    try:                                         # one baseline failing does not stop the other
        code = OUT / "code" / name
        subprocess.run(["git", "clone", "-q", repo, str(code)], check=True)
        subprocess.run(["git", "-C", str(code), "checkout", "-q", commit], check=True)
        got = gdown.download(id=drive_id, output=str(OUT / f"{name}_download"), quiet=True)
        if not got:
            raise RuntimeError(f"Google Drive download failed for {drive_id}")
        (code / "_e51_runner.py").write_text(RUNNER)
        argv = flags.split() + ["--image_dir", "/", "--ann_path", str(ann_path), "--save_dir", str(OUT / "results" / name),
                                "--load", str(checkpoint(Path(got)))]
        dest = OUT / f"{name}_reports.json"
        subprocess.run([sys.executable, "_e51_runner.py", json.dumps(argv), str(dest)], cwd=code, check=True)
        reports = json.loads(dest.read_text())
        (OUT / f"external_{name}.json").write_text(json.dumps({
            "about": f"{name}: the authors' code ({repo} at {commit[:7]}) and released IU X-Ray model, v2's test split",
            "rows": {name: reports}}))
        status[name] = f"ok: {len(reports)} reports"
    except Exception as e:
        status[name] = f"failed: {e!r}"
    print(name, status[name], flush=True)
(OUT / "status.json").write_text(json.dumps(status, indent=1))
