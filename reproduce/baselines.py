# %% [markdown]
# # Released baselines on v2's split (E51)
#
# Released models write reports for v2's test studies. The v2 notebook then scores them as rows `ext_<name>` (its
# `EXTERNAL` setting), with the scorers it uses for its own rows. `ONLY` picks the models (default: all).
#
# **r2gen, r2gencmn:** R2Gen (Chen et al., EMNLP 2020, arXiv 2010.16056) and R2GenCMN (Chen et al., ACL-IJCNLP 2021,
# arXiv 2204.13258), with the authors' code and their released IU X-Ray models.
#
# - **Code:** the authors' repositories, cloned at pinned commits and not modified.
# - **Models:** the IU X-Ray checkpoints linked from their `data/r2gen.md` and `data/r2gencmn.md` (Google Drive).
# - **Data:** their annotation format, built from the Kaggle IU-Xray data and v2's split (`SPLIT_JSON`, the text of
#   `data/iu_r2gen_split.json`). Each study gets its findings section, a frontal view first and a lateral second, as
#   the notebook's `load_iu` picks them. Their tokenizer rebuilds the vocabulary from the training reports. These are
#   the split and text their models were trained on (checked 2026-12-08), so a vocabulary that differs fails at load.
# - **Decoding:** the flags of their `test_iu_xray.sh` (beam 3, at most 60 tokens), run by their own parser, tokenizer,
#   data loader and model. Their scoring is skipped (its METEOR needs Java); only the reports are kept. Their tokenizer
#   writes a full stop as a word of its own; it is joined to the word before, as in the notebook's references (v1's
#   reports get the same).
# - **CPU:** their beam search calls `.cuda()` on new tensors. Without a GPU that call returns the tensor itself, so
#   their unmodified code runs on a CPU session (no GPU quota).
# - **Deviation:** they trained with the study's two images in Open-i order; here the frontal view comes first.
# - **Checkpoints** are read with torch's safe loader only (`weights_only=True`: tensors and plain values, never
#   code). A checkpoint that needs more fails, and `status.json` says so.
#
# **chexagent:** CheXagent-2-3b (Stanford AIMI, MIT licence, Hugging Face revision pinned), zero-shot, as the authors'
# `model_chexagent/chexagent.py` runs findings generation: their prompt with the study's indication, both views, greedy
# decoding, at most 512 new tokens.
#
# - **Indication:** v2 does not read it, so this makes the baseline stronger, not weaker.
# - **Precision:** float32, the stored weights' type (the authors cast to bfloat16, which a T4 lacks).
# - **Library:** the authors' environment from their README (Python 3.10, torch 2.7.1, torchvision 0.22.1 and
#   transformers 4.40.0, which their remote code asserts), built with uv in its own virtual environment: Kaggle's
#   Python 3.13 has no wheels for that transformers. huggingface_hub, accelerate and numpy, which the README leaves
#   open, are pinned to releases from the same months.
# - **Text:** it writes structured findings ("[Breathing: Lungs] The lungs are clear. ..."). The bracketed section
#   labels and markdown bold are removed and the sentences kept as written, so the format does not cost it BLEU.
# - **Leakage:** the CheXagent paper says OpenI (IU X-Ray) was held out of training (arXiv 2401.12208); the card
#   does not say so for this 2-3b release.
# - **Cost:** a GPU session (`LIMIT=n` runs the first n test studies on a CPU as a canary).
#
# **medgemma:** MedGemma 1.5 4B, instruction-tuned (Google, Health AI Developer Foundations terms), zero-shot, from
# Kaggle's copy `keras/medgemma` (Keras format, version pinned), run by KerasHub with the torch backend.
#
# - **Prompt:** Gemma's chat turns, both views as images, the study's indication (as CheXagent gets it) and a request
#   for the findings section. Greedy decoding, at most 512 new tokens.
# - **Images:** resized to 896 x 896, the model's input size, before KerasHub's own preprocessing.
# - **Text:** it answers "FINDINGS: ... IMPRESSION: ..." although asked for findings (X28). Only the findings are
#   scored, without the label, since the references are findings sections; `medgemma_reports.json` keeps the whole text.
# - **Precision:** float32 on a CPU, bfloat16 on a GPU (float32 needs 16 GB or more for 4B parameters, more than a
#   T4's 15 GB; the T4 has no bfloat16 units, so its speed there is not known until it runs). `MEDGEMMA_DTYPE`
#   overrides it.
# - **Leakage:** its technical report (arXiv 2507.05201) never mentions IU X-Ray (X25).
# - **Cost:** a GPU session (`LIMIT=n` runs the first n test studies on a CPU as a canary).
# - **Attach the model:** `MODEL_FROM=keras/medgemma/keras/medgemma_1.5_instruct_4b/1`. A batch session cannot
#   download a model that is not attached (X28).
#
# **Kaggle:** `python scripts/kaggle_push.py script reproduce/baselines.py <slug> SPLIT_JSON=@data/iu_r2gen_split.json
# ONLY=r2gen,r2gencmn GPU=0` (or `ONLY=chexagent`, `ONLY=medgemma`). Internet must be on. An `external_<name>.json` is written only when
# a model covered every test study.

# %%
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

SPLIT_JSON = os.environ.get("SPLIT_JSON", "")
ONLY = os.environ.get("ONLY", "")                   # comma-separated model names; empty: all
LIMIT = int(os.environ.get("LIMIT") or 0)           # the first n test studies, a canary (so no external file)
OUT = Path(os.environ.get("OUT_DIR") or ("/kaggle/working" if Path("/kaggle/working").exists() else "baselines_out"))
WORK = Path(tempfile.mkdtemp(prefix="e51-"))       # code and downloads, kept out of OUT (Kaggle's saved output)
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
CHEXAGENT = ("StanfordAIMI/CheXagent-2-3b", "8f19b53a2eceda4c33b0acec6c81fbc293ad80d0")    # repository, revision
MEDGEMMA = "keras/medgemma/keras/medgemma_1.5_instruct_4b/1"   # Kaggle model handle, version pinned
CHEXAGENT_ENV = ["torch==2.7.1", "torchvision==0.22.1", "transformers==4.40.0", "huggingface_hub==0.23.4",
                 "accelerate==0.30.1", "numpy<2", "einops", "albumentations", "opencv-python-headless", "pillow",
                 "matplotlib", "pyarrow", "sentencepiece", "protobuf", "regex", "requests"]   # on Python 3.10
RUNNER = '''"""Their parser, tokenizer, data loader, model and decoding for the IU X-Ray test, as their tester runs them. It
stops before their scoring and writes {study id: report}."""
import json, sys, time
import numpy as np, torch
if not torch.cuda.is_available():                # their beam search calls .cuda(); on a CPU it is the tensor itself
    torch.Tensor.cuda = lambda self, *a, **k: self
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
out, t0 = {}, time.time()
with torch.no_grad():
    for ids, images, _, _ in loader:
        o = model(images.to(dev), mode="sample")
        out.update(zip(ids, tok.decode_batch((o[0] if isinstance(o, tuple) else o).cpu().numpy())))
        print(len(out), "studies,", round(time.time() - t0), "s", flush=True)   # X23: a slow model and a stuck one look alike without it
json.dump(out, open(dest, "w"))
print(len(out), "reports; vocabulary", tok.get_vocab_size())
'''
CHEXAGENT_RUNNER = '''"""CheXagent-2-3b's findings generation as the authors' model_chexagent/chexagent.py runs it, in float32. Writes
{study id: report}."""
import json, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
(repo, revision), studies, dest = json.loads(sys.argv[1]), json.loads(open(sys.argv[2]).read()), sys.argv[3]
tok = AutoTokenizer.from_pretrained(repo, revision=revision, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, device_map="auto", trust_remote_code=True,
                                             torch_dtype=torch.float32).eval()
out = {}
for i, s in enumerate(studies):
    prompt = f'Given the indication: "{s["indication"]}", write a structured findings section for the CXR.'
    query = tok.from_list_format([*[{"image": p} for p in s["images"]], {"text": prompt}])
    conv = [{"from": "system", "value": "You are a helpful assistant."}, {"from": "human", "value": query}]
    ids = tok.apply_chat_template(conv, add_generation_prompt=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        o = model.generate(ids, do_sample=False, num_beams=1, temperature=1., top_p=1., use_cache=True,
                           max_new_tokens=512)[0]
    out[s["id"]] = tok.decode(o[ids.size(1):-1])
    if i < 3 or i % 50 == 0:
        print(i, repr(out[s["id"]][:300]), flush=True)
json.dump(out, open(dest, "w"))
'''
MEDGEMMA_RUNNER = '''"""MedGemma zero-shot findings with KerasHub. Writes {study id: report}."""
import json, os, sys
os.environ.setdefault("KERAS_BACKEND", "torch")
import numpy as np, keras, keras_hub
from PIL import Image
handle, studies, dest, dtype = sys.argv[1], json.loads(open(sys.argv[2]).read()), sys.argv[3], sys.argv[4]
print("keras", keras.__version__, "keras_hub", keras_hub.__version__, "dtype", dtype, flush=True)
import glob
mounted = os.path.join("/kaggle/input", handle.split("/", 1)[1])     # attached by kaggle_push.py MODEL_FROM=
if not os.path.isdir(mounted):                                       # the mount path, if Kaggle names it otherwise
    found = [os.path.dirname(f) for f in glob.glob("/kaggle/input/**/config.json", recursive=True) if handle.split("/")[3] in f]
    print("attached copies:", found, flush=True)
    mounted = found[0] if found else mounted
lm = keras_hub.models.Gemma3CausalLM.from_preset(mounted if os.path.isdir(mounted) else "kaggle://" + handle, dtype=dtype)
lm.compile(sampler="greedy")
turn = "<start_of_turn>model\\n"
out = {}
for i, s in enumerate(studies):
    images = np.stack([np.asarray(Image.open(p).convert("RGB").resize((896, 896)), dtype="float32") for p in s["images"]])
    why = f"Indication: {s['indication']}\\n" if s["indication"] else ""
    prompt = ("<start_of_turn>user\\n" + "<start_of_image>\\n" * len(s["images"]) + why
              + "Write the findings section of the radiology report for this chest X-ray study.<end_of_turn>\\n" + turn)
    # a batch of one: generate() batches a bare prompt string but not the images, which then read as 2 prompts (X28)
    text = lm.generate({"images": images[None], "prompts": [prompt]}, max_length=256 * len(s["images"]) + 640)[0]
    answer = text.split(turn)[-1] if turn in text else text.split("\\nmodel\\n", 1)[-1]
    out[s["id"]] = answer.split("<end_of_turn>")[0].strip()
    if i < 3 or i % 50 == 0:
        print(i, repr(text[-500:]), flush=True)
json.dump(out, open(dest, "w"))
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
            g, text, why = views.get(uid), rep["findings"].get(uid), rep["indication"].get(uid)
            if g is None or not isinstance(text, str) or not text.strip():
                raise ValueError(f"split study {uid} has no projections or no findings")
            pick = lambda kind: [files[f] for f in g[g.projection == kind].filename if f in files]  # noqa: E731
            fr, la, anyv = pick("Frontal"), pick("Lateral"), [files[f] for f in g.filename if f in files]
            if not anyv:
                raise ValueError(f"split study {uid}: no image file found")
            first = (fr or la or anyv)[0]
            second = next((q for q in la + fr + anyv if q != first), first)
            ann[name].append({"id": str(uid), "report": " ".join(text.split()), "split": name,
                              "image_path": [str(first), str(second)],      # absolute: their image_dir is "/"
                              "indication": " ".join(why.split()) if isinstance(why, str) else ""})
    return ann


def checkpoint(download: Path) -> Path:
    """The .pth file: the download itself (a torch checkpoint is a zip too, or an older pickle), or the .pth inside a
    zip that holds one."""
    inner = zipfile.is_zipfile(download) and [n for n in zipfile.ZipFile(download).namelist() if n.endswith(".pth")]
    if not inner:
        return download
    return Path(zipfile.ZipFile(download).extract(inner[0], download.with_suffix(".unzipped")))


def plain_text(text: str) -> str:
    """A zero-shot report as prose findings, the section the references hold: CheXagent's "[Breathing: Lungs]" labels
    and markdown bold removed, and of a "FINDINGS: ... IMPRESSION: ..." report (MedGemma's) the findings only."""
    findings = re.split(r"\bIMPRESSION:", re.split(r"\bFINDINGS:", text, flags=re.I)[-1], flags=re.I)[0]
    clean = lambda t: " ".join(re.sub(r"\[[^\]]*\]|\*\*|\b(?:FINDINGS|IMPRESSION):", " ", t, flags=re.I).split())  # noqa: E731
    return clean(findings) or clean(text)       # an impression alone is kept, not scored as an empty report


def r2gen_reports(name: str, ann_path: Path, dest: Path):
    """The authors' code and released model, run by RUNNER: (row description, {study id: report})."""
    repo, commit, drive_id, flags = BASELINES[name]
    code = WORK / name
    subprocess.run(["git", "clone", "-q", repo, str(code)], check=True)
    subprocess.run(["git", "-C", str(code), "checkout", "-q", commit], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
    import gdown
    got = gdown.download(id=drive_id, output=str(WORK / f"{name}_download"), quiet=True)
    if not got:
        raise RuntimeError(f"Google Drive download failed for {drive_id}")
    (code / "_e51_runner.py").write_text(RUNNER)
    if LIMIT:                                  # the vocabulary still comes from all the training reports
        ann = json.loads(ann_path.read_text())
        ann_path = WORK / f"{name}_annotation.json"
        ann_path.write_text(json.dumps({**ann, "test": ann["test"][:LIMIT]}))
    argv = flags.split() + ["--image_dir", "/", "--ann_path", str(ann_path), "--save_dir", str(WORK / f"{name}_results"),
                            "--load", str(checkpoint(Path(got)))]
    subprocess.run([sys.executable, "_e51_runner.py", json.dumps(argv), str(dest)], cwd=code, check=True)
    return (f"{name}: the authors' code ({repo} at {commit[:7]}) and released IU X-Ray model, v2's test split",
            {k: v.replace(" .", ".") for k, v in json.loads(dest.read_text()).items()})


def chexagent_reports(name: str, ann_path: Path, dest: Path):
    """CheXagent-2-3b zero-shot, run by CHEXAGENT_RUNNER: (row description, {study id: report})."""
    import torch
    if not torch.cuda.is_available() and not LIMIT:
        raise RuntimeError("CheXagent needs a GPU session (LIMIT=n runs a CPU canary)")
    env = WORK / "chexagent_env"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    subprocess.run([sys.executable, "-m", "uv", "venv", "-q", "--python", "3.10", str(env)], check=True)
    subprocess.run([sys.executable, "-m", "uv", "pip", "install", "-q", "--python", str(env / "bin" / "python"),
                    *CHEXAGENT_ENV], check=True)
    test = json.loads(ann_path.read_text())["test"][:LIMIT or None]
    studies = [{"id": e["id"], "images": list(dict.fromkeys(e["image_path"])), "indication": e["indication"]} for e in test]
    (WORK / "chexagent_studies.json").write_text(json.dumps(studies))
    (WORK / "chexagent_runner.py").write_text(CHEXAGENT_RUNNER)
    subprocess.run([str(env / "bin" / "python"), str(WORK / "chexagent_runner.py"), json.dumps(CHEXAGENT),
                    str(WORK / "chexagent_studies.json"), str(dest)], cwd=WORK, check=True)
    return (f"chexagent: {CHEXAGENT[0]} at {CHEXAGENT[1][:7]}, zero-shot, the authors' findings prompt with the study's "
            f"indication, v2's test split", {k: plain_text(v) for k, v in json.loads(dest.read_text()).items()})


def medgemma_reports(name: str, ann_path: Path, dest: Path):
    """MedGemma zero-shot, run by MEDGEMMA_RUNNER: (row description, {study id: report})."""
    import torch
    if not torch.cuda.is_available() and not LIMIT:
        raise RuntimeError("MedGemma needs a GPU session (LIMIT=n runs a CPU canary)")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "keras-hub", "kagglehub"], check=True)
    dtype = os.environ.get("MEDGEMMA_DTYPE") or ("bfloat16" if torch.cuda.is_available() else "float32")
    test = json.loads(ann_path.read_text())["test"][:LIMIT or None]
    studies = [{"id": e["id"], "images": list(dict.fromkeys(e["image_path"])), "indication": e["indication"]} for e in test]
    (WORK / "medgemma_studies.json").write_text(json.dumps(studies))
    (WORK / "medgemma_runner.py").write_text(MEDGEMMA_RUNNER)
    subprocess.run([sys.executable, str(WORK / "medgemma_runner.py"), MEDGEMMA, str(WORK / "medgemma_studies.json"),
                    str(dest), dtype], cwd=WORK, check=True, env={**os.environ, "KERAS_BACKEND": "torch",
                    "CUDA_VISIBLE_DEVICES": "0"})   # on 2 T4s Keras split the layers across cuda:0 and cuda:1 (X35)
    return (f"medgemma: {MEDGEMMA} (KerasHub, {dtype}), zero-shot, a findings prompt with the study's indication, "
            f"v2's test split", {k: plain_text(v) for k, v in json.loads(dest.read_text()).items()})


MODELS = {"r2gen": r2gen_reports, "r2gencmn": r2gen_reports, "chexagent": chexagent_reports,
          "medgemma": medgemma_reports}


# %% [markdown]
# ## Run

# %%
if not SPLIT_JSON:
    sys.exit("set SPLIT_JSON to the text of data/iu_r2gen_split.json (kaggle_push.py: SPLIT_JSON=@data/iu_r2gen_split.json)")
root = Path(os.environ.get("IU_XRAY_DIR") or next(Path("/kaggle/input").glob("**/indiana_reports.csv")).parent)
OUT.mkdir(parents=True, exist_ok=True)
ann = annotation(root, json.loads(SPLIT_JSON))
ann_path = OUT / "iu_xray_annotation.json"
ann_path.write_text(json.dumps(ann))
status, test_ids = {}, {e["id"] for e in ann["test"]}
for name in ONLY.split(",") if ONLY else MODELS:
    try:                                         # one model failing does not stop the others
        about, reports = MODELS[name](name, ann_path, OUT / f"{name}_reports.json")
        if set(reports) == test_ids:
            (OUT / f"external_{name}.json").write_text(json.dumps({"about": about, "rows": {name: reports}}))
            status[name] = f"ok: {len(reports)} reports"
        else:
            status[name] = f"partial: {len(reports)} of {len(test_ids)} test studies, so no external file"
    except Exception as e:
        status[name] = f"failed: {e!r}"
    print(name, status[name], flush=True)
(OUT / "status.json").write_text(json.dumps(status, indent=1))
