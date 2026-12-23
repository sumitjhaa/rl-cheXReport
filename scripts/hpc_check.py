#!/usr/bin/env python
"""Checks a cluster run of the v2 notebook before it starts and after it ends (docs/hpc/FAILSAFE.md).

  pre   before any GPU time: every package at its pin, the Jupyter kernel, Java, every model the run loads in the
        cache, the scorers' own caches, the run's data, free space for its feature cache, and OUT. With --fix it
        repairs what it can: pip installs from hpc_requirements.txt, downloads missing models, rebuilds a broken
        scorer cache (a broken folder is set aside, not deleted).
  post  after: results.json holds every row the run asks for, with finite main metrics; flags empty or looping reports.

It takes the run's settings from the environment by running the notebook's own CONFIG cell, so it sees what the
notebook will. On the login node, before sbatch (hpc_run.sbatch runs `pre --fix` again inside the job):
  RUN=canary OUT=$PWD/runs/canary-iu IU_DIR=$HOME/data/iu python hpc_check.py pre --fix
Exit status 0 when every check passes (after any repair), 1 when one fails.
"""
import argparse, ast, csv, importlib.metadata as md, importlib.util, json, math, os, random, re, shutil, subprocess
import sys, tarfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REQ = Path(__file__).resolve().with_name("hpc_requirements.txt")
IMPORT_PKG = {"PIL": "pillow", "sklearn": "scikit-learn"}       # import name -> package name, where they differ
TOKENIZER_ONLY = {"bert-base-uncased",                          # CheXbert and RadGraph take only their tokenizer and
                  "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"}   # config here: weights are their own
STUDY_GB = 2 * 144 * 768 * 2 / 2**30                            # one study's cached features: 2 views x 144 x 768, fp16
SESSION = {"OUT", "RESUME", "VARIANTS", "SEEDS", "IU_DIR", "IMAGE_ROOT", "HOURS", "GIT_COMMIT", "EXTERNAL"}   # may differ between sessions
MAIN = ["BLEU-4", "METEOR", "ROUGE-L", "CIDEr", "CheXbert-F1-micro-14", "CheXbert-example-F1", "RadGraph-F1-partial"]
failed = []


def say(status, what, detail=""):
    print(f"{status:4s}  {what:36s} {detail}", flush=True)
    if status == "FAIL":
        failed.append(what)


def norm(name):                                                  # pip's rule: case and -_. do not matter
    return re.sub(r"[-_.]+", "-", name).lower()


def read_notebook(path):
    """Runs the notebook's CONFIG cell here (RUN presets, KEY=value overrides) and lists its third-party imports."""
    cells = ["".join(c["source"]) for c in json.loads(Path(path).read_text())["cells"] if c["cell_type"] == "code"]
    ns = {}
    exec(next(c for c in cells if "CFG = dict(" in c), ns)
    mods = set()
    for c in cells:
        for n in ast.walk(ast.parse("\n".join(x for x in c.splitlines() if not x.lstrip().startswith(("!", "%"))))):
            if isinstance(n, ast.Import):
                mods |= {a.name.split(".")[0] for a in n.names}
            elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
                mods.add(n.module.split(".")[0])
    return ns, sorted(mods - set(sys.stdlib_module_names))


def pins():
    out = {}
    for line in REQ.read_text().splitlines():
        line = line.split("#")[0].strip()
        if line and not line.startswith("-"):
            name, _, ver = line.partition("==")
            out[norm(name)] = ver.strip()
    return out


def version(pkg):
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def packages(mods, fix):
    want = pins()
    for m in mods:
        if norm(IMPORT_PKG.get(m, m)) not in want:
            say("FAIL", f"import {m}", f"its package is not in {REQ.name}: add it there, pinned")

    def problems():
        importlib.invalidate_caches()
        return ({p: version(p) for p, v in want.items() if version(p) != v},
                [m for m in mods if importlib.util.find_spec(m) is None])

    bad, gone = problems()
    if (bad or gone) and fix:
        say("FIX", "packages", f"pip install -r {REQ.name}: " + ", ".join(
            [f"{p} {h or 'missing'} -> {want[p]}" for p, h in bad.items()] + [f"import {m} fails" for m in gone]))
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(REQ)], check=False)
        for m in problems()[1]:                                  # listed as installed but its files are gone
            p = norm(IMPORT_PKG.get(m, m))
            if p in want:
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps",
                                f"{p}=={want[p]}"], check=False)
        bad, gone = problems()
    for p, h in bad.items():
        say("FAIL", f"package {p}", f"{h or 'not installed'}; the pin is {want[p]}")
    for m in gone:
        say("FAIL", f"import {m}", "not importable")
    if not bad and not gone:
        say("ok", "packages", f"{len(want)} at their pins; the {len(mods)} the notebook imports are all there")


def kernel():
    try:
        from jupyter_client.kernelspec import KernelSpecManager
        exe = KernelSpecManager().get_kernel_spec("python3").argv[0]
    except Exception as e:
        return say("FAIL", "jupyter kernel python3", f"{type(e).__name__}: {e}")
    ok = exe in {"python", "python3", "python%d.%d" % sys.version_info[:2]} or \
        Path(exe).resolve() == Path(sys.executable).resolve()
    say("ok" if ok else "FAIL", "jupyter kernel python3",
        f"runs {exe}" + ("" if ok else f", not this env's {sys.executable}: remove that kernelspec"))


def java():
    exe = shutil.which("java")
    ok = bool(exe) and subprocess.run([exe, "-version"], capture_output=True).returncode == 0
    say("ok" if ok else "WARN", "java (METEOR)", exe if ok else
        "not working: module load openjdk/21.0.3_9-gcc-12.3.0-wnceitb; without it the run leaves METEOR out")


def models(ns, fix):
    cfg, offline = ns["CFG"], os.environ.get("HF_HUB_OFFLINE") == "1"
    try:
        from huggingface_hub import HfApi, hf_hub_download, snapshot_download
        from appdirs import user_cache_dir                       # what f1chexbert and radgraph use
    except ImportError as e:
        return say("FAIL", "models", f"cannot check them: {e}")
    names = [n for n in cfg["VARIANTS"].split(",") if n]
    repos = [cfg["DECODER"], "microsoft/rad-dino", "sentence-transformers/all-MiniLM-L6-v2"]
    repos += [cfg["TEACHER"]] if any(ns["VARIANTS"][n].get("distill") for n in names) else []
    repos += sorted(TOKENIZER_ONLY) if ns["RUN"] != "smoke" else []
    for repo in repos:
        weights, note = repo not in TOKENIZER_ONLY, ""
        if fix and not offline:                                  # fetches only what is missing
            try:
                files = HfApi().list_repo_files(repo)
                w = [f for f in files if f.endswith(".safetensors")] or [f for f in files if f.endswith("pytorch_model.bin")]
                snapshot_download(repo, allow_patterns=["*.json", "*.txt", "*.model", "*.jinja", *(w if weights else [])])
            except Exception as e:
                note = f"; download failed: {type(e).__name__}: {str(e)[:80]}"
        try:
            snap = Path(snapshot_download(repo, local_files_only=True))
            ok = (snap / "config.json").exists() and (not weights or any(snap.glob("*.safetensors"))
                                                       or (snap / "pytorch_model.bin").exists())
        except Exception:
            ok = False
        say("ok" if ok else "FAIL", f"model {repo}",
            ("cached" if ok else "not cached, or no weights: run --fix where there is internet") + note)
    if ns["RUN"] == "smoke":
        return
    ck = Path(user_cache_dir("chexbert")) / "chexbert.pth"
    whole_ck = lambda: ck.exists() and ck.stat().st_size > 1e9   # noqa: E731  (1.3 GB when whole)
    if not whole_ck() and fix and not offline:                   # as the notebook's Scorer: f1chexbert 0.0.2's own download fails
        try:
            ck.parent.mkdir(parents=True, exist_ok=True)
            ck.unlink(missing_ok=True)
            ck.symlink_to(hf_hub_download("StanfordAIMI/RRG_scorers", "chexbert.pth", force_download=True))
        except Exception as e:
            say("WARN", "CheXbert weights", f"repair failed: {type(e).__name__}: {e}")
    say("ok" if whole_ck() else "FAIL", "CheXbert weights", str(ck) + ("" if whole_ck() else ": missing or cut short"))
    rg = Path(user_cache_dir("radgraph")) / str(version("radgraph")) / "radgraph"
    whole_rg = lambda: (rg / "config.json").exists() and (rg / "vocabulary").is_dir() and \
        (rg / "weights.th").exists() and (rg / "weights.th").stat().st_size > 4e8   # noqa: E731
    if not whole_rg() and fix and not offline:
        try:
            if rg.exists() and any(rg.iterdir()):                # radgraph downloads only into a missing or empty folder
                rg.rename(rg.with_name(f"radgraph.broken-{time.strftime('%Y%m%d-%H%M%S')}"))
            rg.mkdir(parents=True, exist_ok=True)
            tgz = hf_hub_download("StanfordAIMI/RRG_scorers", "radgraph.tar.gz", cache_dir=str(rg.parent))  # as radgraph does
            with tarfile.open(tgz, "r:gz") as t:
                t.extractall(rg, filter="data")
        except Exception as e:
            say("WARN", "RadGraph model", f"repair failed: {type(e).__name__}: {e}")
    say("ok" if whole_rg() else "FAIL", "RadGraph model", str(rg) + ("" if whole_rg() else ": incomplete"))


def data(ns):
    """The run's studies, as the notebook will load them; returns how many (for the space check)."""
    cfg = ns["CFG"]
    cap = int(cfg["MAX_STUDIES"] or 0)
    if ns["RUN"] == "smoke":
        say("ok", "data", "smoke: synthetic images")
        return 16
    if cfg["DATA"] == "iu":
        hits = sorted(Path(cfg["IU_DIR"] or "/kaggle/input").glob("**/indiana_reports.csv"))
        if not hits:
            say("FAIL", "data: IU-Xray", f"no indiana_reports.csv under IU_DIR={cfg['IU_DIR'] or '(unset)'}")
            return 0
        root = hits[0].parent
        pngs = sum(1 for _ in root.glob("**/*.png"))
        ok = (root / "indiana_projections.csv").exists() and pngs > 7000
        say("ok" if ok else "FAIL", "data: IU-Xray", f"{root}: {pngs} PNG images (7,470 in the set), projections "
            f"csv {'found' if (root / 'indiana_projections.csv').exists() else 'MISSING'}")
        ev = int(cfg.get("MAX_EVAL") or 0) or cap
        return sum(min(n, c) if c else n for n, c in ((2069, cap), (296, ev), (590, ev)))   # the R2Gen split the notebook carries
    path, root = Path(cfg["ANNOTATION"]), Path(cfg["IMAGE_ROOT"])
    if not path.is_file():
        say("FAIL", "data: annotation", f"ANNOTATION={cfg['ANNOTATION'] or '(unset)'} is not a file")
        return 0
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    lacking = {"uid", "split", "report", "images"} - set(rows[0] if rows else ())
    if lacking:
        say("FAIL", "data: annotation", f"{path.name} has no column {', '.join(sorted(lacking))}")
        return 0
    alias, use = {"valid": "val", "validate": "val", "validation": "val"}, {"train": [], "val": [], "test": []}
    for r in rows:                                               # the notebook's rule, then each split's first MAX_STUDIES
        s = alias.get(r["split"].lower(), r["split"].lower())
        if s in use and r["images"]:
            use[s].append(r)
    lim = lambda s: cfg.get("MAX_EVAL") if cfg.get("MAX_EVAL") and s != "train" else cap   # noqa: E731  (the notebook's MAX_EVAL)
    use = {s: v[:lim(s)] if lim(s) else v for s, v in use.items()}
    studies = [r for v in use.values() for r in v]
    blank = sum(not r["report"].strip() for r in studies)        # pandas would read these as the report "nan"
    pick = studies                                               # every image is looked up: one missing stops the feature pass
    paths = [root / p for r in pick for p in r["images"].split(";")[:2]]
    sample = random.Random(1).sample(paths, min(100, len(paths)))

    def decodes(p):                                              # a file that does not decode would stop the feature pass
        try:
            from PIL import Image
            Image.open(p).convert("L").load()
            return True
        except Exception:
            return False

    with ThreadPoolExecutor(32) as pool:                         # one lookup at a time takes minutes on the shared disk
        lost = [p for p, ok in zip(paths, pool.map(Path.is_file, paths)) if not ok]
        bad = [p for p, ok in zip(sample, pool.map(decodes, sample)) if not ok and p not in lost]
    ok = all(use.values()) and not blank and not lost and not bad
    say("ok" if ok else "FAIL", f"data: {path.name}",
        f"train/val/test {len(use['train'])}/{len(use['val'])}/{len(use['test'])}; {len(paths)} images of {len(pick)} "
        f"studies: {len(lost)} missing" + (f" (e.g. {lost[0]})" if lost else "") + f"; {len(sample)} decoded: "
        f"{len(bad)} broken" + (f" (e.g. {bad[0]})" if bad else "") + (f"; {blank} studies without a report" if blank else ""))
    return len(studies)


def quota_free_gb():
    try:
        line = subprocess.run(["lfs", "quota", "-u", os.environ["USER"], "/iitgn"], capture_output=True, text=True,
                              timeout=300).stdout.splitlines()[2].replace("*", "").split()
        return (int(line[2]) - int(line[1])) / 2**20             # the same fields as hpc_run.sbatch's guard
    except Exception:
        return None


def space(ns, studies):
    cfg = ns["CFG"]
    feats = Path(cfg["OUT"]) / f"features_{cfg['DATA']}_p{cfg['POOL']}{'_smoke' if ns['RUN'] == 'smoke' else ''}.npy"
    need = (0 if feats.exists() else studies * STUDY_GB) + 10
    free = quota_free_gb()
    if free is None:
        return say("WARN", "space", "lfs quota did not answer: not checked")
    say("ok" if free >= need else "FAIL", "space", f"{free:.0f} GB free; the run needs ~{need:.0f} GB: features of "
        f"{studies} studies{' (already cached)' if feats.exists() else ''} + 10 GB for models and results")


def out_dir(cfg):
    out = Path(cfg["OUT"])
    if not out.is_absolute():
        return say("FAIL", "OUT", f"{out} is relative: the kernel runs in smallrl/, so the run would write there "
                   "(job 290037); give an absolute path")
    try:
        out.mkdir(parents=True, exist_ok=True)
        (out / ".hpc_check").write_text("ok")
        (out / ".hpc_check").unlink()
        say("ok", "OUT", f"{out} writable")
    except OSError as e:
        return say("FAIL", "OUT", f"{out}: {e}")
    res = out / "results.json"
    if not res.exists():
        return
    try:                                                         # the resume skips every saved row: they must be this run's
        old = json.loads(res.read_text())["provenance"][-1]["config"]
    except (ValueError, KeyError, IndexError, TypeError) as e:
        return say("FAIL", "resume", f"{res} does not read: {type(e).__name__}: {e}")
    name = lambda k, v: Path(str(v)).name if k == "ANNOTATION" else str(v)   # noqa: E731  (the file, not where it sits)
    diff = [f"{k} {old[k]} -> {cfg[k]}" for k in cfg if k not in SESSION and k in old and name(k, old[k]) != name(k, cfg[k])]
    diff += [f"{k} (new setting) -> {cfg[k]}" for k in cfg if k not in SESSION and k not in old and cfg[k] not in (0, "", None)]
    say("FAIL" if diff else "ok", "resume", (f"{out.name} holds rows made with other settings ({'; '.join(diff)}): "
        "they would be kept as this run's; use a new OUT") if diff else "results.json there, same settings: the run resumes")


def post(ns):
    cfg = ns["CFG"]
    res = Path(cfg["OUT"]) / "results.json"
    if not res.exists():
        return say("FAIL", "results.json", f"not in {cfg['OUT']}")
    R = json.loads(res.read_text())
    want = ["sft"] + [f"{n}_s{s}" for s in str(cfg["SEEDS"]).split(",") for n in cfg["VARIANTS"].split(",") if n]
    lost = [k for k in want if k not in R]
    say("FAIL" if lost else "ok", "rows", f"{len(want) - len(lost)} of the {len(want)} the config asks for"
        + (f"; missing: {', '.join(lost)}" if lost else ""))
    for k, v in R.items():
        m = v.get("metrics") if isinstance(v, dict) else None
        if not isinstance(m, dict):
            continue
        if bad := [x for x in MAIN if isinstance(m.get(x), float) and not math.isfinite(m[x])]:
            say("FAIL", f"row {k}", "not finite: " + ", ".join(bad))
        if k.startswith("floor_"):
            continue
        if (m.get("mean_words") or 0) < 3:
            say("WARN", f"row {k}", f"{m.get('mean_words')} words a report on average: empty reports?")
        if (m.get("repeat_4gram_rate") or 0) > 0.3:
            say("WARN", f"row {k}", f"repeat_4gram_rate {m['repeat_4gram_rate']:.2f}: looping reports")
        if m.get("distinct_reports") == 1:
            say("WARN", f"row {k}", "the same report for every study")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", nargs="?", default="pre", choices=["pre", "post"])
    ap.add_argument("--fix", action="store_true", help="repair what can be repaired (pre)")
    ap.add_argument("--notebook", default="smallrl/chexreport_v2.ipynb")
    a = ap.parse_args()
    t0 = time.time()
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")       # bars would fill the job log
    try:
        ns, mods = read_notebook(a.notebook)
    except Exception as e:                                       # e.g. VARIANTS naming a variant that does not exist
        say("FAIL", "the notebook's CONFIG cell", f"{type(e).__name__}: {e}")
        sys.exit(1)
    cfg = ns["CFG"]
    print(f"hpc_check {a.mode}{' --fix' if a.fix else ''}: RUN={ns['RUN']} DATA={cfg['DATA']} OUT={cfg['OUT']} "
          f"MAX_STUDIES={cfg['MAX_STUDIES']} VARIANTS={cfg['VARIANTS']} SEEDS={cfg['SEEDS']}", flush=True)
    if a.mode == "post":
        post(ns)
    else:
        packages(mods, a.fix)
        kernel()
        java()
        models(ns, a.fix)
        space(ns, data(ns))
        out_dir(cfg)
    print(f"{'FAILED: ' + '; '.join(failed) if failed else 'all checks passed'} ({time.time() - t0:.0f} s)", flush=True)
    sys.exit(1 if failed else 0)


assert norm("huggingface_hub") == norm("Huggingface-Hub") == "huggingface-hub"
if __name__ == "__main__":
    main()
