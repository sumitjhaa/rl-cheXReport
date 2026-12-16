"""Push the notebook to Kaggle as a private kernel on a T4.

    python scripts/kaggle_push.py canary          # 64 studies per split, every variant, about 1 h
    python scripts/kaggle_push.py full            # all of IU-Xray: about 1.5 h per variant (canary of 2026-12-14),
                                                  # so the default list spans 3 sessions: continue with RESUME_FROM
    python scripts/kaggle_push.py full my-slug    # another kernel name
    python scripts/kaggle_push.py full part2 VARIANTS=privileged,g2 RESUME_FROM=chexreport-v2-full
                                                  # settings, and continue from an earlier kernel's output
    python scripts/kaggle_push.py full part3 RESUME_FROM=chexreport-v2-full-part2 EXTERNAL_FROM=rl-acrgnet-r2gen
                                                  # also score other kernels' external*.json as ext_ rows (E51)
    python scripts/kaggle_push.py script reproduce/rl_acrgnet.py rl-acrgnet-r2gen SPLIT_JSON=@data/iu_r2gen_split.json
                                                  # a reproduction script as its own kernel; KEY=@file: the file's text

Copies smallrl/chexreport_v2.ipynb into a scratch folder with RUN set, writes kernel-metadata.json and pushes with
the T4 accelerator (without it the run waits for a retired P100). Then watch it: scripts/kaggle_watch.sh.
KEY=value arguments become environment settings at the top of the notebook (the CONFIG cell reads them).
RESUME_FROM=<slug> attaches that kernel's output and sets RESUME, so its finished rows and models are kept: a run
longer than one 12 h session continues in the next. EXTERNAL_FROM=<slug>[,<slug>] attaches other kernels' outputs and
sets EXTERNAL. DATA_FROM=<owner>/<slug>[,...] attaches datasets (another account's outputs, uploaded). GPU=0 runs on a CPU session: no GPU quota, and not counted in Kaggle's two concurrent GPU sessions.
A script gets its settings as os.environ lines at its top, since Kaggle uploads only the code file.
GIT_COMMIT is set to the commit the notebook comes from
("+dirty" if it has uncommitted changes), so results.json says which code produced it.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

USER = os.environ.get("KAGGLE_USER", "sumitjha57")   # the account the token in ~/.kaggle logs into
DATASET = "raddar/chest-xrays-indiana-university"
INPUTS = f"/kaggle/input/notebooks/{USER}"   # attached kernels' outputs; some at /kaggle/input/<slug>: the notebook's mounted() (X31)
ROOT = Path(__file__).resolve().parent.parent
NB = ROOT / "smallrl" / "chexreport_v2.ipynb"
KAGGLE = Path.home() / ".venvs" / "kaggle" / "bin" / "kaggle"


def git_commit(path=NB):
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=ROOT).stdout.strip()  # noqa: E731
    return git("rev-parse", "--short", "HEAD") + ("+dirty" if git("status", "--porcelain", "--", str(path)) else "")


def settings_env(settings, path):
    """KEY=value settings as environment values, the kernels and models the run reads, and whether it needs a GPU."""
    env = dict(x.split("=", 1) for x in settings)
    if any(not k.isupper() or not k.replace("_", "").isalnum() for k in env):
        sys.exit(f"settings must look like KEY=value: {settings}")
    env = {k: (ROOT / v[1:]).read_text() if v.startswith("@") else v for k, v in env.items()}   # KEY=@file
    env.setdefault("GIT_COMMIT", git_commit(path))
    gpu = env.pop("GPU", "1") != "0"
    sources = []
    if source := env.pop("RESUME_FROM", None):
        env["RESUME"] = f"{INPUTS}/{source}/v2"
        sources.append(source)
    if external := env.pop("EXTERNAL_FROM", None):
        env["EXTERNAL"] = ",".join(f"{INPUTS}/{x}" for x in external.split(","))
        sources += external.split(",")
    if models := env.pop("MODEL_FROM", None):    # Kaggle models (owner/model/framework/variation/version): a batch
        sources += models.split(",")             # session cannot download one, it must be attached
    if data := env.pop("DATA_FROM", None):       # datasets (owner/slug), at /kaggle/input/datasets/<owner>/<slug>
        sources += data.split(",")
    return env, sources, gpu


def push(out, slug, code_file, kernel_type, sources, gpu=True):
    # The title must match the slug, or Kaggle renames the kernel and the push lands somewhere else.
    meta = {"id": f"{USER}/{slug}", "title": slug, "code_file": code_file, "language": "python", "kernel_type": kernel_type,
            "is_private": True, "enable_gpu": gpu, "enable_internet": True, "dataset_sources": [DATASET] + [x for x in sources if x.count("/") == 1],
            "competition_sources": [], "kernel_sources": [f"{USER}/{x}" for x in sources if "/" not in x],
            "model_sources": [x for x in sources if x.count("/") > 1]}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    cmd = [str(KAGGLE) if KAGGLE.exists() else "kaggle", "kernels", "push", "-p", str(out)]
    r = subprocess.run(cmd + (["--accelerator", "NvidiaTeslaT4"] if gpu else []), capture_output=True, text=True)
    print(r.stdout + r.stderr, end="")
    if r.returncode or "error" in (r.stdout + r.stderr).lower():    # the CLI can print an error and still exit 0
        sys.exit(f"push failed: {slug}")


def push_script(path, slug, *settings):
    src = ROOT / path
    env, sources, gpu = settings_env(settings, src)
    out = Path(tempfile.mkdtemp(prefix=f"{slug}-"))
    head = "import os\n" + "".join(f"os.environ[{k!r}] = {v!r}\n" for k, v in env.items())
    (out / src.name).write_text(head + src.read_text())
    push(out, slug, src.name, "script", sources, gpu)
    print(f"pushed {USER}/{slug} from {path}; watch: scripts/kaggle_watch.sh {USER}/{slug} 300")


def main(run, *args):
    if run == "script":
        return push_script(*args)
    if run not in ("canary", "full"):
        sys.exit("usage: kaggle_push.py canary|full [slug] [KEY=value ...]  or  script <file.py> <slug> [KEY=value ...]")
    named = bool(args) and "=" not in args[0]
    slug, settings = (args[0], args[1:]) if named else (f"chexreport-v2-{run}", args)
    env, sources, gpu = settings_env(settings, NB)
    nb = json.loads(NB.read_text())
    lines = [line for c in nb["cells"] for line in c["source"] if line.startswith("RUN = os.environ.get(")]
    if len(lines) != 1:
        sys.exit(f"expected one RUN line in {NB.name}, found {len(lines)}")
    for c in nb["cells"]:
        src = []
        for line in c["source"]:
            if line == lines[0]:             # after `import os` in the CONFIG cell, before RUN is read
                src += [f"os.environ[{k!r}] = {v!r}\n" for k, v in env.items()]
                line = f'RUN = os.environ.get("RUN", "{run}")' + line[line.index(")") + 1:]
            src.append(line)
        c["source"] = src
    out = Path(tempfile.mkdtemp(prefix=f"{slug}-"))
    (out / NB.name).write_text(json.dumps(nb, indent=1))
    push(out, slug, NB.name, "notebook", sources, gpu)
    shown = {k: v if len(v) < 80 else f"<{len(v)} characters>" for k, v in env.items()}
    print(f"pushed {USER}/{slug} with RUN={run} {shown}; watch: scripts/kaggle_watch.sh {USER}/{slug} 720")


if __name__ == "__main__":
    main(*sys.argv[1:])
