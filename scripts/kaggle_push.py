"""Push the notebook to Kaggle as a private kernel on a T4.

    python scripts/kaggle_push.py canary          # 64 studies per split, every variant, about 1 h
    python scripts/kaggle_push.py full            # all of IU-Xray: about 1.5 h per variant (canary of 2026-12-14),
                                                  # so the default list spans 3 sessions: continue with RESUME_FROM
    python scripts/kaggle_push.py full my-slug    # another kernel name
    python scripts/kaggle_push.py full part2 VARIANTS=privileged,g2 RESUME_FROM=chexreport-v2-full
                                                  # settings, and continue from an earlier kernel's output

Copies smallrl/chexreport_v2.ipynb into a scratch folder with RUN set, writes kernel-metadata.json and pushes with
the T4 accelerator (without it the run waits for a retired P100). Then watch it: scripts/kaggle_watch.sh.
KEY=value arguments become environment settings at the top of the notebook (the CONFIG cell reads them).
RESUME_FROM=<slug> attaches that kernel's output and sets RESUME, so its finished rows and models are kept: a run
longer than one 12 h session continues in the next. GIT_COMMIT is set to the commit the notebook comes from
("+dirty" if it has uncommitted changes), so results.json says which code produced it.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

USER, DATASET = "sumitjha57", "raddar/chest-xrays-indiana-university"
NB = Path(__file__).resolve().parent.parent / "smallrl" / "chexreport_v2.ipynb"
KAGGLE = Path.home() / ".venvs" / "kaggle" / "bin" / "kaggle"


def git_commit():
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=NB.parent).stdout.strip()  # noqa: E731
    return git("rev-parse", "--short", "HEAD") + ("+dirty" if git("status", "--porcelain", "--", str(NB)) else "")


def main(run, slug=None, *settings):
    if run not in ("canary", "full"):
        sys.exit("usage: kaggle_push.py canary|full [slug] [KEY=value ...]")
    slug = slug or f"chexreport-v2-{run}"
    env = dict(x.split("=", 1) for x in settings)
    if any(not k.isupper() or not k.replace("_", "").isalnum() for k in env):
        sys.exit(f"settings must look like KEY=value: {settings}")
    env.setdefault("GIT_COMMIT", git_commit())
    source = env.pop("RESUME_FROM", None)
    if source:
        env["RESUME"] = f"/kaggle/input/{source}/v2"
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
    # The title must match the slug, or Kaggle renames the kernel and the push lands somewhere else.
    meta = {"id": f"{USER}/{slug}", "title": slug, "code_file": NB.name, "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": [DATASET],
            "competition_sources": [], "kernel_sources": [f"{USER}/{source}"] if source else []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    subprocess.run([str(KAGGLE) if KAGGLE.exists() else "kaggle", "kernels", "push", "-p", str(out),
                    "--accelerator", "NvidiaTeslaT4"], check=True)
    print(f"pushed {USER}/{slug} with RUN={run} {env or ''}; watch: scripts/kaggle_watch.sh {USER}/{slug} 720")


if __name__ == "__main__":
    main(*sys.argv[1:])
