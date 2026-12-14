"""Push the notebook to Kaggle as a private kernel on a T4.

    python scripts/kaggle_push.py canary          # 64 studies per split, every variant, about 40 min
    python scripts/kaggle_push.py full            # all of IU-Xray, about 8 h
    python scripts/kaggle_push.py full my-slug    # another kernel name

Copies smallrl/chexreport_v2.ipynb into a scratch folder with RUN set, writes kernel-metadata.json and pushes with
the T4 accelerator (without it the run waits for a retired P100). Then watch it: scripts/kaggle_watch.sh.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

USER, DATASET = "sumitjha57", "raddar/chest-xrays-indiana-university"
NB = Path(__file__).resolve().parent.parent / "smallrl" / "chexreport_v2.ipynb"
KAGGLE = Path.home() / ".venvs" / "kaggle" / "bin" / "kaggle"


def main(run, slug=None):
    if run not in ("canary", "full"):
        sys.exit("usage: kaggle_push.py canary|full [slug]")
    slug = slug or f"chexreport-v2-{run}"
    nb = json.loads(NB.read_text())
    lines = [line for c in nb["cells"] for line in c["source"] if line.startswith("RUN = os.environ.get(")]
    if len(lines) != 1:
        sys.exit(f"expected one RUN line in {NB.name}, found {len(lines)}")
    for c in nb["cells"]:
        c["source"] = [f'RUN = os.environ.get("RUN", "{run}")' + line[line.index(")") + 1:] if line == lines[0] else line
                       for line in c["source"]]
    out = Path(tempfile.mkdtemp(prefix=f"{slug}-"))
    (out / NB.name).write_text(json.dumps(nb, indent=1))
    # The title must match the slug, or Kaggle renames the kernel and the push lands somewhere else.
    meta = {"id": f"{USER}/{slug}", "title": slug, "code_file": NB.name, "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": [DATASET],
            "competition_sources": [], "kernel_sources": []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    subprocess.run([str(KAGGLE) if KAGGLE.exists() else "kaggle", "kernels", "push", "-p", str(out),
                    "--accelerator", "NvidiaTeslaT4"], check=True)
    print(f"pushed {USER}/{slug} with RUN={run}; watch: scripts/kaggle_watch.sh {USER}/{slug} 720")


if __name__ == "__main__":
    main(*sys.argv[1:3])
