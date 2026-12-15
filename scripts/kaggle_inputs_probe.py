"""Before a session that resumes: where did Kaggle mount the kernels that RESUME and EXTERNAL name? (X30, X31)

    python scripts/kaggle_push.py script scripts/kaggle_inputs_probe.py input-layout-probe GPU=0 \
        RESUME_FROM=chexreport-v2-full EXTERNAL_FROM=rl-acrgnet-r2gen,baselines-chexagent

A CPU session of about a minute, then read its log (kaggle kernels output). Kaggle mounts some kernels at the
folder kaggle_push.py sets, /kaggle/input/notebooks/<owner>/<slug>, and others at /kaggle/input/<slug>; the
notebook's mounted() uses the second when only it is there. Each folder is printed with the place found and its
first files, or with what /kaggle/input holds when it is in neither.
"""
import os
from pathlib import Path

for key in ("RESUME", "EXTERNAL"):
    for folder in filter(None, os.environ.get(key, "").split(",")):
        p = Path(folder)
        old = Path("/kaggle/input", *p.parts[5:])
        there = p if p.is_dir() else old if old.is_dir() else None
        if there:
            print(f"{key} {folder}: at {there}", sorted(x.name for x in there.iterdir())[:12])
        else:
            print(f"{key} {folder}: NOT MOUNTED; /kaggle/input holds", sorted(os.listdir("/kaggle/input")))
