"""Write the notebook's run report for a finished run.

    python scripts/run_report.py RESULTS_JSON OUT_MD [KAGGLE_LOG] [KEY=value ...]

It calls the notebook's own run_report (the cells before "## Run everything", as the tests do), so a past run gets
the report a new run writes at its end. With the Kaggle log, each row gets the minute it finished, counted from the
session's start, and the session's length. KEY=value pairs become header lines, for runs older than the provenance
record (for example "Kernel=sumitjha57/chexreport-v2-canary").
"""
import json
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_notebook import notebook_namespace  # noqa: E402


def main(results, out, *rest):
    R = json.loads(Path(results).read_text())
    meta = dict(a.split("=", 1) for a in rest if "=" in a)
    for log in (a for a in rest if "=" not in a):
        events = json.loads(Path(log).read_text())
        for e in events:
            for line in e["data"].splitlines():          # row() prints "<row> {'BLEU-4': ...}" when the row is saved
                if (m := re.match(r"(\S+) \{'BLEU-4'", line)) and isinstance(R.get(m[1]), dict):
                    R[m[1]].setdefault("finished", f"+{e['time'] / 60:.0f} min")
        meta.setdefault("Session minutes (Kaggle log)", f"{max(e['time'] for e in events) / 60:.0f}")
    Path(out).write_text(notebook_namespace(tempfile.mkdtemp())["run_report"](R, meta=meta) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
