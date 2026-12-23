"""The ledger of every run copied to this Mac: one line per results.json under runs/, with where it ran, when, from
which commit, its settings and its rows, so runs can be compared later without opening each folder.

    python scripts/runs_index.py [OUT_MD]      # default docs/reports/runs-index.md; scripts/fetch_results.sh calls it
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
META = {"provenance", "probe", "probe_ablation", "probe_test", "strata"}
# history was rewritten 2026-12-23 (commit messages only); runs saved before it carry the old IDs
NEW_ID = dict(l.split() for l in (ROOT / "scripts/commit_map.txt").read_text().splitlines())


def score(r, k):
    m = r.get("metrics", {}) if isinstance(r, dict) else {}
    return m.get(k)


def main(out):
    lines = ["# Runs on this Mac", "",
             "Rebuilt by `scripts/runs_index.py` after every `scripts/fetch_results.sh` (the watchers call it). One row "
             "per `results.json` under `runs/` (git-ignored: the files stay on this Mac). Best: the trained row with the "
             "highest CheXbert-F1-micro-14; abnormal-only and per-seed comparisons: `scripts/seed_summary.py`.", "",
             "| Folder | Where | Started | Commit | Run | Data | Rows (trained) | SFT F1-14 | Best trained row (F1-14) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for res in sorted(ROOT.glob("runs/**/results.json")):
        try:
            R = json.loads(res.read_text())
        except ValueError:
            continue
        prov = (R.get("provenance") or [{}])[-1]
        cfg = prov.get("config", {})
        rows = {k: v for k, v in R.items() if k not in META and isinstance(v, dict) and "metrics" in v}
        trained = {k: v for k, v in rows.items() if k[-3:-1] == "_s"}
        best = max(trained, key=lambda k: score(trained[k], "CheXbert-F1-micro-14") or -1, default=None)
        folder = str(res.parent.relative_to(ROOT / "runs"))
        where = "cluster" if folder.startswith("hpc-") else "Kaggle" if folder.startswith("kaggle-") else "Kaggle/local"
        data = cfg.get("DATA", "")
        if data == "annotation":
            data = Path(str(cfg.get("ANNOTATION", ""))).stem
        if cfg.get("MAX_STUDIES"):
            data += f" ≤{cfg['MAX_STUDIES']}" + (f"/{cfg['MAX_EVAL']}" if cfg.get("MAX_EVAL") else "")
        if cfg.get("CLEAN_XXXX"):
            data += " clean"
        sft = score(rows.get("sft"), "CheXbert-F1-micro-14")
        b = f"`{best}` {score(trained[best], 'CheXbert-F1-micro-14'):.3f}" if best else "–"
        lines.append(f"| `{folder}` | {where} | {prov.get('started', '')[:16]} | {(lambda c: NEW_ID.get(c[:7], c))(prov.get('commit') or cfg.get('GIT_COMMIT', ''))} "
                     f"| {prov.get('run', '')} | {data} | {len(rows)} ({len(trained)}) | {'–' if sft is None else f'{sft:.3f}'} | {b} |")
    Path(out).write_text("\n".join(lines) + "\n")
    print("wrote", out, len(lines) - 6, "runs")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "docs" / "reports" / "runs-index.md")
