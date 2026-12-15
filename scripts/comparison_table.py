"""The comparison table (E51): the rows a run measured on v2's test split, then rows quoted from papers.

    python scripts/comparison_table.py RESULTS_JSON OUT_MD

Measured rows share one scorer, the notebook's evaluate: v2's own rows, and the ext_ rows it scored from other
methods' reports (v1 re-run on v2's split, released baselines, zero-shot models). Quoted rows come from
data/quoted_iu_xray.json, each with the table it was copied from. They are grouped by setting: R2Gen's 7:1:2 split, or
another split, section or unit, which is not comparable with ours. Tables use the notebook's own md_table.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_notebook import notebook_namespace  # noqa: E402

QUOTED = Path(__file__).resolve().parent.parent / "data" / "quoted_iu_xray.json"
COLS = ["BLEU-1", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr", "CheXbert-F1-micro-14", "CheXbert-F1-micro-5",
        "CheXbert-example-F1-abnormal", "RadGraph-F1-partial"]   # X13: a constant normal report gets 0.54 on 14 labels


def tables(R, quoted):
    """[(caption, DataFrame)]: the measured rows, then the quoted rows on R2Gen's split, then the others."""
    ab = np.array(R.get("strata", {}).get("abnormal", []), dtype=bool)   # references with any of the 12 pathologies
    measured = {n: {**r["metrics"], "CheXbert-example-F1-abnormal":
                    float(np.mean(np.array(r["per_study"]["example_f1"])[ab])) if ab.any() else np.nan}
                for n, r in R.items() if isinstance(r, dict) and "metrics" in r}
    caption = "Measured on v2's test split, one scorer" + (f"; abnormal: the {ab.sum()} studies whose reference has any "
                                                            "of the 12 pathologies" if ab.any() else "")
    out = [(caption, pd.DataFrame.from_dict(measured, orient="index").reindex(columns=COLS))]
    for same, caption in ((True, "Quoted, R2Gen's 7:1:2 split"), (False, "Quoted, another setting: not comparable")):
        rows = {q["method"]: {**{k: v / q.get("scale", 1) for k, v in q["metrics"].items()},
                              "also reported": q.get("also", ""), "setting": q["setting"], "source": f"{q['paper']}, {q['table']}"}
                for q in quoted["rows"] if q["r2gen_split"] is same}
        out.append((caption, pd.DataFrame.from_dict(rows, orient="index").reindex(
            columns=COLS[:5] + ["also reported", "setting", "source"])))
    return out


def main(results, out):
    R, quoted = json.loads(Path(results).read_text()), json.loads(QUOTED.read_text())
    md_table = notebook_namespace(tempfile.mkdtemp())["md_table"]
    parts = [f"# Comparison table (E51)\n\nMeasured: `{results}`. Quoted: `data/quoted_iu_xray.json` ({quoted['checked']})."]
    parts += [f"## {caption}\n\n{md_table(df)}" for caption, df in tables(R, quoted)]
    parts.append("## Not quoted\n\n" + "\n".join(f"- **{k}:** {v}" for k, v in quoted["not_quoted"].items()))
    Path(out).write_text("\n\n".join(parts) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
