"""Seeds 0-2 per variant on IU X-Ray: mean and spread of the scores, and paired bootstrap CIs on the per-study scores.

    python scripts/seed_summary.py OUT_MD RESULTS_JSON [RESULTS_JSON ...]

Rows named <variant>_s<seed> are merged from the files (a row in two files must be identical). For each variant:
CheXbert-F1-micro-14 (a corpus score: mean, sd, min-max over seeds), distinct reports, RadGraph-F1-partial, and the
per-study CheXbert example F1 averaged over its seeds, compared study by study with the always-normal floor, with
dapo and with the variant's own control (`vs`), by a paired bootstrap (95% CI of the mean difference).
"""
import json
import sys

import numpy as np

META = {"provenance", "probe", "probe_ablation", "probe_test", "strata"}
VS = {"value": "sum", "value_sentence": "value"}          # the notebook's `vs` (VARIANTS, cell 3)


def load(paths):
    rows, ab = {}, None
    for p in paths:
        R = json.load(open(p))
        a = R.get("strata", {}).get("abnormal")
        assert ab is None or a is None or a == ab, f"another test set in {p}"
        ab = ab or a
        for k, v in R.items():
            if k in META:
                continue
            assert rows.setdefault(k, v) == v, f"{k} differs in {p}"
    return rows, np.array(ab, bool)


def boot(d, n=10000, seed=0):
    """Mean of d and the 95% CI of that mean, resampling studies."""
    i = np.random.default_rng(seed).integers(0, len(d), (n, len(d)))
    m = d[i].mean(1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def main(out, paths):
    R, ab = load(paths)
    seeds = {}
    for k in R:
        if k[-3:-1] == "_s" and k[-1].isdigit():
            seeds.setdefault(k[:-3], []).append(k)
    ex = lambda k: np.array(R[k]["per_study"]["example_f1"], float)  # noqa: E731
    avg = {v: np.mean([ex(k) for k in ks], 0) for v, ks in seeds.items()}
    floor = ex("floor_most_common")
    fm = lambda d: f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]" + (" *" if d[1] > 0 or d[2] < 0 else "")  # noqa: E731
    L = ["# IU X-Ray: seeds 0-2 per variant", "",
         f"From {', '.join(f'`{p}`' for p in paths)}. All rows from session 1's SFT (the `sft` row is the same in "
         "every file). Test: 590 studies. CheXbert-F1-micro-14 is a corpus score, so only its spread over seeds is "
         "shown; the CIs are on the per-study CheXbert example F1, averaged over the variant's seeds, paired by study "
         "(10,000 resamples; * = the CI excludes 0). **Abnormal**: the same, on the "
         f"{ab.sum()} studies whose reference names any of the 12 pathologies, where a normal template scores 0: the "
         "headline, since it cannot be met by always writing a normal report.", "",
         f"Floors: always-normal CheXbert-F1-micro-14 {R['floor_most_common']['metrics']['CheXbert-F1-micro-14']:.3f}, "
         f"example F1 {floor.mean():.3f}; SFT {R['sft']['metrics']['CheXbert-F1-micro-14']:.3f} / "
         f"{ex('sft').mean():.3f}.", "",
         "| Variant | seeds | example F1, abnormal | abnormal vs dapo | F1-micro-5 | F1-micro-14 mean ± sd (min-max) | distinct reports | RadGraph | example F1 | vs floor | vs dapo | vs own control |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    order = sorted(seeds, key=lambda v: -np.mean([R[k]["metrics"]["CheXbert-F1-micro-14"] for k in seeds[v]]))
    for v in order:
        ks = sorted(seeds[v])
        m = np.array([R[k]["metrics"]["CheXbert-F1-micro-14"] for k in ks])
        dist = "/".join(str(R[k]["metrics"]["distinct_reports"]) for k in ks)
        rg = np.mean([R[k]["metrics"]["RadGraph-F1-partial"] for k in ks])
        own = fm(boot(avg[v] - avg[VS[v]])) + f" ({VS[v]})" if v in VS and VS[v] in avg else "–"
        m5 = np.mean([R[k]["metrics"]["CheXbert-F1-micro-5"] for k in ks])
        abn = f"{avg[v][ab].mean():.3f} | {'–' if v == 'dapo' else fm(boot(avg[v][ab] - avg['dapo'][ab]))} | {m5:.3f}"
        L.append(f"| `{v}` | {len(ks)} | {abn} | {m.mean():.3f} ± {m.std(ddof=1) if len(m) > 1 else 0:.3f} ({m.min():.3f}-{m.max():.3f}) "
                 f"| {dist} | {rg:.3f} | {avg[v].mean():.3f} | {fm(boot(avg[v] - floor))} "
                 f"| {'–' if v == 'dapo' else fm(boot(avg[v] - avg['dapo']))} | {own} |")
    open(out, "w").write("\n".join(L) + "\n")
    print("wrote", out, len(order), "variants")


if __name__ == "__main__":
    d = boot(np.ones(50))                      # self-check: a constant difference has a zero-width CI at its value
    assert abs(d[0] - 1) < 1e-12 and abs(d[1] - 1) < 1e-12 and abs(d[2] - 1) < 1e-12
    main(sys.argv[1], sys.argv[2:])
