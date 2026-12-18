"""FORA and CheXpert Plus (shrunk to 1024 px on the cluster) as the CSV the notebook reads with DATA=annotation:
uid, split, report, images (';'-joined, relative to IMAGE_ROOT = ~/data), plus patient for audits.
Runs on the cluster (docs/hpc/PLAN.md §5):  python make_annotations.py [--data ~/data] [--out ~/data/annotations]

Rules (2026-12-18; to confirm with Yogesh sir):
- report = the Findings section only, whitespace collapsed, as IU-Xray in R2Gen's split;
- two views as the notebook's IU loader picks them: a frontal first, then a lateral, else another view;
- splits by whole patients, seed 0. FORA: test = patients of its official val up to >= 2,000 studies, the rest of
  its val -> "holdout" (the notebook ignores it); val = patients of its train up to >= 1,000 studies.
  CheXpert Plus: test = its official valid studies + train patients up to >= 2,000; val as FORA's;
- rows shuffled (seed 0), so the first N of a split (MAX_STUDIES=N) is a random sample of it.
The CSVs hold report text: they stay on the cluster, never in the repo or any public place.
"""
import argparse, glob, json, os, random, time

import pandas as pd

SEED, N_TEST, N_VAL = 0, 2000, 1000
FORA_RANK = {"PA": 0, "AP": 1, "frontal-?": 2, "lateral": 3}  # best frontal first; anything else after


def two_views(paths, kinds):
    """As the IU loader: a frontal first (or a lateral, or any), then a lateral, else another view."""
    fr = [p for p, k in zip(paths, kinds) if k == "frontal"]
    la = [p for p, k in zip(paths, kinds) if k == "lateral"]
    first = (fr or la or list(paths))[0]
    second = next((p for p in la + fr + list(paths) if p != first), None)
    return [first] + ([second] if second else [])  # one image: the notebook repeats it


def by_patient(df, pool, n, rng):
    """Whole patients of df[pool], in a seeded random order, until they hold >= n studies."""
    counts = df[pool].groupby("patient").size()
    pats = sorted(counts.index)
    rng.shuffle(pats)
    take, total = set(), 0
    for p in pats:
        if total >= n:
            break
        take.add(p)
        total += counts[p]
    return take


def fora(data, rng):
    rep = pd.concat(pd.read_csv(p, usecols=["patient_uid", "study_uid", "split", "findings"])
                    for p in sorted(glob.glob(f"{data}/fora/reports/*.csv")))
    meta = pd.concat(pd.read_csv(p, usecols=["study_uid", "file", "view"])
                     for p in sorted(glob.glob(f"{data}/fora/metadata/*.csv")))
    meta["path"] = "fora_1024/" + meta.file.str.split("::").str[1].str.replace(r"\.jls$", ".jpg", regex=True)
    meta["kind"] = meta.view.map(lambda v: "frontal" if v in ("PA", "AP", "frontal-?") else
                                 "lateral" if v == "lateral" else "other")
    meta = meta.assign(rank=meta.view.map(lambda v: FORA_RANK.get(v, 9))).sort_values(["study_uid", "rank", "path"])
    views = {s: ";".join(two_views(list(g.path), list(g.kind))) for s, g in meta.groupby("study_uid", sort=False)}
    df = pd.DataFrame({"uid": rep.study_uid.values, "patient": rep.patient_uid.values,
                       "official": rep.split.values, "report": rep.findings.values})
    df["images"] = df.uid.map(views)
    assert df.images.notna().all(), "a FORA study has no image"
    test = by_patient(df, df.official.eq("val"), N_TEST, rng)
    val = by_patient(df, df.official.eq("train"), N_VAL, rng)
    df["split"] = [("test" if p in test else "holdout") if o == "val" else ("val" if p in val else "train")
                   for p, o in zip(df.patient, df.official)]
    return df


def chexpert(data, rng):
    c = pd.read_csv(glob.glob(f"{data}/chexpert_plus/df_chexpert_plus_*.csv")[0],
                    usecols=["path_to_image", "split", "section_findings", "frontal_lateral"])
    c = c[c.section_findings.fillna("").str.strip().ne("")].copy()
    c["study"] = c.path_to_image.str.rsplit("/", n=1).str[0]
    c["patient"] = c.path_to_image.str.split("/").str[1]
    c["path"] = "chexpert_plus_1024/PNG/" + c.path_to_image.str.replace(r"\.(png|jpg)$", ".jpg", regex=True)
    c["kind"] = c.frontal_lateral.str.lower().map({"frontal": "frontal", "lateral": "lateral"}).fillna("other")
    c = c.sort_values(["study", "path"])
    # each image row carries its own report (patient_report_date_order); in some study folders they differ (often only
    # in de-identified dates), so a study keeps the first image's report and only the images written up in it
    c["norm"] = [" ".join(t.split()) for t in c.section_findings]
    rows, dropped = [], 0
    for s, g in c.groupby("study", sort=False):
        same = g[g.norm == g.norm.iat[0]]
        dropped += len(g) - len(same)
        rows.append({"uid": s.replace("/", "_"), "patient": g.patient.iat[0], "official": g.split.iat[0],
                     "report": g.section_findings.iat[0], "images": ";".join(two_views(list(same.path), list(same.kind)))})
    print(f"CheXpert Plus: {dropped} images left out: their own report differs from their study's first one")
    df = pd.DataFrame(rows)
    official = df.official.eq("valid")
    test = set(df.patient[official]) | by_patient(df, ~official, N_TEST - int(official.sum()), rng)
    val = by_patient(df, ~official & ~df.patient.isin(test), N_VAL, rng)
    df["split"] = ["test" if p in test else "val" if p in val else "train" for p in df.patient]
    return df


def check(name, df, data, tok, rng):
    """Asserts the rules above; returns the summary written beside the CSV."""
    df["report"] = [" ".join(r.split()) if isinstance(r, str) else "" for r in df.report]
    assert df.uid.is_unique and df.report.str.len().gt(0).all(), f"{name}: duplicate study or empty report"
    n_img = df.images.str.count(";") + 1
    assert n_img.between(1, 2).all(), f"{name}: a study without 1-2 images"
    held = {"val", "valid"}  # official held-out splits never reach our train or val
    assert not (df.official.isin(held) & df.split.isin(["train", "val"])).any(), f"{name}: official val in train/val"
    pats = df[df.split != "holdout"].groupby("patient").split.nunique()
    assert (pats == 1).all(), f"{name}: {int((pats > 1).sum())} patients in two splits"
    sample = rng.sample(sorted(p for ims in df.images for p in ims.split(";")), 500)
    missing = [p for p in sample if not os.path.exists(os.path.join(data, p))]
    assert not missing, f"{name}: images missing, e.g. {missing[:3]}"
    n_tok = pd.Series([len(e.ids) + 1 for e in tok.encode_batch(list(df.report), add_special_tokens=False)])  # + EOS
    summary = {
        "studies": df.split.value_counts().to_dict(),
        "patients": df.groupby("split").patient.nunique().to_dict(),
        "two_images": int((n_img == 2).sum()),
        "tokens_qwen3": {"median": int(n_tok.median()), "p95": int(n_tok.quantile(.95)), "p99": int(n_tok.quantile(.99)),
                         "over_96": round(float((n_tok > 96).mean()), 4), "over_160": round(float((n_tok > 160).mean()), 4)},
        "seed": SEED, "made": time.strftime("%Y-%m-%d %H:%M"),
    }
    print(name, json.dumps(summary))
    for _, r in df.sample(2, random_state=SEED).iterrows():
        print(f"  e.g. [{r.split}] {r.images} | {r.report[:160]}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="~/data")
    ap.add_argument("--out", default="~/data/annotations")
    a = ap.parse_args()
    data, out = os.path.expanduser(a.data), os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    from tokenizers import Tokenizer  # not transformers: importing torch takes minutes on the shared disk
    tok = Tokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")  # the writer's tokenizer: MAX_NEW counts these
    for name, make in (("fora", fora), ("chexpert_plus", chexpert)):
        df = make(data, random.Random(SEED))
        summary = check(name, df, data, tok, random.Random(SEED))
        df = df.sample(frac=1, random_state=SEED)  # a split's first N rows are a random sample of it
        df[["uid", "split", "report", "images", "patient"]].to_csv(f"{out}/{name}.csv.part", index=False)
        os.replace(f"{out}/{name}.csv.part", f"{out}/{name}.csv")
        json.dump(summary, open(f"{out}/{name}.json", "w"), indent=1)
    print("ALL DONE")


if __name__ == "__main__":
    main()
