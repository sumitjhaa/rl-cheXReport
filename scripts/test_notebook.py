"""Checks on the notebook's code without running it: pytest scripts/ (CPU, seconds, no data, no downloads).

The cells before "## Run everything" only define functions (and run the notebook's own self-checks), so the
fixture executes them and the tests call the RL maths with hand-computed answers. Ported from the first engine's
tests (git show a1e7c6a:smallrl/tests/test_rl_objectives.py), whose derivations are in git history.
"""
import base64
import itertools
import json
import math
import os
import shutil
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.testing import assert_close

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "smallrl" / "chexreport_v2.ipynb"
ALL = ["scst", "rloo", "grpo", "drgrpo", "dapo", "gspo", "cispo"]
T = lambda *rows: torch.tensor(rows, dtype=torch.float64)  # noqa: E731


def notebook_namespace(out):
    """Run the notebook's library cells (everything before "## Run everything") with RUN=smoke; return their names."""
    os.environ["RUN"], os.environ["OUT"] = "smoke", str(out)
    code = []
    for cell in json.loads(NOTEBOOK.read_text())["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "markdown" and src.startswith("## Run everything"):
            break
        if cell["cell_type"] == "code":
            code.append(src)
    ns = {"__name__": "notebook"}
    exec(compile("\n\n".join(code), str(NOTEBOOK), "exec"), ns)
    return ns


def _reproduction(name):
    """A reproduction script's library part (everything before its '# ## Run' cell), as a namespace."""
    src = ROOT / "reproduce" / f"{name}.py"
    ns = {"__name__": name}
    exec(compile(src.read_text().split("\n# ## Run\n")[0], str(src), "exec"), ns)
    return ns


@pytest.fixture(scope="module")
def nb(tmp_path_factory):
    return notebook_namespace(tmp_path_factory.mktemp("out"))


def test_atomic_write_keeps_the_old_file_when_stopped_mid_write(nb, tmp_path):
    path = tmp_path / "results.json"
    nb["atomic"](path, lambda p: p.write_text("old"))

    def stopped(p):                          # a job killed by its time limit while writing
        p.write_text("half")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        nb["atomic"](path, stopped)
    assert path.read_text() == "old"


def grad_of(nb, algo, new, old, adv, mask, denom, ref=None):
    new = new.clone().requires_grad_(True)
    nb["policy_loss"](new, old, adv, mask, algo, denom, ref).backward()
    return new.grad


def test_embedded_split_matches_the_data_file(nb):
    ref = json.loads((ROOT / "data" / "iu_r2gen_split.json").read_text())
    got = {k: list(itertools.accumulate(v)) for k, v in json.loads(zlib.decompress(base64.b64decode(nb["SPLIT"]))).items()}
    assert {k: sorted(ref[k]) for k in ("train", "val", "test")} == got


def test_drgrpo_advantages_subtract_the_mean_only(nb):
    assert_close(nb["advantages"](T([1., 0., 0., 1.]), "drgrpo"), T([0.5, -0.5, -0.5, 0.5]))


def test_grpo_advantages_divide_by_unbiased_std(nb):
    assert_close(nb["advantages"](T([1., 0., 0., 1.]), "grpo"), T([0.5, -0.5, -0.5, 0.5]) / (math.sqrt(1 / 3) + 1e-4))


def test_rloo_baseline_is_the_mean_of_the_others(nb):
    assert_close(nb["advantages"](T([1., 2., 3.]), "rloo"), T([-1.5, 0., 1.5]))


def test_scst_baseline_is_the_greedy_reward(nb):
    assert_close(nb["advantages"](T([1., 2.]), "scst", torch.tensor([1.5], dtype=torch.float64)), T([-0.5, 0.5]))


def test_reward_scale(nb):
    """The std division makes grpo scale-free; drgrpo's advantages follow the reward's scale."""
    r, g = T([1., 2., 3., 4.]), nb["advantages"]
    assert_close(g(10 * r, "grpo"), g(r, "grpo"), rtol=1e-3, atol=0)
    assert_close(g(10 * r, "drgrpo"), 10 * g(r, "drgrpo"))


def test_informative_drops_constant_groups(nb):
    a = nb["advantages"](T([1., 1., 1.], [0., 1., 0.]), "drgrpo").reshape(-1, 1)
    assert nb["informative"](a, torch.ones_like(a), 3).tolist() == [False] * 3 + [True] * 3


@pytest.mark.parametrize("algo,expected", [("dapo", 3), ("cispo", 3), ("drgrpo", 6), ("grpo", 2), ("gspo", 2),
                                           ("scst", 2), ("rloo", 2)])
def test_loss_denominator(nb, algo, expected):
    assert float(nb["loss_denominator"](algo, T([1, 1, 0], [1, 0, 0]), 3)) == expected


def test_grpo_on_policy_gradient(nb):
    """Per-report token mean, summed over reports, over the denominator: -A_i / (len_i * denom) on valid tokens."""
    z = torch.zeros(2, 2, dtype=torch.float64)
    assert_close(grad_of(nb, "grpo", z, z, T(1., -1.), T([1, 1], [1, 0]), 2.0), T([-0.25, -0.25], [0.5, 0.]))


def test_clip_contrast_at_ratio_1_25(nb):
    """1.25 is outside grpo's 1.2 but inside dapo's clip-higher 1.28."""
    new, old, one = T([math.log(1.25)]), torch.zeros(1, 1, dtype=torch.float64), T([1.])
    assert float(grad_of(nb, "grpo", new, old, T(1.), one, 1.0).abs().sum()) == 0.0
    assert float(grad_of(nb, "dapo", new, old, T(1.), one, 1.0).abs().sum()) > 0.0


def test_negative_advantage_is_not_clipped_from_above(nb):
    new, old, one = T([math.log(1.5)]), torch.zeros(1, 1, dtype=torch.float64), T([1.])
    assert float(nb["policy_loss"](new, old, T(-1.), one, "dapo", 1.0)) == pytest.approx(1.5)
    assert float(grad_of(nb, "dapo", new, old, T(-1.), one, 1.0).abs().sum()) > 0.0


def test_gspo_clips_the_length_normalised_sequence_ratio(nb):
    old, mask = torch.zeros(1, 2, dtype=torch.float64), T([1., 1.])
    assert float(grad_of(nb, "gspo", T([0.1, 0.3]), old, T(1.), mask, 1.0).abs().sum()) == 0.0   # exp(0.2) > 1 + 4e-4
    assert float(grad_of(nb, "gspo", T([1e-5, 1e-5]), old, T(1.), mask, 1.0).abs().sum()) > 0.0


def test_cispo_keeps_the_gradient_with_a_capped_weight(nb):
    g = grad_of(nb, "cispo", T([math.log(10.)]), torch.zeros(1, 1, dtype=torch.float64), T(1.), T([1.]), 1.0)
    assert_close(g, T([-4.0]))


def test_drgrpo_weighs_tokens_equally_grpo_favours_short_reports(nb):
    z, mask, adv = torch.zeros(2, 4, dtype=torch.float64), T([1, 1, 1, 1], [1, 0, 0, 0]), T(1., 1.)
    gd = grad_of(nb, "drgrpo", z, z, adv, mask, nb["loss_denominator"]("drgrpo", mask, 4))
    assert torch.unique(gd[mask.bool()]).numel() == 1
    gg = grad_of(nb, "grpo", z, z, adv, mask, nb["loss_denominator"]("grpo", mask, 4))
    assert_close(gg[1, 0], 4 * gg[0, 0])


def test_grpo_kl_term(nb):
    new, mask, loss = T([0.3, -0.2]), T([1., 1.]), nb["policy_loss"]
    assert_close(loss(new, new, T(1.), mask, "grpo", 1.0, ref=new), loss(new, new, T(1.), mask, "grpo", 1.0))
    k3 = 0.04 * (math.exp(-0.5) + 0.5 - 1)          # per token; the report's token mean is the same value
    assert float(loss(new, new, T(0.), mask, "grpo", 1.0, ref=new - 0.5)) == pytest.approx(k3)


def test_token_level_advantages_equal_report_level_when_constant(nb):
    """Per-sentence credit (E26) hands policy_loss an (N, T) advantage; a constant row must match the (N,) form."""
    torch.manual_seed(2)
    new, adv, mask = torch.randn(3, 4, dtype=torch.float64), torch.randn(3, dtype=torch.float64), torch.ones(3, 4, dtype=torch.float64)
    for algo in ALL:
        assert_close(nb["policy_loss"](new, new + 0.01, adv, mask, algo, 3.0),
                     nb["policy_loss"](new, new + 0.01, adv[:, None].expand(3, 4), mask, algo, 3.0))


@pytest.mark.parametrize("algo", ALL)
def test_micro_batches_add_up(nb, algo):
    torch.manual_seed(0)
    new = torch.randn(4, 5, dtype=torch.float64)
    old = new + 0.01 * torch.randn(4, 5, dtype=torch.float64)
    adv, mask = torch.randn(4, dtype=torch.float64), (torch.rand(4, 5) > 0.4).double()
    mask[:, 0] = 1
    denom, f = nb["loss_denominator"](algo, mask, 5), nb["policy_loss"]
    whole = f(new, old, adv, mask, algo, denom, ref=old)
    halves = sum(f(new[s], old[s], adv[s], mask[s], algo, denom, ref=old[s]) for s in (slice(0, 2), slice(2, 4)))
    assert_close(halves, whole)


@pytest.mark.parametrize("algo", ALL)
def test_masked_positions_do_not_matter(nb, algo):
    """float32 on purpose: exp(100) overflows there, so unmasked padding would give inf * 0 = nan."""
    torch.manual_seed(1)
    new = torch.randn(3, 4)
    old = new + 0.01 * torch.randn(3, 4)
    adv, mask = torch.randn(3), T([1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 1, 0]).float()
    denom, f = nb["loss_denominator"](algo, mask, 4), nb["policy_loss"]
    junk_new, junk_old = new.masked_fill(mask == 0, 50.), old.masked_fill(mask == 0, -50.)
    assert_close(f(junk_new, junk_old, adv, mask, algo, denom, ref=junk_old), f(new, old, adv, mask, algo, denom, ref=old))


def test_gdpo_is_batch_normalised_and_sum_is_plain(nb):
    comps = {"a": [0.1, 0.5, 0.9, 0.2, 0.2, 0.3], "b": [1.0, 0.0, 1.0, 0.0, 1.0, 1.0]}
    m = nb["mix"](comps, 3, "gdpo")
    assert abs(m.mean()) < 1e-9 and abs(m.std() - 1) < 1e-3
    assert_close(torch.tensor(nb["mix"](comps, 3, "sum")), torch.tensor(comps["a"]) + torch.tensor(comps["b"]),
                 check_dtype=False)


def test_random_reward_is_reproducible_and_salted(nb):
    studies = [{"uid": "42", "report": "x"}] * 4
    a, b = (nb["reward_terms"](["x"] * 4, studies, ["random"], salt=s)["random"] for s in (1, 1))
    c = nb["reward_terms"](["x"] * 4, studies, ["random"], salt=2)["random"]
    assert (a == b).all() and not (a == c).all()


def _encode_split(split):
    """The notebook's SPLIT format: sorted uids, delta-encoded, JSON, zlib, base64."""
    deltas = {k: [b - a for a, b in zip([0] + sorted(v), sorted(v))] for k, v in split.items()}
    return base64.b64encode(zlib.compress(json.dumps(deltas).encode())).decode()


def test_load_iu_picks_views_and_keeps_the_split(nb, tmp_path, monkeypatch):
    """Frontal first and lateral second; two laterals when there is no frontal; a lone frontal is repeated."""
    from PIL import Image
    (tmp_path / "images").mkdir()
    rows = [(1, "f1.png", "Frontal"), (1, "l1.png", "Lateral"), (2, "l2a.png", "Lateral"), (2, "l2b.png", "Lateral"),
            (3, "f3.png", "Frontal")]
    for _, name, _ in rows:
        Image.new("RGB", (4, 4)).save(tmp_path / "images" / name)
    (tmp_path / "indiana_projections.csv").write_text("uid,filename,projection\n" +
                                                      "".join(f"{u},{n},{p}\n" for u, n, p in rows))
    (tmp_path / "indiana_reports.csv").write_text(
        "uid,indication,findings,impression\n1,Chest  pain,Heart  normal.,x\n2,,Lungs clear.,y\n3,XXXX cough,No effusion.,z\n")
    monkeypatch.setitem(nb["CFG"], "IU_DIR", str(tmp_path))
    monkeypatch.setitem(nb, "SPLIT", _encode_split({"train": [1, 2], "val": [], "test": [3]}))
    out = nb["load_iu"]()
    names = {s["uid"]: [p.name for p in s["images"]] for v in out.values() for s in v}
    assert names == {"1": ["f1.png", "l1.png"], "2": ["l2a.png", "l2b.png"], "3": ["f3.png", "f3.png"]}
    assert [s["uid"] for s in out["train"]] == ["1", "2"] and out["train"][0]["report"] == "Heart normal."
    want = {k: [(s["uid"], s["report"], s["images"]) for s in v] for k, v in out.items()}   # E51: all see what v2 sees
    studies, idx = _reproduction("rl_acrgnet")["load_r2gen"](tmp_path, {"train": [1, 2], "val": [], "test": [3]})
    assert {k: [(str(studies[i]["uid"]), studies[i]["report"], studies[i]["images"]) for i in v] for k, v in idx.items()} == want
    ann = _reproduction("baselines")["annotation"](tmp_path, {"train": [1, 2], "val": [], "test": [3]})
    assert {k: [(e["id"], e["report"], [Path(p) for p in e["image_path"]]) for e in v] for k, v in ann.items()} == want
    assert [e["indication"] for e in ann["train"] + ann["test"]] == ["Chest pain", "", "XXXX cough"]   # chexagent's prompt
    monkeypatch.setitem(nb, "SPLIT", _encode_split({"train": [1, 4], "val": [], "test": []}))
    with pytest.raises(ValueError, match="study 4"):
        nb["load_iu"]()


def test_load_annotation_reads_r2gen_json_and_csv(nb, tmp_path):
    """The loader for bigger data: R2Gen's annotation.json ('valid' means val) or a CSV; one image is repeated."""
    from PIL import Image
    for name in ("a0.png", "a1.png", "b0.png", "c0.png", "c1.png"):
        Image.new("RGB", (4, 4)).save(tmp_path / name)
    ann = {"train": [{"id": "a", "report": "Heart  normal.", "image_path": ["a0.png", "a1.png"]}],
           "valid": [{"id": "b", "report": "No effusion.", "image_path": ["b0.png"]}], "test": []}
    (tmp_path / "annotation.json").write_text(json.dumps(ann))
    out = nb["load_annotation"](tmp_path / "annotation.json", tmp_path)
    assert out["train"][0]["report"] == "Heart normal."
    assert [p.name for p in out["val"][0]["images"]] == ["b0.png", "b0.png"]
    (tmp_path / "ann.csv").write_text("uid,split,report,images\nc,test,Lungs clear.,c0.png;c1.png\n")
    assert [p.name for p in nb["load_annotation"](tmp_path / "ann.csv", tmp_path)["test"][0]["images"]] == ["c0.png", "c1.png"]
    ann["train"][0]["image_path"] = ["missing.png"]
    (tmp_path / "annotation.json").write_text(json.dumps(ann))
    with pytest.raises(AssertionError, match="images missing"):
        nb["load_annotation"](tmp_path / "annotation.json", tmp_path)


def test_example_f1_conventions(nb):
    h = np.array([[1, 0, 0], [0, 0, 0], [1, 1, 0]])
    r = np.array([[1, 0, 0], [0, 0, 0], [1, 0, 1]])
    assert np.allclose(nb["example_f1"](h, r), [1.0, 1.0, 0.5])      # both empty = agreement; 2*1/(2+2)


def test_floors(nb):
    """The nearest neighbour is found by cosine on mean-pooled features; the other floor is the modal report."""
    feats = {i: torch.zeros(2, 4, 3, dtype=torch.float16) for i in range(4)}
    for i, axis in enumerate([0, 1, 1, 0]):
        feats[i][..., axis] = 1.0
    splits = {"train": [{"uid": 0, "report": "A"}, {"uid": 1, "report": "B"}, {"uid": 2, "report": "B"}],
              "test": [{"uid": 3, "report": "?"}]}
    floors = nb["floor_reports"](feats, splits)
    assert floors["nearest"] == ["A"] and floors["most_common"] == ["B"]


def test_image_tokens_sit_at_word_vector_scale(nb):
    """Image tokens are RMS-scaled to the LM's word vectors, whatever the projector does. Unscaled, a N(0,1) view
    vector made them 8-33x larger, and SmolLM2's activations then overflowed fp16 on a T4."""
    class TinyLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(50, 16)
            torch.nn.init.normal_(self.emb.weight, std=0.03)

        def get_input_embeddings(self):
            return self.emb

    torch.manual_seed(0)
    w = nb["Writer"](TinyLM())
    assert torch.all(w.view.weight == 0)
    w.proj[2].weight.data *= 100.0                       # a projector that has drifted far from word scale
    out = w.prefix(torch.randn(3, 2, 4, 768) * 7, torch.tensor([[1, 2]]))
    assert out.shape == (3, 2 * 4 + 2, 16)
    vis_rms = out[:, :8].pow(2).mean(-1).sqrt()          # per image token
    word_rms = w.lm.emb.weight.pow(2).mean().sqrt()
    assert torch.allclose(vis_rms, word_rms.expand_as(vis_rms), rtol=1e-3)
    assert torch.equal(out[:, 8:], w.lm.emb(torch.tensor([[1, 2]])).expand(3, -1, -1))   # prompt untouched


def test_evaluate_reports_precision_recall_and_a_bleu_only_interval(nb, monkeypatch):
    """Reviewer 1 asked for CheXbert P/R/F1; the BLEU-4 interval must not re-run METEOR per resample."""
    eff, nf = nb["LABELS"].index("Pleural Effusion"), nb["LABELS"].index("No Finding")

    class FakeScorer:                       # 'effusion' -> Pleural Effusion, anything else -> No Finding
        cx, rg = True, None

        def labels(self, texts):
            out = np.zeros((len(texts), 14), np.int64)
            for i, t in enumerate(texts):
                out[i, eff if "effusion" in t else nf] = 1
            return out

        def ref_labels(self, studies):
            return self.labels([s["report"] for s in studies])

        def embed(self, texts):             # letter counts at unit length: enough for set_sim's cosines
            v = np.array([[t.count(c) for c in "abcdefghijklmnopqrstuvwxyz"] for t in texts], np.float32) + 1e-3
            return v / np.linalg.norm(v, axis=1, keepdims=True)

    monkeypatch.setitem(nb, "scorer", FakeScorer())
    refs = ["small left effusion .", "lungs are clear .", "lungs are clear .", "right effusion ."]
    hyps = ["left effusion .", "lungs are clear .", "small effusion .", "heart is normal ."]
    out, per = nb["evaluate"](hyps, [{"uid": str(i), "report": r} for i, r in enumerate(refs)], refs)
    assert abs(out["CheXbert-P-micro-14"] - 0.5) < 1e-9 and abs(out["CheXbert-R-micro-14"] - 0.5) < 1e-9
    assert out["per_label"]["Pleural Effusion"] == {"P": 0.5, "R": 0.5, "F1": 0.5, "n_ref": 2}
    assert len(per["example_f1"]) == 4 and "METEOR_error" not in str(out["CI95_BLEU-4"])
    lo, hi = out["CI95_BLEU-4"]
    assert 0.0 <= lo <= hi <= 1.0


def test_privileged_weights_keep_the_sign_and_each_reports_total(nb):
    """E63: the reward sets each token's direction, the privileged writer only its size (mean 1 per report)."""
    gap, valid = T([1.0, 0.0, -1.0, 5.0]), T([1.0, 1.0, 1.0, 0.0])
    up = nb["privileged_weights"](T(2.0), gap, valid, 1.0, 2.0)
    down = nb["privileged_weights"](T(-2.0), gap, valid, 1.0, 2.0)
    assert (up[0, :3] > 0).all() and (down[0, :3] < 0).all() and up[0, 3] == 0 == down[0, 3]
    assert up[0, 0] > up[0, 1] > up[0, 2] and down[0, 0].abs() < down[0, 1].abs() < down[0, 2].abs()
    assert_close(up[0, :3].mean(), torch.tensor(2.0, dtype=torch.float64))
    assert_close(nb["privileged_weights"](T(2.0), torch.zeros(1, 4, dtype=torch.float64), valid, 1.0, 2.0), 2.0 * valid)


def test_wrong_patient_floor_is_a_derangement(nb):
    feats = {i: torch.rand(2, 4, 3) for i in range(9)}
    splits = {"train": [{"uid": i, "report": f"r{i}"} for i in range(3)], "test": [{"uid": i, "report": f"t{i}"} for i in range(3, 9)]}
    wrong = nb["floor_reports"](feats, splits)["wrong_patient"]
    assert sorted(wrong) == sorted(s["report"] for s in splits["test"])
    assert all(w != s["report"] for w, s in zip(wrong, splits["test"]))


def test_calibration_helpers(nb):
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 20000)
    y = rng.uniform(0, 1, 20000) < p                      # calibrated by construction
    assert nb["ece"](y, p) < 0.02 and nb["ece"](y, np.clip(p + 0.3, 0, 1)) > 0.15
    z = rng.normal(0, 2, 20000)
    yz = rng.uniform(0, 1, 20000) < 1 / (1 + np.exp(-z))
    assert abs(nb["fit_temperature"](yz, 2 * z) - 2) < 0.25   # logits twice too confident: T close to 2


def test_holm_and_paired(nb):
    assert np.allclose(nb["holm"]([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    mean, lo, hi, p = nb["paired"]([1.0] * 50, [1.0] * 50)
    assert mean == 0 and p == 1.0
    mean, lo, hi, p = nb["paired"](np.linspace(1, 2, 60), np.zeros(60))
    assert lo > 0 and p < 0.01


def test_at_length_keeps_whole_sentences(nb):
    out = nb["at_length"](["One two three. Four five. Six.", "A very long first sentence here."], [5, 2])
    assert out == ["One two three. Four five.", "A very long first sentence here."]


def test_risk_coverage_rewards_a_confidence_that_tracks_the_score(nb):
    score = np.linspace(0, 1, 100)
    good, bad = nb["risk_coverage"](score, score), nb["risk_coverage"](-score, score)
    assert good["score"][0] > good["score"][-1] and good["area"] > bad["area"]
    assert abs(good["score"][-1] - score.mean()) < 1e-9


def test_samplers(nb, monkeypatch):
    class FakeScorer:
        def ref_labels(self, studies):
            return np.array([[1] + [0] * 13 if s["uid"] in ("a", "b") else [0] * 13 + [1] for s in studies])

    monkeypatch.setitem(nb, "scorer", FakeScorer())
    train = [{"uid": u, "report": u} for u in "abcd"]
    s = nb["Sampler"](train, "abnormal")
    assert s.w.tolist() == [nb["CFG"]["ABNORMAL_W"]] * 2 + [1.0, 1.0] and len(s.draw(2)) == 2
    v = nb["Sampler"](train, "variance")
    v.update(train[:2], [0.0, 1.0, 0.5, 0.5], 2)          # study a varied, study b did not
    v.draw(1)
    assert v.w[0] > v.w[1] and v.w[2] == v.w[3] == v.w[0]  # unseen studies get the current maximum


def test_variant_registry_names_a_matched_control_for_every_variant(nb):
    V, control = nb["VARIANTS"], nb["control"]
    assert {"sft_more", "value_mc", "labeldrop"} <= set(V) and set(nb["CFG"]["VARIANTS"].split(",")) <= set(V)
    assert (control("dapo"), control("value"), control("value_sentence"), control("value_mc")) == ("sft", "sum", "value", "value_sentence")
    assert control("privileged") == control("sft_more") == "dapo"
    assert all(o.get("algo", "dapo") in nb["ALGOS"] for o in V.values())


def test_label_mask_hides_a_reproducible_share_and_keeps_one(nb):
    m = nb["label_mask"]
    assert m(1, 0.0).all() and m(1, 0.0).shape == (14,)
    assert (m(1, 0.25) == m(1, 0.25)).all() and any((m(s, 0.25) != m(1, 0.25)).any() for s in range(2, 6))
    assert all(m(s, 1.0).sum() == 1 for s in range(5))


def test_expected_max_matches_brute_force(nb):
    em = nb["expected_max"]
    assert em([[0.0, 1.0]], 1) == 0.5 and em([[0.0, 1.0]], 2) == 1.0
    x = np.random.default_rng(0).random((3, 5))
    brute = np.mean([np.mean([max(c) for c in itertools.combinations(r, 3)]) for r in x])
    assert abs(em(x, 3) - brute) < 1e-12


def test_perturbations_change_one_known_thing(nb):
    p, t = nb["perturb"], "Left lung is clear. No pneumothorax."
    assert p(t, "laterality") == "right lung is clear. No pneumothorax."
    assert p(t, "negate") == "Left lung is clear. pneumothorax."
    assert p(t, "drop") == "No pneumothorax." and p("One sentence.", "drop") == "One sentence."
    assert p(t, "shuffle") == "No pneumothorax. Left lung is clear."
    assert p(t, "insert").startswith(t) and "pneumothorax" in p(t, "insert")[len(t):]
    with pytest.raises(ValueError):
        p(t, "nonsense")


def test_strata_loops_and_hedges(nb, monkeypatch):
    class FakeScorer:
        def ref_labels(self, studies):
            return np.array([[1] + [0] * 13 if "effusion" in s["report"] else [0] * 13 + [1] for s in studies])

    monkeypatch.setitem(nb, "scorer", FakeScorer())
    st = nb["strata"]([{"report": "effusion"}, {"report": "clear"}], ["clear"])
    assert st["abnormal"].tolist() == [True, False] and st["seen"].tolist() == [False, True]
    assert (st["normal"] == ~st["abnormal"]).all() and (st["unseen"] == ~st["seen"]).all()
    assert nb["has_repeat"]("no focal airspace disease no focal airspace disease") and not nb["has_repeat"]("the heart is normal")
    assert nb["HEDGE"].search("possible atelectasis") and not nb["HEDGE"].search("no pneumothorax")


def test_run_report_states_when_what_and_the_rule_based_observations(nb):
    base = {"CheXbert-example-F1": 0.55, "CheXbert-F1-micro-5": 0.0, "repeat_4gram_rate": 0.0, "hedge_rate": 0.0}
    R = {"floor_most_common": {"metrics": dict(base)},
         "sft": {"metrics": {**base, "repeat_4gram_rate": 0.8}},
         "dapo_s0": {"metrics": dict(base), "train": {"minutes": 2.5, "peak_gb": 4.75}, "finished": "2026-12-15 03:20:00"},
         "metric_check": {"laterality": {"n": 13, "setdist": 0.99, "chexbert": 0.99, "radgraph": 0.95, "BLEU-4": 0.5},
                          "shuffle": {"n": 64, "setdist": 1.0, "chexbert": 0.93, "radgraph": 0.92, "BLEU-4": 0.82}},
         "provenance": [{"run": "canary", "started": "2026-12-15 03:11:21", "config": {"VARIANTS": "dapo,g2", "SEEDS": "0"}}]}
    obs = " ".join(nb["observations"](R))
    assert "1 of 1 trained rows" in obs and "sft 80%" in obs and "g2_s0" in obs        # floor, loops, a row not done
    assert "'laterality' (13 studies) leaves these at 0.9 or more: setdist, chexbert, radgraph." in obs
    assert "keeps the meaning, drops these below 0.9: BLEU-4." in obs                 # shuffle is the control case
    text = nb["run_report"](R)
    assert text.startswith("# Run report: canary, 2026-12-15 03:11:21")
    assert "| dapo_s0 |" in text and "2026-12-15 03:20:00" in text and "## Rewards and BLEU on planted errors" in text


def test_external_reports_come_in_test_order_and_must_cover_the_test_set(nb, tmp_path):
    test = [{"uid": "1"}, {"uid": "2"}]
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    (tmp_path / "a" / "external.json").write_text(json.dumps({"about": "v1", "rows": {"v1": {"2": "b.", "1": "a."}}}))
    assert nb["external_reports"](str(tmp_path / "a"), test) == [("ext_v1", ["a.", "b."], "v1")]
    (tmp_path / "b" / "external_r2gen.json").write_text(json.dumps({"rows": {"r2gen": {"1": "a."}}}))
    with pytest.raises(ValueError, match="no report for 1 of 2 test studies"):
        nb["external_reports"](f"{tmp_path / 'a'},{tmp_path / 'b'}", test)
    (tmp_path / "b" / "external_r2gen.json").write_text(json.dumps({"rows": {"v1": {"1": "a.", "2": "b."}}}))
    with pytest.raises(ValueError, match="a second row named 'v1'"):
        nb["external_reports"](f"{tmp_path / 'a'},{tmp_path / 'b'}", test)
    with pytest.raises(FileNotFoundError, match="does not exist"):        # a wrong mount path is not "no rows"
        nb["external_reports"](str(tmp_path / "not-mounted"), test)


def test_mounted_tries_both_kaggle_layouts(nb, tmp_path, monkeypatch):
    new, old = "/kaggle/input/notebooks/u/run/v2", Path("/kaggle/input/run/v2")
    assert nb["mounted"](new) == Path(new) and nb["mounted"](tmp_path) == tmp_path   # nothing there: kept as set
    monkeypatch.setattr(Path, "exists", lambda self: self == old)
    assert nb["mounted"](new) == old                                                  # the older layout (X31)


def test_kaggle_push_script_carries_its_settings_and_data_files(monkeypatch):
    import subprocess
    import kaggle_push
    calls = []
    monkeypatch.setattr(kaggle_push.subprocess, "run",
                        lambda cmd, **kw: calls.append(cmd) or subprocess.CompletedProcess(cmd, 0, "abc1234", ""))
    kaggle_push.main("script", "reproduce/rl_acrgnet.py", "rl-test", "SPLIT_JSON=@data/iu_r2gen_split.json",
                     "EXTERNAL_FROM=a,b", "GPU=0", "MODEL_FROM=keras/m/keras/v/1", "DATA_FROM=u/carry")
    cmd = next(c for c in calls if "push" in c)
    out = Path(cmd[cmd.index("-p") + 1])
    meta, code = json.loads((out / "kernel-metadata.json").read_text()), (out / "rl_acrgnet.py").read_text()
    shutil.rmtree(out)
    assert meta["kernel_type"] == "script" and meta["kernel_sources"] == ["sumitjha57/a", "sumitjha57/b"]
    assert meta["enable_gpu"] is False and "--accelerator" not in cmd                  # GPU=0: a CPU session
    assert meta["dataset_sources"][1:] == ["u/carry"]
    assert meta["model_sources"] == ["keras/m/keras/v/1"] and all("/" not in k.split("/", 1)[1] for k in meta["kernel_sources"])
    env = {}
    exec(code[:code.index("# %%")].replace("import os", ""), {"os": type("os", (), {"environ": env})})
    assert json.loads(env["SPLIT_JSON"])["test"][:2] == [3030, 38]
    assert env["EXTERNAL"] == "/kaggle/input/notebooks/sumitjha57/a,/kaggle/input/notebooks/sumitjha57/b"
    assert env["GIT_COMMIT"].startswith("abc1234")


def test_baselines_checkpoint_is_the_download_or_the_pth_inside_its_zip(tmp_path):
    import zipfile
    find = _reproduction("baselines")["checkpoint"]
    (tmp_path / "plain").write_bytes(b"not a zip")
    assert find(tmp_path / "plain") == tmp_path / "plain"
    with zipfile.ZipFile(tmp_path / "packed", "w") as z:
        z.writestr("models/model_iu_xray.pth", b"weights")
    assert find(tmp_path / "packed").read_bytes() == b"weights"
    with zipfile.ZipFile(tmp_path / "torch_zip", "w") as z:             # torch saves a checkpoint as a zip, too
        z.writestr("archive/data.pkl", b"pickle")
    assert find(tmp_path / "torch_zip") == tmp_path / "torch_zip"


def test_kaggle_push_fails_when_the_cli_prints_an_error(monkeypatch):
    import subprocess
    import kaggle_push
    said = "Kernel push error: Maximum batch GPU session count of 2 reached."      # seen 2026-12-15, with exit code 0
    monkeypatch.setattr(kaggle_push.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, said, ""))
    with pytest.raises(SystemExit, match="push failed"):
        kaggle_push.main("script", "reproduce/rl_acrgnet.py", "rl-test")


def test_comparison_table_keeps_measured_and_quoted_rows_apart():
    import comparison_table
    R = {"provenance": [{"run": "x"}], "strata": {"abnormal": [True, False, True]},
         "sft": {"metrics": {"BLEU-4": 0.1, "CheXbert-F1-micro-14": 0.3}, "per_study": {"example_f1": [0.2, 1.0, 0.4]}},
         "ext_r2gen": {"metrics": {"BLEU-4": 0.15}, "per_study": {"example_f1": [0.0, 1.0, 0.5]}, "external": "r2gen: ..."}}
    quoted = {"rows": [{"method": "A", "paper": "p", "table": "T1", "r2gen_split": True, "setting": "s", "metrics": {"BLEU-4": 0.2}},
                       {"method": "B", "paper": "q", "table": "T2", "r2gen_split": False, "setting": "t", "scale": 100,
                        "metrics": {"BLEU-4": 6.7}, "also": "F1 30"}]}
    (_, mine), (_, same), (_, other) = comparison_table.tables(R, quoted)
    assert list(mine.index) == ["sft", "ext_r2gen"] and mine.loc["ext_r2gen", "BLEU-4"] == 0.15
    assert mine["CheXbert-example-F1-abnormal"].tolist() == pytest.approx([0.3, 0.25])   # abnormal studies only (X13)
    assert list(same.index) == ["A"] and list(other.index) == ["B"]
    assert other.loc["B", "BLEU-4"] == pytest.approx(0.067) and other.loc["B", "also reported"] == "F1 30"


def test_comparison_table_merges_sessions_and_labels_a_fresh_one(tmp_path):
    import comparison_table
    row = lambda b: {"metrics": {"BLEU-4": b}, "per_study": {"example_f1": [b]}}   # noqa: E731
    files = {"part2/v2": {"strata": {"abnormal": [True]}, "floor": row(0.1), "sft": row(0.2), "dapo_s0": row(0.3)},
             "part3/v2": {"strata": {"abnormal": [True]}, "floor": row(0.1), "sft": row(0.25), "g2_s0": row(0.4)},
             "other/v2": {"strata": {"abnormal": [False]}, "vcrl_s0": row(0.5)},
             "ext/v2": {"strata": {"abnormal": [True]}, "sft": row(0.9), "ext_m": row(0.6)}}
    paths = []
    for name, R in files.items():
        (tmp_path / name).mkdir(parents=True)
        paths.append(tmp_path / name / "results.json")
        paths[-1].write_text(json.dumps(R))
    R = comparison_table.merge(paths[:2])
    assert [k for k in R if k != "strata"] == ["floor", "sft", "dapo_s0", "sft [part3]", "g2_s0 [part3]"]   # equal floor dropped
    assert comparison_table.merge(paths[:1] + [paths[0]]) == files["part2/v2"]   # a resumed copy adds nothing
    with pytest.raises(ValueError, match="other test studies"):
        comparison_table.merge([paths[0], paths[2]])
    R = comparison_table.merge([paths[0], f"ext:{paths[3]}"])   # only its ext_ rows: its own sft is left out
    assert [k for k in R if k != "strata"] == ["floor", "sft", "dapo_s0", "ext_m"] and R["sft"] == row(0.2)


def test_quoted_rows_name_their_source_and_setting():
    q = json.loads((ROOT / "data" / "quoted_iu_xray.json").read_text())
    for r in q["rows"]:
        assert {"method", "paper", "table", "r2gen_split", "setting", "metrics"} <= set(r) and isinstance(r["r2gen_split"], bool)
        assert r["metrics"] or r.get("also"), r["method"]
        assert all(0 < v / r.get("scale", 1) < 1 for v in r["metrics"].values()), r["method"]   # a scale slip shows here


def test_chexagent_text_keeps_the_sentences_and_drops_the_markup():
    said = "[Breathing: Lungs] The lungs are clear. [Everything else: Mediastinal] **Calcified mediastinal lymph nodes are noted.**"
    assert _reproduction("baselines")["plain_text"](said) == "The lungs are clear. Calcified mediastinal lymph nodes are noted."


def test_medgemma_text_keeps_the_findings_section_only():
    plain = _reproduction("baselines")["plain_text"]
    said = "FINDINGS:\nThe heart size is normal. The lungs are clear. IMPRESSION:\nNo acute cardiopulmonary process."
    assert plain(said) == "The heart size is normal. The lungs are clear."
    assert plain("IMPRESSION: No acute process. FINDINGS: Clear lungs.") == "Clear lungs."
    assert plain("IMPRESSION: No acute process.") == "No acute process."      # never an empty report
    assert plain("No significant findings.") == "No significant findings."  # "findings" without a colon is a word


def test_hpc_submit_guard_resubmits_only_a_launch_failure(tmp_path):
    """The guard submits a job again only when SLURM failed it before it could run (job 290992: 0 s), at most 3
    launches; a job that ran, was cancelled or cannot be looked up is left alone. sbatch, sacct and scontrol are stubs."""
    import subprocess
    stubs, repo, calls = tmp_path / "bin", tmp_path / "repo", tmp_path / "calls"
    stubs.mkdir(); (repo / "runs").mkdir(parents=True)
    for name, body in {"sbatch": 'echo "${SLURM_JOB_ID:-none}|$*" >> "$CALLS"; echo $(( $(wc -l < "$CALLS") + 100 ))',
                       "sacct": 'printf "%s" "${SACCT:-}"', "scontrol": 'printf "%s" "${SCONTROL:-}"'}.items():
        (stubs / name).write_text(f"#!/bin/bash\n{body}\n"); (stubs / name).chmod(0o755)

    def run(*args, **env):
        calls.write_text("")
        p = subprocess.run(["bash", str(ROOT / "scripts" / "hpc_submit.sh"), "chex-x", "01:00:00", *map(str, args)],
                           env={**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}", "REPO": str(repo),
                                "CALLS": str(calls), **env}, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        return calls.read_text().splitlines(), p.stdout.strip().splitlines()[-1]

    sent, out = run()   # a first submit: the job, then its guard
    assert sent == ["none|--parsable -J chex-x -t 01:00:00 hpc_run.sbatch",
                    "none|--parsable -p small -c 1 --mem=1G -t 00:05:00 -J chex-x-guard -o runs/slurm-%x-%j.out "
                    "--dependency=afternotok:101 --kill-on-invalid-dep=yes --wrap bash hpc_submit.sh chex-x 01:00:00 1 101"]
    assert out == "101"
    sent, _ = run(1, 290992, SACCT="FAILED|0", SLURM_JOB_ID="7")   # failed at launch: again in 5 min, launch 2
    assert sent[0] == "none|--parsable --begin=now+300 -J chex-x -t 01:00:00 hpc_run.sbatch"   # guard's job id unset
    assert sent[1].endswith("--wrap bash hpc_submit.sh chex-x 01:00:00 2 101")
    sent, _ = run(1, 290992, SCONTROL="JobId=290992 JobState=FAILED Reason=x RunTime=00:00:00 TimeLimit=1")
    assert len(sent) == 2   # the controller's record first: sacct is empty for a while after a job ends
    for args, env, said in [((1, 5), {"SACCT": "FAILED|3600"}, "so it ran: left for me"),
                            ((1, 5), {"SACCT": "CANCELLED by 12|0"}, "ended CANCELLED: nothing to do"),
                            ((3, 5), {"SACCT": "FAILED|0"}, "launch 3 of 3: no more"),
                            ((1, 5), {"SCONTROL": "JobState=FAILED RunTime=1-02:03:08"}, "after 93788 s, so it ran: left for me"),
                            ((1, 5), {}, "ended unknown: nothing to do")]:
        sent, out = run(*args, **env)
        assert sent == [] and out.endswith(said), (env, out)
    assert "job 101 submitted, launch 2 (job 290992 failed at launch)" in (repo / "runs" / "hpc_guard.log").read_text()
