"""The pictures in docs/METHOD_LOG.md: one SVG per method, figures/m<nn>-<name>.svg.

    python3 scripts/method_figures.py      # writes every figure (standard library only)

Each picture is a list of boxes, arrows and text in one style, so a fix is one line here and a re-run. Numbers come
from the log, an X entry or the notebook's defaults; numbers made up to show a mechanism say "example numbers".
Square pictures (340 wide) float right of their method's text; the two pipelines (840 wide) span the page.
"""
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "figures"
INK, SUB, MUTED, GRID = "#111827", "#374151", "#6b7280", "#d1d5db"
RED, GREEN, BLUE, AMBER, VIOLET, INDIGO = "#b91c1c", "#15803d", "#1d4ed8", "#b45309", "#6d28d9", "#4338ca"
KIND = {"data": ("#f3f4f6", MUTED), "model": ("#dbeafe", BLUE), "frozen": ("#e0e7ff", INDIGO),
        "good": ("#dcfce7", GREEN), "bad": ("#fee2e2", RED), "note": ("#fef3c7", AMBER),
        "check": ("#ede9fe", VIOLET), "plain": ("#ffffff", "#9ca3af")}
UP, DOWN = "#86efac", "#fca5a5"            # bar fills: above and below zero
MARKS = {c: f"a{i}" for i, c in enumerate([SUB, RED, GREEN, BLUE, AMBER, VIOLET, MUTED, INDIGO])}
DEFS = "<defs>" + "".join(
    f'<marker id="{m}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
    f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>' for c, m in MARKS.items()) + "</defs>"
DASH = ' stroke-dasharray="5 3"'
LH = 1.25                                   # line height, in font sizes


def T(x, y, s, size=12, color=SUB, anchor="middle", bold=False, italic=False, mono=False, rotate=0):
    """Text at baseline y; each '\\n' starts a line below."""
    extra = ((' font-weight="bold"' if bold else "") + (' font-style="italic"' if italic else "")
             + (' font-family="Menlo, Consolas, monospace"' if mono else "")
             + (f' transform="rotate({rotate} {x:g} {y:g})"' if rotate else ""))
    return "".join(f'<text x="{x:g}" y="{y + i * size * LH:g}" font-size="{size}" fill="{color}" '
                   f'text-anchor="{anchor}"{extra}>{escape(line)}</text>' for i, line in enumerate(str(s).split("\n")))


def B(x, y, w, h, label="", kind="model", size=12, sub="", dash=False, mono=False, r=6):
    """A box with its label centred; with sub, the label is bold and sub's lines follow, one size smaller."""
    fill, stroke = KIND[kind]
    out = (f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r}" fill="{fill}" stroke="{stroke}" '
           f'stroke-width="1.5"{DASH if dash else ""}/>')
    lines = [(t, size, bool(sub), INK) for t in label.split("\n") if label] + [(t, size - 1, False, SUB) for t in sub.split("\n") if sub]
    top = y + h / 2 - sum(s * LH for _, s, _, _ in lines) / 2
    for text, s, bold, color in lines:
        out += T(x + w / 2, top + 0.92 * s, text, s, color, bold=bold, mono=mono)
        top += s * LH
    return out


def A(x1, y1, x2, y2, color=SUB, dash=False, width=1.5):
    """An arrow from (x1, y1) to (x2, y2)."""
    return (f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" stroke="{color}" stroke-width="{width}"'
            f'{DASH if dash else ""} marker-end="url(#{MARKS[color]})"/>')


def P(d, color=SUB, width=1.5, dash=False, arrow=True, fill="none"):
    """A path (curves, polylines), with an arrowhead at its end unless arrow=False."""
    return (f'<path d="{d}" fill="{fill}" stroke="{color}" stroke-width="{width}"{DASH if dash else ""}'
            + (f' marker-end="url(#{MARKS[color]})"' if arrow else "") + "/>")


def L(x1, y1, x2, y2, color=GRID, width=1, dash=False):
    return f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" stroke="{color}" stroke-width="{width}"{DASH if dash else ""}/>'


def R(x, y, w, h, fill, stroke="none", r=0, width=1):
    return f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>'


def C(cx, cy, r, fill, stroke="none", width=1.5):
    return f'<circle cx="{cx:g}" cy="{cy:g}" r="{r:g}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>'


def xray(x, y, s, view="frontal"):
    """A chest X-ray thumbnail: dark film, body, dark lungs and a pale heart (two lungs frontal, one lateral)."""
    e = lambda cx, cy, rx, ry, c: f'<ellipse cx="{x + cx * s:g}" cy="{y + cy * s:g}" rx="{rx * s:g}" ry="{ry * s:g}" fill="{c}"/>'  # noqa: E731
    out = R(x, y, s, s, "#111827", r=3) + e(0.5, 0.55, 0.42, 0.42, "#6b7280")
    if view == "frontal":
        return out + e(0.33, 0.5, 0.13, 0.27, "#1f2937") + e(0.67, 0.5, 0.13, 0.27, "#1f2937") + e(0.57, 0.66, 0.12, 0.1, "#d1d5db")
    return out + e(0.5, 0.48, 0.22, 0.28, "#1f2937") + e(0.38, 0.66, 0.11, 0.1, "#d1d5db")


def bar(x, zero, v, scale, w, horizontal=False):
    """A bar of value v from a zero line: green above zero, red below."""
    n = abs(v) * scale
    if horizontal:
        return R(zero if v >= 0 else zero - n, x - w / 2, n, w, UP if v >= 0 else DOWN)
    return R(x - w / 2, zero - n if v >= 0 else zero, w, n, UP if v >= 0 else DOWN)


def example(w, y):
    return T(w - 10, y, "example numbers", 9.5, MUTED, "end", italic=True)


def svg(w, h, title, *parts):
    return "\n".join([f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
                      f'font-family="Helvetica, Arial, sans-serif">', DEFS, R(0, 0, w, h, "#ffffff"),
                      T(14, 26, title, 15, INK, "start", bold=True), *parts, "</svg>"]) + "\n"


FIGS = {}


def fig(name):
    def keep(make):
        FIGS[name] = make
        return make
    return keep


@fig("m00-objective")
def _():
    xs = [18 + i * 117 for i in range(7)]
    steps = [("Study", "2 views", "data", "M1"), ("RAD-DINO", "frozen", "frozen", "M2"), ("Probe", "label words", "model", "M3, M20"),
             ("Writer", "0.6B + LoRA", "model", "M4"), ("SFT", "imitate", "model", "M5, M22"),
             ("Group RL", "score, nudge", "good", "M6–M16, M19,\nM21, M23, M24"), ("Evaluate", "clinical, CIs", "check", "M17, M18,\nM25–M31")]
    out = []
    for x, (name, sub, kind, ms) in zip(xs, steps):
        out += [B(x, 46, 102, 50, name, kind, sub=sub), T(x + 51, 114, ms, 11, MUTED)]
    out += [A(x + 104, 71, x + 115, 71) for x in xs[:-1]]
    rx = [28 + i * 162 for i in range(5)]
    rl = [("8 studies", "one batch", "data"), ("4 reports each", "sampled", "model"), ("a reward each", "M6, M7", "good"),
          ("advantages", "M8–M14, M19", "model"), ("update the LoRA", "KL to SFT: M15", "model")]
    out += [T(18, 162, "One RL step (M9), 150 per variant:", 12, INK, "start", bold=True)]
    out += [B(x, 172, 136, 44, name, kind, sub=sub) for x, (name, sub, kind) in zip(rx, rl)]
    out += [A(x + 138, 194, x + 160, 194) for x in rx[:-1]]
    out += [P("M744,216 C744,250 258,250 258,219"), T(501, 262, "next batch", 11, MUTED)]
    out += [T(420, 282, "Worth a paper only if the RL rows beat SFT on clinical metrics (paired bootstrap) and the "
                        "random reward does not.", 12, INK)]
    return svg(840, 296, "M0 · v2 in one picture: two X-ray views in, a scored report out", *out)


@fig("m01-data")
def _():
    out = [R(20, 44, 210, 26, "#dbeafe", BLUE), R(230, 44, 30, 26, "#fef3c7", AMBER), R(260, 44, 60, 26, "#ede9fe", VIOLET),
           T(125, 61, "2,069", 12, INK, bold=True), T(245, 61, "296", 11, INK), T(290, 61, "590", 11, INK),
           T(125, 86, "train 70%", 11, MUTED), T(245, 86, "val", 11, MUTED), T(290, 86, "test 20%", 11, MUTED),
           T(20, 120, "one study", 12, INK, "start", bold=True),
           xray(20, 130, 64), xray(94, 130, 64, "lateral"), T(52, 210, "frontal", 11, MUTED), T(126, 210, "lateral", 11, MUTED),
           A(164, 162, 182, 162), B(184, 130, 136, 64, kind="plain"), T(196, 148, "Findings", 11, INK, "start", bold=True),
           R(196, 156, 110, 5, GRID), R(196, 167, 96, 5, GRID), R(196, 178, 104, 5, GRID), T(252, 210, "this section only", 11, MUTED),
           T(170, 238, "A study with one image repeats it.", 11),
           T(170, 255, "load_annotation reads any R2Gen-style file or CSV.", 11, MUTED)]
    return svg(340, 268, "M1 · IU X-Ray, the R2Gen split", *out)


@fig("m02-rad-dino")
def _():
    grid = "".join(L(18 + 8 * i, 46, 18 + 8 * i, 142, "#e5e7eb", 0.5) + L(18, 46 + 8 * i, 114, 46 + 8 * i, "#e5e7eb", 0.5) for i in range(1, 12))
    small = "".join(L(236 + 7 * i, 52, 236 + 7 * i, 136, INDIGO, 0.4) + L(236, 52 + 7 * i, 320, 52 + 7 * i, INDIGO, 0.4) for i in range(1, 12))
    out = [xray(18, 46, 96), grid, T(66, 158, "one view, in\n14×14-pixel patches", 11, MUTED),
           A(117, 94, 133, 94), B(136, 66, 78, 56, "RAD-DINO", "frozen", sub="ViT-B/14\nfrozen"), A(216, 94, 233, 94),
           R(236, 52, 84, 84, "#e0e7ff", INDIGO), small, T(278, 152, "averaged to a\n12×12 grid", 11, MUTED),
           T(170, 196, "2 views × 144 = 288 vectors per study", 12.5, INK, bold=True),
           T(104, 222, "patch tokens", 11, SUB, "end"), R(110, 213, 186, 12, "#93c5fd"), T(300, 223, "0.964", 11, INK, "start"),
           T(104, 242, "one CLS vector", 11, SUB, "end"), R(110, 233, 134, 12, GRID), T(248, 243, "0.836", 11, INK, "start"),
           T(200, 260, "finding a nodule: AUC, bars from 0.5 (R399)", 10, MUTED),
           T(170, 280, "Encoded once, cached on disk in fp16.", 11)]
    return svg(340, 292, "M2 · Frozen RAD-DINO patch tokens", *out)


@fig("m03-probe")
def _():
    tokens = "".join(R(27 + 11 * i, 52, 8, 8, "#c7d2fe", INDIGO, width=0.5) for i in range(26))
    lines = "".join(L(40 + 20 * q, 104, 31 + 11 * ((q * 5 + k * 9) % 26), 61, "#d1d5db", 0.7) for q in range(14) for k in range(3))
    queries = "".join(C(40 + 20 * q, 110, 6, "#fef3c7", AMBER, 1.2) for q in range(14))
    out = [T(170, 44, "patch tokens of both views (288)", 11, MUTED), lines, tokens, queries,
           T(170, 134, "14 queries, one per CheXbert finding, attend to them", 11),
           T(170, 151, "one threshold per label, chosen on validation (F1)", 10.5, MUTED),
           B(16, 160, 308, 30, "Labels: cardiomegaly: no; edema: yes; …", "note", size=11, mono=True),
           A(96, 192, 90, 220), A(244, 192, 250, 220),
           B(16, 222, 148, 50, "writer's prompt", "model", sub="these words, then\n“Findings:” (M4)"),
           B(176, 222, 148, 50, "template row", "check", sub="commonest training\nreport with these labels"),
           T(170, 292, "If the template ties the writer, the writer adds nothing.", 11, MUTED, italic=True)]
    return svg(340, 304, "M3 · Findings first: a probe, then words", *out)


@fig("m04-writer-lora")
def _():
    out = [B(16, 42, 150, 28, "288 image vectors", "data", size=11), A(91, 70, 91, 86),
           B(16, 88, 150, 50, "projector, 2 layers", "model", sub="RMS-scaled to word size,\n+ a view embedding at 0"),
           B(182, 42, 142, 28, "prompt words", "data", size=11), A(91, 138, 91, 160), A(253, 70, 253, 160),
           B(16, 162, 308, 32, "Qwen3-0.6B-Base: 0.6 B weights, frozen", "frozen"),
           T(16, 214, "inside each linear layer:", 11, MUTED, "start"),
           T(26, 271, "x", 14, INK, bold=True), L(36, 266, 56, 266, SUB, 1.5), L(56, 244, 56, 290, SUB, 1.5),
           A(56, 244, 76, 244), A(56, 290, 76, 290),
           B(78, 224, 86, 40, "W", "frozen", sub="frozen"), B(78, 276, 34, 28, "A", "model"), A(112, 290, 124, 290),
           B(126, 276, 34, 28, "B", "model"),
           L(164, 244, 206, 244, SUB, 1.5), A(206, 244, 206, 255), L(160, 290, 206, 290, SUB, 1.5), A(206, 290, 206, 277),
           C(206, 266, 10, "#ffffff", SUB), T(206, 271, "+", 15, INK, bold=True), A(216, 266, 234, 266),
           T(238, 271, "h = Wx + BAx", 13, INK, "start", bold=True), T(119, 320, "LoRA: small, trained", 11, BLUE),
           T(238, 290, "A, B: rank r", 10.5, MUTED, "start"),
           T(170, 342, "fp16 model, trainable weights in fp32 (a T4 has no bf16)", 11)]
    return svg(340, 354, "M4 · The writer: Qwen3-0.6B with LoRA", *out)


@fig("m05-sft")
def _():
    said, nxt = ["The", "heart", "is", "normal", "."], ["heart", "is", "normal", ".", "(end)"]
    out = [T(170, 46, "learns each next word: loss = −log p(true word)", 11)]
    out += [B(20 + 60 * i, 54, 52, 24, w, "good", size=11) for i, w in enumerate(nxt)]
    out += [A(46 + 60 * i, 100, 46 + 60 * i, 80) for i in range(5)]
    out += [B(20, 100, 292, 26, "writer (reads the words so far)", "model", size=11)]
    out += [A(46 + 60 * i, 148, 46 + 60 * i, 128) for i in range(5)]
    out += [B(20 + 60 * i, 148, 52, 24, w, "data", size=11) for i, w in enumerate(said)]
    out += [T(170, 192, "reads the true report: teacher forcing", 11, MUTED),
            T(170, 218, "Early stopping on validation NLL; the best epoch is kept.", 11),
            T(170, 236, "RL then adds a fresh LoRA: switched off, it is SFT again.", 11)]
    return svg(340, 250, "M5 · SFT: predict each next word", *out)


@fig("m06-rewards")
def _():
    bricks = "".join(R(14 + 24 * i + (12 if row else 0), 214 + 11 * row, 23, 10, "#fca5a5", RED, width=0.6)
                     for row in (0, 1) for i in range(13 - row))
    out = [B(16, 40, 144, 28, "sampled report", "model", size=11), B(180, 40, 144, 28, "reference report", "data", size=11),
           L(88, 68, 88, 82, SUB, 1.5), L(252, 68, 252, 82, SUB, 1.5), L(64, 82, 276, 82, SUB, 1.5),
           A(64, 82, 64, 98), A(170, 82, 170, 98), A(276, 82, 276, 98),
           B(14, 100, 100, 58, "CheXbert", "good", sub="14 labels\n→ example-F1"),
           B(120, 100, 100, 58, "RadGraph", "good", sub="entity graph\n→ partial F1"),
           B(226, 100, 100, 58, "Set similarity", "good", sub="sentence cosines,\nboth ways"),
           A(64, 158, 64, 174), A(170, 158, 170, 174), A(276, 158, 276, 174),
           B(14, 176, 312, 28, "reward terms (+ the guard, M7)", "good"), bricks,
           T(170, 252, "firewall: never inside the reward", 11, RED, bold=True),
           B(14, 260, 312, 30, "BLEU, METEOR, ROUGE-L, CIDEr: test only", "bad", size=11)]
    return svg(340, 302, "M6 · Clinical rewards, behind a firewall", *out)


@fig("m07-guard")
def _():
    px = lambda v: 56 + 260 / 3 * v  # noqa: E731
    out = [R(56, 52, px(1.6) - 56, 120, "#f0fdf4"), T(125, 128, "no penalty", 11, GREEN),
           L(56, 52, 316, 52, "#9ca3af"), L(56, 46, 56, 176, "#9ca3af"),
           P(f"M56,52 L{px(1.6):g},52 L{px(2.6):g},172 L316,172", RED, 2.5, arrow=False),
           T(250, 100, "−(ratio − 1.6)", 11, RED, "start")]
    for v in (0, 1, 1.6, 2, 3):
        out += [L(px(v), 172, px(v), 177, "#9ca3af"), T(px(v), 190, f"{v:g}", 11, MUTED)]
    out += [T(50, 56, "0", 11, MUTED, "end"), T(50, 116, "−0.5", 11, MUTED, "end"), T(50, 176, "−1", 11, MUTED, "end"),
            T(186, 206, "report words ÷ reference words", 11, MUTED), T(18, 112, "penalty", 11, MUTED, rotate=-90),
            T(170, 232, "+ repeated sentences: −0.5 × the share repeated", 11),
            T(170, 250, "never below −1; one more term in the mix (M8)", 11, MUTED)]
    return svg(340, 262, "M7 · The stuffing guard", *out)


@fig("m08-mix")
def _():
    out = [T(90, 48, "common term", 12, INK, bold=True), T(250, 48, "rare term", 12, INK, bold=True),
           T(90, 62, "varies in 90% of groups", 10.5, MUTED), T(250, 62, "varies in 10% of groups", 10.5, MUTED),
           L(40, 112, 140, 112, "#9ca3af"), L(200, 112, 300, 112, "#9ca3af")]
    out += [bar(56 + 24 * i, 112, z, 18, 16) for i, z in enumerate([-1.39, 0.28, 1.39, -0.28])]
    out += [bar(216 + 24 * i, 112, z, 18, 16) for i, z in enumerate([-0.58, -0.58, 1.73, -0.58])]
    out += [T(170, 160, "each term z-scored inside its group of 4 samples", 11),
            T(16, 186, "GDPO", 12, INK, "start", bold=True), T(90, 186, "× 1", 12), T(250, 186, "× 1", 12),
            T(16, 206, "DARA", 12, INK, "start", bold=True), T(90, 206, "× 1", 12), T(250, 206, "× 3", 12, GREEN, bold=True),
            T(250, 222, "min(5, √(0.9 / 0.1))", 10.5, MUTED),
            T(170, 246, "add the terms, then normalise once over the batch", 11.5, INK),
            T(170, 268, "Dividing by each group's spread after this", 11, RED),
            T(170, 283, "cancelled DARA's weights (F6, fixed).", 11, RED), example(340, 300)]
    return svg(340, 306, "M8 · Mixing terms: GDPO and DARA", *out)


@fig("m09-group-rl")
def _():
    ys, rewards = [56, 92, 128, 164], [0.2, 0.6, 0.4, 0.8]
    out = [T(54, 46, "1 study", 11, MUTED), T(151, 46, "G = 4 samples", 11, MUTED), T(222, 46, "reward", 11, MUTED),
           T(286, 46, "advantage", 11, MUTED), xray(28, 92, 52), L(286, 52, 286, 194, "#9ca3af")]
    for y, r in zip(ys, rewards):
        a = r - 0.5
        out += [A(82, 118, 108, y + 13), B(110, y, 82, 26, f"report {ys.index(y) + 1}", "model", size=11),
                T(222, y + 17, f"{r:.1f}", 12, INK), bar(y + 13, 286, a, 70, 14, horizontal=True),
                T(286 + (70 * a + 4 if a > 0 else 70 * a - 4), y + 17, f"{a:+.1f}".replace("-", "−"), 11,
                  GREEN if a > 0 else RED, "start" if a > 0 else "end")]
    out += [T(170, 216, "group mean 0.5 is the baseline: advantage = r − 0.5", 11, INK),
            T(170, 234, "better than the siblings: more likely; worse: less likely", 11),
            T(170, 260, "Variants change the baseline or the loss:", 11, MUTED),
            T(170, 276, "GRPO · Dr. GRPO · DAPO (default) · GSPO\nCISPO · RLOO · SCST (greedy baseline)", 11, MUTED),
            example(340, 312)]
    return svg(340, 318, "M9 · Group RL: siblings are the baseline", *out)


@fig("m10-value-head")
def _():
    out = [R(16, 42, 132, 72, "#dbeafe", BLUE, 6, 1.5)]
    out += [L(26, 52 + 10 * k, 138, 52 + 10 * k, AMBER if k == 3 else "#93c5fd", 4 if k == 3 else 3) for k in range(6)]
    out += [T(82, 130, "writer: 36 layers", 11, MUTED), A(150, 82, 202, 82, AMBER, dash=True),
            T(175, 74, "layer 19", 10.5, AMBER), T(175, 98, "detached", 10.5, MUTED),
            B(204, 62, 120, 40, "value head", "note", sub="predicts the reward"), A(264, 102, 264, 118),
            T(264, 134, "V = 0.6", 12, INK, bold=True),
            T(170, 162, "advantage = reward − V   (not the group mean)", 11.5, INK),
            L(30, 206, 310, 206, "#9ca3af", 1.5), L(30, 201, 30, 211, "#9ca3af"), L(310, 201, 310, 211, "#9ca3af"),
            T(30, 196, "0", 10.5, MUTED), T(310, 196, "1", 10.5, MUTED),
            P("M142,199 C148,182 164,182 168,197", AMBER),
            C(142, 206, 6, BLUE), C(254, 206, 6, GREEN), C(170, 206, 6, AMBER),
            T(136, 228, "old V 0.4", 10.5, BLUE, "end"), T(176, 228, "target 0.5", 10.5, AMBER, "start", bold=True),
            T(254, 228, "reward 0.8", 10.5, GREEN),
            T(170, 254, "target = (β·V_old + r) / (1 + β),  β = 3", 11.5, INK),
            T(170, 272, "each fit moves a quarter of the way to the reward", 11, MUTED),
            T(170, 290, "first 10 steps use the group mean (warm-up)", 11, MUTED)]
    return svg(340, 302, "M10 · A value head, trained the PAC way", *out)


@fig("m11-sentence-credit")
def _():
    said = [("The heart is normal.", "good", 0.5), ("Large right effusion.", "bad", 0.8), ("No pneumothorax.", "good", 0.3)]
    out = [T(16, 46, "sentence", 11, MUTED, "start"), T(214, 46, "V before", 11, MUTED), T(290, 46, "advantage", 11, MUTED),
           L(290, 52, 290, 166, "#9ca3af")]
    for i, (s, kind, v) in enumerate(said):
        y, a = 56 + 38 * i, round(0.4 - v, 2)
        out += [B(16, y, 176, 28, s, kind, size=11), T(214, y + 18, f"{v:.1f}", 12, INK),
                bar(y + 14, 290, a, 80, 14, horizontal=True),
                T(290 + (80 * a + 4 if a > 0 else 80 * a - 4), y + 18, f"{a:+.1f}".replace("-", "−"), 11,
                  GREEN if a > 0 else RED, "start" if a > 0 else "end")]
    out += [T(170, 190, "final reward r = 0.4; sentence k gets r − V(before k)", 11, INK),
            T(170, 208, "one advantage per report would give all three −0.1", 11, MUTED),
            T(170, 232, "align: each sentence's best cosine match to the\nreference, z-scored in its group, mixed 50/50", 11, MUTED),
            T(170, 272, "The wrong sentence is singled out.", 12, RED, italic=True), example(340, 292)]
    return svg(340, 298, "M11 · One advantage per sentence", *out)


@fig("m12-reference-in-group")
def _():
    names = ["sampled report 1", "sampled report 2", "sampled report 3", "sampled report 4", "the radiologist's report"]
    rewards = [0.3, 0.4, 0.2, 0.5, 0.9]
    mean = sum(rewards) / 5
    out = [T(100, 46, "group of 5", 11, MUTED), T(222, 46, "reward", 11, MUTED), T(292, 46, "advantage", 11, MUTED),
           L(292, 50, 292, 212, "#9ca3af")]
    for i, (n, r) in enumerate(zip(names, rewards)):
        y = 54 + 32 * i
        out += [B(16, y, 168, 26, n, "note" if i == 4 else "model", size=11), T(222, y + 17, f"{r:.1f}", 12, INK),
                bar(y + 13, 292, r - mean, 80, 14, horizontal=True)]
    out += [T(292, 228, f"mean {mean:.2f}", 10.5, MUTED),
            T(170, 250, "A finding the writer never samples is still rewarded:", 11),
            T(170, 266, "the reference carries it into the update.", 11), example(340, 284)]
    return svg(340, 290, "M12 · The reference joins the group", *out)


@fig("m13-clip-cov")
def _():
    pts = [(60, 96), (72, 120), (84, 100), (100, 118), (110, 104), (118, 122), (76, 108), (92, 126), (104, 92), (66, 130),
           (126, 100), (88, 88), (114, 132), (80, 140), (130, 116), (98, 104), (70, 86), (122, 86), (62, 112), (108, 140)]
    out = [R(24, 44, 140, 130, "#ffffff", "#e5e7eb"), L(30, 109, 158, 109), L(94, 50, 94, 168)]
    out += [C(x, y, 3, "#9ca3af") for x, y in pts] + [C(150, 58, 4.5, RED), C(36, 162, 4.5, RED)]
    out += [T(94, 188, "log-prob (centred)", 10.5, MUTED), T(16, 109, "advantage", 10.5, MUTED, rotate=-90),
            T(94, 206, "red: top 2% by covariance,\ntheir gradient is stopped", 10.5, RED),
            R(184, 44, 142, 130, "#ffffff", "#e5e7eb"), L(192, 166, 320, 166, "#9ca3af"), L(192, 52, 192, 166, "#9ca3af"),
            P("M192,70 C210,72 214,150 240,157 S300,162 320,162", RED, 2, arrow=False),
            P("M192,70 C230,74 262,102 320,112", BLUE, 2, arrow=False),
            T(318, 152, "no control", 10.5, RED, "end"), T(318, 104, "Clip-Cov", 10.5, BLUE, "end"),
            T(198, 62, "entropy", 10.5, MUTED, "start"), T(256, 188, "RL steps", 10.5, MUTED),
            T(170, 246, "Tokens whose log-prob and advantage move together\ndrive the collapse; Clip-Cov detaches the top 2%.", 11),
            T(330, 284, "schematic", 9.5, MUTED, "end", italic=True)]
    return svg(340, 290, "M13 · Clip-Cov: keep the writer exploring", *out)


@fig("m14-distill")
def _():
    words, gaps = ["The", "heart", "is", "large", "."], [0.2, 0.1, 0.0, -1.2, 0.1]
    out = [B(16, 40, 146, 40, "student 0.6B", "model", sub="writes the report"),
           B(178, 40, 146, 40, "teacher 1.7B", "note", sub="same tokenizer, SFT'd"),
           A(89, 80, 89, 102), A(251, 80, 251, 102), T(244, 96, "scores each token", 10.5, AMBER, "end")]
    out += [B(16 + 62 * i, 104, 56, 24, w, "data", size=11) for i, w in enumerate(words)]
    out += [T(170, 150, "log p(teacher) − log p(student), per token", 11, INK), L(16, 186, 326, 186, "#9ca3af")]
    out += [bar(44 + 62 * i, 186, g, 30, 20) for i, g in enumerate(gaps)]
    out += [T(230, 238, "the teacher disagrees", 10.5, RED),
            T(170, 258, "clipped to ±3, normalised over the batch, then:", 11, INK),
            T(170, 274, "distill: task advantage + 0.5 × this", 11, MUTED),
            T(170, 290, "distill_only: this alone", 11, MUTED), example(340, 306)]
    return svg(340, 312, "M14 · On-policy distillation", *out)


@fig("m15-kl")
def _():
    sft, rl, words = [0.5, 0.3, 0.1, 0.1], [0.2, 0.2, 0.5, 0.1], ["normal", "clear", "large", "no"]
    out = [R(26, 44, 10, 10, GRID), T(40, 53, "SFT (adapter off)", 10.5, SUB, "start"),
           R(26, 60, 10, 10, "#93c5fd"), T(40, 69, "RL (adapter on)", 10.5, SUB, "start"), L(22, 166, 176, 166, "#9ca3af")]
    for i, (a, b, w) in enumerate(zip(sft, rl, words)):
        x = 30 + 38 * i
        out += [R(x, 166 - 160 * a, 13, 160 * a, GRID), R(x + 14, 166 - 160 * b, 13, 160 * b, "#93c5fd"), T(x + 13, 180, w, 10, MUTED)]
    out += [T(99, 198, "next-word probabilities", 10.5, MUTED),
            B(196, 44, 130, 46, "one network", "frozen", sub="adapter off = SFT,\nno extra memory"),
            L(200, 176, 326, 176, "#9ca3af"), L(200, 106, 200, 176, "#9ca3af"),
            P("M200,170 L250,166 L272,163 C284,160 292,128 326,114", RED, 2, arrow=False),
            T(206, 118, "KL", 10.5, MUTED, "start"), T(263, 192, "RL steps", 10.5, MUTED),
            T(170, 222, "A sudden KL rise with a flat validation score", 11, RED),
            T(170, 238, "is the hacking signature. GRPO also pays β = 0.04.", 11, MUTED)]
    return svg(340, 250, "M15 · KL to the SFT model", *out)


@fig("m16-random-control")
def _():
    val = [0.31, 0.36, 0.42, 0.40, 0.39, 0.41]
    out = []
    for y, (rw, kind, row) in zip((44, 80), [("real reward", "good", "row dapo"), ("noise reward", "bad", "row random")]):
        out += [B(16, y, 92, 28, rw, kind, size=11), A(110, y + 14, 128, y + 14), B(130, y, 80, 28, "RL", "model", size=11),
                A(212, y + 14, 230, y + 14), B(232, y, 92, 28, row, "data", size=11)]
    out += [T(170, 130, "random must not beat sft on the clinical columns", 11, VIOLET, bold=True),
            L(24, 172, 252, 172, "#9ca3af", 2)]
    for i, v in enumerate(val):
        x = 40 + 40 * i
        out += [C(x, 172, 4, BLUE), T(x, 160, f"{v:.2f}", 10, MUTED)]
    out += [C(120, 172, 9, "none", GREEN, 2), A(254, 172, 264, 172), B(266, 159, 58, 26, "test", "check", size=11),
            T(134, 196, "validation every 30 steps (example scores);\nthe best checkpoint is kept", 10.5, MUTED),
            T(295, 200, "once, at\nthe end", 10, MUTED),
            T(170, 240, "If noise helps too, the gain came from the RL\nprocedure, not from the reward.", 11, INK)]
    return svg(340, 266, "M16 · Random-reward control", *out)


@fig("m17-search")
def _():
    out = [T(204, 52, "best-of-n (n = 8)", 12.5, INK, bold=True), xray(22, 92, 52), A(78, 118, 90, 118)]
    out += [B(94 + 42 * (i % 4), 76 + 38 * (i // 4), 36, 28, f"r{i + 1}", "model", size=10.5) for i in range(8)]
    out += [A(260, 118, 278, 118), T(284, 86, "pick one by:", 11.5, INK, "start", bold=True),
            T(284, 104, "• the value head\n• consensus: the one\n\u00a0\u00a0\u00a0most like the rest\n• mean log-prob", 11, SUB, "start"),
            T(204, 250, "8 samples per study, one kept; beam and best-of-n\nare compared at the tokens each spends", 10.5, MUTED),
            L(416, 44, 416, 262, "#e5e7eb"), T(627, 52, "value-guided beam (k = 2, m = 4)", 12.5, INK, bold=True),
            C(452, 131, 7, "#e5e7eb", MUTED), T(452, 154, "start", 10, MUTED),
            A(459, 127, 504, 99), A(459, 135, 504, 163),
            B(506, 84, 48, 24, "A", "good", size=11), B(506, 152, 48, 24, "B", "good", size=11)]
    kids = [(96, [0.61, 0.72, 0.40, 0.55], 62), (164, [0.66, 0.35, 0.58, 0.49], 152)]
    best = sorted(v for _, vs, _ in kids for v in vs)[-2:]
    for py, vals, y0 in kids:
        for j, v in enumerate(vals):
            y = y0 + 22 * j
            keep = v in best
            out += [L(554, py, 616, y + 9, "#9ca3af"), B(618, y, 44, 18, "", "good" if keep else "data", r=4),
                    T(668, y + 13, f"{v:.2f}", 10.5, GREEN if keep else MUTED, "start", bold=keep)]
    out += [A(706, 93, 770, 130, GREEN), A(706, 161, 770, 144, GREEN), B(772, 124, 46, 28, "…", "good"),
            T(795, 172, "repeat", 10, MUTED),
            T(627, 262, "each kept prefix gets 4 sampled next sentences;\nthe value head keeps the best 2", 10.5, MUTED)]
    return svg(840, 290, "M17 · Test-time compute: best-of-n, and a beam guided by the value head", *out)


@fig("m18-evaluation")
def _():
    tiles = [("Text metrics", "BLEU, METEOR, ROUGE-L,\nCIDEr: never rewarded", "data"),
             ("Clinical", "CheXbert P/R/F1,\nRadGraph-F1, set sim.", "good"),
             ("Intervals", "95% bootstrap", "model"), ("Paired vs SFT", "per-study bootstrap,\nHolm-adjusted (M29)", "model"),
             ("Floors", "commonest report;\nnearest study's report", "bad"),
             ("Seeing checks", "another study's image;\na blank image", "check"),
             ("RL curves", "reward, KL, entropy,\nwords", "note"), ("Wording", "commonest sentences;\nshare never seen", "data")]
    out = [B(14 + 160 * (i % 2), 42 + 62 * (i // 2), 152, 54, t, k, sub=s) for i, (t, s, k) in enumerate(tiles)]
    out += [T(170, 296, "It reads the image only if visual_benefit_nll > 0\nand blank images give few distinct reports.", 10.5, MUTED)]
    return svg(340, 324, "M18 · Evaluation: what every row gets", *out)


@fig("m19-privileged")
def _():
    words, gaps = ["The", "heart", "is", "enlarged", "."], [0.0, 0.1, 0.0, 0.9, 0.0]
    good, bad = [0.82, 0.91, 0.82, 1.64, 0.82], [1.14, 1.03, 1.14, 0.57, 1.14]
    out = [B(16, 40, 148, 38, "writer", "model", sub="+ the probe's labels"),
           B(176, 40, 148, 38, "same writer", "note", sub="+ the true labels"), A(90, 78, 90, 94), A(250, 78, 250, 94)]
    out += [B(16 + 62 * i, 96, 56, 22, w, "data", size=10.5) for i, w in enumerate(words)]
    out += [T(170, 136, "gap = log p(true labels) − log p(probe's labels)", 10.5, INK)]
    out += [T(44 + 62 * i, 154, "0" if g == 0 else f"+{g:.1f}", 11, AMBER if g > 0.5 else MUTED, bold=g > 0.5)
            for i, g in enumerate(gaps)]
    out += [T(16, 174, "step weights, good report (A > 0)", 10.5, GREEN, "start", bold=True), L(16, 214, 326, 214, "#e5e7eb")]
    out += [R(33 + 62 * i, 214 - 20 * w, 22, 20 * w, UP) for i, w in enumerate(good)]
    out += [T(16, 236, "step weights, bad report (A < 0)", 10.5, RED, "start", bold=True), L(16, 276, 326, 276, "#e5e7eb")]
    out += [R(33 + 62 * i, 276 - 20 * w, 22, 20 * w, DOWN) for i, w in enumerate(bad)]
    out += [T(170, 296, "weight = exp(sign(A) · gap), clipped to [½, 2], mean 1:\nthe reward keeps the direction, the gap the share", 10.5, MUTED),
            example(340, 330)]
    return svg(340, 336, "M19 · Privileged self-distillation", *out)


@fig("m20-omission")
def _():
    rows = [("Cardiomegaly", "present", "1", "1"), ("Effusion", "absent", "0", "0"), ("Pneumothorax", "not mentioned", "0", "skipped"),
            ("Nodule", "not mentioned", "0", "skipped"), ("No Finding", "always counts", "0", "0")]
    out = [B(16, 40, 308, 26, "reference: “The heart is enlarged. No effusion.”", "data", size=11),
           T(16, 88, "finding", 10.5, MUTED, "start"), T(148, 88, "in the report", 10.5, MUTED),
           T(232, 88, "plain", 10.5, MUTED), T(290, 88, "omission", 10.5, MUTED)]
    for i, (f, said, plain, om) in enumerate(rows):
        y, silent = 108 + 20 * i, said == "not mentioned"
        out += [L(16, y + 6, 324, y + 6, "#f3f4f6"), T(16, y, f, 11, INK, "start"), T(148, y, said, 11, MUTED),
                T(232, y, plain, 11, RED if silent else INK, bold=silent), T(290, y, om, 11, AMBER if silent else INK, bold=silent)]
    out += [T(170, 218, "validation picks the probe (canary 2, AUROC):", 11, INK),
            T(90, 238, "plain", 11, SUB, "end"), R(96, 229, 78, 12, "#93c5fd"), T(180, 239, "0.718", 11, INK, "start"),
            T(90, 258, "omission", 11, SUB, "end"), R(96, 249, 17, 12, "#fcd34d"), T(119, 259, "0.547", 11, INK, "start"),
            T(170, 282, "Calibration: ECE and Brier, before and after\none temperature fitted on validation", 10.5, MUTED)]
    return svg(340, 310, "M20 · Silence is unknown, not absent", *out)


@fig("m21-sampling")
def _():
    sick, spread, unseen = {3, 8}, [3, 8, 4, 6, 9, 3, 5, 10, 4, 7, 3, 6], {5, 10}
    out = []
    for y, name, sub in [(58, "uniform", "plain RL"), (112, "abnormal", "E4: ×2 if abnormal"), (166, "vcrl", "E78: reward spread")]:
        out += [T(16, y, name, 12, INK, "start", bold=True), T(16, y + 15, sub, 10, MUTED, "start")]
        for i in range(12):
            x, ill = 122 + 18 * i, i in sick
            if name == "vcrl":
                out += [C(x, y - 2, spread[i] * 0.8, "none" if i in unseen else ("#fca5a5" if ill else GRID), RED if ill else MUTED, 1)]
            else:
                out += [C(x, y - 2, 8 if ill and name == "abnormal" else 5.5, "#fca5a5" if ill else GRID, RED if ill else MUTED, 1)]
    out += [T(16, 224, "g2", 12, INK, "start", bold=True), T(16, 239, "E79: 2, not 4", 10, MUTED, "start"),
            T(116, 226, "dapo:", 10.5, MUTED, "start"), T(224, 226, "g2:", 10.5, MUTED, "start")]
    out += [B(150 + 15 * i, 214, 11, 18, "", "model", r=2) for i in range(4)]
    out += [B(246 + 15 * i, 214, 11, 18, "", "model", r=2) for i in range(2)]
    out += [T(170, 262, "dot size = the chance a study is drawn; red = abnormal;\nhollow = not drawn yet, so drawn first",
              10.5, MUTED), T(170, 296, "g2 used 3,101 rollout tokens to dapo's 6,671 (X15)", 10.5, INK)]
    return svg(340, 308, "M21 · Which studies a step sees", *out)


@fig("m22-sft-more")
def _():
    out = [B(16, 98, 64, 40, "SFT", "model"), A(82, 110, 118, 72), A(82, 126, 118, 164),
           B(120, 44, 204, 52, "RL, one run's GPU time", "good", sub="checkpoint picked by the\nvalidation clinical reward"),
           B(120, 140, 204, 52, "SFT, 4 more epochs", "data", sub="epoch picked by the same\nvalidation clinical reward"),
           T(170, 222, "Same time, same pick: only the training signal differs.", 11, INK),
           T(170, 240, "On a 0.6B model, longer SFT beat SFT + GRPO (R559).", 10.5, MUTED)]
    return svg(340, 252, "M22 · Continued SFT, the fair rival", *out)


@fig("m23-gae")
def _():
    vy = lambda v: 160 - 120 * v  # noqa: E731
    pts = [(50, 0.5), (130, 0.8), (210, 0.3), (290, 0.4)]
    out = [L(36, 160, 306, 160, "#9ca3af"),
           P("M" + " L".join(f"{x},{vy(v):g}" for x, v in pts), "#93c5fd", 1.5, dash=True, arrow=False)]
    out += [L(x, 156, x, 164, "#9ca3af") for x, _ in pts]
    out += [T(90 + 80 * i, 176, f"sentence {i + 1}", 10.5, MUTED) for i in range(3)]
    out += [C(x, vy(v), 5, BLUE) for x, v in pts[:3]] + [C(290, vy(0.4), 6, GREEN)]
    out += [T(50, 90, "V 0.5", 10.5, BLUE), T(130, 54, "V 0.8", 10.5, BLUE), T(210, 142, "V 0.3", 10.5, BLUE),
            T(290, 98, "r 0.4", 10.5, GREEN, bold=True),
            T(84, 74, "δ +0.3", 10.5, GREEN, "end"), T(178, 86, "δ −0.5", 10.5, RED, "start"), T(244, 108, "δ +0.1", 10.5, GREEN, "end")]
    head, rows = ["sentence", "δ", "A, λ = 1", "A, λ = 0.9"], [["1", "+0.3", "−0.10", "−0.07"], ["2", "−0.5", "−0.40", "−0.41"],
                                                               ["3", "+0.1", "+0.10", "+0.10"]]
    cols = [60, 140, 210, 280]
    out += [T(x, 202, h, 10.5, MUTED) for x, h in zip(cols, head)]
    out += [T(x, 220 + 16 * i, c, 11, INK) for i, r in enumerate(rows) for x, c in zip(cols, r)]
    out += [T(170, 282, "A(k) = Σ λ^(j−k) δ(j). At λ = 1 everything after a sentence\ncounts; at 0.9, the default, later changes count less.", 10.5, MUTED),
            example(340, 44)]
    return svg(340, 312, "M23 · Sentence credit with GAE", *out)


@fig("m24-label-dropout")
def _():
    hidden = [{2, 7, 11}, {0, 5, 9, 12}, {3, 13}, set()]
    out = [T(68 + 19 * i + 8.5, 52, str(i + 1), 9.5, MUTED) for i in range(14)]
    for r, (name, off) in enumerate(zip(["step 1", "step 2", "step 3", "val, test"], hidden)):
        y = 60 + 32 * r
        out += [T(16, y + 13, name, 11, INK if r < 3 else VIOLET, "start", bold=r == 3)]
        for i in range(14):
            x = 68 + 19 * i
            out += [R(x, y, 17, 18, "#e5e7eb" if i in off else "#dcfce7", MUTED if i in off else GREEN, 3, 0.8)]
            out += [T(x + 8.5, y + 13, "×", 11, MUTED)] if i in off else []
    out += [T(170, 204, "each of the 14 labels hidden with probability ¼, the same\nones for every report of the step; at least one kept;\n"
                        "validation and test always count all 14", 10.5, INK)]
    return svg(340, 252, "M24 · Label dropout", *out)


@fig("m25-route")
def _():
    rows = [("own image", GREEN, "other study's words", "bad", "label_follow_rate", "follows the words?"),
            ("other's image", RED, "own words", "good", "image_only_flip_rate", "changes with the image?")]
    out = []
    for i, (img, ic, words, wk, name, q) in enumerate(rows):
        y = 44 + 70 * i
        out += [xray(16, y, 40), R(14, y - 2, 44, 44, "none", ic, 3, 2), T(36, y + 54, img, 9.5, ic),
                T(64, y + 25, "+", 14, INK, bold=True), B(76, y + 8, 98, 26, words, wk, size=10),
                A(178, y + 21, 194, y + 21), B(196, y + 2, 130, 38, name, "check", size=10.5, sub=q)]
    y = 184
    out += [B(16, y, 158, 40, "value head: a true report,", "note", sub="own image vs another's"), A(178, y + 20, 194, y + 20),
            B(196, y + 1, 130, 38, "value_auc", "check", size=10.5, sub="above 0.5?"),
            T(170, 254, "follow near 1 with flip near 0: the probe decides,\nnot the writer's eyes", 10.5, RED)]
    return svg(340, 284, "M25 · Does it look, and by which route?", *out)


@fig("m26-strata")
def _():
    cells = {(0, 0): 0.06, (0, 1): 0.03, (1, 0): -0.02, (1, 1): -0.05}
    out = [T(144, 54, "seen in training", 10.5, MUTED), T(244, 54, "unseen", 10.5, MUTED),
           T(88, 88, "normal", 11, INK, "end"), T(88, 136, "abnormal", 11, INK, "end")]
    for (r, c), v in cells.items():
        out += [B(96 + 100 * c, 62 + 48 * r, 96, 42, f"{v:+.2f}".replace("-", "−"), "good" if v > 0 else "bad", size=13)]
    out += [T(318, 98, "mean", 10.5, MUTED), T(318, 116, "+0.03", 13, GREEN, bold=True),
            T(170, 176, "the mean rises while abnormal studies get worse", 11, RED),
            B(16, 192, 98, 40, "loops", "data", sub="repeated 4-gram"), B(121, 192, 98, 40, "hedges", "data", sub="hedge words"),
            B(226, 192, 98, 40, "cut off", "data", sub="at MAX_NEW"),
            T(170, 256, "A gain must hold on the abnormal, unseen stratum.", 11, INK), example(340, 276)]
    return svg(340, 282, "M26 · Where a mean hides things", *out)


@fig("m27-ruler")
def _():
    rows = [("left ↔ right swapped", [0.995, 0.991, 0.955, 0.915]), ("negations removed", [0.938, 0.315, 0.890, 0.860]),
            ("first sentence dropped", [0.916, 0.833, 0.768, 0.698]), ("pneumothorax added", [0.957, 0.284, 0.880, 0.816]),
            ("sentences reversed", [0.998, 0.931, 0.923, 0.818])]
    cols = [164, 214, 264, 314]
    out = [T(16, 46, "planted errors, scored against the unchanged reference (X16)", 10, MUTED, "start")]
    out += [T(x, 66, h, 10, MUTED) for x, h in zip(cols, ["set sim.", "CheXbert", "RadGraph", "BLEU-4"])]
    for i, (name, vals) in enumerate(rows):
        y, harmless = 74 + 25 * i + (6 if i == 4 else 0), i == 4
        out += [T(16, y + 15, name, 10.5, INK if not harmless else MUTED, "start")]
        for x, v in zip(cols, vals):
            kind = ("good" if v >= 0.9 else "note") if harmless else ("bad" if v >= 0.9 else "good")
            out += [B(x - 23, y, 46, 22, f"{v:.3f}", kind, size=10.5, r=3)]
    out += [L(16, 175, 328, 175, "#9ca3af", 1, dash=True),
            R(16, 216, 10, 10, "#fee2e2", RED), T(30, 225, "missed: an error left at 0.9 or more", 10.5, SUB, "start"),
            R(16, 232, 10, 10, "#dcfce7", GREEN), T(30, 241, "noticed, or rightly unmoved", 10.5, SUB, "start"),
            R(16, 248, 10, 10, "#fef3c7", AMBER), T(30, 257, "punished a harmless change", 10.5, SUB, "start"),
            T(170, 284, "Also: a wrong-patient floor, and Kendall τ between\nthe rankings each measure gives", 10.5, MUTED)]
    return svg(340, 312, "M27 · Is the ruler right?", *out)


@fig("m28-ceilings")
def _():
    kx, y = [40, 80, 120, 156], lambda v: 170 - (v - 0.3) * 400  # noqa: E731
    sft, rl = [0.40, 0.48, 0.54, 0.58], [0.46, 0.50, 0.52, 0.53]
    line = lambda vals: "M" + " L".join(f"{x},{y(v):g}" for x, v in zip(kx, vals))  # noqa: E731
    out = [L(30, 170, 164, 170, "#9ca3af"), L(30, 50, 30, 170, "#9ca3af"),
           P(line(sft), MUTED, 2, arrow=False), P(line(rl), BLUE, 2, arrow=False)]
    out += [C(x, y(v), 3, MUTED) for x, v in zip(kx, sft)] + [C(x, y(v), 3, BLUE) for x, v in zip(kx, rl)]
    out += [T(x, 184, str(k), 10.5, MUTED) for x, k in zip(kx, [1, 2, 4, 8])]
    out += [T(150, 52, "SFT", 10.5, MUTED, "end", bold=True), T(150, 98, "RL", 10.5, BLUE, "end", bold=True),
            T(97, 200, "k samples: expected best", 10.5, MUTED),
            L(190, 170, 324, 170, "#9ca3af"), L(190, 50, 190, 170, "#9ca3af"),
            P("M203,62 C240,66 280,90 320,122", VIOLET, 2, arrow=False),
            T(257, 186, "coverage: share answered", 10.5, MUTED), T(198, 62, "score", 10, MUTED, "start"),
            T(97, 228, "RL above SFT at k = 1, below\nat k = 8: the writer narrowed", 10.5, SUB),
            T(257, 228, "unsure studies go to a\nradiologist; the score rises", 10.5, SUB),
            T(330, 274, "schematic", 9.5, MUTED, "end", italic=True)]
    return svg(340, 280, "M28 · Ceilings and deferral", *out)


@fig("m29-plan")
def _():
    steps = [(60, VIOLET, "analysis plan committed", "primary measure, comparisons, Holm,\ncheckpoint rule, seeds, exclusions"),
             (116, BLUE, "the full run", "each variant names its matched\ncontrol (vs)"),
             (172, GREEN, "paired bootstrap", "against SFT and the matched control,\nHolm-adjusted within each measure"),
             (228, MUTED, "provenance per session", "commit, settings, GPU, package versions"),
             (270, MUTED, "every table also in LaTeX", "")]
    out = [L(30, 60, 30, 270, GRID, 2)]
    for y, c, head, sub in steps:
        out += [C(30, y, 7, c), T(46, y + 4, head, 12, INK, "start", bold=True)] + ([T(46, y + 20, sub, 10.5, MUTED, "start")] if sub else [])
    out += [T(170, 302, "Every “beats” in the paper cites a paired-table row.", 11, INK)]
    return svg(340, 314, "M29 · Plan first, then paired tests", *out)


@fig("m30-run-reports")
def _():
    page = "M40,146 L280,146 L300,166 L300,262 L40,262 Z"
    out = [B(16, 42, 148, 28, "results.json", "data", size=11), B(176, 42, 148, 28, "Kaggle log", "data", size=11),
           A(90, 70, 150, 92), A(250, 70, 190, 92), B(80, 94, 180, 40, "run_report(R, tables)", "model", size=11, sub="observations by rule"),
           A(170, 134, 170, 144), P(page, MUTED, 1.5, arrow=False, fill="#ffffff"), P("M280,146 L280,166 L300,166", MUTED, 1, arrow=False),
           T(54, 166, "report_<run>_<UTC>.md", 11, INK, "start", bold=True, mono=True),
           T(54, 188, "• when, where: UTC times, commit, GPU\n• the settings\n• every row: scores, cost, finish time\n"
                      "• observations, by fixed rules\n• every results table", 10.5, SUB, "start"),
           T(170, 282, "A copy goes to docs/reports/.", 10.5, MUTED)]
    return svg(340, 294, "M30 · A dated report for every run", *out)


@fig("m31-external")
def _():
    srcs = ["v1, re-run (X21)", "R2Gen, R2GenCMN", "CheXagent-2-3b", "MedGemma 1.5 4B"]
    out = [B(16, 42 + 32 * i, 126, 26, s, "data", size=10.5) for i, s in enumerate(srcs)]
    out += [A(144, 55 + 32 * i, 164, 94 + 8 * i) for i in range(4)]
    out += [B(166, 78, 80, 54, "external", "note", sub="*.json\n{uid: report}"), A(248, 105, 258, 105),
            B(260, 78, 68, 54, "notebook", "model", sub="EXTERNAL"), A(294, 132, 294, 166),
            B(16, 168, 310, 42, "rows ext_<name>: the same scorers,", "good", size=11.5,
              sub="bootstrap and paired tests, on the same 590 studies"),
            A(170, 210, 170, 226), B(16, 228, 310, 42, "comparison_table.py", "check", sub="measured rows above rows quoted from papers")]
    return svg(340, 284, "M31 · Other methods, scored by our code", *out)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, make in FIGS.items():
        text = make()
        ET.fromstring(text)                      # every picture must parse: an unescaped "<" or "&" fails here
        (OUT / f"{name}.svg").write_text(text)
    print(len(FIGS), "figures written to", OUT)
