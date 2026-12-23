"""Draw the guide's result charts from the run records (python docs/guide/charts.py, from the repo root)."""
import json, matplotlib
matplotlib.use("svg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"Helvetica","font.size":9,"axes.spines.top":False,"axes.spines.right":False,
  "axes.edgecolor":"#9ca3af","xtick.color":"#4b5563","ytick.color":"#374151","svg.fonttype":"none"})
B,O,G="#257de0","#f47230","#6b7280"
OUT=str(__import__("pathlib").Path(__file__).resolve().parent / "figs") + "/"   # run from the repo root
V="dapo sum dara value value_sentence align_sentence ref clipcov random rft sft_more distill distill_only privileged g2 vcrl abnormal".split()
s0=json.load(open("runs/kaggle-full-part4/v2/results.json")); s1=json.load(open("runs/kaggle-seeds-c/v2/results.json"))
m=lambda R,k,x="CheXbert-F1-micro-14":R[k]["metrics"][x] if isinstance(R.get(k),dict) else None
fig,ax=plt.subplots(figsize=(6.6,4.6))
for i,v in enumerate(V):
    a,b=m(s0,v+"_s0"),m(s1,v+"_s1")
    if a is not None and b is not None: ax.plot([a,b],[i,i],color="#d1d5db",lw=2,zorder=1)
    if a is not None: ax.scatter(a,i,s=46,color=B,zorder=3,edgecolor="white",lw=1.5,label="seed 0" if i==0 else None)
    if b is not None: ax.scatter(b,i,s=46,color=O,zorder=3,edgecolor="white",lw=1.5,label="seed 1" if i==0 else None)
fl=m(s0,"floor_most_common"); sf=m(s0,"sft")
ax.axvline(fl,color=G,ls="--",lw=1); ax.text(fl,-0.75,f"always-normal floor {fl:.3f} ",color="#374151",fontsize=8,ha="right",va="center")
ax.axvline(sf,color=G,ls=":",lw=1); ax.text(sf,-0.75,f" SFT {sf:.3f}",color="#374151",fontsize=8,ha="left",va="center")
ax.set_yticks(range(len(V))); ax.set_yticklabels(V); ax.invert_yaxis(); ax.set_ylim(len(V)-0.4,-1.2)
ax.set_xlabel("CheXbert-F1-micro-14 on 590 IU X-Ray test studies (higher is better)")
ax.grid(axis="x",color="#eef0f3"); ax.legend(frameon=False,loc="center left",bbox_to_anchor=(0.12,0.62))
fig.tight_layout(); fig.savefig(OUT+"iu_seeds.svg"); plt.close(fig)
# distinct reports
fig,ax=plt.subplots(figsize=(6.6,4.2))
vals=[m(s0,v+"_s0","distinct_reports") for v in V]
ax.barh(range(len(V)),vals,color=B,height=0.62)
for i,x in enumerate(vals): ax.text(x+0.6,i,f"{x:.0f}",va="center",fontsize=8,color="#374151")
ax.set_yticks(range(len(V))); ax.set_yticklabels(V); ax.invert_yaxis()
ax.set_xlabel("Distinct reports written for 590 test studies (seed 0); the radiologists wrote 590 different ones")
ax.grid(axis="x",color="#eef0f3"); fig.tight_layout(); fig.savefig(OUT+"iu_distinct.svg"); plt.close(fig)
# FORA
F=json.load(open("runs/hpc-canary-fora/results.json"))
rows=["floor_most_common","floor_nearest","template","sft","teacher_sft"]+[v+"_s0" for v in V]
x=[m(F,r) for r in rows]
fig,ax=plt.subplots(figsize=(6.6,5.0))
cols=[G if not r.endswith("_s0") else B for r in rows]
ax.barh(range(len(rows)),x,color=cols,height=0.62)
for i,v in enumerate(x): ax.text(v+0.004,i,f"{v:.3f}",va="center",fontsize=7.5,color="#374151")
ax.axvline(m(F,"floor_most_common"),color=G,ls="--",lw=1)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r.replace("_s0","") for r in rows]); ax.invert_yaxis()
ax.set_xlim(0.3,0.5); ax.set_xlabel("CheXbert-F1-micro-14, FORA canary (2,000 test studies, seed 0)")
ax.grid(axis="x",color="#eef0f3"); fig.tight_layout(); fig.savefig(OUT+"fora.svg"); plt.close(fig)
print("ok")

# the IU X-Ray results table (Chapter 16), from the same records
ex = json.load(open("runs/kaggle-full-part3-ext/v2/results.json"))
f = lambda x, d=3: "–" if x is None else (f"{x:.0f}" if d == 0 else f"{x:.{d}f}")  # noqa: E731
C = ["CheXbert-F1-micro-14", "CheXbert-F1-micro-5", "RadGraph-F1-partial", "BLEU-4", "CIDEr", "distinct_reports"]
rows = ["<table><tr><th>Row</th><th>CheXbert-F1-14<br>seed 0 / seed 1</th><th>CheXbert-F1-5<br>seed 0 / 1</th>"
        "<th>RadGraph-F1<br>seed 0 / 1</th><th>BLEU-4<br>seed 0</th><th>CIDEr<br>seed 0</th><th>Distinct reports<br>seed 0 / 1</th></tr>"]
for k in ["floor_most_common", "floor_nearest", "floor_wrong_patient", "template", "sft", "teacher_sft"]:
    rows.append(f"<tr><td><i>{k}</i></td>" + "".join(f"<td>{f(m(s0, k, c), 0 if c == C[5] else 3)}</td>" for c in C) + "</tr>")
for v in V:
    a, b = v + "_s0", v + "_s1"
    two = lambda c, d=3: f"{f(m(s0, a, c), d)} / {f(m(s1, b, c), d)}"  # noqa: E731
    rows.append(f"<tr><td><code>{v}</code></td><td>{two(C[0])}</td><td>{two(C[1])}</td><td>{two(C[2])}</td>"
                f"<td>{f(m(s0, a, C[3]))}</td><td>{f(m(s0, a, C[4]))}</td><td>{two(C[5], 0)}</td></tr>")
for k in dict.fromkeys([k for k in list(ex) + list(s1) if k.startswith("ext_")]):
    R = ex if k in ex else s1
    rows.append(f"<tr><td><b>{k}</b></td>" + "".join(f"<td>{f(m(R, k, c), 0 if c == C[5] else 3)}</td>" for c in C) + "</tr>")
rows.append("</table>")
(__import__("pathlib").Path(OUT).parent / "_iu_table.html").write_text("\n".join(rows))
print("table ok")
