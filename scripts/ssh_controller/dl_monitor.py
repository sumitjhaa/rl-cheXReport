"""Live view of the dataset downloads on the IITGN cluster: http://localhost:8765

Every 10 s (start to start) one SSH command, over one reused connection, reads:
  - the size of each ~/data/<dataset> (du, includes partial downloads)
  - the size of every file in ~/setup_logs/catalog.tsv (built on the cluster by dl_catalog.py in this folder)
  - the tail of each ~/setup_logs/dl_*.log, the download processes, and disk space.
The page has four tabs: Overview, Files (every batch and file against its upstream size), Jobs, Cluster.
Standard library only. Stop with Ctrl-C.

    python3 scripts/ssh_controller/dl_monitor.py   (or open the Downloads page of server.py)
"""
import json, subprocess, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOST = "sumitjha@10.0.138.33"
PORT = 8765
EVERY = 10  # seconds, start to start

INFO = {  # display name, what it is, plan
    "iu": ("IU-Xray", "7,470 images, 3,955 reports (Indiana)", "Complete"),
    "rexgradient": ("ReXGradient-160K", "273k images, 160k studies, 3 US health systems", "Metadata done; 10 image parts wait for your go"),
    "chexpert_plus": ("CheXpert Plus", "223k images, 187k reports (Stanford); Findings in 59k", "Reports + labels done; 5 PNG zips wait for your go"),
    "fora": ("FORA", "302k images, 287k studies (Istanbul), reports translated to English", "Text done; 98 image batches wait for your go"),
    "chexthought": ("CheXthought", "103k radiologist reasoning traces on CheXpert Plus images", "Complete"),
    "rexvqa": ("ReXVQA", "654k questions on ReXGradient images", "Complete"),
    "xraydar": ("X-Raydar", "979 UK exams with reports, labels, boxes", "Complete"),
    "chexmultimodal": ("CheXmultimodal", "324 Stanford studies with clinical history", "Complete"),
    "chexlocalize": ("CheXlocalize", "Radiologist outlines of 10 findings", "Downloading, 8 files at a time"),
    "radgraph_chexpert": ("RadGraph: CheXpert", "RadGraph annotations of CheXpert reports", "Complete"),
}

REMOTE = r"""
exec 9>~/.dlmon.lock; flock -n 9 || { echo "---BUSY"; exit 0; }  # one poll at a time: slow ones piled up (2026-12-18)
echo "---CATMTIME"; stat -c %Y ~/setup_logs/catalog.tsv 2>/dev/null
echo "---EXP"; cat ~/setup_logs/expected.tsv 2>/dev/null
echo "---DU"; for n in $( (cut -f1 ~/setup_logs/catalog.tsv; cut -f1 ~/setup_logs/expected.tsv) 2>/dev/null | sort -u); do case " $SKIP " in *" $n "*) continue;; esac; [ -d ~/data/"$n" ] && printf '%s\t%s\n' "$n" "$(du -sb ~/data/"$n" 2>/dev/null | cut -f1)"; done  # tracked datasets only: du of the 300k-file *_1024 folders every 10 s slowed the shared disk (2026-12-18)
echo "---STAT"; cd ~/data && awk -F'\t' -v skip=" $SKIP " 'index(skip, " " $1 " ")==0 {print $2}' ~/setup_logs/catalog.tsv 2>/dev/null | xargs -r -d '\n' stat -c '%s	%n' 2>/dev/null; cd ~
echo "---PARTIAL"; find ~/data/*/.cache -name '*.incomplete' -printf '%s\t%P\n' 2>/dev/null
echo "---LOGS"; for f in ~/setup_logs/dl_*.log; do echo "## $(basename "$f") $(stat -c %Y "$f")"; tail -c 6000 "$f" | tr '\r' '\n' | grep -v '^\s*$' | tail -14; done
echo "---PROCS"; ps -u $USER -o pid=,etime=,args= | grep -E 'dl_[a-z_]+\.sh|snapshot_download|rawFiles|curl |hf_hub' | grep -v grep | cut -c1-180
echo "---DF"; df -B1 ~ | tail -1
"""
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ControlMaster=auto",
       "-o", "ControlPath=/tmp/dlmon-%r@%h", "-o", "ControlPersist=120", HOST]

state = {"ok": False, "error": "first poll pending", "t": 0, "t_start": 0, "poll_s": None,
         "datasets": [], "logs": [], "procs": [], "disk": None}
catalog = {"mtime": None, "rows": []}  # rows: (dataset, path, bytes, group, source)
_prev = {}
_done = {}  # finished dataset -> (du bytes, {path: bytes}); not measured again (saves load on the shared disk)


def sections(out):
    sec, cur = {}, None
    for line in out.splitlines():
        if line.startswith("---") and line[3:].isupper():
            cur = line[3:]; sec[cur] = []
        elif cur:
            sec[cur].append(line)
    return sec


def load_catalog(mtime):
    if mtime == catalog["mtime"]:
        return
    r = subprocess.run(SSH + ["cat ~/setup_logs/catalog.tsv"], capture_output=True, text=True, timeout=60)
    rows = []
    for l in r.stdout.splitlines():
        p = l.split("\t")
        if len(p) == 5:
            rows.append((p[0], p[1], int(p[2]), p[3], p[4]))
    catalog.update(mtime=mtime, rows=rows)


def build(sec):
    now = time.time()
    exp = {}
    for l in sec.get("EXP", []):
        p = l.split("\t")
        if len(p) == 2 and p[1].strip().isdigit():
            exp[p[0]] = int(p[1])
    du = {}
    for l in sec.get("DU", []):
        n, _, b = l.partition("\t")
        du[n] = int(b) if b.strip().isdigit() else 0
    have = {}
    for l in sec.get("STAT", []):
        b, _, path = l.partition("\t")
        if b.isdigit():
            have[path] = int(b)
    for d, (b, files) in _done.items():
        du.setdefault(d, b)
        for path, size in files.items():
            have.setdefault(path, size)
    partial = sum(int(l.split("\t")[0]) for l in sec.get("PARTIAL", []) if l.split("\t")[0].isdigit())

    by = {}
    for d, path, size, grp, src in catalog["rows"]:
        by.setdefault(d, []).append((path, size, grp, src))
    out = []
    for d in sorted(set(du) | set(by), key=lambda x: list(INFO).index(x) if x in INFO else 99):
        b = du.get(d, 0)
        t0, b0 = _prev.get(d, (now, b))
        speed = max((b - b0) / (now - t0), 0.0) if now > t0 else 0.0
        _prev[d] = (now, b)
        files = by.get(d, [])
        groups = {}
        for path, size, grp, src in files:
            h = have.get(path, 0)
            g = groups.setdefault(grp, {"name": grp, "n": 0, "done": 0, "up": 0, "have": 0, "files": []})
            g["n"] += 1; g["up"] += size; g["have"] += min(h, size) if size else h
            g["done"] += 1 if (h and (h >= size)) else 0
            g["files"].append([path.split("/", 1)[1], size, h])
        up = sum(g["up"] for g in groups.values()) or exp.get(d, 0)
        n = sum(g["n"] for g in groups.values())
        done = sum(g["done"] for g in groups.values())
        cat_have = sum(g["have"] for g in groups.values())
        if not files:
            n = done = None
            cat_have = b
        complete = (n is not None and n and done == n) or (n is None and up and b >= up)
        status = "Complete" if complete else "Downloading" if speed > 1e5 else "Partial" if cat_have > 0 else "Not started"
        eta = (up - cat_have) / speed if speed > 1e5 and up > cat_have else None
        name, desc, plan = INFO.get(d, (d, "", ""))
        if complete:
            plan = "Complete"
        if complete and d not in _done and (n is not None or up):
            _done[d] = (b, {f"{d}/{f[0]}": f[2] for g in groups.values() for f in g["files"]})
        out.append({"id": d, "name": name, "desc": desc, "plan": plan, "source": files[0][3] if files else "Kaggle",
                    "disk": b, "have": cat_have, "up": up, "n": n, "done": done, "speed": speed, "eta": eta, "status": status,
                    "groups": sorted(groups.values(), key=lambda g: g["name"])})
    logs, cur = [], None
    for l in sec.get("LOGS", []):
        if l.startswith("## "):
            nm, _, mt = l[3:].rpartition(" ")
            cur = {"name": nm, "age": now - int(mt) if mt.isdigit() else None, "lines": []}
            logs.append(cur)
        elif cur:
            cur["lines"].append(l)
    for g in logs:
        tail = " ".join(g["lines"][-2:])
        g["status"] = ("Done" if "ALL DONE" in tail else "Failed" if "FAIL" in tail else "Stopped" if "STOPPED" in tail
                       else "Running" if (g["age"] or 0) < 120 else "Stalled")
    df = (sec.get("DF") or [""])[0].split()
    disk = {"size": int(df[1]), "used": int(df[2]), "free": int(df[3])} if len(df) >= 4 and df[1].isdigit() else None
    return out, logs, [p.strip() for p in sec.get("PROCS", []) if p.strip()], disk, partial


def poll():
    while True:
        t_start = time.time()
        try:
            r = subprocess.run(SSH + [f"SKIP='{' '.join(sorted(_done))}'\n" + REMOTE], capture_output=True, text=True, timeout=120)
            if "---BUSY" in r.stdout:  # the last poll still runs on the cluster: keep its numbers, do not stack another
                state.update(error="the previous poll is still running on the cluster (slow disk)", t=time.time())
                time.sleep(EVERY)
                continue
            if "---DU" not in r.stdout:
                raise RuntimeError((r.stderr or "no output").strip()[:300])
            sec = sections(r.stdout)
            load_catalog((sec.get("CATMTIME") or [None])[0])
            ds, logs, procs, disk, partial = build(sec)
            state.update(ok=True, error=None, t=time.time(), t_start=t_start, poll_s=time.time() - t_start,
                         datasets=ds, logs=logs, procs=procs, disk=disk, partial=partial, catalog_files=len(catalog["rows"]))
        except Exception as e:  # keep the last good numbers, show the error
            state.update(ok=False, error=str(e)[:300], t=time.time())
        time.sleep(max(0, EVERY - (time.time() - t_start)))


PAGE = r"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Downloads · IITGN cluster</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{color-scheme:light dark;--bg:#f5f5f7;--card:#fff;--fg:#1d1d1f;--mute:#6e6e73;--faint:#aeaeb2;--line:#e5e5ea;--track:#ececf0;
 --accent:#007aff;--ok:#248a3d;--warn:#b25000;--bad:#d70015;--sel:#e8f0fe}
@media(prefers-color-scheme:dark){:root{--bg:#161618;--card:#232326;--fg:#f5f5f7;--mute:#98989d;--faint:#636366;--line:#38383a;--track:#2c2c2e;
 --accent:#0a84ff;--ok:#30d158;--warn:#ff9f0a;--bad:#ff453a;--sel:#0a84ff26}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:13px/1.45 -apple-system,BlinkMacSystemFont,"SF Pro Text",system-ui,sans-serif;-webkit-font-smoothing:antialiased}
.wrap{max-width:1120px;margin:0 auto;padding:28px 24px 48px}
header{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:baseline;justify-content:space-between;margin-bottom:18px}
h1{font:600 24px/1.15 -apple-system,"SF Pro Display",system-ui,sans-serif;letter-spacing:-.02em;margin:0}
.sub,.mute{color:var(--mute)} .faint{color:var(--faint)} .num{font-variant-numeric:tabular-nums}
.live{font-size:12px;color:var(--mute)} .live b{font-weight:500;color:var(--fg)} .live .err{color:var(--bad)}
nav{display:inline-flex;background:var(--track);border-radius:8px;padding:2px;margin-bottom:18px}
nav button{all:unset;cursor:pointer;padding:5px 14px;border-radius:6px;font-size:12.5px;color:var(--fg)}
nav button[aria-selected=true]{background:var(--card);box-shadow:0 1px 2px rgba(0,0,0,.12);font-weight:500}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:18px}
.tile{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px}
.tile .k{font-size:11.5px;color:var(--mute)} .tile .v{font:600 22px/1.2 -apple-system,"SF Pro Display",system-ui,sans-serif;letter-spacing:-.01em;margin-top:4px}
.tile .s{font-size:11.5px;color:var(--mute);margin-top:2px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;overflow:hidden}
table{width:100%;border-collapse:collapse}
th{font-weight:500;font-size:11.5px;color:var(--mute);text-align:left;padding:9px 14px;border-bottom:1px solid var(--line);white-space:nowrap}
td{padding:10px 14px;border-bottom:1px solid var(--line);vertical-align:top}
tr:last-child td{border-bottom:0} td.r,th.r{text-align:right}
.track{height:4px;border-radius:2px;background:var(--track);overflow:hidden;margin-top:6px;min-width:90px}
.track i{display:block;height:100%;background:var(--accent)} .track i.full{background:var(--ok)}
.st{font-size:12px;font-weight:500} .st.Complete{color:var(--ok)} .st.Downloading{color:var(--accent)} .st.Partial{color:var(--warn)} .st.Not\ started{color:var(--faint)}
.st.Failed,.st.Stalled{color:var(--bad)} .st.Stopped{color:var(--faint)} .st.Running{color:var(--accent)} .st.Done{color:var(--ok)}
.desc{font-size:11.5px;color:var(--mute);margin-top:1px}
.split{display:grid;grid-template-columns:230px 1fr;gap:16px;align-items:start}
.side{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:6px}
.side button{all:unset;display:flex;justify-content:space-between;gap:8px;width:100%;box-sizing:border-box;padding:7px 10px;border-radius:7px;cursor:pointer}
.side button[aria-selected=true]{background:var(--sel)} .side small{color:var(--mute);font-variant-numeric:tabular-nums}
select.side-m{display:none;width:100%;padding:8px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--fg);font:inherit;margin-bottom:12px}
.dshead{display:flex;flex-wrap:wrap;justify-content:space-between;gap:6px 16px;margin:2px 2px 12px}
.dshead h2{font-size:17px;margin:0;font-weight:600}
.filter{width:100%;padding:7px 10px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--fg);font:inherit;margin-bottom:12px}
tr.grp{cursor:pointer} tr.grp:hover td{background:var(--bg)} .chev{display:inline-block;width:12px;color:var(--mute)}
tr.f td{font-size:12px;padding:6px 14px 6px 34px;color:var(--mute)} tr.f td.r{padding-right:14px}
.mono{font:11.5px/1.5 ui-monospace,"SF Mono",Menlo,monospace}
.job{padding:12px 16px;border-bottom:1px solid var(--line)} .job:last-child{border-bottom:0}
.job pre{margin:8px 0 0;white-space:pre-wrap;word-break:break-all;color:var(--mute);max-height:260px;overflow:auto}
.kv{display:grid;grid-template-columns:170px 1fr;gap:8px 16px;padding:14px 16px}
.hidden{display:none}
@media(max-width:760px){.wrap{padding:18px 12px 36px}.split{grid-template-columns:1fr}.side{display:none}select.side-m{display:block}
 .hide-s{display:none} td,th{padding:8px 10px} .kv{grid-template-columns:1fr}}

/* flat: no boxes, dots or pills */
.tile,.card,.side{background:none;border:0;border-radius:0}
.tiles{gap:0 32px} .tile{padding:4px 0 14px;border-bottom:1px solid var(--line)}
.card{border-top:1px solid var(--line)}
th{background:var(--bg)} td,th{padding-left:0} td:last-child,th:last-child{padding-right:0}
nav{background:none;padding:0;border-radius:0;border-bottom:1px solid var(--line);gap:20px;display:flex}
nav button{border-radius:0;padding:6px 0;margin-bottom:-1px;border-bottom:2px solid transparent}
nav button[aria-selected=true]{background:none;box-shadow:none;border-bottom-color:var(--accent)}
.side{padding:0;border-right:1px solid var(--line)} .side button{border-radius:0;padding:6px 12px 6px 0}
.side button[aria-selected=true]{background:none;color:var(--accent);font-weight:600}
.filter,select.side-m{border-radius:6px}
.track{border-radius:0;height:3px} .track i{border-radius:0}
tr.grp:hover td{background:none;color:var(--accent)}
</style>
<div class="wrap">
<header><h1>Downloads</h1><div class="live num" id="live">Connecting…</div></header>
<nav role="tablist" id="tabs">
 <button role="tab" data-t="overview" aria-selected="true">Overview</button>
 <button role="tab" data-t="files" aria-selected="false">Files</button>
 <button role="tab" data-t="jobs" aria-selected="false">Jobs</button>
 <button role="tab" data-t="cluster" aria-selected="false">Cluster</button>
</nav>
<section id="overview"></section>
<section id="files" class="hidden"></section>
<section id="jobs" class="hidden"></section>
<section id="cluster" class="hidden"></section>
</div>
<script>
const $=id=>document.getElementById(id);
const gb=b=>b==null?'—':b===0?'0':b>=1e12?(b/1e12).toFixed(2)+' TB':b>=1e9?(b/1e9).toFixed(2)+' GB':b>=1e6?(b/1e6).toFixed(1)+' MB':(b/1e3).toFixed(0)+' KB';
const dur=s=>s==null?'—':s<60?Math.round(s)+' s':s<3600?Math.round(s/60)+' min':s<172800?(s/3600).toFixed(1)+' h':(s/86400).toFixed(1)+' d';
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const pct=(a,b)=>b?Math.min(100,100*a/b):null;
const bar=p=>p==null?'':`<div class="track"><i class="${p>=99.95?'full':''}" style="width:${p}%"></i></div>`;
let S=null, tab='overview', sel=null, open=new Set(), q='';

$('tabs').onclick=e=>{const t=e.target.dataset.t;if(!t)return;tab=t;
 for(const b of $('tabs').children)b.setAttribute('aria-selected',b.dataset.t==t);
 for(const s of ['overview','files','jobs','cluster'])$(s).classList.toggle('hidden',s!=t);draw()};

function overview(){
 const D=S.datasets, have=D.reduce((a,d)=>a+d.disk,0), up=D.reduce((a,d)=>a+Math.max(d.up,d.have),0),
  left=D.reduce((a,d)=>a+Math.max(0,d.up-d.have),0), sp=D.reduce((a,d)=>a+d.speed,0),
  nf=D.reduce((a,d)=>a+(d.n||0),0), df=D.reduce((a,d)=>a+(d.done||0),0);
 return `<div class="tiles num">
  <div class="tile"><div class="k">On the cluster</div><div class="v">${gb(have)}</div><div class="s">${D.length} datasets in ~/data</div></div>
  <div class="tile"><div class="k">Everything upstream</div><div class="v">${gb(up)}</div><div class="s">${df.toLocaleString()} of ${nf.toLocaleString()} listed files</div></div>
  <div class="tile"><div class="k">Not downloaded yet</div><div class="v">${gb(left)}</div><div class="s">${sp>1e5?'at '+gb(sp)+'/s now':'nothing moving'}</div></div>
  <div class="tile"><div class="k">Cluster disk free</div><div class="v">${gb(S.disk&&S.disk.free)}</div><div class="s">of ${gb(S.disk&&S.disk.size)} shared</div></div>
 </div>
 <div class="card"><table class="num"><thead><tr><th>Dataset</th><th class="hide-s">Source</th><th class="r">Files</th><th class="r">Size</th><th style="width:16%">Progress</th><th class="r hide-s">Speed</th><th class="r">ETA</th><th>Status</th></tr></thead><tbody>
 ${D.map(d=>{const p=pct(d.have,d.up);return `<tr>
  <td><div>${esc(d.name)}</div><div class="desc">${esc(d.desc)}</div><div class="desc faint">${esc(d.plan)}</div></td>
  <td class="hide-s mute">${esc(d.source)}</td>
  <td class="r">${d.n==null?'—':d.done.toLocaleString()+' / '+d.n.toLocaleString()}</td>
  <td class="r">${gb(d.have)}<div class="desc">of ${gb(d.up)}</div></td>
  <td>${p==null?'':(p<0.05&&p>0?'&lt;0.1':p.toFixed(1))+'%'}${bar(p)}</td>
  <td class="r hide-s">${d.speed>1e5?gb(d.speed)+'/s':'—'}</td>
  <td class="r">${dur(d.eta)}</td>
  <td><span class="st ${d.status}">${d.status}</span></td></tr>`}).join('')}
 </tbody></table></div>`;
}
function files(){
 const D=S.datasets.filter(d=>d.groups.length);
 if(!sel||!D.find(d=>d.id==sel))sel=(D[0]||{}).id;
 const d=D.find(x=>x.id==sel);
 const side=D.map(x=>`<button data-ds="${x.id}" aria-selected="${x.id==sel}"><span>${esc(x.name)}</span><small>${x.done}/${x.n}</small></button>`).join('');
 const opts=D.map(x=>`<option value="${x.id}" ${x.id==sel?'selected':''}>${esc(x.name)} (${x.done}/${x.n})</option>`).join('');
 if(!d)return '<div class="mute">No catalog yet.</div>';
 const ql=q.toLowerCase(), rows=d.groups.map(g=>{
  const fs=ql?g.files.filter(f=>f[0].toLowerCase().includes(ql)):g.files; if(ql&&!fs.length)return '';
  const key=d.id+'|'+g.name, isOpen=open.has(key)||(ql&&fs.length<=200), p=pct(g.have,g.up);
  const st=g.done==g.n?'Complete':g.have>0?'Partial':'Not started';
  let h=`<tr class="grp" data-g="${esc(key)}"><td><span class="chev">${isOpen?'▾':'▸'}</span>${esc(g.name)}</td>
   <td class="r">${g.done.toLocaleString()} / ${g.n.toLocaleString()}</td><td class="r">${gb(g.have)} <span class="faint">/ ${gb(g.up)}</span></td>
   <td class="hide-s" style="width:18%">${bar(p)}</td><td><span class="st ${st}">${st}</span></td></tr>`;
  if(isOpen){const show=fs.slice(0,500);h+=show.map(f=>{const s=f[2]>=f[1]&&f[2]>0?'Complete':f[2]>0?'Downloading':'Not started';
   return `<tr class="f"><td class="mono">${esc(f[0])}</td><td class="r"></td><td class="r">${f[2]?gb(Math.min(f[2],f[1]||f[2])):'—'} <span class="faint">/ ${f[1]?gb(f[1]):'size n/a'}</span></td><td class="hide-s"></td><td><span class="st ${s}">${s}</span></td></tr>`}).join('');
   if(fs.length>500)h+=`<tr class="f"><td colspan="5">… ${fs.length-500} more; filter to narrow down</td></tr>`}
  return h}).join('');
 return `<select class="side-m" id="dsm">${opts}</select><div class="split"><div class="side" id="side">${side}</div><div>
  <div class="dshead num"><h2>${esc(d.name)}</h2><span class="mute">${d.done.toLocaleString()} of ${d.n.toLocaleString()} files · ${gb(d.have)} of ${gb(d.up)} · ${esc(d.source)}</span></div>
  <input class="filter" id="q" placeholder="Filter files, e.g. batch07 or part03" value="${esc(q)}">
  <div class="card"><table class="num"><thead><tr><th>Folder / file</th><th class="r">Files</th><th class="r">Size</th><th class="hide-s">Progress</th><th>Status</th></tr></thead><tbody>${rows||'<tr><td colspan="5" class="mute">No match</td></tr>'}</tbody></table></div></div></div>`;
}
function jobs(){
 if(!S.logs.length)return '<div class="mute">No jobs.</div>';
 return `<div class="card">${S.logs.map(g=>`<div class="job"><div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap">
  <span><b style="font-weight:500">${esc(g.name.replace('.log',''))}</b> <span class="mute mono">~/setup_logs/${esc(g.name)}</span></span>
  <span class="num"><span class="st ${g.status}">${g.status}</span> <span class="mute">· last write ${dur(g.age)} ago</span></span></div>
  <pre class="mono">${esc(g.lines.join('\n'))}</pre></div>`).join('')}</div>`;
}
function cluster(){
 const d=S.disk||{};
 return `<div class="card"><div class="kv num">
  <span class="mute">Host</span><span class="mono">sumitjha@10.0.138.33</span>
  <span class="mute">Disk (shared /iitgn)</span><span>${gb(d.used)} used · ${gb(d.free)} free · ${gb(d.size)} total ${bar(pct(d.used,d.size))}</span>
  <span class="mute">Partial HF files</span><span>${gb(S.partial||0)} in .incomplete files</span>
  <span class="mute">Catalog</span><span>${(S.catalog_files||0).toLocaleString()} upstream files · <span class="mono">~/setup_logs/catalog.tsv</span></span>
  <span class="mute">Poll</span><span>every 10 s · last took ${S.poll_s?S.poll_s.toFixed(1)+' s':'—'}</span>
 </div></div>
 <div class="card" style="margin-top:14px"><div class="job"><b style="font-weight:500">Download processes</b>
  <pre class="mono">${esc(S.procs.length?S.procs.join('\n'):'None running')}</pre></div></div>`;
}
function draw(){
 if(!S)return;
 const y=scrollY;
 if(tab=='overview')$('overview').innerHTML=overview();
 if(tab=='files'){const f=document.activeElement&&document.activeElement.id=='q',pos=f?document.activeElement.selectionStart:0;
  $('files').innerHTML=files(); if(f){const i=$('q');i.focus();i.setSelectionRange(pos,pos)}}
 if(tab=='jobs')$('jobs').innerHTML=jobs();
 if(tab=='cluster')$('cluster').innerHTML=cluster();
 scrollTo(0,y);
}
document.addEventListener('click',e=>{
 const b=e.target.closest('[data-ds]'); if(b){sel=b.dataset.ds;q='';draw();return}
 const g=e.target.closest('tr.grp'); if(g){const k=g.dataset.g;open.has(k)?open.delete(k):open.add(k);draw()}});
document.addEventListener('change',e=>{if(e.target.id=='dsm'){sel=e.target.value;q='';draw()}});
document.addEventListener('input',e=>{if(e.target.id=='q'){q=e.target.value;draw()}});
function live(){
 const el=$('live'); if(!S){el.textContent='Connecting…';return}
 const ago=Math.max(0,Math.round(Date.now()/1000-S.t));
 el.innerHTML=S.ok?`Updated <b>${ago}s</b> ago · every 10 s`:`<span class="err">${esc(S.error||'SSH error')}</span> · ${ago}s ago`;
}
async function tick(){try{S=await (await fetch('/state',{cache:'no-store'})).json();draw()}catch(e){S=S&&{...S,ok:false,error:'Monitor not reachable'}}live()}
if(window.top!==window){document.querySelector('header h1').style.display='none';document.querySelector('.wrap').style.padding='16px 20px 24px'}
tick();setInterval(tick,10000);setInterval(live,1000);
</script></html>"""


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/state":
            body, ctype = json.dumps(state).encode(), "application/json"
        else:
            body, ctype = PAGE.encode(), "text/html; charset=utf-8"
        self.send_response(200); self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store"); self.send_header("Content-Length", str(len(body))); self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    threading.Thread(target=poll, daemon=True).start()
    print(f"Monitor on http://localhost:{PORT}  (Ctrl-C to stop)")
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
