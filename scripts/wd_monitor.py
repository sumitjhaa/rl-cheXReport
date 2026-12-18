"""Live view of scripts/wd_download.sh: what is on the WD drive, against what it should hold.
Run: python3 scripts/wd_monitor.py  ->  http://localhost:8767  (reads the drive and its log only; Ctrl-C to stop)"""
import html, os, re, shutil, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

D, PORT = "/Volumes/sumitjha", 8767
LOG = f"{D}/download.log"
# folder, name, expected bytes (None: Redivis/HF lists it only while downloading), what it is
ITEMS = [
    ("chexpert_plus/png_chexpert_plus_chunk_0.zip", "CheXpert Plus PNG chunk 0", 155699119457, "full-size images"),
    ("chexpert_plus/png_chexpert_plus_chunk_1.zip", "CheXpert Plus PNG chunk 1", 155699656670, "full-size images"),
    ("chexpert_plus/png_chexpert_plus_chunk_2.zip", "CheXpert Plus PNG chunk 2", 155700992293, "full-size images"),
    ("chexpert_plus/png_chexpert_plus_chunk_3.zip", "CheXpert Plus PNG chunk 3", 155700998783, "full-size images"),
    ("chexpert_plus/png_chexpert_plus_chunk_4.zip", "CheXpert Plus PNG chunk 4", 97353226496, "full-size images"),
    ("chexpert_plus/df_chexpert_plus_240401.csv", "CheXpert Plus reports", None, "223,462 reports"),
    ("chexpert_plus/labels", "CheXpert Plus labels", None, "3 JSON files"),
    ("iu/chest-xrays-indiana-university.zip", "IU X-Ray", 14134513955, "7,470 images + reports (Kaggle zip)"),
    ("chexlocalize", "CheXlocalize", 3890000000, "2,349 files (~3.9 GB)"),
    ("chexmultimodal", "CheXmultimodal", 490000000, "324 studies (~0.5 GB)"),
    ("radgraph_chexpert", "RadGraph: CheXpert", None, "3 files"),
    ("chexthought", "CheXthought", 500000000, "reasoning traces (~0.5 GB)"),
    ("rexvqa", "ReXVQA", 1580000000, "~1.6 GB"),
    ("xraydar", "X-Raydar", 2810000000, "979 exams (~2.8 GB)"),
]
prev = {}  # path -> (time, bytes), for speed


def size(p):
    if os.path.isfile(p):
        return os.path.getsize(p)
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs if not f.startswith("._"))


def eta(sec):  # minutes, with hours when it is an hour or more
    m = int(sec // 60)
    return f"{m} min" if m < 60 else f"{m // 60} h {m % 60} min"


def gb(b): return f"{b / 1e9:,.1f} GB" if b >= 1e8 else f"{b / 1e6:,.1f} MB"


def listed():  # rel path -> bytes, from the lists wd_download.sh saves
    w = {}
    for f in [f for f in os.listdir(f"{D}/.lists") if f.endswith(".tsv")] if os.path.isdir(f"{D}/.lists") else []:
        for line in open(f"{D}/.lists/{f}"):
            size, rel = line.rstrip("\n").split("\t", 1)
            w[rel] = int(size)
    return w


def row(rel, name, want, what, log, lists):
    p = f"{D}/{rel}"
    exp = sum(v for k, v in lists.items() if k == rel or k.startswith(rel + "/"))
    want = exp or want  # exact once the download has listed it
    have = size(p) if os.path.exists(p) else 0
    now = time.time()
    t0, b0 = prev.get(rel, (now, have))
    speed = (have - b0) / (now - t0) if now > t0 else 0
    prev[rel] = (now, have)
    exact = bool(exp)
    hf = {"rexvqa": "rajpurkarlab/ReXVQA", "xraydar": "dnamodel/xraydar-multimodal"}.get(rel)  # hf_get logs the repo, not the path
    if hf:
        done = re.search(rf"ok {re.escape(hf)} ", log) is not None
    elif exact:  # a listed file or folder: done when every byte is there and aria2 has removed its control file
        done = have >= want and not os.path.exists(p + ".aria2")
    else:  # not listed yet: a log "ok" for this exact file
        done = os.path.isfile(p) and re.search(rf"ok {re.escape(p)} ", log) is not None
    if done:
        state = "done"
    elif re.search(rf"FAIL {re.escape(p)}", log):
        state = "failed"
    else:
        state = "downloading" if speed > 0 else ("waiting" if have == 0 else "partial")
    pct = min(100, 100 * have / want) if want else (100 if state == "done" else 0)
    left = eta((want - have) / speed) if exact and speed > 0 and have < want else ""
    return have, want or 0, state, f"""<tr class="{state}"><td>{html.escape(name)}<div class="w">{html.escape(what)}</div></td>
<td><div class="bar"><i style="width:{pct:.1f}%"></i></div></td><td>{gb(have)}{f' of {gb(want)}' if want else ''}</td>
<td>{state}</td><td>{f'{speed / 1e6:.1f} MB/s' if speed > 0 else ''}</td><td>{left}</td></tr>"""


def page():
    if not os.path.isdir(D):
        return f"<p>{D} is not mounted. Plug in the WD drive.</p>"
    log = open(LOG, errors="replace").read() if os.path.exists(LOG) else ""
    log = log[log.rfind("== restarted"):] if "== restarted" in log else log  # only this run: older FAIL lines are retried
    lists = listed()
    rows = [row(*it, log, lists) for it in ITEMS]
    have, want = sum(r[0] for r in rows), sum(r[1] for r in rows)
    running = os.popen("pgrep -f wd_download.sh").read().strip() != ""
    conns = os.popen("pgrep -x aria2c >/dev/null && lsof -a -p $(pgrep -x aria2c | paste -sd, -) -iTCP -sTCP:ESTABLISHED 2>/dev/null | tail -n +2 | wc -l").read().strip() or "0"
    free = shutil.disk_usage(D).free
    now = time.time()
    t0, b0 = prev.get("__all__", (now, have))
    speed = (have - b0) / (now - t0) if now > t0 else 0
    prev["__all__"] = (now, have)
    overall = f" · {speed / 1e6:.1f} MB/s · about {eta((want - have) / speed)} left" if speed > 0 else ""
    status = ("ALL DONE" if "ALL DONE" in log else "FINISHED WITH FAILURES: rerun scripts/wd_download.sh" if "FAIL:" in log
              else "running" if running
              else "PAUSED: waiting for Redivis's weekly 2 TB limit to reset (checked every 2 h, then it resumes itself)"
              if os.popen("pgrep -f wd_resume_when_allowed.sh").read().strip()
              else "NOT RUNNING: rerun scripts/wd_download.sh (it resumes)")
    full = open(LOG, errors="replace").read() if os.path.exists(LOG) else ""
    w = [l for l in full.splitlines() if " watcher: " in l]
    watch = ""
    if w and not running:
        last = w[-1]
        try:
            t = time.mktime(time.strptime(time.strftime("%Y-") + last[:14], "%Y-%m-%d %H:%M:%S"))
            nxt = f" · next check about {time.strftime('%H:%M', time.localtime(t + 7200))}"
        except ValueError:
            nxt = ""
        watch = f'<p class="bad"><b>Not downloading.</b> Redivis weekly limit: last check {html.escape(last)}{nxt}</p>'
    tail = html.escape("\n".join(log.splitlines()[-25:]))
    ck = open(f"{D}/check.txt").read().splitlines() if os.path.exists(f"{D}/check.txt") else ["no check yet (runs every 15 min)"]
    cls = "ok" if ck[0].endswith("OK") else "bad"
    check = f'<h2>Inconsistency check <small>scripts/wd_check.py</small></h2><p class="{cls}"><b>{html.escape(ck[0])}</b></p><ul>' + \
        "".join(f"<li>{html.escape(l)}</li>" for l in ck[1:]) + "</ul>"
    return f"""<h1>WD drive download <small>{D}</small></h1>
<p class="s">Script: <b>{status}</b> · aria2 connections open: {conns} (zips at once: {os.popen("pgrep -x aria2c | wc -l").read().strip()}) · {gb(have)} of ~{gb(want)} ({100 * have / want:.1f}%){overall} · {gb(free)} free on the drive ·
updated {time.strftime('%H:%M:%S')}</p>
{watch}<table><tr><th>Dataset</th><th></th><th>On drive</th><th>State</th><th>Speed</th><th>ETA</th></tr>{''.join(r[3] for r in rows)}</table>
{check}<h2>Log (last 25 lines)</h2><pre>{tail}</pre>"""


CSS = """body{font:14px system-ui;margin:24px;max-width:1100px;color:#222}h1 small{color:#888;font-weight:400;font-size:14px}
table{border-collapse:collapse;width:100%}td,th{padding:6px 8px;border-bottom:1px solid #eee;text-align:left}
.w{color:#888;font-size:12px}.bar{width:220px;height:10px;background:#eee;border-radius:5px;overflow:hidden}
.bar i{display:block;height:100%;background:#4a7}.downloading .bar i{background:#48c}.failed{color:#c33}
.ok{color:#2a7}.bad{color:#c33}h2 small{color:#888;font-weight:400;font-size:13px}pre{background:#f6f6f6;padding:10px;font-size:12px;overflow:auto}.s{color:#444}
@media(prefers-color-scheme:dark){body{background:#111;color:#ddd}td,th{border-color:#333}.bar{background:#333}.ok{color:#2a7}.bad{color:#c33}h2 small{color:#888;font-weight:400;font-size:13px}pre{background:#1b1b1b}}"""


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        body = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta http-equiv="refresh" content="10">
<title>WD drive download</title><style>{CSS}</style>{page()}</html>""".encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a): pass


if __name__ == "__main__":
    print(f"Monitor on http://localhost:{PORT}  (Ctrl-C to stop)")
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
