"""SSH controller: a local web panel for the hosts you can reach by SSH key. http://localhost:8766

Pages (sidebar): Overview (CPU, memory, disk, network graphs), Processes (sort, filter, kill your own),
Terminal (run a command), Files (browse, preview), Network (latency, download speed test),
Connection (resolved ssh config, round-trip, multiplexing), SLURM (queue, partitions), GPU, Downloads.

Security: listens on 127.0.0.1 only; the Host header must be localhost (blocks DNS rebinding) and every API call
needs a random per-run token that only this page carries (other sites cannot read it across origins). Key login only
(BatchMode): no passwords are asked for or stored. Hosts live in ~/.config/ssh-controller/hosts.json.
Standard library only.

    python3 scripts/ssh_controller/server.py
"""
import json, os, re, secrets, shlex, subprocess, sys, threading, time, urllib.parse, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import dl_monitor  # Downloads page reuses the monitor's poller

PORT = 8766
EVERY = 10  # seconds between background samples
TOKEN = secrets.token_urlsafe(18)
CONF = Path.home() / ".config/ssh-controller/hosts.json"
DEFAULT_HOSTS = [{"name": "iitgn", "target": "sumitjha@10.0.138.33", "port": 22, "note": "IITGN HPC login node"}]
HISTORY = {}  # host -> list of samples for graphs


# ---------- hosts ----------
def ssh_config_hosts():
    out, f = [], Path.home() / ".ssh/config"
    if f.exists():
        for line in f.read_text().splitlines():
            m = re.match(r"\s*Host\s+(.+)", line, re.I)
            if m:
                out += [h for h in m.group(1).split() if not any(c in h for c in "*?!")]
    return out


def load_hosts():
    hosts = json.loads(CONF.read_text()) if CONF.exists() else list(DEFAULT_HOSTS)
    known = {h["name"] for h in hosts}
    hosts += [{"name": h, "target": h, "port": None, "note": "from ~/.ssh/config"} for h in ssh_config_hosts() if h not in known]
    return hosts


def save_hosts(hosts):
    CONF.parent.mkdir(parents=True, exist_ok=True)
    CONF.write_text(json.dumps([h for h in hosts if h.get("note") != "from ~/.ssh/config"], indent=1))


def host(name):
    for h in load_hosts():
        if h["name"] == name:
            return h
    raise KeyError(f"unknown host {name}")


def ssh_base(h):
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "ControlMaster=auto",
           "-o", f"ControlPath=/tmp/sshctl-{h['name']}", "-o", "ControlPersist=300"]
    if h.get("port"):
        cmd += ["-p", str(h["port"])]
    return cmd + [h["target"]]


def run(h, remote, timeout=60):
    t = time.time()
    try:
        r = subprocess.run(ssh_base(h) + [remote], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:  # some sshd keep the session open while a started process lives
        dec = lambda b: b.decode(errors="replace") if isinstance(b, bytes) else (b or "")
        return {"code": "timeout", "out": dec(e.stdout), "secs": round(time.time() - t, 3),
                "err": dec(e.stderr) + f"\n[stopped waiting after {timeout} s; anything it started may still be running on the host]"}
    return {"code": r.returncode, "out": r.stdout, "err": r.stderr, "secs": round(time.time() - t, 3)}


def sections(text):
    sec, cur = {}, None
    for line in text.splitlines():
        if line.startswith("@@"):
            cur = line[2:].strip(); sec[cur] = []
        elif cur:
            sec[cur].append(line)
    return sec


# ---------- collectors ----------
STATS = r"""
echo @@host; hostname; echo @@os; (. /etc/os-release 2>/dev/null; echo "$PRETTY_NAME"); echo @@kernel; uname -srm
echo @@uptime; cut -d' ' -f1 /proc/uptime; echo @@load; cat /proc/loadavg; echo @@nproc; nproc
echo @@cpu; grep -m1 'model name' /proc/cpuinfo | cut -d: -f2
echo @@stat; head -1 /proc/stat; echo @@net; tail -n +3 /proc/net/dev; sleep 1
echo @@stat2; head -1 /proc/stat; echo @@net2; tail -n +3 /proc/net/dev
echo @@mem; grep -E '^(MemTotal|MemAvailable|SwapTotal|SwapFree):' /proc/meminfo
echo @@df; df -B1 -P -x tmpfs -x devtmpfs -x overlay -x squashfs 2>/dev/null | tail -n +2
echo @@users; who | wc -l; echo @@procs; ps -e --no-headers | wc -l
echo @@me; whoami; echo @@top; ps -eo pid=,user=,pcpu=,pmem=,args= --sort=-pcpu | head -8; echo @@gpu; nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits 2>/dev/null
"""


def stats(name):
    h = host(name)
    r = run(h, STATS, timeout=30)
    if r["code"] != 0 and "@@host" not in r["out"]:
        raise RuntimeError(r["err"].strip() or f"ssh exit {r['code']}")
    s, now = sections(r["out"]), time.time()
    one = lambda k: (s.get(k) or [""])[0].strip()
    mem = {l.split(":")[0]: int(l.split()[1]) * 1024 for l in s.get("mem", []) if ":" in l}
    # cpu % and network rates from two readings 1 s apart inside the same call: right from the first sample
    def cpuline(k):
        f = [int(x) for x in one(k).split()[1:]]
        return (f[3] + f[4], sum(f)) if len(f) >= 5 else (0, 0)
    (i1, t1), (i2, t2) = cpuline("stat"), cpuline("stat2")
    cpu = 100 * (1 - (i2 - i1) / (t2 - t1)) if t2 > t1 else None

    def netread(k):
        out = {}
        for l in s.get(k, []):
            iface, _, rest = l.partition(":")
            v = rest.split()
            if len(v) >= 9 and iface.strip() != "lo":
                out[iface.strip()] = (int(v[0]), int(v[8]))
        return out
    n1, n2 = netread("net"), netread("net2")
    net = [{"iface": i, "rx": rx, "tx": tx, "rx_s": max(rx - n1.get(i, (rx, tx))[0], 0), "tx_s": max(tx - n1.get(i, (rx, tx))[1], 0)}
           for i, (rx, tx) in n2.items()]
    disks = []
    for l in s.get("df", []):
        p = l.split()
        if len(p) >= 6 and p[1].isdigit() and not p[0].startswith("/dev/loop"):  # loop mounts: read-only images, always "full"
            disks.append({"fs": p[0], "size": int(p[1]), "used": int(p[2]), "free": int(p[3]), "mount": p[5]})
    gpus = [dict(zip(["name", "util", "mem_used", "mem_total", "temp"], [x.strip() for x in l.split(",")])) for l in s.get("gpu", []) if l.strip()]
    top = []
    for l in s.get("top", []):
        p = l.split(None, 4)
        if len(p) == 5 and p[0].isdigit():
            top.append({"pid": int(p[0]), "user": p[1], "cpu": float(p[2]), "mem": float(p[3]), "cmd": p[4]})
    load = one("load").split()
    rtt = max(r["secs"] - 1.0, 0.0)  # the call includes a 1 s sleep for the CPU/network readings
    sample = {"t": now, "cpu": cpu, "mem": (mem.get("MemTotal", 0) - mem.get("MemAvailable", 0)) / max(mem.get("MemTotal", 1), 1) * 100,
              "load1": float(load[0]) if load else None, "rx": sum(n["rx_s"] for n in net), "tx": sum(n["tx_s"] for n in net), "rtt": rtt}
    hist = HISTORY.setdefault(name, []); hist.append(sample); del hist[:-90]
    return {"host": one("host"), "os": one("os"), "kernel": one("kernel"), "uptime": float(one("uptime") or 0), "load": load[:3],
            "nproc": int(one("nproc") or 0), "cpu_model": one("cpu"), "cpu": cpu, "mem": mem, "disks": disks, "net": net,
            "users": one("users"), "procs": one("procs"), "me": one("me"), "gpus": gpus, "rtt": rtt, "history": hist,
            "top": top, "t": now}


def ps(name, user_only):
    h = host(name)
    sel = "-u $(whoami)" if user_only else "-e"
    r = run(h, f"echo @@me; whoami; echo @@ps; ps {sel} -o pid=,user=,pcpu=,pmem=,rss=,etime=,stat=,args= --sort=-pcpu | head -400")
    s = sections(r["out"])
    rows = []
    for l in s.get("ps", []):
        p = l.split(None, 7)
        if len(p) >= 8 and p[0].isdigit():
            rows.append({"pid": int(p[0]), "user": p[1], "cpu": float(p[2]), "mem": float(p[3]), "rss": int(p[4]) * 1024,
                         "etime": p[5], "stat": p[6], "cmd": p[7]})
    return {"rows": rows, "me": (s.get("me") or [""])[0].strip(), "err": r["err"]}


def ls(name, path):
    h = host(name)
    path = path or "~"
    # keep ~ expandable, quote the rest
    q = "~" if path == "~" else "~/" + shlex.quote(path[2:]) if path.startswith("~/") else shlex.quote(path)
    # markers: login hooks on some hosts print noise on cd
    r = run(h, f"cd {q} >/dev/null 2>&1 || {{ echo No such folder: {shlex.quote(path)}; exit 3; }}; "
               "echo @@cwd; pwd; echo @@ls; find . -mindepth 1 -maxdepth 1 -printf '%M\\t%u\\t%s\\t%TY-%Tm-%TdT%TH:%TM\\t%f\\n' 2>/dev/null | head -2000")
    s = sections(r["out"])
    if "cwd" not in s:
        raise RuntimeError(r["out"].strip().splitlines()[-1] if r["out"].strip() else r["err"].strip())
    lines = [s["cwd"][0]] + s.get("ls", [])
    items = [{"perm": "", "owner": "", "size": 0, "mtime": "", "name": "..", "dir": True, "link": False}] if lines[0] != "/" else []
    for l in lines[1:]:
        p = l.split("\t")
        if len(p) == 5:
            items.append({"perm": p[0], "owner": p[1], "size": int(p[2]) if p[2].isdigit() else 0, "mtime": p[3][:16],
                          "name": p[4], "dir": p[0].startswith("d"), "link": p[0].startswith("l")})
    return {"cwd": lines[0], "items": items}


def cat(name, path):
    r = run(host(name), f"head -c 200000 {shlex.quote(path)} | cat -v | head -2000")
    return {"text": r["out"] or r["err"]}


def slurm(name):
    r = run(host(name), "echo @@q; squeue -u $(whoami) -o '%i|%j|%P|%T|%M|%l|%D|%R' 2>&1; echo @@all; squeue -h 2>/dev/null | wc -l; "
                        "echo @@p; sinfo -h -o '%P|%a|%l|%D|%t|%G' 2>&1")
    s = sections(r["out"])
    split = lambda ls_: [l.split("|") for l in ls_ if "|" in l]
    return {"mine": split(s.get("q", [])), "total_jobs": (s.get("all") or ["?"])[0], "parts": split(s.get("p", [])),
            "available": "command not found" not in r["out"]}


def conn(name):
    h = host(name)
    g = subprocess.run(["ssh", "-G"] + (["-p", str(h["port"])] if h.get("port") else []) + [h["target"]], capture_output=True, text=True)
    cfg = dict(l.split(" ", 1) for l in g.stdout.splitlines() if " " in l)
    keep = ["hostname", "user", "port", "identityfile", "ciphers", "kexalgorithms", "macs", "serveraliveinterval", "compression",
            "connecttimeout", "controlmaster", "controlpath", "forwardagent", "stricthostkeychecking", "hostkeyalgorithms"]
    ver = subprocess.run(["ssh", "-V"], capture_output=True, text=True).stderr.strip()
    chk = subprocess.run(ssh_base(h)[:-1] + ["-O", "check", h["target"]], capture_output=True, text=True).stderr.strip()
    rtts = []
    for _ in range(3):
        rtts.append(run(h, "true", timeout=20)["secs"])
    r = run(h, "echo $SSH_CONNECTION; ssh -V 2>&1; echo; cat /etc/ssh/sshd_config 2>/dev/null | grep -iE '^(ciphers|macs|kex)' | head")
    sc = r["out"].split()
    return {"config": {k: cfg.get(k, "") for k in keep}, "client": ver, "master": chk or "no master",
            "rtt_ms": [round(x * 1000) for x in rtts], "remote": r["out"].strip(),
            "client_addr": sc[0] if len(sc) > 3 else "", "server_addr": sc[2] if len(sc) > 3 else ""}


SPEED_URL = "https://speed.cloudflare.com/__down?bytes=50000000"


def speedtest(name, where):
    if where == "local":
        t = time.time()
        req = urllib.request.Request(SPEED_URL, headers={"User-Agent": "ssh-controller"})
        n = len(urllib.request.urlopen(req, timeout=60).read())
        lat = subprocess.run(["ping", "-c", "4", "1.1.1.1"], capture_output=True, text=True).stdout
    else:
        r = run(host(name), f"curl -s -o /dev/null -w '%{{size_download}} %{{time_total}}' -A ssh-controller '{SPEED_URL}'; echo; "
                            "ping -c 4 1.1.1.1 2>&1 | tail -2", timeout=120)
        first = (r["out"].splitlines() or ["0 1"])[0].split()
        n, t = int(float(first[0])), time.time() - float(first[1])
        lat = r["out"]
    m = re.search(r"= [\d.]+/([\d.]+)/", lat)
    secs = time.time() - t
    return {"where": where, "bytes": n, "secs": round(secs, 2), "mbps": round(n * 8 / secs / 1e6, 1) if secs else None,
            "MBps": round(n / secs / 1e6, 1) if secs else None, "ping_ms": float(m.group(1)) if m else None}


# ---------- background sampler: every page reads fresh numbers instantly ----------
ACTIVE, LATEST = {}, {}  # host -> last time a page asked; host -> latest stats or error


def sampler():
    while True:
        t0 = time.time()
        for name, last in list(ACTIVE.items()):
            if t0 - last > 300:  # nobody looking for 5 min
                ACTIVE.pop(name, None); continue
            try:
                LATEST[name] = stats(name)
            except Exception as e:
                LATEST[name] = {"error": f"{type(e).__name__}: {e}"[:300], "t": time.time()}
        time.sleep(max(0.5, EVERY - (time.time() - t0)))


def latest(name):
    ACTIVE[name] = time.time()
    if name not in LATEST:
        LATEST[name] = stats(name)
    return LATEST[name]


def fetch_file(name, path):
    """Copy one remote file to ~/Downloads on this Mac (up to 2 GB)."""
    h = host(name)
    size = run(h, f"stat -c %s {shlex.quote(path)}")["out"].strip()
    if not size.isdigit():
        raise RuntimeError("not a file: " + path)
    if int(size) > 2e9:
        raise RuntimeError("bigger than 2 GB: copy it with scp yourself")
    dest = Path.home() / "Downloads" / Path(path).name
    i = 1
    while dest.exists():
        dest = dest.with_name(f"{Path(path).stem} ({i}){Path(path).suffix}"); i += 1
    cmd = ["scp", "-q", "-o", "BatchMode=yes", "-o", f"ControlPath=/tmp/sshctl-{h['name']}"] + (["-P", str(h["port"])] if h.get("port") else [])
    r = subprocess.run(cmd + [f"{h['target']}:{path}", str(dest)], capture_output=True, text=True, timeout=1800)
    if r.returncode:
        raise RuntimeError(r.stderr.strip() or "scp failed")
    return {"saved": str(dest), "bytes": int(size)}


# ---------- http ----------
class H(BaseHTTPRequestHandler):
    def _send(self, code, obj, ctype="application/json"):
        body = obj.encode() if isinstance(obj, str) else json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def _ok_origin(self):
        hosthdr = self.headers.get("Host", "")
        return hosthdr in (f"localhost:{PORT}", f"127.0.0.1:{PORT}")

    def _route(self, method):
        if not self._ok_origin():
            return self._send(403, {"error": "bad host header"})
        u = urllib.parse.urlparse(self.path); q = dict(urllib.parse.parse_qsl(u.query))
        if u.path == "/":
            page = (Path(__file__).parent / "index.html").read_text().replace("__TOKEN__", TOKEN)
            return self._send(200, page, "text/html; charset=utf-8")
        if u.path == "/dl/":  # full download monitor, embedded on the Downloads page
            return self._send(200, dl_monitor.PAGE, "text/html; charset=utf-8")
        if u.path == "/state":  # what the embedded monitor polls (same-origin only)
            return self._send(200, dl_monitor.state)
        if not secrets.compare_digest(self.headers.get("X-Token", ""), TOKEN):
            return self._send(401, {"error": "missing or wrong token"})
        body = {}
        if method == "POST":
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
        p = u.path.split("/")[2:]  # /api/<...>
        try:
            if p == ["hosts"] and method == "GET":
                return self._send(200, load_hosts())
            if p == ["hosts"] and method == "POST":
                hs = [h for h in load_hosts() if h["name"] != body["name"]]
                if not re.fullmatch(r"[\w.-]+", body["name"]) or not re.fullmatch(r"[\w.@-]+", body["target"]):
                    return self._send(400, {"error": "name and target: letters, digits, . _ - @ only"})
                hs.append({"name": body["name"], "target": body["target"], "port": int(body["port"]) if body.get("port") else None,
                           "note": body.get("note", "")})
                save_hosts(hs); return self._send(200, {"ok": True})
            if p == ["hosts"] and method == "DELETE":
                save_hosts([h for h in load_hosts() if h["name"] != q.get("name")]); return self._send(200, {"ok": True})
            if p == ["downloads"]:
                return self._send(200, dl_monitor.state)
            if len(p) == 2 and p[0] == "h":
                name, what = q.get("host", ""), p[1]
                if what == "test":
                    r = run(host(name), "echo ok; hostname", timeout=20); return self._send(200, r)
                if what == "stats":
                    return self._send(200, latest(name))
                if what == "get" and method == "POST":
                    return self._send(200, fetch_file(name, body["path"]))
                if what == "ps":
                    return self._send(200, ps(name, q.get("mine") == "1"))
                if what == "kill" and method == "POST":
                    sig = body.get("sig", "TERM")
                    if sig not in ("TERM", "KILL", "INT", "HUP", "STOP", "CONT"):
                        return self._send(400, {"error": "bad signal"})
                    return self._send(200, run(host(name), f"kill -{sig} {int(body['pid'])}"))
                if what == "run" and method == "POST":
                    return self._send(200, run(host(name), body["cmd"], timeout=min(int(body.get("timeout", 60)), 600)))
                if what == "ls":
                    return self._send(200, ls(name, q.get("path", "")))
                if what == "cat":
                    return self._send(200, cat(name, q["path"]))
                if what == "slurm":
                    return self._send(200, slurm(name))
                if what == "conn":
                    return self._send(200, conn(name))
                if what == "speed" and method == "POST":
                    return self._send(200, speedtest(name, body.get("where", "remote")))
            return self._send(404, {"error": "no such endpoint"})
        except subprocess.TimeoutExpired:
            return self._send(504, {"error": "timed out"})
        except Exception as e:
            return self._send(500, {"error": f"{type(e).__name__}: {e}"[:500]})

    def do_GET(self): self._route("GET")
    def do_POST(self): self._route("POST")
    def do_DELETE(self): self._route("DELETE")
    def log_message(self, *a): pass


if __name__ == "__main__":
    threading.Thread(target=dl_monitor.poll, daemon=True).start()
    threading.Thread(target=sampler, daemon=True).start()
    url = f"http://localhost:{PORT}/"
    print(f"SSH controller on {url}  (Ctrl-C to stop)")
    if "--no-open" not in sys.argv:
        subprocess.run(["open", url])
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
