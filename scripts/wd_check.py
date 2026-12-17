"""Inconsistency check of the WD drive download (scripts/wd_download.sh runs it every 15 min and at the end).
Compares every file on the drive with the lists the download saved in /Volumes/sumitjha/.lists/ (size<TAB>path):
missing, partial, bigger than expected (corrupt), stray files no list names, finished zips that do not open,
the reports CSV row count, a stalled download, free space. Writes check.txt (first line: summary) and appends
the summary to check_history.txt.  Run by hand: python3 scripts/wd_check.py"""
import csv, glob, json, os, shutil, subprocess, sys, time, zipfile

D = "/Volumes/sumitjha"
REPORT_ROWS = 223462  # CheXpert Plus df_chexpert_plus_240401.csv (the count scripts/hpc_dl/dl_small.sh expects)
# folders whose every file is named in a .lists file, so anything else there is stray
LISTED_DIRS = ["chexlocalize", "chexthought", "chexmultimodal/images", "radgraph_chexpert", "chexpert_plus/labels"]


def main():
    if not os.path.isdir(D):
        print("drive not mounted"); return 1
    st_path = f"{D}/.check_state.json"
    state = json.load(open(st_path)) if os.path.exists(st_path) else {}
    want = {}
    for f in glob.glob(f"{D}/.lists/*.tsv"):
        for line in open(f):
            size, rel = line.rstrip("\n").split("\t", 1)
            want[rel] = int(size)
    probs, notes = [], []
    done = missing = partial = 0
    total = 0
    for rel, size in sorted(want.items()):
        p = f"{D}/{rel}"
        have = os.path.getsize(p) if os.path.exists(p) else -1
        total += max(have, 0)
        if have == size and not os.path.exists(p + ".aria2"):  # aria2 keeps its control file until the end
            done += 1
        elif have < 0:
            missing += 1
        elif have <= size:
            partial += 1
        else:
            probs.append(f"BIGGER than expected (corrupt, delete it and rerun): {rel} {have} > {size}")
    notes.append(f"{done} of {len(want)} listed files complete, {partial} partial, {missing} not started")

    for d in LISTED_DIRS:
        for r, _, fs in os.walk(f"{D}/{d}"):
            for f in fs:
                rel = os.path.relpath(os.path.join(r, f), D)
                if not f.startswith(".") and rel not in want and any(k.startswith(d + "/") for k in want):
                    probs.append(f"STRAY file no list names (left by an error?): {rel}")

    zips = state.setdefault("zips_ok", {})
    for rel, size in want.items():
        p = f"{D}/{rel}"
        if rel.endswith(".zip") and os.path.exists(p) and os.path.getsize(p) == size and not os.path.exists(p + ".aria2") and rel not in zips:
            try:  # reads the central directory only; a full CRC test of 155 GB would take hours
                zips[rel] = len(zipfile.ZipFile(p).namelist())
            except Exception as e:
                probs.append(f"ZIP does not open: {rel}: {e}")
    for rel, n in sorted(zips.items()):
        notes.append(f"zip opens, {n:,} entries: {rel}")

    rep = f"{D}/chexpert_plus/df_chexpert_plus_240401.csv"
    if os.path.exists(rep) and "report_rows" not in state:
        with open(rep, newline="", errors="replace") as fh:
            state["report_rows"] = sum(1 for _ in csv.reader(fh)) - 1
    if "report_rows" in state:
        (notes if state["report_rows"] == REPORT_ROWS else probs).append(
            f"reports CSV rows: {state['report_rows']:,} (want {REPORT_ROWS:,})")

    for name in ("rexvqa", "xraydar"):  # shortcut: HF files are checked by hf itself; here only leftovers
        left = glob.glob(f"{D}/{name}/.cache/huggingface/download/**/*.incomplete", recursive=True)
        if left:
            notes.append(f"{name}: {len(left)} files still downloading or cut off (rerun finishes them)")

    running = subprocess.run(["pgrep", "-f", "wd_download.sh"], capture_output=True).stdout.strip() != b""
    now = time.time()
    if running and state.get("total") == total and now - state.get("t", now) > 600:
        probs.append(f"STALLED: no bytes added since {time.strftime('%H:%M', time.localtime(state['t']))}")
    if state.get("total") != total:
        state["t"] = now
    state["total"] = total
    left = sum(want.values()) - total
    free = shutil.disk_usage(D).free
    notes.append(f"{total / 1e9:,.1f} GB of {sum(want.values()) / 1e9:,.1f} GB listed; {free / 1e9:,.0f} GB free")
    if left > free:
        probs.append(f"NOT ENOUGH SPACE: {left / 1e9:,.0f} GB still to come, {free / 1e9:,.0f} GB free")

    logp = f"{D}/download.log"
    if os.path.exists(logp):
        fails = [l.strip() for l in open(logp, errors="replace") if " FAIL" in l]
        if fails:
            notes.append(f"log has {len(fails)} FAIL lines (rounds retry them); last: {fails[-1][:140]}")
    if not running and not (os.path.exists(logp) and "ALL DONE" in open(logp, errors="replace").read()[-2000:]):
        probs.append("download script NOT RUNNING and not finished: rerun scripts/wd_download.sh")

    json.dump(state, open(st_path, "w"))
    stamp = time.strftime("%m-%d %H:%M")
    head = f"{stamp} OK" if not probs else f"{stamp} {len(probs)} PROBLEM(S)"
    open(f"{D}/check.txt", "w").write("\n".join([head] + probs + notes) + "\n")
    with open(f"{D}/check_history.txt", "a") as fh:
        fh.write(f"{head}: {notes[0]}; {notes[-1] if len(notes) > 1 else ''}\n")
    print(open(f"{D}/check.txt").read())
    return 1 if probs else 0


if __name__ == "__main__":
    sys.exit(main())
