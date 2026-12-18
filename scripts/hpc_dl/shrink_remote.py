"""Read image zips straight from Hugging Face or Redivis in byte ranges, shrink each image in memory, save only a JPEG.

No original archive ever touches the disk, so a 156 GB CheXpert Plus zip fits in a 200 GB account.
Output: <out>/<path inside the zip, extension .jpg>, longest side <= SIDE, greyscale, JPEG quality Q.
Resumes: images already written are skipped; <out>/.done/<archive>.ok marks a finished archive.

  python shrink_remote.py hf  <repo> <path in repo> <out> [--workers 8] [--limit N]
  python shrink_remote.py rv  <redivis file id> <name for logs> <out> [--workers 8] [--limit N]
"""
import argparse, http.client, io, os, sys, time, urllib.error, urllib.request, zipfile
from multiprocessing import Pool

import numpy as np
from PIL import Image

SIDE, Q, CHUNK = 1024, 90, 16 << 20
EXT = (".png", ".jpg", ".jpeg", ".jls")
WIN = {}  # zip member -> (window centre, width), from FORA metadata (--windows)


def token(kind):
    p = "~/.cache/huggingface/token" if kind == "hf" else "~/.secrets/redivis_token"
    return open(os.path.expanduser(p)).read().strip()


def url_of(kind, ref, path):
    if kind == "hf":
        return f"https://huggingface.co/datasets/{ref}/resolve/main/{path}"
    return f"https://redivis.com/api/v1/rawFiles/{ref}"


class RangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range requests, with a 16 MB read-ahead buffer."""

    def __init__(self, url, tok):
        self.url, self.tok, self.pos, self.buf, self.at, self.fetched = url, tok, 0, b"", 0, 0
        self.size = int(self._get(0, 0)[1].split("/")[-1])

    def _get(self, a, b):
        for i in range(15):  # retry ~40 min in all: networks drop, signed redirects expire
            try:
                r = urllib.request.Request(self.url, headers={"Authorization": f"Bearer {self.tok}", "Range": f"bytes={a}-{b}"})
                with urllib.request.urlopen(r, timeout=120) as f:
                    if f.status != 206:
                        raise IOError(f"no range support: HTTP {f.status}")
                    d = f.read()
                    if len(d) != b - a + 1:
                        raise IOError(f"short read {len(d)} of {b - a + 1}")
                    self.fetched += len(d)
                    return d, f.headers["Content-Range"]
            except (urllib.error.URLError, http.client.HTTPException, IOError, TimeoutError) as e:  # IncompleteRead is an HTTPException
                if i == 14:
                    raise
                time.sleep(min(2 ** i, 300))

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if not (self.at <= self.pos and self.pos + n <= self.at + len(self.buf)):
            end = min(self.size, self.pos + max(n, CHUNK)) - 1
            self.buf, self.at = self._get(self.pos, end)[0], self.pos
        d = self.buf[self.pos - self.at:self.pos - self.at + n]
        self.pos += n
        return d


def shrink(data, name=""):
    if name.endswith(".jls"):  # FORA: 16-bit JPEG-LS; window as in FORA's README, else stretch min..max
        import imagecodecs
        a = imagecodecs.jpegls_decode(data).astype(np.float32)
        c, w = WIN.get(name, (None, None))
        lo, w = (c - w / 2, w) if w else (a.min(), max(a.max() - a.min(), 1))
        im = Image.fromarray((np.clip((a - lo) / w, 0, 1) * 255).astype(np.uint8))
    elif (im := Image.open(io.BytesIO(data))).mode in ("I;16", "I;16B", "I"):  # 16-bit greyscale: stretch to 8 bits, convert("L") would clip
        a = np.asarray(im, dtype=np.float32)
        im = Image.fromarray((a * (255 / max(a.max(), 1))).astype(np.uint8))
    else:
        im = im.convert("L")
    im.thumbnail((SIDE, SIDE), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=Q)
    return b.getvalue()


def key(path):  # "PNG/train/p1/s1/view1_frontal.png" and "train/p1/s1/view1_frontal.jpg" -> "train/p1/s1/view1_frontal"
    k = os.path.splitext(path.strip())[0]
    return k[4:] if k.startswith("PNG/") else k


def target(out, name):
    return os.path.join(out, os.path.splitext(name)[0] + ".jpg")


def work(job):
    url, tok, out, names = job
    rf = RangeFile(url, tok)
    z = zipfile.ZipFile(rf)
    done = bad = 0
    for name in names:
        t = target(out, name)
        try:
            jpg = shrink(z.read(name), name)
            os.makedirs(os.path.dirname(t), exist_ok=True)
            with open(t + ".tmp", "wb") as f:
                f.write(jpg)
            os.replace(t + ".tmp", t)
            done += 1
        except Exception as e:  # one broken picture must not stop the archive
            bad += 1
            print(f"{time.strftime('%H:%M:%S')} error {name}: {e}", flush=True)
    return done, bad, rf.fetched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["hf", "rv"])
    ap.add_argument("ref"); ap.add_argument("path"); ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="test: only the first N images")
    ap.add_argument("--windows", help="FORA metadata CSV: per-image display window")
    ap.add_argument("--keep", help="file of image paths to take (any extension); all others are not read")
    a = ap.parse_args()
    if a.windows:
        import csv
        for r in csv.DictReader(open(os.path.expanduser(a.windows))):
            if r["window_width"] and float(r["window_width"]) > 0:
                WIN[r["file"].split("::", 1)[1]] = (float(r["window_center"]), float(r["window_width"]))
    out = os.path.expanduser(a.out)
    label = os.path.basename(a.path)
    ok = os.path.join(out, ".done", label + ".ok")
    if os.path.exists(ok):
        print(f"{time.strftime('%H:%M:%S')} have {label}", flush=True)
        return
    url, tok = url_of(a.kind, a.ref, a.path), token(a.kind)
    t0 = time.time()
    infos = [i for i in zipfile.ZipFile(RangeFile(url, tok)).infolist() if i.filename.lower().endswith(EXT)]
    if a.keep:
        keep = {key(l) for l in open(os.path.expanduser(a.keep)) if l.strip()}
        infos = [i for i in infos if key(i.filename) in keep]
    infos.sort(key=lambda i: i.header_offset)  # neighbours in one worker share the read-ahead buffer
    todo = [i.filename for i in infos if not os.path.exists(target(out, i.filename))]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{time.strftime('%H:%M:%S')} {label}: {len(infos)} images, {len(todo)} to do", flush=True)
    k = max(1, -(-len(todo) // (a.workers * 4)))  # contiguous slices, 4 per worker for balance
    jobs = [(url, tok, out, todo[i:i + k]) for i in range(0, len(todo), k)]
    done = bad = got = 0
    with Pool(a.workers) as p:
        for d, b, f in p.imap_unordered(work, jobs):
            done, bad, got = done + d, bad + b, got + f
            s = time.time() - t0
            print(f"{time.strftime('%H:%M:%S')} {label}: {done}/{len(todo)} written, {bad} errors, "
                  f"{got / 1e9:.1f} GB read, {got / 1e6 / s:.1f} MB/s", flush=True)
    if not a.limit and bad == 0:
        os.makedirs(os.path.dirname(ok), exist_ok=True)
        open(ok, "w").write(f"{done} images\n")
        print(f"{time.strftime('%H:%M:%S')} ok {label}", flush=True)
    elif bad:
        print(f"{time.strftime('%H:%M:%S')} FAIL {label}: {bad} errors; rerun to retry them", flush=True)
        sys.exit(1)


assert key("PNG/train/p1/s1/v_frontal.png") == key("train/p1/s1/v_frontal.jpg") == "train/p1/s1/v_frontal"

if __name__ == "__main__":
    main()
