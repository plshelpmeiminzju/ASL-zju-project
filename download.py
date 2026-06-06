"""
download.py — robust single-process parallel downloader for the cu128 wheels.
- 8 byte-range chunks downloaded in parallel threads (one process => no orphans)
- hard per-chunk byte cap => overshoot impossible
- requires HTTP 206 on resume => a range-ignoring response cannot corrupt data
- final ZIP integrity check on the assembled wheel
Run: python download.py
"""
import os, sys, time, threading, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

WD = r"f:/csl_project_v2/_wheels"
BASE = "https://download.pytorch.org/whl/cu128"
TORCH_URL = BASE + "/torch-2.11.0%2Bcu128-cp313-cp313-win_amd64.whl"
TORCH_SIZE = 2753196039
TV_URL = BASE + "/torchvision-0.26.0%2Bcu128-cp313-cp313-win_amd64.whl"
TV_SIZE = 9649962
N = 8
os.makedirs(WD, exist_ok=True)
for flag in (".alldone", ".failed"):
    p = os.path.join(WD, flag)
    if os.path.exists(p):
        os.remove(p)


def fsize(p):
    return os.path.getsize(p) if os.path.exists(p) else 0


def download_range(url, start, end, out):
    """Download bytes [start, end] (inclusive) into `out`, resumable, capped."""
    target = end - start + 1
    attempts = 0
    while True:
        got = fsize(out)
        if got > target:                      # overshoot safety -> trim
            with open(out, "r+b") as f:
                f.truncate(target)
            got = target
        if got >= target:
            return True
        rs = start + got
        req = urllib.request.Request(url, headers={"Range": f"bytes={rs}-{end}"})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                code = r.getcode()
                if rs > 0 and code != 206:     # server ignored Range -> unsafe to append
                    raise RuntimeError(f"expected 206, got {code}")
                remaining = target - got
                with open(out, "ab") as f:
                    while remaining > 0:
                        chunk = r.read(min(1 << 20, remaining))
                        if not chunk:
                            break
                        f.write(chunk)
                        remaining -= len(chunk)
        except Exception as e:
            attempts += 1
            if attempts > 2000:
                print(f"[part {out}] giving up: {e}", flush=True)
                return False
            time.sleep(min(1.5 + attempts * 0.3, 8))


def parallel_torch():
    chunk = (TORCH_SIZE + N - 1) // N
    jobs = []
    for i in range(N):
        s = i * chunk
        if s >= TORCH_SIZE:
            break
        e = min(s + chunk - 1, TORCH_SIZE - 1)
        jobs.append((i, s, e, os.path.join(WD, f"torch.whl.part{i}")))

    stop = threading.Event()

    def progress():
        while not stop.is_set():
            tot = sum(fsize(j[3]) for j in jobs)
            print(f"PROGRESS {tot//1048576} / {TORCH_SIZE//1048576} MB "
                  f"({tot*100//TORCH_SIZE}%)", flush=True)
            stop.wait(10)

    pt = threading.Thread(target=progress, daemon=True)
    pt.start()
    ok = True
    with ThreadPoolExecutor(max_workers=N) as ex:
        futs = {ex.submit(download_range, TORCH_URL, s, e, o): i for (i, s, e, o) in jobs}
        for f in as_completed(futs):
            if not f.result():
                ok = False
    stop.set()
    pt.join(timeout=1)
    if not ok:
        return False

    # assemble
    print("assembling torch.whl ...", flush=True)
    out = os.path.join(WD, "torch.whl")
    with open(out, "wb") as dst:
        for (i, s, e, o) in jobs:
            with open(o, "rb") as src:
                while True:
                    b = src.read(1 << 22)
                    if not b:
                        break
                    dst.write(b)
    fs = fsize(out)
    print(f"torch.whl assembled: {fs} / {TORCH_SIZE}", flush=True)
    if fs != TORCH_SIZE:
        return False
    # ZIP integrity (a wheel is a zip)
    print("verifying ZIP integrity ...", flush=True)
    try:
        with zipfile.ZipFile(out) as z:
            bad = z.testzip()
        if bad is not None:
            print(f"ZIP corrupt entry: {bad}", flush=True)
            return False
    except Exception as e:
        print(f"ZIP open failed: {e}", flush=True)
        return False
    print("torch.whl OK (size + zip verified)", flush=True)
    for (i, s, e, o) in jobs:
        try:
            os.remove(o)
        except OSError:
            pass
    return True


def get_torchvision():
    out = os.path.join(WD, "torchvision.whl")
    if os.path.exists(out):
        os.remove(out)
    print("downloading torchvision ...", flush=True)
    ok = download_range(TV_URL, 0, TV_SIZE - 1, out)
    if not ok or fsize(out) != TV_SIZE:
        return False
    try:
        with zipfile.ZipFile(out) as z:
            if z.testzip() is not None:
                return False
    except Exception:
        return False
    print("torchvision.whl OK", flush=True)
    return True


if __name__ == "__main__":
    t0 = time.time()
    ok = parallel_torch() and get_torchvision()
    flag = ".alldone" if ok else ".failed"
    open(os.path.join(WD, flag), "w").close()
    print(f"{'DONE OK' if ok else 'FAILED'} in {time.time()-t0:.0f}s", flush=True)
    sys.exit(0 if ok else 1)
