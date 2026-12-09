import argparse
import os
import threading
import time
import zipfile

import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

API_URL = (
    "https://openi.pcl.ac.cn/api/v1/dataset/file"
    "?dataset_name=enter%2FQwenModel&file_name=llm.zip&parent_dir="
)
DEFAULT_PROXY = "http://127.0.0.1:7897"
CHUNK_SIZE = 16 * 1024 * 1024


def proxies(use_proxy):
    if not use_proxy:
        return None
    return {"http": DEFAULT_PROXY, "https": DEFAULT_PROXY}


def resolve(api_url, use_proxy):
    r = requests.get(
        api_url,
        headers={"Range": "bytes=0-0"},
        proxies=proxies(use_proxy),
        allow_redirects=True,
        stream=True,
        timeout=60,
    )
    r.raise_for_status()
    cr = r.headers.get("Content-Range", "")
    total = int(cr.split("/")[-1]) if "/" in cr else int(r.headers.get("Content-Length", "0"))
    url = r.url
    r.close()
    return url, total


def timed_range(url, start, end, use_proxy):
    t = time.time()
    r = requests.get(
        url,
        headers={"Range": f"bytes={start}-{end}"},
        proxies=proxies(use_proxy),
        stream=True,
        timeout=120,
    )
    r.raise_for_status()
    n = 0
    for chunk in r.iter_content(1024 * 1024):
        n += len(chunk)
    dt = time.time() - t
    return n, dt, n / dt / 1024 / 1024


def download_range(url, start, end, path, use_proxy, retries=4):
    for attempt in range(retries):
        try:
            r = requests.get(
                url,
                headers={"Range": f"bytes={start}-{end}"},
                proxies=proxies(use_proxy),
                timeout=180,
            )
            if r.status_code not in (200, 206):
                raise RuntimeError(f"HTTP {r.status_code}")
            data = r.content
            expected = end - start + 1
            if len(data) != expected:
                raise RuntimeError(f"short chunk {len(data)}/{expected}")
            with open(path, "r+b") as f:
                f.seek(start)
                f.write(data)
            return len(data)
        except Exception as exc:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--no-proxy", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    use_proxy = not args.no_proxy
    url, total = resolve(API_URL, use_proxy)
    print(f"total={total} ({(total / 1024 ** 3):.2f} GiB)")
    print(f"proxy={use_proxy} threads={args.threads}")

    if args.test:
        span = 8 * 1024 * 1024
        for label, flag in [("proxy", True), ("direct", False)]:
            try:
                n, dt, mbps = timed_range(url, 0, span - 1, flag)
                print(f"{label}: {n / 1024 ** 2:.1f} MiB in {dt:.1f}s = {mbps:.2f} MiB/s")
            except Exception as exc:
                print(f"{label}: ERR {type(exc).__name__} {exc}")
        return

    out = args.out or os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "chatlaw",
        "resources",
        "llm",
        "llm.zip",
    )
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "wb") as f:
        f.truncate(total)

    ranges = []
    start = 0
    while start < total:
        end = min(start + CHUNK_SIZE - 1, total - 1)
        ranges.append((start, end))
        start = end + 1

    lock = threading.Lock()
    done = {"bytes": 0, "chunks": 0}
    started = time.time()

    def task(rng):
        n = download_range(url, rng[0], rng[1], out, use_proxy)
        with lock:
            done["bytes"] += n
            done["chunks"] += 1
            pct = done["bytes"] / total * 100
            if done["chunks"] % 8 == 0 or done["chunks"] == len(ranges):
                speed = done["bytes"] / max(1e-6, time.time() - started) / 1024 / 1024
                print(f"{pct:5.1f}%  {done['bytes'] / 1024 ** 2:.0f}/{total / 1024 ** 2:.0f} MiB  {speed:.2f} MiB/s", flush=True)

    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        futures = [pool.submit(task, rng) for rng in ranges]
        for fut in as_completed(futures):
            fut.result()

    size = os.path.getsize(out)
    print(f"downloaded={size} expected={total} elapsed={time.time() - started:.1f}s")
    if size != total:
        raise SystemExit("size mismatch")
    with zipfile.ZipFile(out) as zf:
        names = zf.namelist()
        print(f"zip entries={len(names)} first={names[:3]} last={names[-1:]}")
    print(f"saved={out}")


if __name__ == "__main__":
    main()
