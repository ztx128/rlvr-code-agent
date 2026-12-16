#!/usr/bin/env python3
"""Download CodeContests parquet shards from the HuggingFace Hub.

Streams shard by shard (never loads the dataset into memory), resumes partial
downloads, and writes a manifest with the real byte counts.

    python3 data/download.py --splits valid test
    python3 data/download.py --splits train --max-shards 1
    python3 data/download.py --splits all

HF_ENDPOINT (mirror) is honoured by huggingface_hub automatically; set it in
.env or the environment. Nothing here needs a token: the dataset is public.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

# huggingface_hub >=2 routes transfers through the Xet CAS backend, which
# returns sporadic HTTP 500s; plain HTTP range downloads are slower but stable.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import HfApi, hf_hub_download  # noqa: E402

REPO_ID = "deepmind/code_contests"
REPO_TYPE = "dataset"
RAW_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw", "code_contests")


def remote_files(api: HfApi) -> list:
    entries = []
    for item in api.list_repo_tree(REPO_ID, path_in_repo="data", repo_type=REPO_TYPE, recursive=False):
        if not getattr(item, "path", "").endswith(".parquet"):
            continue
        size = getattr(item, "size", None)
        if size is None and getattr(item, "lfs", None) is not None:
            size = item.lfs.get("size")
        entries.append({"path": item.path, "size": int(size or 0)})
    entries.sort(key=lambda e: e["path"])
    return entries


def split_of(path: str) -> str:
    name = os.path.basename(path)
    for split in ("train", "valid", "test"):
        if name.startswith(split):
            return split
    return "other"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["all"], choices=["all", "train", "valid", "test"])
    ap.add_argument("--max-shards", type=int, default=0, help="0 = all train shards")
    ap.add_argument("--out", default=RAW_DIR)
    ap.add_argument("--revision", default="main")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    api = HfApi()
    print(f"endpoint: {os.environ.get('HF_ENDPOINT') or 'https://huggingface.co (default)'}")
    files = remote_files(api)
    wanted = set(args.splits)
    if "all" in wanted:
        wanted = {"train", "valid", "test"}

    selected = [f for f in files if split_of(f["path"]) in wanted]
    if args.max_shards and "train" in wanted:
        train = [f for f in selected if split_of(f["path"]) == "train"]
        others = [f for f in selected if split_of(f["path"]) != "train"]
        selected = train[: args.max_shards] + others

    total_bytes = sum(f["size"] for f in selected)
    print(f"shards to fetch: {len(selected)}  ({total_bytes / 1024 ** 3:.2f} GiB nominal)")

    manifest = {"repo": REPO_ID, "files": [], "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    done_bytes = 0
    t0 = time.perf_counter()
    for i, entry in enumerate(selected, 1):
        name = os.path.basename(entry["path"])
        # hf_hub_download(local_dir=...) mirrors the repo layout, so the local
        # path keeps the "data/" prefix.
        target = os.path.join(args.out, os.path.dirname(entry["path"]), name)
        if os.path.exists(target) and entry["size"] and os.path.getsize(target) == entry["size"]:
            print(f"[{i}/{len(selected)}] {name}: already complete, skip")
            manifest["files"].append({**entry, "local": target, "skipped": True})
            continue
        t1 = time.perf_counter()
        last_error = None
        for attempt in range(1, 5):
            try:
                path = hf_hub_download(
                    repo_id=REPO_ID,
                    filename=entry["path"],
                    repo_type=REPO_TYPE,
                    revision=args.revision,
                    local_dir=args.out,
                )
                break
            except Exception as exc:  # noqa: BLE001 - retry transport errors
                last_error = exc
                wait = min(30, 2 ** attempt)
                print(f"    retry {attempt}/4 for {name} after {type(exc).__name__}: {exc} "
                      f"(sleep {wait}s)")
                time.sleep(wait)
        else:
            print(f"FAILED {name}: {last_error}")
            manifest["files"].append({**entry, "error": str(last_error)})
            continue
        elapsed = time.perf_counter() - t1
        size = os.path.getsize(path)
        done_bytes += size
        rate = size / elapsed / 1024 / 1024 if elapsed > 0 else 0.0
        print(f"[{i}/{len(selected)}] {name}: {size / 1024 ** 2:.1f} MiB in {elapsed:.1f}s ({rate:.1f} MiB/s)")
        manifest["files"].append({**entry, "local": path, "actual_size": size, "seconds": round(elapsed, 2)})

    wall = time.perf_counter() - t0
    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    manifest["downloaded_bytes"] = done_bytes
    manifest["wall_seconds"] = round(wall, 2)
    dest = os.path.join(args.out, "manifest.json")
    with open(dest, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"\ndone: {done_bytes / 1024 ** 2:.1f} MiB downloaded in {wall:.1f}s "
          f"({(done_bytes / 1024 / 1024 / wall) if wall else 0:.1f} MiB/s)")
    print(f"manifest: {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())