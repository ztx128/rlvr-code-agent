"""Shared helpers for the data pipeline: shard discovery, streaming reads, enums.

Nothing here loads a full split into memory: shards are opened one at a time and
iterated in record batches.

Field shapes in the parquet release (verified against the actual files, not the
docs): every "list of pairs" is a **struct of parallel arrays**, e.g.

    solutions = {"language": [2, 2, 3], "solution": ["...", "...", "..."]}
    public_tests = {"input": ["..."], "output": ["..."]}

so they must be zipped, not read as lists of structs.
"""
from __future__ import annotations

import json
import os
from typing import Dict, Iterator, List, Optional

import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
RAW_DIR = os.path.join(HERE, "raw", "code_contests")
PROCESSED_DIR = os.path.join(HERE, "processed")

SPLITS = ("train", "valid", "test")

# Enums, transcribed from the dataset card (deepmind/code_contests README).
SOURCE_NAMES = {
    0: "UNKNOWN_SOURCE",
    1: "CODECHEF",
    2: "CODEFORCES",
    3: "HACKEREARTH",
    4: "CODEJAM",
    5: "ATCODER",
    6: "AIZU",
}

DIFFICULTY_NAMES = {
    0: "UNKNOWN_DIFFICULTY",
    1: "EASY",
    2: "MEDIUM",
    3: "HARD",
    4: "HARDER",
    5: "HARDEST",
    6: "EXTERNAL",
    7: "A", 8: "B", 9: "C", 10: "D", 11: "E", 12: "F", 13: "G", 14: "H",
    15: "I", 16: "J", 17: "K", 18: "L", 19: "M", 20: "N", 21: "O", 22: "P",
    23: "Q", 24: "R", 25: "S", 26: "T", 27: "U", 28: "V",
}

# NOTE: 1 is Python **2** on CodeContests. Only 3 (PYTHON3) is runnable here.
LANGUAGE_NAMES = {0: "UNKNOWN_LANGUAGE", 1: "PYTHON2", 2: "CPP", 3: "PYTHON3", 4: "JAVA"}

COL_ID = ["name", "source", "cf_contest_id", "cf_index"]
COL_TEXT = ["description", "name", "source"]
COL_LIMITS = ["time_limit", "memory_limit_bytes", "input_file", "output_file"]
COL_TESTS = ["public_tests", "private_tests", "generated_tests"]
COL_SOLUTIONS = ["solutions", "incorrect_solutions"]
COL_META = ["difficulty", "cf_rating", "cf_tags", "cf_points"]


def shard_paths(split: str, limit: int = 0) -> List[str]:
    """All local parquet shards for a split, sorted; limit>0 caps the count."""
    out: List[str] = []
    for root, _dirs, files in os.walk(RAW_DIR):
        for name in sorted(files):
            if name.startswith(split + "-") and name.endswith(".parquet"):
                out.append(os.path.join(root, name))
    out.sort()
    if limit:
        out = out[:limit]
    return out


def iter_rows(
    split: str,
    columns: Optional[List[str]] = None,
    batch_size: int = 128,
    limit_shards: int = 0,
    shard_offset: int = 0,
    log=print,
) -> Iterator[Dict]:
    """Yield row dicts, streaming shard by shard (offset enables resuming)."""
    paths = shard_paths(split, limit=0)[shard_offset:]
    if limit_shards:
        paths = paths[:limit_shards]
    if not paths:
        raise SystemExit(
            f"no {split} parquet under {RAW_DIR}; run: python3 data/download.py --splits {split}"
        )
    for path in paths:
        pf = pq.ParquetFile(path)
        log(f"[read] {os.path.basename(path)} rows={pf.metadata.num_rows}")
        for batch in pf.iter_batches(batch_size=batch_size, columns=columns):
            for row in batch.to_pylist():
                yield row


def struct_pairs(block) -> List[Dict[str, str]]:
    """{'input': [...], 'output': [...]} -> [{'input':.., 'output':..}]."""
    if not block:
        return []
    return [
        {"input": i, "output": o}
        for i, o in zip(block.get("input") or [], block.get("output") or [])
    ]


def solution_pairs(block) -> List[Dict[str, str]]:
    """{'language': [...], 'solution': [...]} -> [{'lang':.., 'code':..}]."""
    if not block:
        return []
    langs = block.get("language") or []
    codes = block.get("solution") or []
    return [
        {"lang": LANGUAGE_NAMES.get(lang, f"UNKNOWN_{lang}"), "code": code}
        for lang, code in zip(langs, codes)
    ]


def write_jsonl(path: str, rows) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)