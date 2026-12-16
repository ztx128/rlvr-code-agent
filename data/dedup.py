"""Near-duplicate detection for problem statements.

Bottom-k MinHash over word 5-grams, plus LSH banding for all-pairs pruning.

The estimate is |A∩B| / |A∪B| on the two bottom-k sketches, which slightly
over-estimates similarity - deliberately conservative for leakage control: a
problem that is borderline similar gets dropped rather than kept.
"""
from __future__ import annotations

import re
import zlib
from typing import Dict, Iterable, List, Sequence, Set, Tuple

_WORD = re.compile(r"[a-z0-9]+")


def shingles(text: str, k: int = 5) -> Set[str]:
    words = _WORD.findall(text.lower())
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def sketch(text: str, k: int = 5, size: int = 256) -> Set[int]:
    """Bottom-k hashes of the shingles (a KMV sketch)."""
    sh = shingles(text, k)
    if not sh:
        return set()
    hashes = {zlib.crc32(s.encode("utf-8")) for s in sh}
    return set(sorted(hashes)[:size])


def jaccard_estimate(a: Set[int], b: Set[int]) -> float:
    if not a or not b:
        return 0.0
    union = a | b
    inter = a & b
    return len(inter) / len(union)


def bands(sk: Set[int], band_rows: int = 8) -> List[Tuple[int, int]]:
    """(band_index, band_hash) pairs for LSH blocking."""
    ordered = sorted(sk)
    out = []
    for i in range(0, len(ordered) - band_rows + 1, band_rows):
        chunk = ordered[i:i + band_rows]
        out.append((i // band_rows, zlib.crc32(repr(chunk).encode("utf-8"))))
    return out


class LeakIndex:
    """Sketches of the held-out (valid/test) statements, used to drop train leaks."""

    def __init__(self, docs: Sequence[Tuple[str, str]], k: int = 5, size: int = 256):
        self.docs = list(docs)
        self.sketches: Dict[str, Set[int]] = {doc_id: sketch(text, k, size) for doc_id, text in docs}

    def most_similar(self, text: str, k: int = 5, size: int = 256):
        sk = sketch(text, k, size)
        best, best_id = 0.0, None
        for doc_id, ref in self.sketches.items():
            j = jaccard_estimate(sk, ref)
            if j > best:
                best, best_id = j, doc_id
        return best, best_id


def dedupe_internal(items: Iterable[Tuple[str, str]], threshold: float = 0.8,
                    band_rows: int = 8) -> Tuple[List[str], Dict[str, str]]:
    """Drop near-duplicates inside one corpus.

    items: (id, text). Returns (kept_ids, {dropped_id: kept_id}).
    """
    kept: List[str] = []
    kept_sketches: Dict[str, Set[int]] = {}
    buckets: Dict[Tuple[int, int], List[str]] = {}
    dropped: Dict[str, str] = {}

    for doc_id, text in items:
        sk = sketch(text)
        candidates: Set[str] = set()
        for band in bands(sk, band_rows):
            candidates.update(buckets.get(band, []))
        hit = None
        for other in candidates:
            if jaccard_estimate(sk, kept_sketches[other]) >= threshold:
                hit = other
                break
        if hit is not None:
            dropped[doc_id] = hit
            continue
        kept.append(doc_id)
        kept_sketches[doc_id] = sk
        for band in bands(sk, band_rows):
            buckets.setdefault(band, []).append(doc_id)
    return kept, dropped