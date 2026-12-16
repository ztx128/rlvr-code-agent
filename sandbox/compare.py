"""Output comparison.

Rules (also documented in sandbox/README.md):
  * tokens are compared, not raw characters: "a  b" equals "a b";
  * trailing whitespace on each line is ignored;
  * trailing blank lines are ignored;
  * CRLF / CR are normalised to LF;
  * with float_tol > 0, a token pair that both parse as float is accepted when
    abs(x - y) <= tol + tol * abs(y).
"""
from __future__ import annotations

from typing import List, Optional


def split_lines(text: str) -> List[str]:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [ln.rstrip() for ln in text.split("\n")]
    while lines and lines[-1] == "":
        lines.pop()
    return lines


def _as_float(tok: str) -> Optional[float]:
    try:
        return float(tok)
    except (TypeError, ValueError):
        return None


def _token_close(a: str, b: str, tol: float) -> bool:
    fa, fb = _as_float(a), _as_float(b)
    if fa is None or fb is None:
        return False
    if fa != fa or fb != fb:  # NaN never matches, even itself
        return False
    diff = abs(fa - fb)
    return diff <= tol + tol * abs(fb)


def compare_output(actual: str, expected: str, float_tol: float = 0.0) -> bool:
    a_lines = split_lines(actual)
    e_lines = split_lines(expected)
    if len(a_lines) != len(e_lines):
        return False
    for a_line, e_line in zip(a_lines, e_lines):
        if a_line == e_line:
            continue
        a_tok, e_tok = a_line.split(), e_line.split()
        if len(a_tok) != len(e_tok):
            return False
        for x, y in zip(a_tok, e_tok):
            if x == y:
                continue
            if float_tol > 0.0 and _token_close(x, y, float_tol):
                continue
            return False
    return True


def first_diff(actual: str, expected: str) -> str:
    """Short human-readable description of where outputs diverge."""
    a_lines = split_lines(actual)
    e_lines = split_lines(expected)
    for i in range(max(len(a_lines), len(e_lines))):
        a = a_lines[i] if i < len(a_lines) else "<missing line>"
        e = e_lines[i] if i < len(e_lines) else "<missing line>"
        if a != e:
            return f"line {i + 1}: expected {e!r}, got {a!r}"
    return "no difference"