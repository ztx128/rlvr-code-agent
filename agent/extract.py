"""Robust extraction of the final code block from a model answer.

Models routinely wrap the answer in prose, show a draft block and then the real
one, or omit the language tag. Rules, in order:

  1. take every fenced block; prefer blocks tagged with a language we can run
     (python / py / python3 / cpp / c++); among those take the LAST one, because
     a revision usually follows the draft;
  2. otherwise take the last untagged fenced block;
  3. otherwise, if the text looks like code, take it wholesale;
  4. otherwise return "" (the caller treats that as a failed attempt).
"""
from __future__ import annotations

import re
from typing import List, Tuple

FENCE = re.compile(r"```([A-Za-z0-9_+.\-]*)[ \t]*\n(.*?)```", re.DOTALL)
PY_TAGS = {"python", "py", "python3", "py3"}
CPP_TAGS = {"cpp", "c++", "cc", "cxx"}


def blocks(text: str) -> List[Tuple[str, str]]:
    return [(m.group(1).strip().lower(), m.group(2)) for m in FENCE.finditer(text or "")]


def extract_code(text: str, lang: str = "python") -> str:
    text = text or ""
    found = blocks(text)
    want = CPP_TAGS if lang in {"cpp", "c++"} else PY_TAGS

    tagged = [body for tag, body in found if tag in want]
    if tagged:
        return _clean(tagged[-1])

    untagged = [body for tag, body in found if not tag]
    if untagged:
        return _clean(untagged[-1])

    if found:  # only a foreign language block: better than nothing
        return _clean(found[-1][1])

    stripped = text.strip()
    if _looks_like_code(stripped):
        return _clean(stripped)
    return ""


def extract_two(text: str) -> Tuple[str, str]:
    """For the stress prompt: (brute force, generator), by order of appearance."""
    found = blocks(text)
    if len(found) >= 2:
        return _clean(found[0][1]), _clean(found[1][1])
    if len(found) == 1:
        return _clean(found[0][1]), ""
    return "", ""


def _looks_like_code(text: str) -> bool:
    if not text:
        return False
    markers = ("import ", "def ", "print(", "input(", "for ", "while ", "#include", "int main", "std::")
    first = text.lstrip().splitlines()[0] if text.strip() else ""
    return any(m in text for m in markers) and not first.startswith(("Here", "Sure", "这道", "思路"))


def _clean(code: str) -> str:
    code = code.replace("\r\n", "\n").replace("\r", "\n")
    lines = code.split("\n")
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines) + ("\n" if lines else "")