#!/usr/bin/env python3
"""In-sandbox test harness (runs INSIDE bubblewrap, not on the host).

The host side (sandbox/batched.py) copies this file into the work dir and runs

    /usr/bin/python3 -I -B harness.py manifest.json result.json

It executes one solution against every test in a single sandbox, which keeps
namespace usage at one per submission instead of one per test (WSL2 caps the
total number of user namespaces a session can create).

Security: expected outputs are never written into the sandbox. The harness only
returns each run's raw stdout; the host compares it against the expected output,
so untrusted code cannot read the answers.

manifest = {
  "time_limit_s": 2.0, "mem_limit_mb": 256, "poll_s": 0.003,
  "solutions": [{"id": "s0", "argv": ["/usr/bin/python3", "-I", "sol_0.py"]}],
  "tests": [{"id": "t0", "input": "t0.in"}]
}
result = {"solutions": [{"id": "s0", "tests": [{"id": "t0", "stdout": "...",
          "exit_code": 0, "signal": null, "timed_out": false,
          "wall_ms": 12.3, "peak_mb": 8.4}]}]}
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time

MAX_SNIPPET = 65536


def _children_of(pid: int):
    try:
        with open(f"/proc/{pid}/task/{pid}/children", "r") as fh:
            return [int(x) for x in fh.read().split()]
    except (OSError, ValueError):
        return []


def _descendants(pid: int, depth: int = 4):
    out, frontier = [], [pid]
    for _ in range(depth):
        nxt = []
        for parent in frontier:
            for child in _children_of(parent):
                if child not in out:
                    out.append(child)
                    nxt.append(child)
        if not nxt:
            break
        frontier = nxt
    return out


def _peak_mb(pids) -> float:
    total = 0.0
    for pid in pids:
        try:
            with open(f"/proc/{pid}/status", "r") as fh:
                for line in fh:
                    if line.startswith("VmHWM:"):
                        total += float(line.split()[1])
                        break
        except (OSError, ValueError, IndexError):
            continue
    return total / 1024.0


def run_one(argv, in_path, work_dir, tag, time_limit_s, mem_limit_mb, poll_s) -> dict:
    out_path = os.path.join(work_dir, f"out_{tag}.txt")
    err_path = os.path.join(work_dir, f"err_{tag}.txt")
    started = time.monotonic()
    peak = 0.0
    timed_out = False
    with open(in_path, "rb") as fin, open(out_path, "wb") as fout, open(err_path, "wb") as ferr:
        proc = subprocess.Popen(
            argv, stdin=fin, stdout=fout, stderr=ferr, start_new_session=True, close_fds=True
        )
        deadline = started + time_limit_s
        while True:
            if proc.poll() is not None:
                break
            # The solution *is* proc.pid; its descendants are extra forks.
            peak = max(peak, _peak_mb([proc.pid] + _descendants(proc.pid)))
            if time.monotonic() >= deadline:
                timed_out = True
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                break
            time.sleep(poll_s)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)

    wall_ms = (time.monotonic() - started) * 1000.0
    try:
        with open(out_path, "rb") as fh:
            stdout = fh.read(MAX_SNIPPET).decode("utf-8", "replace")
    except OSError:
        stdout = ""
    try:
        with open(err_path, "r", encoding="utf-8", errors="replace") as fh:
            stderr = fh.read(2048)
    except OSError:
        stderr = ""
    for path in (out_path, err_path):
        try:
            os.unlink(path)
        except OSError:
            pass

    rc = proc.returncode if proc.returncode is not None else -9
    # bwrap's pid-1 init reports a signal death as 128+signal.
    if 128 < rc <= 192:
        rc = -(rc - 128)
    return {
        "stdout": stdout,
        "stderr": stderr,
        "exit_code": rc,
        "signal": -rc if rc < 0 else None,
        "timed_out": timed_out,
        "wall_ms": round(wall_ms, 2),
        "peak_mb": round(peak, 3),
    }


def main() -> int:
    manifest_path, result_path = sys.argv[1], sys.argv[2]
    with open(manifest_path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    time_limit_s = float(manifest.get("time_limit_s") or 2.0)
    mem_limit_mb = float(manifest.get("mem_limit_mb") or 256)
    poll_s = float(manifest.get("poll_s") or 0.003)
    work_dir = os.path.dirname(os.path.abspath(manifest_path))

    results = []
    for sol in manifest["solutions"]:
        entries = []
        for test in manifest["tests"]:
            entry = run_one(
                sol["argv"],
                os.path.join(work_dir, test["input"]),
                work_dir,
                f"{sol['id']}_{test['id']}",
                time_limit_s,
                mem_limit_mb,
                poll_s,
            )
            entry["id"] = test["id"]
            entries.append(entry)
            if entry["timed_out"] or entry["exit_code"] != 0:
                break  # mirrors stop_on_first_fail
        results.append({"id": sol["id"], "tests": entries})

    with open(result_path, "w", encoding="utf-8") as fh:
        json.dump({"solutions": results}, fh)
    return 0


if __name__ == "__main__":
    sys.exit(main())