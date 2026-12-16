"""Run one program inside (optionally) the bubblewrap sandbox.

Measurement model (approximate by construction, see README):
  * wall time   : measured by the parent around Popen, exact enough;
  * CPU time    : /proc/<pid>/stat utime+stime sampled while the program lives.
                  A program that finishes between two samples reports 0;
  * peak memory : /proc/<pid>/status VmHWM (high-water mark) of the whole
                  descendant tree, sampled the same way. This is the *only*
                  enforcement of mem_limit, so a very short process can
                  overshoot its limit before we notice.

Limits are applied by an inner `bash -c 'ulimit ...; exec ...'` shim, i.e. after
the sandbox has already entered its user namespace, so RLIMIT_NPROC counts the
namespace's processes instead of the caller's.
"""
from __future__ import annotations

import logging
import math
import os
import signal
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from . import config, isolation, ns_guard

log = logging.getLogger(__name__)

_CLK_TCK = os.sysconf("SC_CLK_TCK")

# Global cap on concurrently running sandboxes; see config.MAX_CONCURRENT_RUNS.
_RUN_SLOTS = threading.BoundedSemaphore(max(1, config.MAX_CONCURRENT_RUNS))


@dataclass
class RunResult:
    exit_code: int
    signal_num: Optional[int]
    wall_ms: float
    cpu_ms: float
    peak_rss_mb: float
    stdout: str
    stderr: str
    timed_out: bool
    killed_reason: str  # "", "wall_timeout", "rss_limit", "output_limit"
    isolated: bool
    output_truncated: bool
    infra_error: str = ""
    cmd: List[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# /proc helpers
# --------------------------------------------------------------------------
def _children_of(pid: int) -> List[int]:
    path = f"/proc/{pid}/task/{pid}/children"
    try:
        with open(path, "r") as fh:
            return [int(x) for x in fh.read().split()]
    except (OSError, ValueError):
        return []


def _descendants_of(pid: int, max_depth: int = 6) -> List[int]:
    """All live descendants of pid.

    bwrap with --unshare-pid inserts its own pid-1 "init" process between the
    bwrap parent and the program, so the program is a GRANDchild; sampling only
    direct children reports the init's ~0.1 MB instead of the program's RSS.
    """
    out: List[int] = []
    frontier = [pid]
    for _ in range(max_depth):
        nxt: List[int] = []
        for parent in frontier:
            for child in _children_of(parent):
                if child not in out:
                    out.append(child)
                    nxt.append(child)
        if not nxt:
            break
        frontier = nxt
    return out


def _stat_fields(pid: int) -> Optional[List[str]]:
    try:
        with open(f"/proc/{pid}/stat", "rb") as fh:
            raw = fh.read().decode("utf-8", "replace")
    except OSError:
        return None
    cut = raw.rfind(")")
    if cut < 0:
        return None
    return raw[cut + 2:].split()


def _cpu_ms_of(pids: Sequence[int]) -> float:
    ticks = 0
    for pid in pids:
        fields = _stat_fields(pid)
        if not fields or len(fields) < 13:
            continue
        try:
            ticks += int(fields[11]) + int(fields[12])
        except ValueError:
            continue
    return ticks * 1000.0 / _CLK_TCK


def _peak_rss_mb_of(pids: Sequence[int]) -> float:
    total_kb = 0.0
    for pid in pids:
        try:
            with open(f"/proc/{pid}/status", "r") as fh:
                for line in fh:
                    if line.startswith("VmHWM:"):
                        total_kb += float(line.split()[1])
                        break
        except (OSError, ValueError, IndexError):
            continue
    return total_kb / 1024.0


def _pids_in_pgid(pgid: int) -> List[int]:
    out: List[int] = []
    try:
        names = os.listdir("/proc")
    except OSError:
        return out
    for name in names:
        if not name.isdigit():
            continue
        pid = int(name)
        if pid == pgid:
            continue
        fields = _stat_fields(pid)
        if fields and len(fields) > 3:
            try:
                if int(fields[2]) == pgid:
                    out.append(pid)
            except ValueError:
                continue
    return out


# --------------------------------------------------------------------------
# process control
# --------------------------------------------------------------------------
def _limit_wrapper(
    argv: Sequence[str],
    cpu_limit_s: float,
    as_mb: float,
    fsize_bytes: int,
    nproc: Optional[int],
) -> List[str]:
    parts: List[str] = []
    if cpu_limit_s and cpu_limit_s > 0:
        parts.append(f"ulimit -t {int(math.ceil(cpu_limit_s))} 2>/dev/null || true")
    if as_mb and as_mb > 0:
        parts.append(f"ulimit -v {int(as_mb) * 1024} 2>/dev/null || true")
    if fsize_bytes and fsize_bytes > 0:
        # bash counts -f in 1024-byte blocks; this is a backstop, not the output
        # check (we measure the file ourselves).
        parts.append(f"ulimit -f {max(1, int(fsize_bytes) // 1024)} 2>/dev/null || true")
    if nproc:
        parts.append(f"ulimit -u {int(nproc)} 2>/dev/null || true")
    parts.append("ulimit -c 0 2>/dev/null || true")
    script = "; ".join(parts) + '; exec "$@"'
    return ["/bin/bash", "-c", script, "cpagent-limits"] + list(argv)


def _kill_group(proc: subprocess.Popen) -> Optional[int]:
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        pgid = None
    if pgid is not None:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    for pid in _descendants_of(proc.pid):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        proc.wait(timeout=10)
    if pgid is not None:
        for _ in range(20):
            alive = _pids_in_pgid(pgid)
            if not alive:
                break
            for pid in alive:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            time.sleep(0.01)
    return pgid


def _read_capped(path: str, limit: int) -> tuple:
    try:
        size = os.path.getsize(path)
    except OSError:
        return "", False
    try:
        with open(path, "rb") as fh:
            data = fh.read(limit + 1)
    except OSError:
        return "", size > limit
    return data[:limit].decode("utf-8", "replace"), size > limit


# --------------------------------------------------------------------------
# public entry point
# --------------------------------------------------------------------------
def run_program(
    argv: Sequence[str],
    workdir: str,
    stdin_bytes: bytes = b"",
    *,
    time_limit_s: float,
    mem_limit_mb: float,
    isolate: bool = True,
    output_limit_bytes: Optional[int] = None,
    poll_interval_s: Optional[float] = None,
    wall_grace_s: Optional[float] = None,
    nproc: Optional[int] = None,
    as_factor: Optional[float] = None,
    as_floor_mb: Optional[int] = None,
    extra_env: Optional[Dict[str, str]] = None,
) -> RunResult:
    output_limit_bytes = output_limit_bytes or config.OUTPUT_LIMIT_BYTES
    poll_interval_s = poll_interval_s or config.POLL_INTERVAL_S
    wall_grace_s = config.WALL_GRACE_S if wall_grace_s is None else wall_grace_s
    as_factor = config.AS_FACTOR if as_factor is None else as_factor
    as_floor_mb = config.AS_FLOOR_MB if as_floor_mb is None else as_floor_mb

    as_mb = max(mem_limit_mb * as_factor, as_floor_mb)
    fsize_bytes = max(output_limit_bytes * 2, 1024 * 1024)
    wall_limit = max(
        0.05,
        float(time_limit_s) + float(wall_grace_s),
        float(time_limit_s) * 1.5,
    )

    isolated = bool(isolate) and isolation.available()
    if bool(isolate) and not isolated:
        if not config.ALLOW_FALLBACK:
            raise RuntimeError(isolation.fallback_warning())
        log.warning(isolation.fallback_warning())
    # RLIMIT_NPROC is per-uid: never set it outside a user namespace.
    if not isolated:
        nproc = None

    # The CPU rlimit must never fire before the wall-clock check, otherwise a
    # fractional limit like 0.3 s is rounded up to 1 s and the verdict becomes
    # a confusing RE instead of TLE.
    inner = _limit_wrapper(argv, wall_limit + 1.0, as_mb, fsize_bytes, nproc)
    if isolated:
        cmd = isolation.build_argv(inner, workdir, extra_env)
    else:
        cmd = inner

    run_dir = tempfile.mkdtemp(prefix="cpagent-run-")
    stdin_path = os.path.join(run_dir, "stdin.txt")
    out_path = os.path.join(run_dir, "stdout.txt")
    err_path = os.path.join(run_dir, "stderr.txt")
    with open(stdin_path, "wb") as fh:
        fh.write(stdin_bytes)

    started = time.perf_counter()
    deadline = started + wall_limit
    timed_out = False
    killed_reason = ""
    peak_rss_mb = 0.0
    cpu_ms = 0.0

    ns_guard.before_spawn()
    with _RUN_SLOTS, open(stdin_path, "rb") as fin, open(out_path, "wb") as fout, open(err_path, "wb") as ferr:
        proc = subprocess.Popen(
            cmd,
            stdin=fin,
            stdout=fout,
            stderr=ferr,
            start_new_session=True,
            close_fds=True,
        )
        try:
            while True:
                ret = proc.poll()
                if ret is not None:
                    break
                pids = _descendants_of(proc.pid)
                if pids:
                    peak_rss_mb = max(peak_rss_mb, _peak_rss_mb_of(pids))
                    cpu_ms = max(cpu_ms, _cpu_ms_of(pids))
                now = time.perf_counter()
                if now >= deadline:
                    timed_out = True
                    killed_reason = "wall_timeout"
                    break
                if peak_rss_mb > mem_limit_mb:
                    killed_reason = "rss_limit"
                    break
                try:
                    if os.path.getsize(out_path) > output_limit_bytes:
                        killed_reason = "output_limit"
                        break
                except OSError:
                    pass
                time.sleep(poll_interval_s)
        finally:
            if killed_reason or timed_out:
                _kill_group(proc)
            elif proc.poll() is None:
                _kill_group(proc)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)

    wall_ms = (time.perf_counter() - started) * 1000.0

    stdout, out_truncated = _read_capped(out_path, output_limit_bytes)
    stderr, err_truncated = _read_capped(err_path, 64 * 1024)
    try:
        os.unlink(stdin_path)
        os.unlink(out_path)
        os.unlink(err_path)
        os.rmdir(run_dir)
    except OSError:
        pass

    infra_error = ""
    if stderr.startswith("bwrap:") or "Creating new namespace failed" in stderr:
        infra_error = stderr.strip().splitlines()[0][:200]
    if infra_error:
        ns_guard.report_infra_failure(infra_error)
    else:
        ns_guard.report_success()
    rc = proc.returncode if proc.returncode is not None else -9
    # bwrap's pid-1 init reports a signal death as 128+signal instead of
    # propagating the signal; normalise it back to a negative return code.
    if 128 < rc <= 192:
        rc = -(rc - 128)
    signal_num = -rc if rc < 0 else None

    return RunResult(
        exit_code=rc,
        signal_num=signal_num,
        wall_ms=wall_ms,
        cpu_ms=cpu_ms,
        peak_rss_mb=peak_rss_mb,
        stdout=stdout,
        stderr=stderr,
        timed_out=timed_out,
        killed_reason=killed_reason,
        isolated=isolated,
        output_truncated=out_truncated or err_truncated or killed_reason == "output_limit",
        infra_error=infra_error,
        cmd=list(cmd),
    )