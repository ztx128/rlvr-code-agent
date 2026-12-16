"""C++17 compilation with an on-disk cache.

The cache key covers the source text, the compiler identity and the flags, so a
changed compiler or flag set never silently reuses a stale binary. Compilation
itself runs inside the same sandbox: a malicious #include or a template bomb
cannot reach the network or the user's files.
"""
from __future__ import annotations

import fcntl
import hashlib
import os
import shutil
import stat
import subprocess
import tempfile
from typing import List, Optional, Sequence, Tuple

from . import config, isolation, runner


def gpp_path() -> Optional[str]:
    return shutil.which("g++")


_version_cache: Optional[str] = None


def gpp_version() -> str:
    global _version_cache
    if _version_cache is not None:
        return _version_cache
    path = gpp_path()
    if path is None:
        _version_cache = "missing"
        return _version_cache
    try:
        proc = subprocess.run([path, "--version"], capture_output=True, timeout=20)
        _version_cache = proc.stdout.decode("utf-8", "replace").splitlines()[0].strip()
    except Exception as exc:  # noqa: BLE001
        _version_cache = f"unknown ({type(exc).__name__})"
    return _version_cache


def cache_key(code: str, flags: Sequence[str]) -> str:
    payload = "\x00".join(
        ["cpp", gpp_path() or "missing", gpp_version(), " ".join(flags), code]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compile_cpp(
    code: str,
    flags: Optional[Sequence[str]] = None,
    *,
    cache_dir: Optional[str] = None,
    isolate: bool = True,
    timeout_s: Optional[float] = None,
    mem_limit_mb: Optional[int] = None,
) -> Tuple[Optional[str], str, bool]:
    """Compile *code* to a cached binary.

    Returns (binary_path or None, compiler log, cache_hit).
    """
    flags = list(flags or (config.CPP_STANDARD, config.CPP_OPT))
    cache_dir = cache_dir or config.CACHE_DIR
    timeout_s = config.COMPILE_TIMEOUT_S if timeout_s is None else timeout_s
    mem_limit_mb = config.COMPILE_MEM_MB if mem_limit_mb is None else mem_limit_mb

    gpp = gpp_path()
    if gpp is None:
        return None, "g++ not found on PATH", False

    key = cache_key(code, flags)
    bin_dir = os.path.join(cache_dir, "bin")
    lock_dir = os.path.join(cache_dir, "lock")
    os.makedirs(bin_dir, exist_ok=True)
    os.makedirs(lock_dir, exist_ok=True)
    target = os.path.join(bin_dir, key)

    if os.path.exists(target) and os.path.getsize(target) > 0:
        return target, "", True

    with open(os.path.join(lock_dir, key + ".lock"), "w") as lock_fh:
        try:
            fcntl.flock(lock_fh, fcntl.LOCK_EX)
        except OSError:
            pass
        if os.path.exists(target) and os.path.getsize(target) > 0:
            return target, "", True

        workdir = tempfile.mkdtemp(prefix="cpagent-cc-")
        try:
            src = os.path.join(workdir, "main.cpp")
            with open(src, "w", encoding="utf-8") as fh:
                fh.write(code)
            out_bin = os.path.join(workdir, "main.bin")
            argv = [gpp, *flags, "-pipe", "-o", "main.bin", "main.cpp"]
            res = runner.run_program(
                argv,
                workdir,
                b"",
                time_limit_s=timeout_s,
                mem_limit_mb=mem_limit_mb,
                isolate=isolate,
                nproc=config.NPROC if isolate else None,
                wall_grace_s=1.0,
            )
            log_text = (res.stdout + res.stderr).strip()
            if res.exit_code != 0 or not os.path.exists(out_bin) or os.path.getsize(out_bin) == 0:
                if res.timed_out:
                    log_text = (log_text + "\n[compiler timed out]").strip()
                return None, log_text or "compilation failed with no output", False
            tmp_target = target + ".tmp"
            shutil.copyfile(out_bin, tmp_target)
            os.chmod(tmp_target, stat.S_IRWXU)
            os.replace(tmp_target, target)
            return target, log_text, False
        finally:
            shutil.rmtree(workdir, ignore_errors=True)