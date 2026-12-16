"""bubblewrap based isolation.

Design:
  * the whole root filesystem is bind-mounted read-only;
  * tmpfs is mounted on /tmp and the caller's work directory is bound to
    /tmp/work -- that bind is the ONLY writable path the program can see.
    (It has to live under a writable mountpoint: with `/` mounted read-only,
    bwrap cannot mkdir `/work`.)
  * /mnt (so /mnt/c, /mnt/d), /home, /root, /media, /run, /var, /opt, /srv,
    /boot, /snap are over-mounted with empty tmpfs: the sandbox cannot read the
    user's files or the project itself;
  * all namespaces are unshared (user, pid, net, ipc, uts, cgroup);
  * --die-with-parent plus a new session make the whole process tree killable
    with a single killpg.

Known limitation: this is not a seccomp sandbox. A determined program can still
burn CPU/wall time until the rlimits fire; see README.md for the threat model.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
from typing import Dict, List, Optional, Sequence

log = logging.getLogger(__name__)

BWRAP_BIN = shutil.which("bwrap")

SANDBOX_WORKDIR = "/tmp/work"

# Over-mounted with an empty tmpfs after the workdir bind. Order matters: the
# caller's workdir usually lives under /home or /tmp, so the bind must happen
# before those are masked.
HIDDEN_PATHS = (
    "/mnt",
    "/home",
    "/root",
    "/media",
    "/run",
    "/var",
    "/opt",
    "/srv",
    "/boot",
    "/snap",
)

BASE_ENV = {
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "HOME": SANDBOX_WORKDIR,
    "TMPDIR": "/tmp",
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
}


def available() -> bool:
    return BWRAP_BIN is not None


def probe() -> tuple:
    """Cheap capability check; call once at startup, not per judge call."""
    if BWRAP_BIN is None:
        return False, "bwrap not found on PATH"
    cmd = [
        BWRAP_BIN,
        "--ro-bind", "/", "/",
        "--dev", "/dev",
        "--proc", "/proc",
        "--unshare-all",
        "--die-with-parent",
        "--", "/bin/true",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=15)
    except Exception as exc:  # noqa: BLE001 - report any failure verbatim
        return False, f"{type(exc).__name__}: {exc}"
    if proc.returncode != 0:
        return False, proc.stderr.decode("utf-8", "replace")[:800]
    return True, "ok"


def build_argv(
    argv: Sequence[str],
    workdir: str,
    extra_env: Optional[Dict[str, str]] = None,
) -> List[str]:
    """Wrap *argv* so it runs inside the sandbox with *workdir* as cwd."""
    if BWRAP_BIN is None:
        raise RuntimeError("bwrap is not available")
    env = dict(BASE_ENV)
    if extra_env:
        env.update(extra_env)

    cmd: List[str] = [
        BWRAP_BIN,
        "--ro-bind", "/", "/",
        "--proc", "/proc",
        "--dev", "/dev",
        # /tmp must exist as a writable mountpoint before the workdir bind,
        # because the root itself is read-only inside the sandbox.
        "--tmpfs", "/tmp",
        "--bind", workdir, SANDBOX_WORKDIR,
    ]
    for path in HIDDEN_PATHS:
        # Only paths that exist can be over-mounted; bwrap cannot mkdir on the
        # read-only root.
        if os.path.isdir(path):
            cmd += ["--tmpfs", path]
    cmd += [
        "--chdir", SANDBOX_WORKDIR,
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--cap-drop", "ALL",
        "--clearenv",
    ]
    for key, val in env.items():
        cmd += ["--setenv", key, val]
    cmd.append("--")
    cmd += list(argv)
    return cmd


def fallback_warning() -> str:
    return (
        "sandbox isolation DISABLED: bwrap unavailable; running code with rlimits only. "
        "Network access, filesystem access and the user's home directory are NOT contained."
    )