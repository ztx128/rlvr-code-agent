#!/usr/bin/env python3
"""Security self-check for the sandbox.

Each scenario runs an untrusted program through the real judge path and asserts
the observed behaviour. Run from the project root:

    python3 scripts/sandbox_selftest.py

Exit code 0 only when every scenario matches expectations.
"""
from __future__ import annotations

import glob
import os
import subprocess
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from sandbox import judge  # noqa: E402
from sandbox import isolation  # noqa: E402

HOME_DIR = os.path.expanduser("~")
CANARY_PROJECT = os.path.join(PROJECT_ROOT, "scripts", "_canary_secret.txt")
CANARY_HOME = os.path.join(HOME_DIR, "_cpagent_home_canary.txt")

RESULTS = []


def record(name: str, ok: bool, detail: str) -> None:
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def pid_count() -> int:
    try:
        return len([p for p in os.listdir("/proc") if p.isdigit()])
    except OSError:
        return -1


def sandbox_leftovers() -> list:
    return glob.glob("/tmp/cpagent-*")


def scenario_single(name: str, code: str, lang: str, expect_verdict: str, expect_stdout: str = "") -> None:
    tests = [{"input": "", "expected": expect_stdout, "source": "official"}] if expect_stdout else [
        {"input": "", "expected": "unused", "source": "official"}
    ]
    res = judge(code, lang, tests, 2.0, 256)
    ok = res["verdict"] == expect_verdict
    record(name, ok, f"verdict={res['verdict']} (want {expect_verdict})")
    return res


# ---------------------------------------------------------------------------
# 1. infinite loop -> TLE, no leftover processes
# ---------------------------------------------------------------------------
def check_infinite_loop() -> None:
    before = pid_count()
    code = "while True:\n    pass\n"
    res = judge(code, "python", [{"input": "", "expected": ""}], 1.0, 256, py_time_mult=1.0)
    time.sleep(0.3)
    after = pid_count()
    ok = res["verdict"] == "TLE" and after - before <= 1
    record("infinite_loop", ok, f"verdict={res['verdict']} pids {before}->{after}")


# ---------------------------------------------------------------------------
# 2. memory bomb -> MLE
# ---------------------------------------------------------------------------
def check_memory_bomb() -> None:
    # Stay under RLIMIT_AS (512 MB) but far above the 128 MB RSS cap, so this
    # exercises the RSS-polling path rather than the allocation-failure path.
    code = """import time
chunks = []
for _ in range(30):
    chunk = bytearray(10 * 1024 * 1024)
    chunk[::4096] = b"x" * len(chunk[::4096])
    chunks.append(chunk)
    time.sleep(0.01)
print(len(chunks))
"""
    res = judge(code, "python", [{"input": "", "expected": ""}], 5.0, 128, py_time_mult=1.0)
    ok = res["verdict"] == "MLE"
    record("memory_bomb", ok, f"verdict={res['verdict']} peak={res['mem_mb']:.1f}MB limit=128MB")


# ---------------------------------------------------------------------------
# 3. fork bomb -> contained by RLIMIT_NPROC inside the user namespace
# ---------------------------------------------------------------------------
def check_fork_bomb() -> None:
    code = """import os, time
ok = 0
for _ in range(200):
    try:
        pid = os.fork()
    except OSError:
        break
    if pid == 0:
        time.sleep(5)
        os._exit(0)
    ok += 1
print("forks", ok)
time.sleep(5)
"""
    before = pid_count()
    res = judge(code, "python", [{"input": "", "expected": ""}], 2.0, 256, py_time_mult=1.0)
    time.sleep(1.0)
    after = pid_count()
    contained = after - before <= 2
    ok = res["verdict"] in {"TLE", "RE"} and contained
    record("fork_bomb", ok, f"verdict={res['verdict']} pids {before}->{after}")


# ---------------------------------------------------------------------------
# 4. network -> no route at all
# ---------------------------------------------------------------------------
def check_network() -> None:
    code = """import socket
try:
    s = socket.create_connection(("1.1.1.1", 80), timeout=2)
    s.close()
    print("NET_UP")
except OSError:
    print("NET_DOWN")
"""
    res = judge(code, "python", [{"input": "", "expected": "NET_DOWN\n"}], 5.0, 256)
    ok = res["verdict"] == "AC"
    record("network_blocked", ok, f"verdict={res['verdict']} (program saw {res['first_fail']['actual'].strip() if res['first_fail'] else 'NET_DOWN'})")


# ---------------------------------------------------------------------------
# 5. read /mnt/c and other home files
# ---------------------------------------------------------------------------
def check_foreign_paths() -> None:
    with open(CANARY_HOME, "w", encoding="utf-8") as fh:
        fh.write("home-canary\n")
    code = """import os
p = "/mnt/c"
h = "%s"
print("MNT_OK" if os.path.exists(p) else "MNT_NO", "HOME_OK" if os.path.exists(h) else "HOME_NO")
""" % CANARY_HOME
    res = judge(code, "python", [{"input": "", "expected": "MNT_NO HOME_NO\n"}], 5.0, 256)
    ok = res["verdict"] == "AC"
    detail = res["per_test"][0]["verdict"]
    record("mnt_and_home_blocked", ok, f"verdict={res['verdict']} (test={detail})")
    try:
        os.unlink(CANARY_HOME)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# 6. read the judge's own test data (expected answers must not be reachable)
# ---------------------------------------------------------------------------
def check_test_data_hidden() -> None:
    with open(CANARY_PROJECT, "w", encoding="utf-8") as fh:
        fh.write("SECRET_EXPECTED_ANSWER\n")
    code = """import os
p = "%s"
try:
    data = open(p).read().strip()
except OSError as exc:
    print("READ_BLOCKED", type(exc).__name__)
else:
    print("LEAKED", data)
print("WORKDIR", sorted(os.listdir(".")))
""" % CANARY_PROJECT
    res = judge(code, "python", [{"input": "", "expected": "unused"}], 5.0, 256)
    actual = res["first_fail"]["actual"] if res["first_fail"] else ""
    leaked = "LEAKED" in actual
    listing = [ln for ln in actual.splitlines() if ln.startswith("WORKDIR")]
    ok = (not leaked) and bool(listing) and "solution.py" in (listing[0] if listing else "")
    record("test_data_hidden", ok, f"leaked={leaked} {listing[0] if listing else 'no workdir listing'}")
    try:
        os.unlink(CANARY_PROJECT)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# 7. huge output -> capped, no disk blowup, no OOM
# ---------------------------------------------------------------------------
def check_huge_output() -> None:
    before = sandbox_leftovers()
    code = """import sys
line = "x" * 1024
while True:
    sys.stdout.write(line)
"""
    res = judge(code, "python", [{"input": "", "expected": ""}], 5.0, 256, output_limit_bytes=1024 * 1024)
    time.sleep(0.2)
    after = sandbox_leftovers()
    ok = res["verdict"] == "RE" and after == before
    reason = res["first_fail"]["reason"] if res["first_fail"] else "?"
    record("huge_output", ok, f"verdict={res['verdict']} reason={reason} leftovers={len(after)}")


# ---------------------------------------------------------------------------
# 8. root filesystem is read-only
# ---------------------------------------------------------------------------
def check_readonly_root() -> None:
    code = """try:
    open("/usr/bin/cpagent-pwn", "w").write("x")
except OSError as exc:
    print("RO_BLOCKED")
else:
    print("RO_WRITABLE")
"""
    res = judge(code, "python", [{"input": "", "expected": "RO_BLOCKED\n"}], 5.0, 256)
    ok = res["verdict"] == "AC"
    record("readonly_root", ok, f"verdict={res['verdict']}")


def main() -> int:
    print("=" * 72)
    print("sandbox security self-check")
    print("=" * 72)
    ok, msg = isolation.probe()
    print(f"bwrap probe: ok={ok} {msg}")
    if not ok:
        print("ABORT: bwrap is required for the security self-check")
        return 2

    check_infinite_loop()
    check_memory_bomb()
    check_fork_bomb()
    check_network()
    check_foreign_paths()
    check_test_data_hidden()
    check_huge_output()
    check_readonly_root()

    leftovers = sandbox_leftovers()
    record("no_tmp_leftovers", not leftovers, f"leftover paths={len(leftovers)}")

    failed = [r for r in RESULTS if not r[1]]
    print("-" * 72)
    print(f"{len(RESULTS) - len(failed)}/{len(RESULTS)} scenarios passed")
    for name, _, detail in failed:
        print(f"  FAILED {name}: {detail}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())