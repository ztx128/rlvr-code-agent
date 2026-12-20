"""Unit tests for the sandbox judge.

Run from the project root:
    python3 -m unittest discover -s tests -v
    # or
    python3 -m pytest tests/ -v

Coverage: AC / WA / CE / RE / TLE / MLE for both C++17 and Python, output
comparison rules, compile caching, batch judging, and two isolation properties
(no network, no access to the caller's home directory).
"""
from __future__ import annotations

import os
import sys
import unittest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from sandbox import TestCase, compare_output, judge, judge_batch, judge_many  # noqa: E402
from sandbox.compare import first_diff, split_lines  # noqa: E402

# Keep every test cheap: limits are deliberately tiny.
TL = 0.30
MEM = 128


def T(inp: str, exp: str, source: str = "official") -> dict:
    return {"input": inp, "expected": exp, "source": source}


# ---------------------------------------------------------------------------
# C++ sources
# ---------------------------------------------------------------------------
CPP_AC = """#include <iostream>
int main() {
    long long a, b;
    if (!(std::cin >> a >> b)) return 0;
    std::cout << a + b << "\\n";
    return 0;
}
"""

CPP_WA = """#include <iostream>
int main() {
    long long a, b;
    std::cin >> a >> b;
    std::cout << a - b << "\\n";
    return 0;
}
"""

CPP_CE = """#include <iostream>
int main() {
    this does not compile
}
"""

CPP_RE_DIVZERO = """#include <iostream>
int main() {
    volatile int zero = 0;
    int x = 1 / zero;
    std::cout << x << "\\n";
    return 0;
}
"""

CPP_RE_SEGV = """#include <iostream>
int main() {
    volatile int *p = nullptr;
    *p = 42;
    std::cout << "unreachable\\n";
    return 0;
}
"""

CPP_TLE = """#include <iostream>
int main() {
    volatile unsigned long long x = 0;
    while (true) { x = x + 1; }
    return 0;
}
"""

CPP_MLE = """#include <iostream>
#include <vector>
int main() {
    std::vector<char> big(900ull * 1024 * 1024, 'x');
    std::cout << big.size() << "\\n";
    return 0;
}
"""

CPP_NET = """#include <iostream>
#include <cstring>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
int main() {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) { std::cout << "NET_DOWN\\n"; return 0; }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(80);
    ::inet_pton(AF_INET, "1.1.1.1", &addr.sin_addr);
    int rc = ::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr));
    std::cout << (rc == 0 ? "NET_UP" : "NET_DOWN") << "\\n";
    ::close(fd);
    return 0;
}
"""

def cpp_read_home_source() -> str:
    """C++ probe that reports whether a real file inside $HOME is readable.

    The path is resolved at runtime (no hardcoded user name): the sandbox is
    expected to mask /home, so reading any file there must fail.
    """
    home = os.path.expanduser("~")
    for name in (".bashrc", ".profile", ".bash_profile", ".gitconfig"):
        candidate = os.path.join(home, name)
        if os.path.exists(candidate):
            return (
                '#include <iostream>\n'
                '#include <fstream>\n'
                'int main() {\n'
                f'    std::ifstream f("{candidate}");\n'
                '    std::cout << (f.good() ? "HOME_READABLE" : "HOME_BLOCKED") << "\\n";\n'
                '    return 0;\n'
                '}\n'
            )
    return ""


CPP_READ_HOME = cpp_read_home_source()

# ---------------------------------------------------------------------------
# Python sources
# ---------------------------------------------------------------------------
PY_AC = """import sys
data = sys.stdin.read().split()
a, b = int(data[0]), int(data[1])
print(a + b)
"""

PY_WA = """import sys
data = sys.stdin.read().split()
a, b = int(data[0]), int(data[1])
print(a * b)
"""

PY_CE = """def broken(:
    pass
"""

PY_RE = """raise ValueError("boom")
"""

PY_RE_EXIT = """import sys
sys.stderr.write("bad thing\\n")
sys.exit(3)
"""

PY_TLE = """while True:
    pass
"""

PY_MLE = """big = bytearray(400 * 1024 * 1024)
big[::4096] = b"\\x01" * len(big[::4096])
print(len(big))
"""

PY_NET = """import socket
try:
    s = socket.create_connection(("1.1.1.1", 80), timeout=2)
    s.close()
    print("NET_UP")
except OSError:
    print("NET_DOWN")
"""

PY_READ_MNT = """import os
ok = os.path.exists("/mnt/c") or os.path.exists("/mnt/d")
print("MNT_VISIBLE" if ok else "MNT_BLOCKED")
"""

PY_SLEEP = """import time
time.sleep(0.45)
print("done")
"""


class TestCppVerdicts(unittest.TestCase):
    def test_cpp_ac(self):
        res = judge(CPP_AC, "cpp", [T("1 2\n", "3\n")], TL, MEM)
        self.assertEqual(res["verdict"], "AC", res)
        self.assertEqual((res["passed"], res["total"]), (1, 1))
        self.assertGreater(res["time_ms"], 0.0)
        self.assertTrue(res["isolated"])

    def test_cpp_ac_multiple_tests(self):
        tests = [T("1 2\n", "3\n"), T("10 20\n", "30\n"), T("-5 5\n", "0\n", "synthetic")]
        res = judge(CPP_AC, "cpp", tests, TL, MEM)
        self.assertEqual(res["verdict"], "AC", res)
        self.assertEqual((res["passed"], res["total"]), (3, 3))
        self.assertEqual([t["source"] for t in res["per_test"]], ["official", "official", "synthetic"])

    def test_cpp_wa(self):
        res = judge(CPP_WA, "cpp", [T("5 3\n", "8\n")], TL, MEM)
        self.assertEqual(res["verdict"], "WA", res)
        self.assertEqual(res["passed"], 0)
        fail = res["first_fail"]
        self.assertIsNotNone(fail)
        self.assertEqual(fail["expected"].strip(), "8")
        self.assertEqual(fail["actual"].strip(), "2")
        self.assertIn("line 1", fail["reason"])

    def test_cpp_ce(self):
        res = judge(CPP_CE, "cpp", [T("1\n", "1\n")], TL, MEM)
        self.assertEqual(res["verdict"], "CE", res)
        self.assertTrue(res["compile_error"])
        self.assertEqual(res["tests_run"], 0)

    def test_cpp_re_division_by_zero(self):
        res = judge(CPP_RE_DIVZERO, "cpp", [T("1\n", "1\n")], TL, MEM)
        self.assertEqual(res["verdict"], "RE", res)
        self.assertIn("SIGFPE", res["first_fail"]["reason"])

    def test_cpp_re_segfault(self):
        res = judge(CPP_RE_SEGV, "cpp", [T("1\n", "1\n")], TL, MEM)
        self.assertEqual(res["verdict"], "RE", res)
        self.assertIn("SIGSEGV", res["first_fail"]["reason"])

    def test_cpp_tle(self):
        res = judge(CPP_TLE, "cpp", [T("1\n", "1\n")], TL, MEM)
        self.assertEqual(res["verdict"], "TLE", res)
        self.assertGreaterEqual(res["time_ms"], TL * 1000.0)

    def test_cpp_mle(self):
        res = judge(CPP_MLE, "cpp", [T("1\n", "1\n")], TL, MEM)
        self.assertEqual(res["verdict"], "MLE", res)

    def test_cpp_compile_cache_hit(self):
        from sandbox.compiler import compile_cpp

        # Unique source so this does not hit a cache entry warmed by another test.
        src = CPP_AC + "\n// cache-probe-%d\n" % id(self)
        first, _, cached1 = compile_cpp(src)
        second, _, cached2 = compile_cpp(src)
        self.assertIsNotNone(first)
        self.assertEqual(first, second)
        self.assertFalse(cached1)
        self.assertTrue(cached2)

    def test_cpp_trailing_whitespace_accepted(self):
        code = """#include <iostream>
int main(){ std::cout << "3   \\n\\n\\n"; return 0; }
"""
        res = judge(code, "cpp", [T("1 2\n", "3\n")], TL, MEM)
        self.assertEqual(res["verdict"], "AC", res)

    def test_cpp_no_network(self):
        res = judge(CPP_NET, "cpp", [T("", "NET_DOWN\n")], 2.0, 256)
        self.assertEqual(res["verdict"], "AC", res)

    def test_cpp_cannot_read_home(self):
        if not CPP_READ_HOME:
            self.skipTest("no readable file under $HOME to probe with")
        res = judge(CPP_READ_HOME, "cpp", [T("", "HOME_BLOCKED\n")], 2.0, 256)
        self.assertEqual(res["verdict"], "AC", res)


class TestPythonVerdicts(unittest.TestCase):
    def test_py_ac(self):
        res = judge(PY_AC, "python", [T("1 2\n", "3\n")], TL, MEM)
        self.assertEqual(res["verdict"], "AC", res)
        self.assertEqual((res["passed"], res["total"]), (1, 1))

    def test_py_ac_multiple_tests(self):
        tests = [T("1 2\n", "3\n"), T("100000 200000\n", "300000\n"), T("0 0\n", "0\n")]
        res = judge(PY_AC, "python", tests, TL, MEM)
        self.assertEqual(res["verdict"], "AC", res)
        self.assertEqual(res["passed"], 3)

    def test_py_wa(self):
        res = judge(PY_WA, "python", [T("3 4\n", "7\n")], TL, MEM)
        self.assertEqual(res["verdict"], "WA", res)
        self.assertEqual(res["first_fail"]["actual"].strip(), "12")

    def test_py_ce(self):
        res = judge(PY_CE, "python", [T("1\n", "1\n")], TL, MEM)
        self.assertEqual(res["verdict"], "CE", res)
        self.assertIn("SyntaxError", res["compile_error"])

    def test_py_re_exception(self):
        res = judge(PY_RE, "python", [T("1\n", "1\n")], TL, MEM)
        self.assertEqual(res["verdict"], "RE", res)

    def test_py_re_exit_code(self):
        res = judge(PY_RE_EXIT, "python", [T("1\n", "1\n")], TL, MEM)
        self.assertEqual(res["verdict"], "RE", res)
        self.assertIn("exit_code=3", res["first_fail"]["reason"])

    def test_py_tle(self):
        res = judge(PY_TLE, "python", [T("1\n", "1\n")], TL, MEM)
        self.assertEqual(res["verdict"], "TLE", res)

    def test_py_mle(self):
        res = judge(PY_MLE, "python", [T("1\n", "1\n")], TL, MEM)
        self.assertEqual(res["verdict"], "MLE", res)

    def test_py_time_multiplier_math(self):
        from sandbox.judge import effective_time_limit

        self.assertAlmostEqual(effective_time_limit("python", 1.0, 3.0), 3.0)
        self.assertAlmostEqual(effective_time_limit("python", 1.0, 1.0), 1.0)
        self.assertAlmostEqual(effective_time_limit("cpp", 1.0, 3.0), 1.0)

    def test_py_slow_but_within_relaxed_multiplier(self):
        # 0.45 s of sleeping passes only when the multiplier raises the limit.
        tests = [T("", "done\n")]
        fast = judge(PY_SLEEP, "python", tests, TL, MEM, py_time_mult=5.0)
        self.assertEqual(fast["verdict"], "AC", fast)

    def test_py_no_network(self):
        res = judge(PY_NET, "python", [T("", "NET_DOWN\n")], 3.0, 256)
        self.assertEqual(res["verdict"], "AC", res)

    def test_py_cannot_see_mnt(self):
        res = judge(PY_READ_MNT, "python", [T("", "MNT_BLOCKED\n")], 3.0, 256)
        self.assertEqual(res["verdict"], "AC", res)


class TestComparison(unittest.TestCase):
    def test_trailing_spaces(self):
        self.assertTrue(compare_output("3   \n", "3\n"))
        self.assertTrue(compare_output("3\n", "3   \n"))

    def test_trailing_blank_lines(self):
        self.assertTrue(compare_output("3\n\n\n", "3\n"))
        self.assertTrue(compare_output("3", "3\n"))

    def test_internal_spacing_is_token_based(self):
        self.assertTrue(compare_output("a  b\n", "a b\n"))
        self.assertFalse(compare_output("ab\n", "a b\n"))

    def test_crlf_normalised(self):
        self.assertTrue(compare_output("1\r\n2\r\n", "1\n2\n"))

    def test_float_tolerance_accepts(self):
        self.assertTrue(compare_output("3.1415926\n", "3.1415927\n", float_tol=1e-5))
        self.assertFalse(compare_output("3.1415926\n", "3.1415927\n", float_tol=0.0))

    def test_float_tolerance_rejects_large_error(self):
        self.assertFalse(compare_output("3.2\n", "3.14159\n", float_tol=1e-3))

    def test_line_count_mismatch(self):
        self.assertFalse(compare_output("1\n2\n", "1\n"))

    def test_first_diff_message(self):
        self.assertIn("line 2", first_diff("1\n9\n", "1\n2\n"))

    def test_split_lines(self):
        self.assertEqual(split_lines("a\nb\n\n"), ["a", "b"])


class TestBatch(unittest.TestCase):
    def test_batch_all_ac(self):
        items = [
            {"code": PY_AC, "lang": "python", "tests": [T("1 2\n", "3\n")]},
            {"code": CPP_AC, "lang": "cpp", "tests": [T("2 3\n", "5\n")]},
            {"code": PY_AC, "lang": "python", "tests": [T("7 8\n", "15\n")]},
        ]
        results = judge_batch(items, workers=3, time_limit_s=1.0, mem_limit_mb=256)
        self.assertEqual([r["verdict"] for r in results], ["AC", "AC", "AC"])
        self.assertTrue(all("latency_ms" in r for r in results))

    def test_batch_captures_errors(self):
        items = [{"code": PY_AC, "lang": "klingon", "tests": [T("1\n", "1\n")]}]
        results = judge_batch(items, workers=1)
        self.assertEqual(results[0]["verdict"], "RE")
        self.assertIn("error", results[0])

    def test_batch_mixed_verdicts(self):
        items = [
            {"code": PY_AC, "lang": "python", "tests": [T("1 2\n", "3\n")]},
            {"code": PY_WA, "lang": "python", "tests": [T("3 4\n", "7\n")]},
            {"code": PY_CE, "lang": "python", "tests": [T("1\n", "1\n")]},
        ]
        results = judge_batch(items, workers=3, time_limit_s=1.0, mem_limit_mb=256)
        self.assertEqual([r["verdict"] for r in results], ["AC", "WA", "CE"])

    def test_testcase_dataclass(self):
        tc = TestCase(input="1 2\n", expected="3\n", source="synthetic", name="gen1")
        res = judge(PY_AC, "python", [tc], TL, MEM)
        self.assertEqual(res["verdict"], "AC")
        self.assertEqual(res["per_test"][0]["source"], "synthetic")
        self.assertEqual(res["per_test"][0]["name"], "gen1")

    def test_invalid_source_rejected(self):
        with self.assertRaises(ValueError):
            TestCase(input="", expected="", source="generated")


class TestBatchedJudge(unittest.TestCase):
    """judge_many runs all tests inside ONE sandbox invocation."""

    def test_many_ac_all_tests(self):
        tests = [T("1 2\n", "3\n"), T("5 5\n", "10\n"), T("-1 1\n", "0\n")]
        res = judge_many(PY_AC, "python", tests, TL, MEM)
        self.assertEqual(res["verdict"], "AC", res)
        self.assertEqual((res["passed"], res["total"]), (3, 3))
        self.assertEqual(len(res["per_test"]), 3)
        self.assertTrue(res["batched"])

    def test_many_wa_on_second_test(self):
        # PY_WA prints a*b: first case correct, second diverges, third skipped.
        tests = [T("1 3\n", "3\n"), T("3 4\n", "7\n"), T("0 0\n", "0\n")]
        res = judge_many(PY_WA, "python", tests, TL, MEM)
        self.assertEqual(res["verdict"], "WA", res)
        self.assertEqual(res["passed"], 1)
        self.assertEqual(res["per_test"][1]["verdict"], "WA")
        self.assertEqual(res["first_fail"]["actual"].strip(), "12")
        self.assertEqual(res["per_test"][2]["verdict"], "SKIP")

    def test_many_tle(self):
        res = judge_many(PY_TLE, "python", [T("", "")], TL, MEM, py_time_mult=1.0)
        self.assertEqual(res["verdict"], "TLE", res)

    def test_many_python_ce(self):
        res = judge_many(PY_CE, "python", [T("1\n", "1\n")], TL, MEM)
        self.assertEqual(res["verdict"], "CE", res)
        self.assertIn("SyntaxError", res["compile_error"])

    def test_many_cpp_ce(self):
        res = judge_many(CPP_CE, "cpp", [T("1\n", "1\n")], TL, MEM)
        self.assertEqual(res["verdict"], "CE", res)

    def test_many_cpp_ac(self):
        res = judge_many(CPP_AC, "cpp", [T("1 2\n", "3\n"), T("4 5\n", "9\n")], TL, MEM)
        self.assertEqual(res["verdict"], "AC", res)
        self.assertEqual(res["passed"], 2)

    def test_many_matches_single_test_judge(self):
        tests = [T("7 8\n", "15\n"), T("1 1\n", "2\n")]
        many = judge_many(PY_AC, "python", tests, TL, MEM)
        one = judge(PY_AC, "python", tests[1:], TL, MEM)
        self.assertEqual(many["verdict"], one["verdict"])
        self.assertEqual(many["per_test"][1]["verdict"], one["per_test"][0]["verdict"])

    def test_many_mle(self):
        res = judge_many(PY_MLE, "python", [T("", "")], TL, MEM, py_time_mult=1.0)
        self.assertEqual(res["verdict"], "MLE", res)


if __name__ == "__main__":
    unittest.main(verbosity=2)