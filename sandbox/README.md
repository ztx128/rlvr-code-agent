# sandbox/ — 代码执行与判题

本模块只做一件事：**给定一段不可信代码和一组测试，返回一个可信的判决**。它不调用任何 LLM，不知道自己服务于 SFT 还是 GRPO，也不区分"训练奖励用的测试"和"最终评测用的测试"——那由数据层用 `TestCase.source` 与本模块的调用方保证。

无第三方依赖，只用 CPython 3.10 标准库 + `g++` + `bubblewrap`。

---

## 1. 快速开始

```bash
cd ~/cp-agent

# 单元测试（38 个）
python3 -m unittest discover -s tests -v

# 安全自检（9 个场景：死循环 / 爆内存 / fork 炸弹 / 联网 / 读 /mnt 与家目录 / 读测试数据 / 超大输出 / 只读根）
python3 scripts/sandbox_selftest.py

# 吞吐压测（默认 100 次判题，50 C++ + 50 Python，各 3 个测试）
python3 scripts/sandbox_bench.py
python3 scripts/sandbox_bench.py --workers 4 --json docs/sandbox_bench_w4.json
```

最小调用：

```python
import sys; sys.path.insert(0, "/home/ztx/cp-agent")
from sandbox import judge

tests = [
    {"input": "1 2\n",  "expected": "3\n",  "source": "official",  "name": "sample1"},
    {"input": "10 20\n", "expected": "30\n", "source": "synthetic", "name": "gen1"},
]
res = judge("a, b = map(int, input().split())\nprint(a + b)\n", "python", tests,
            time_limit_s=2.0, mem_limit_mb=256)
print(res["verdict"], res["passed"], res["total"], res["time_ms"], res["mem_mb"])
```

---

## 2. 接口契约

### `judge(code, lang, tests, time_limit_s, mem_limit_mb, **kw) -> dict`

| 参数 | 说明 |
|---|---|
| `code` | 源码字符串 |
| `lang` | `"cpp"` / `"c++"` / `"cc"` / `"cxx"`，或 `"python"` / `"py"` / `"python3"` |
| `tests` | `TestCase` / `dict`（`input`、`expected`、`source`、`name`）/ `(input, expected)` 元组，组成的可迭代对象。`expected` 也可写成 `output` |
| `time_limit_s` | **基准时限**（C++ 直接用；Python 再乘倍数） |
| `mem_limit_mb` | 峰值 RSS 上限 |
| `py_time_mult` | 覆盖默认 Python 时限倍数（默认取 `CPAGENT_PY_TIME_MULT`，出厂 3.0） |
| `float_tol` | 浮点容差，默认 0（精确 token 比对） |
| `stop_on_first_fail` | 默认 True；首个非 AC 后剩余测试标记为 `SKIP` |
| `isolate` | 默认 True；bwrap 不可用时按 `CPAGENT_ALLOW_FALLBACK` 决定降级或报错 |
| `cpp_flags` | 覆盖编译参数，默认 `-std=c++17 -O2` |

返回：

```python
{
  "verdict": "AC",            # AC / WA / TLE / RE / MLE / CE
  "passed": 3, "total": 3,
  "time_ms": 41.2,            # 所有测试中最大的墙钟耗时
  "mem_mb": 8.46,             # 所有测试中最大的峰值 RSS
  "first_fail": {             # 全过时为 None
      "name": "gen1", "source": "synthetic", "verdict": "WA",
      "reason": "line 1: expected '30', got '12'",
      "input": "...", "expected": "...", "actual": "...", "stderr": "...",
  },
  # 诊断字段（非契约，可自由扩展）
  "lang": "python", "isolated": True,
  "compile_ms": 0.0, "compile_error": None,
  "per_test": [{"name": "...", "source": "...", "verdict": "AC",
                "time_ms": 12.3, "mem_mb": 8.4, "note": ""}],
  "tests_run": 3,
}
```

`first_fail` 里的 `input/expected/actual/stderr` 截断到 2000 字符（`MAX_SNIPPET`），避免把巨型输出灌进日志。

### `judge_batch(items, workers=8, **common) -> list[dict]`

`items` 是 `judge()` 的 kwargs 列表，`common` 是公共默认值，单条可覆盖。顺序保证与输入一致；单条异常会被捕获成 `{"verdict": "RE", "error": ...}`，不会中断整批。每条额外带 `latency_ms`（含排队时间）。

### `judge_many(code, lang, tests, ...)` — 一次沙箱跑完全部测试

```python
from sandbox import judge_many
res = judge_many(code, "python", tests, time_limit_s=2.0, mem_limit_mb=256)
```

返回结构与 `judge()` 完全一致（`verdict/passed/total/time_ms/mem_mb/first_fail/per_test`
外加 `"batched": True`），额外字段 `per_test[i]["verdict"]` 也一致。

**为什么需要它**：WSL2 限制一个会话能创建的 user namespace 总数
（本机 `user.max_user_namespaces = 62892`，且回收极慢）。`judge()` 每个测试点起一次沙箱，
一道 20 测试点的题就是 20 次；`judge_many` 只起 **1 次**，在沙箱内用
`sandbox/harness.py` 顺序跑完所有测试点并回传原始 stdout，比较仍在宿主侧完成
（**期望输出不会进入沙箱**，被测代码读不到答案）。

| | `judge` | `judge_many` |
|---|---|---|
| 沙箱次数 | 每测试点 1 次 | 整个提交 1 次 |
| 每测试点超时/内存 | 精确 | 精确（沙箱内 `wait` + `/proc` 采样） |
| 崩溃隔离 | 单测试点 | 整个提交（报 RE，不会误判成 WA） |
| 适用 | 1~3 个测试点、需要最严格语义 | 批量构建、eval、GRPO 奖励 |

已知代价：如果一个测试点把沙箱内的 harness 打挂，整次提交作废（判为 RE）。

---

## 3. 判决规则（顺序敏感）

按下列顺序判定，命中即返回：

| 顺序 | 条件 | 判决 |
|---|---|---|
| 1 | 源码为空 / C++ 编译失败 / Python `SyntaxError` | `CE` |
| 2 | 输出文件超过 `output_limit_bytes`（默认 8 MiB） | `RE`（reason=`output_limit_exceeded`） |
| 3 | 父进程墙钟 deadline 命中并 killpg | `TLE` |
| 4 | `SIGXCPU`，或 `SIGKILL` 且耗时 ≥ 有效时限的 90% | `TLE` |
| 5 | RSS 轮询超过 `mem_limit_mb` | `MLE` |
| 6 | 峰值 RSS 超过上限（退出后再核对一次） | `MLE` |
| 7 | 非零退出码 / 致命信号，且 stderr 含 `MemoryError`/`bad_alloc` 等 | `MLE` |
| 8 | 其他非零退出码 / 致命信号 | `RE` |
| 9 | 输出与期望不一致 | `WA` |
| 10 | 其余 | `AC` |

有效时限 = `time_limit_s × (3.0 若 Python 否则 1.0)`；墙钟上限 = `max(limit + 0.25, limit × 1.5)`。

---

## 4. 隔离设计

每次运行的真实命令行（`bwrap` 部分）：

```
bwrap --ro-bind / / --proc /proc --dev /dev
      --tmpfs /tmp --bind <workdir> /tmp/work
      --tmpfs /mnt --tmpfs /home --tmpfs /root --tmpfs /media --tmpfs /run
      --tmpfs /var --tmpfs /opt --tmpfs /srv --tmpfs /boot --tmpfs /snap
      --chdir /tmp/work --unshare-all --die-with-parent --new-session
      --cap-drop ALL --clearenv --setenv PATH=... --setenv HOME=/tmp/work ...
      -- /bin/bash -c 'ulimit -t N; ulimit -v K; ulimit -f B; ulimit -u P; ulimit -c 0; exec "$@"' ...
```

几个不显然但必须这样写的点：

1. **工作目录挂在 `/tmp/work` 而不是 `/work`。** 根是只读挂载的，bwrap 无法在 `/` 下 `mkdir /work`，会报 `bwrap: Can't mkdir /work: Read-only file system`（这是实际踩到的第一个 bug）。`/tmp` 先挂成 tmpfs 才有可写的挂载点。
2. **`--bind` 必须排在 `--tmpfs /home` 之前。** 工作目录在 `/home/ztx/...` 下，先遮蔽 `/home` 就找不到 bind 源了。
3. **只对存在的路径做 tmpfs。** WSL 里没有 `/snap`，对不存在的目录 `--tmpfs` 会在只读根上 mkdir 失败——所以 `HIDDEN_PATHS` 逐个 `os.path.isdir` 过滤。
4. **`ulimit` 在沙箱内部执行。** `RLIMIT_NPROC` 是按 uid 计数的；如果在宿主机侧设置，被计入的是你自己的 uid（几百个进程），随便 fork 就 `EAGAIN`，甚至让会话无法再开子进程。放到 `--unshare-all` 之后的 user namespace 里设置，计数范围就只剩沙箱内的进程。
5. **子进程不是 bwrap 的直接子进程。** `--unshare-pid` 会让 bwrap 在新 PID namespace 里塞一个 pid 1 的 init，真正跑的程序是**孙进程**。只采样直接子进程会读到 init 的 ~0.14 MB，MLE 永远不触发（这是踩到的第二个 bug）。`runner._descendants_of()` 递归取整棵子树。

---

## 5. 限制的精确性（重要）

| 资源 | 机制 | 精确性 |
|---|---|---|
| CPU 时间 | `RLIMIT_CPU`（`ulimit -t`，向上取整到秒） | **硬**，粒度 1 s，只作兜底 |
| 墙钟时间 | 父进程 deadline + `killpg(SIGKILL)` + 进程组清扫 | **硬**，粒度 = 轮询间隔（5 ms） |
| 内存 | 轮询 `/proc/<pid>/status` 的 `VmHWM`，超限即杀；`RLIMIT_AS` = 4× 上限（下限 512 MB）只防失控 | **近似**，见风险 2、3 |
| 输出大小 | 父进程监控输出文件大小 + `RLIMIT_FSIZE` 兜底 | **硬**，默认 8 MiB |
| 文件系统 | `--ro-bind` 只读根 + 敏感目录 tmpfs 遮蔽 + 仅 `/tmp/work` 可写 | **硬** |
| 网络 | `--unshare-net`（只剩 loopback，无路由） | **硬**，已实测 |
| 进程数 | `RLIMIT_NPROC=64` 于 user namespace 内 | **硬**，已实测能挡 fork 炸弹且不影响宿主 |
| 磁盘写入 | `RLIMIT_FSIZE` + 仅 `/tmp/work` 可写 + 运行后整体删除 | 近似（单文件受限，总量不受限） |

**没有做 seccomp。** 见风险 1。

---

## 6. 实测数据（本机，2026-12-16，WSL2 / RTX 4060 Laptop 主机）

环境：`5.15.167.4-microsoft-standard-WSL2`，Python 3.10.12，g++ 11.4.0，`os.cpu_count()=8`。

| 项目 | 结果 |
|---|---|
| 单元测试 | **38 / 38 通过**，耗时 3.42 s |
| 安全自检 | **9 / 9 场景通过**（含 fork 炸弹后宿主 pid 数不增长、`/tmp` 无残留） |
| 空缓存冷编译（`-std=c++17 -O2`，`iostream`） | **169.8 ms** |
| 编译缓存命中 | 二进制 32 KB/个，命中后 `compile_ms ≈ 0.1 ms` |
| 串行 100 次判题（300 测试点） | **5.85 s → 17.1 次判题/s，51.3 测试点/s** |
| 并发 4 workers（同 100 次） | **3.03 s → 33.0 次判题/s，99.1 测试点/s**，p50 103 ms，p95 215 ms，最大 496 ms，单点执行均值 39.0 ms |
| 并发 8 workers（同 100 次） | **3.02 s → 33.2 次判题/s，99.4 测试点/s**，p50 104 ms，**p95 668 ms，最大 3011 ms**，单点执行均值 76.5 ms |
| 单点内存峰值 | 均值 4.3 MB，最大 8.8 MB |

原始报告：`docs/sandbox_bench.json`（8 workers）、`docs/sandbox_bench_w4.json`（4 workers）。

**读法**：4 workers 与 8 workers 吞吐几乎相同（都在 99 测试点/s 上下），但尾延迟差一个数量级（p95 215 ms vs 668 ms，两次独立运行在 215–668 ms / 241–320 ms 之间波动）。默认建议 `workers=4`；机器是 8 核但 WSL2 与 Windows 共享 CPU，超配只会换来长尾。另外这些数字是"极短程序"的下界，真实 CF 题单点通常 100 ms~2 s，进程启动开销占比会小很多。

---

## 7. 已知风险与限制

1. **没有 seccomp / 系统调用白名单。** 沙箱能挡住文件、网络、进程数，但挡不住任意 syscall（如 `ptrace` 自身、`futex` 滥用、CPU 侧信道）。威胁模型是"本机自学习、代码来自自己和模型"，**不是多租户生产环境**。
2. **内存是近似限制。** 轮询间隔 5 ms（`CPAGENT_POLL_INTERVAL_S`）：一个 <5 ms 就结束的超短进程可能远超声明的内存上限而不被发现；反过来，程序 fork 之后父子 RSS 相加会**高估**峰值，可能把正常程序误判成 MLE。
3. **`RLIMIT_AS` 是 `4×` 上限且下限 512 MB**，因为 Python/JIT 会预留大量虚拟地址空间。它只防"失控"，不承担"精确限额"的职责。真正的判定靠 RSS。
4. **信号死亡被归一化。** bwrap 的 init 把"程序被信号杀死"报告成退出码 `128+sig`，`runner` 会反向映射回负返回值。代价：程序若真的以 129~192 退出，会被误判为信号死亡。
5. **没有 cgroup 硬上限。** 实测 `systemd-run --user --scope -p MemoryMax=200M` 在 WSL 的 cgroup v1 hybrid 下**静默失效**（200 MB 的 scope 里分配 400 MB 成功），所以"硬内存上限"在本机不可达。
6. **bwrap 缺失时降级。** 只加 rlimit，不隔离（`isolated=False` 且打印 WARNING）。训练/评测批量跑之前请设 `CPAGENT_ALLOW_FALLBACK=0`，让它直接失败而不是静默降级。
7. **编译也在沙箱内**，`g++` 受 30 s / 2 GB 限制。模板炸弹会以 `CE`（日志含 `[compiler timed out]`）而不是 `TLE` 的形式出现。
8. **不防"过样例"。** 测试输入本身就是程序的 stdin，程序完全可以在检测到样例输入时硬编码输出。这是"可验证奖励"的固有漏洞，只能靠 P2/P4 的隐藏测试分离来缓解，沙箱层无法解决。
9. **吞吐受宿主负载影响。** WSL2 的 CPU 与 Windows 共享，同一脚本不同时间的数字会有 ±20% 波动，只能相对比较。
10. **默认在首个失败处停止**，剩余测试标记 `SKIP`。后续做部分分奖励（GRPO）时需要显式传 `stop_on_first_fail=False` 才能拿到每个测试点的结果。
11. **并发创建 namespace 会让 WSL2 降级**：`bwrap: Creating new namespace failed: No space left on device`。实测串行 300 次 0 失败、8 路并发 400/400 失败、降级后需约 25 分钟恢复。`runner` 因此用 `CPAGENT_MAX_CONCURRENT_RUNS`（默认 4）做进程级限流；批量任务请从这个值起步。

---

## 8. 环境变量

| 变量 | 默认 | 含义 |
|---|---|---|
| `CPAGENT_TIME_LIMIT_S` | 2.0 | 基准时限 |
| `CPAGENT_PY_TIME_MULT` | 3.0 | Python 时限倍数 |
| `CPAGENT_MEM_LIMIT_MB` | 256 | 内存上限 |
| `CPAGENT_AS_FACTOR` / `CPAGENT_AS_FLOOR_MB` | 4.0 / 512 | `RLIMIT_AS` 宽松倍数与下限 |
| `CPAGENT_POLL_INTERVAL_S` | 0.005 | RSS/CPU 采样间隔 |
| `CPAGENT_OUTPUT_LIMIT_BYTES` | 8388608 | 输出上限 |
| `CPAGENT_NPROC` | 64 | 沙箱内进程数上限 |
| `CPAGENT_MAX_CONCURRENT_RUNS` | 4 | 进程级并发沙箱数上限。**WSL2 在并发创建 namespace 时会降级**，8 路并发实测 400/400 全部失败且需约 25 分钟恢复；不要调高 |
| `CPAGENT_COMPILE_TIMEOUT_S` / `CPAGENT_COMPILE_MEM_MB` | 30 / 2048 | 编译限制 |
| `CPAGENT_ISOLATE` | 1 | 0 = 不隔离（仅调试） |
| `CPAGENT_ALLOW_FALLBACK` | 1 | 0 = bwrap 不可用时直接报错 |
| `CPAGENT_SANDBOX_CACHE` | `~/.cache/cpagent/sandbox` | 编译缓存目录 |

清缓存：`rm -rf ~/.cache/cpagent/sandbox`。

---

## 9. 文件

| 路径 | 职责 |
|---|---|
| `sandbox/judge.py` | `judge` / `judge_batch` / 判定规则 |
| `sandbox/runner.py` | 进程启动、`/proc` 采样、超时 killpg、进程组清扫 |
| `sandbox/isolation.py` | bwrap 命令行构造、能力探测、降级开关 |
| `sandbox/compiler.py` | C++17 编译 + 内容寻址缓存 + flock 并发保护 |
| `sandbox/compare.py` | token 级比对、浮点容差、首个差异定位 |
| `sandbox/types.py` | `TestCase`、`VERDICTS` |
| `sandbox/config.py` | 环境变量与默认值 |
| `sandbox/harness.py` | 沙箱内跑全部测试点的脚本（`judge_many` 用） |
| `sandbox/batched.py` | `judge_many` 实现 |
| `sandbox/ns_guard.py` | namespace 预算与降级保护 |
| `tests/test_sandbox.py` | 46 个单元测试（38 个单测 + 8 个 batched） |
| `scripts/sandbox_selftest.py` | 9 个安全场景自检 |
| `scripts/sandbox_bench.py` | 吞吐压测 |