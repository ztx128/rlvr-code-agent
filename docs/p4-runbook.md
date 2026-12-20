# P4 执行手册（并发 → 放大样本 → 消融）

> 这份手册只写"在 Ubuntu 终端跑什么、怎么判断跑对了、出问题怎么办"。
> 结果解释与结论在 `docs/agent-eval-p4.md`（等数据跑完再写，不预先编数）。
>
> 设计口径：完全复用 P3 的评测链路（`agent.graph` / `agent.llm` / `sandbox.judge_many` /
> `bootstrap_ci`），本次新增的只有：并发调度（`agent/run_one.py`）、可复现的 LLM 回放缓存
> （`agent/caching.py`）、成对统计（`eval/stats.py`）与批量作业（`eval/p4.py`）。

---

## 0. 前置检查（1 分钟）

```bash
cd ~/cp-agent
V=~/venvs/cpagent/bin/python

$V -m unittest discover -s tests          # 必须 81 tests OK
bash scripts/run_p4.sh jobs               # 打印 10 个作业及其配置
df -h . | tail -1                         # 预计 < 1 GiB（轨迹写入 runs/，不入库）
```

`.env` 必须含 `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY`；`eval/p4.py` 自己读 `.env`，
**不会打印任何密钥**（输出里的 key 一律是 `sk-w...Tw` 这种掩码形式）。

并发口径（三个限流是叠加的，不是相乘）：

| 限制 | 默认值 | 在哪里 |
|---|---|---|
| 同时在跑多少道题 | `--concurrency` | `agent/run_one.py` |
| 同时在飞的 HTTP 请求 | `LLM_CONCURRENCY`（默认 4） | `agent/llm.py` 信号量 |
| 同时存在的 bwrap 沙箱 | `CPAGENT_MAX_CONCURRENT_RUNS`（默认 4） | `sandbox/runner.py` 全局信号量 |

判题只占单题耗时的一小部分（0.05–2 s vs 单题 5–300 s），所以沙箱这一层几乎不会成为瓶颈；
`--concurrency` 超过 4 时建议同步 `export LLM_CONCURRENCY=6`，否则请求仍在 4 上排队。

---

## 1. 任务 1：串行 vs 并发（约 10–15 分钟）

```bash
export LLM_CONCURRENCY=4
bash scripts/run_p4.sh run --job t1_serial     --concurrency 1
bash scripts/run_p4.sh run --job t1_concurrent --concurrency 4   # 同时录制回放缓存
bash scripts/run_p4.sh run --job t1_replay_serial                # 零 API 调用
bash scripts/run_p4.sh run --job t1_replay_concurrent            # 零 API 调用
```

- 前两条用**同一批 20 题**（`seed=3`，即 P3 报告那 20 题）各跑一次；只有这两条花钱。
- 后两条从 `t1_concurrent` 录下的模型回复回放，不联网、不计费，用来证明"同一批回复在串行与
  并发调度下结果完全一致"。**live 两次不可能逐字相同**（temperature 0.2 的采样噪声），所以
  "完全一致"用回放验证，live 两次的一致性用"判决一致率/代码一致率"量化。
- 判对的标准：`replay_serial_vs_concurrent` 的 `verdict_agreement`、`pass_agreement`、
  `code_identical` 三项都是 **100.0%**。

---

## 2. 任务 2：放大到 270 题（约 30–50 分钟，视接口速度）

```bash
bash scripts/run_p4.sh run --job scale --concurrency 4
```

题目：`dev` 全部 200（`buckets/dev_heldout.jsonl`）+ `test` 的 800-1600 子集全部 50 +
P3 的 `valid` 20 = **270**。配置与 P3 口径一致：thinking 关、`max_tokens=4096`、
`max_iter=3`、reflect 开、stress 关；判分统一 `holdout_tests`。

想先试跑 5 题确认链路：

```bash
CPAGENT_P4_RUNS=/tmp/p4-try bash scripts/run_p4.sh run --job scale --limit 5
```

（`CPAGENT_P4_RUNS` 只是把落盘位置挪走，避免试跑结果被正式作业当成"已完成"。）

---

## 3. 任务 3：四组消融（约 30–50 分钟）

五条命令，同一批 **40 道 dev 题**（`seed=7` 固定），逐题成对比较：

```bash
bash scripts/run_p4.sh run --job abl_base          # 基线：thinking 关 / 4096 / reflect 开 / stress 关
bash scripts/run_p4.sh run --job abl_thinking_on   # thinking 开，8192（与下一组同预算，只变 thinking）
bash scripts/run_p4.sh run --job abl_tokens_8192   # thinking 关，8192（只变预算）
bash scripts/run_p4.sh run --job abl_reflect_off   # 关 reflect
bash scripts/run_p4.sh run --job abl_stress_on     # 开 stress（对拍）
```

设计说明（为什么是这五组）：

- `thinking` 与 `max_tokens` 分开，避免"开思考必然要更大预算"的混淆；两组都在 8192 下比较。
- `reflect` / `stress` 各自只翻一个开关，其余与基线一致。
- `abl_base` 与 `scale` 里那 40 道 dev 题配置相同、题目相同、但不是同一次运行，因此两者的
  一致率就是**同一配置的运行间噪声地板**，用来判断成对差异是否只是采样噪声。

---

## 4. 汇总（几秒）

```bash
bash scripts/run_p4.sh report
```

产出：

| 文件 | 内容 |
|---|---|
| `docs/p4-stats.json` | 全量数字（每作业聚合、分 split、分桶、成对比较、McNemar） |
| `docs/p4-tables.md` | 上面这些表，Markdown |
| `runs/p4/<job>/results.jsonl` | 每题一行，断点续跑的依据 |
| `runs/p4/<job>/traces/<id>.json` | 每题完整轨迹（含 prompt/response/code） |

`runs/` 已在 `.gitignore` 中；只有 `docs/` 下的两个文件会进版本库。

---

## 5. 一键跑完（可选）

```bash
bash scripts/run_p4_all.sh 4        # 顺序跑完上面全部，日志同时写 runs/p4/p4-run.log
```

中途断了就再跑一次同一条命令：每个作业都会跳过 `results.jsonl` 里已有的题目，
最多损失一道题。

---

## 6. 常见故障

| 现象 | 原因 | 处理 |
|---|---|---|
| `replay cache miss` | 改了 `max_tokens`/`thinking` 或没先跑 `t1_concurrent` | 按顺序先跑 `t1_concurrent`；回放只认录制时的配置 |
| HTTP 429 | 并发过高 | 降 `--concurrency` 或 `LLM_CONCURRENCY`；客户端已有退避重试 |
| `finish_reason=length` 反复出现 | 输出超长被截断（P3 已知问题） | 客户端自动翻倍重试到 16384；统计里 `truncated_steps` 会记录，报告里单独说明 |
| `bwrap: Creating new namespace failed` | WSL namespace 预算耗尽（P3 已知） | `sandbox/ns_guard.py` 会自动冷却并探测；不要手动重试，等它恢复 |
| 某题 `eval_verdict=ERROR` | 单题异常（网络/超时） | 该题不计入 pass@1，`n_errors` 单独统计；删掉该行后重跑即可 |

---

## 7. 跑完给我什么

任意一种都行：

1. 直接把 `bash scripts/run_p4.sh report` 的输出贴给我；或
2. 说一句"跑完了"——`docs/p4-stats.json` 就在工作区里，我直接读。

我据此写 `docs/agent-eval-p4.md`（实验设置、任务 1–3 结果表、P3 §8 限制的等价表述、
对 P5/P6 的具体建议），不会在报告里写任何没有出现在 `p4-stats.json` 里的数字。