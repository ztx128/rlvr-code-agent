# P3 agent 评测记录（实测）

日期：2026-12-16 22:33 左右。模型：`deepseek-v4.1-flash`（阿里云百炼 OpenAI 兼容端点）。
数据：`data/processed/valid.clean.jsonl`，seed=3 抽 20 题；评分用每题 `holdout_tests`（≤10）。

> **重要声明**：基座模型与强模型的预训练数据可能包含公开竞赛题（CodeContests 本身来自
> Codeforces/AtCoder/Aizu 等公开站点）。这里的**绝对数字不能当作真实泛化能力**，
> 只能用于同一套题、同一套判题下的**相对对比**（例如 P4/P5 微调前后、消融开关之间）。

## 1. 运行配置

| 项 | 值 |
|---|---|
| 后端 | strong（`LLM_BASE_URL` / `LLM_MODEL`） |
| thinking | **关闭**（`--thinking 0`） |
| max_tokens | 4096 |
| max_iter | 3 |
| enable_stress | False |
| enable_reflect | True |
| 语言 | Python |
| 判题 | `sandbox.judge_many`，time_limit 2.0 s，mem 256 MB |

## 2. 结果（n=20）

| 指标 | 实测 |
|---|---|
| pass@1（holdout 全过） | **10 / 20 = 50.0%**，95% bootstrap CI **25.0% – 70.0%** |
| 判决分布 | AC 10、WA 5、CE 5 |
| 按难度桶 | 800-1600：**8/10**；other_rated：**2/10** |
| 平均轮数（code 节点次数） | **2.05**（分布 1/2/3 轮都出现） |
| 平均 token / 题 | prompt **6005.1**、completion **4617.9**、reasoning 0（thinking 关闭） |
| 累计 token | prompt 120,102；completion 92,359 |
| LLM 调用次数 | 106 次，0 失败、0 重试 |
| 总墙钟 | **533.1 s**（≈ 26.7 s/题） |
| 费用估算 | **未给出**：`.env` 未配置 `LLM_PRICE_IN_PER_M/OUT_PER_M`，客户端只报告 token 数，不臆造单价 |

小样本先跑（n=5，同一批题的前 5 道）：

| 配置 | 结果 | 墙钟 |
|---|---|---|
| thinking 关闭、max_tokens=2048、max_iter=2 | 3/5 = 60%（CI 20–100%） | 74.2 s |
| 同一批题、thinking 开启（默认） | 2 题耗时约 11 分钟，**被中止** | — |

## 3. 两个必须记录的发现

### 3.1 思考模式下 `max_tokens` 会被思维链吃光

thinking 开启时 reasoning token 占 completion 的绝大部分（实测某题 4833/5375），
`max_tokens=2048` 会导致 `content` 为空、`finish_reason=length`，客户端遂翻倍重试，
单题耗时从 ~70 s 涨到 ~8 分钟。**结论：批量评测默认关思考，或用 ≥8192 的预算。**

### 3.2 CE 全部是输出截断，不是模型不会

5 个 CE 的共同特征：回答长度 13–16 k 字符，`code` 块在注释中间被切断 → 语法错误 → CE。

初次修复（`finish_reason=length` 时翻倍重试）后，抽样重跑 5 题：CE 消失，
但仍有 2 次重试到达 16384 上限仍被截断。**超长解法（>16k token）目前无解**，
只能靠提高上限或换更短的提示策略。

## 4. 轨迹示例

`runs/agent_traces/<id>.json`（结构见 `agent/README.md` §4）。一次 1 轮通过的典型轨迹：

```
codeforces_1574_C_e42b6ad1   eval=AC (10/10)  iters=1
  analyze       latency≈9 s    prompt 659  completion 1398  reasoning 1279
  plan          latency≈38 s   prompt 738  completion 2087  reasoning 1849
  code          latency≈25 s   prompt 936  completion 1890  reasoning 1705
  run_samples   verdict=AC (3/3)
```

轨迹文件不含 API Key，也不含 reward/holdout 测试内容——只有最终判分结果与首个失败摘要。

## 5. 复现命令

```bash
cd ~/cp-agent
bash scripts/run_agent_val.sh 5  valid --thinking 0 --max-tokens 4096 --max-iter 3
bash scripts/run_agent_val.sh 20 valid --thinking 0 --max-tokens 4096 --max-iter 3
bash scripts/run_agent_val.sh 20 valid --stress        # 打开对拍
```

汇总在 `runs/agent_traces/summary.json`，含 pass@1、CI、平均轮数、平均 token、客户端计量。

## 6. 已知限制

1. **样本量 20**，CI 宽达 25–70 个百分点；任何 ≤10 个百分点的差异都不显著。
2. 强模型分数受**预训练污染**影响，不可外推。
3. 单题延迟 4–70 s，取决于是否触发重试；批量评测建议并发 + 关思考。
4. `stress` 与 `reflect` 的消融尚未跑（P6 做），本报告只覆盖默认配置。
5. 判题只用 holdout（≤10 个测试点），比正式评测宽松，绝对通过率会偏高。

## 7. 第二次 20 题运行（客户端截断重试已生效）

| 指标 | 实测 |
|---|---|
| pass@1 | **9 / 20 = 45.0%**，95% bootstrap CI **25.0% – 65.0%** |
| 平均轮数 | 2.2 |
| 平均 token / 题 | prompt 6557.6、completion 9946.5 |
| LLM 调用 | 117 次，**12 次失败触发重试**（全部是 `finish_reason=length`） |
| 总墙钟 | **1578.3 s**（≈79 s/题，比第一次慢 3 倍，主要花在重试上） |

两次运行（50% vs 45%）差异在 CI 内，属于采样噪声；真正稳定可复现的结论是：

1. **截断是主要成本来源**：第二次 117 次调用里 12 次因长度被打断并重试。
2. **超长解法（>16k token）仍会失败**，表现为 RE/CE，不是模型能力问题。
3. 批量评测必须关思考 + 给足 max_tokens，否则单题成本涨 5–10 倍。
