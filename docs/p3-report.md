# P3 阶段报告：LLM 客户端 + Agent 工作流

> 状态：**完成**。本报告基于代码、单测与两次真实运行的可复现数据整理，不包含估算值。
> 生成时间 2026-12-16；所有"实测"数字来自本机 `~/cp-agent` 的实际输出，命令见 §9。
>
> 配套文档：[agent/README.md](../agent/README.md)（接口与用法）、
> [docs/agent-eval.md](agent-eval.md)（评测原始记录）、[docs/env-report.md](env-report.md)（环境约束）。

---

## 1. 交付物

| 文件 | 行数 | 作用 |
|---|---:|---|
| `agent/llm.py` | 327 | OpenAI 兼容客户端（strong / student / mock）、重试、并发、用量计量 |
| `agent/graph.py` | 314 | LangGraph 状态机、条件边、轨迹记录 |
| `agent/run_one.py` | 232 | 命令行评测入口：抽样、判分、汇总、bootstrap CI |
| `agent/tools.py` | 144 | 判题 / 原始输出捕获 / 随机对拍与最小化 |
| `agent/extract.py` | 73 | 从回答中稳健提取代码块（含双代码块） |
| `agent/__init__.py` | 12 | 包导出 |
| `agent/prompts/*.md` | 77（5 个） | analyze / plan / code / stress / reflect 提示词 |
| `tests/test_agent.py` | 177（**20 用例**） | 全离线单测，mock 后端驱动 |
| `scripts/run_agent_val.sh` | 29 | 加载 `.env` → 调 `run_one.py`，从不打印密钥 |
| `agent/README.md` | — | 接口、环境变量、图与轨迹格式、限制 |
| `docs/agent-eval.md` | — | 两次 20 题运行记录与发现 |
| `docs/agent-summary-valid20.json` | — | 第一次 20 题运行汇总（原始 JSON） |

Python 代码合计约 **1102 行**，提示词 77 行。运行时依赖：`langgraph 1.2.25`、
`langchain-core 1.7.7`（均在 `~/venvs/cpagent` 内，Python 3.10.12）；HTTP 客户端只用标准库
`urllib`，不引入 `openai` SDK。

---

## 2. 目标与验收

目标来自环境报告 §5（强模型 API 的硬约束）与阶段划分：

1. 一个可切换后端（强模型 / 本地 vLLM / mock）的 LLM 客户端，能开关思考模式、配置 `max_tokens`；
2. 并发上限、指数退避重试、超时；统计 prompt / completion / reasoning token；
3. 日志、轨迹、报告中**不得出现 API Key**；
4. 一个"题面 + 公开样例 → 代码"的 Agent 工作流，**只能看到 statement 与 sample_tests**，
   隐藏测试由调用方在 graph 返回后才使用；
5. 能用固定题单跑出带**样本量与 95% 置信区间**的 pass@1，并留下可审计的轨迹。

| # | 验收项 | 结论 | 证据 |
|---|---|---|---|
| 1 | 三后端统一接口 | 通过 | `llm.py` `ChatModel` Protocol；`OpenAICompatClient.from_env("strong"/"student")`、`MockClient` |
| 2 | 思考开关 + `max_tokens` 可配 | 通过 | `enable_thinking` 走请求体顶层字段；`--thinking 0` / `--max-tokens` 命令行可覆盖 |
| 3 | 并发 / 退避 / 超时 | 通过 | `threading.Semaphore(LLM_CONCURRENCY)`；退避 `min(30, 2^(n-1)*0.8)*(0.7~1.3)`；`LLM_TIMEOUT_SEC` |
| 4 | token 计量、不臆造费用 | 通过 | `Meter.summary()`；未配 `LLM_PRICE_*` 时 `cost_estimate=None`、`priced=False`（单测覆盖） |
| 5 | 不泄露 Key | 通过 | `mask_key()`；`grep -rInE 'sk-[A-Za-z0-9]{8,}\|Bearer [A-Za-z0-9]{12,}' runs docs agent` **0 命中**；`.env` 未入库 |
| 6 | 隐藏测试隔离 | 通过 | `run_one.py` 在 `run_agent()` 返回后才读 `holdout_tests`；有断言 + 单测 `test_prompts_never_contain_hidden_tests` |
| 7 | 带 CI 的评测 | 通过 | `bootstrap_ci()` 2000 次重采样；两次实跑 CI 见 §6 |
| 8 | 单测全绿 | 通过 | `Ran 66 tests ... OK`（本次重跑 5.514 s；agent 20 个 1.254 s） |

---

## 3. 架构

```
                ┌──────────── agent/graph.py（LangGraph）────────────┐
statement  ───► │ analyze ─► plan ─► code ─► run_samples ─AC─► [stress] ─► END
sample_tests    │                 ▲            │ 非AC              │ 有反例
                │                 │            ▼                   ▼
                │              plan ◄─rethink─ reflect ◄────────────┘
                │                          └─────► code（fix）
                └───────────────────────────────────────────────────┘
                                     │ final_code
                                     ▼
                   调用方（run_one.py）：读 holdout_tests → sandbox.judge_many → 打分
```

| 层 | 文件 | 职责 | 明确不做 |
|---|---|---|---|
| 客户端 | `llm.py` | HTTP、重试、并发、计量 | 不解析题目、不写文件 |
| 提取 | `extract.py` | 从自然语言里取可执行代码块 | 不做语法检查 |
| 提示词 | `prompts/*.md` | 五节点模板（`string.Template` 的 `$var`） | 不含任何测试数据 |
| 工具 | `tools.py` | 判题、捕获输出、对拍、最小化 | 只经 `sandbox.judge_many/run_many`，一道题一个沙箱 |
| 编排 | `graph.py` | 状态机、条件边、轨迹 | 不接触隐藏测试 |
| 入口 | `run_one.py` | 抽样、判分、汇总、落盘 | 不打印密钥 |

**信息边界**：`AgentState` 只有 `statement` / `samples`，没有任何 `*_tests` 字段；`run_one.py`
在 `run_agent()` 返回后从记录里取 `holdout_tests`（或 `reward_tests`）判分。这是训练奖励与
评测复用的前提——同一个 graph 既能给 P5 当 rollout 策略，也能给 P6 当评测对象。

**图规模**：6 个节点（analyze、plan、code、run_samples、stress、reflect）；`recursion_limit`
= `4 × max_iter + 12`，默认 24。一次 3 轮迭代（analyze→plan→code→run_samples→reflect→code→
run_samples→reflect→code→run_samples）约 10 个节点步骤，余量充足；
`test_max_iteration_stops_without_solving` 覆盖了到达上限即停的路径。

---

## 4. 关键设计决策

1. **只用标准库发 HTTP**。`urllib.request` + 手写 JSON，避免 SDK 版本与思考模式字段的耦合；
   `enable_thinking` 直接放进请求体顶层（百炼 / vLLM 都接受）。
2. **`content` 与 `reasoning_content` 严格分离**。`ChatResponse.text` 只装 `content`，
   `reasoning` 单独记录；`run_one.py` 汇总里 `reasoning_tokens` 单独统计，且**不进 SFT 数据**。
3. **截断双保险**：命中 `finish_reason == "length"` 且 `max_tokens < 16384` 时，预算翻倍
   （`min(max(2x, x+1024), 16384)`）重试，最多 4 次尝试（第 4 次按结果返回，标记 `truncated`）。
   网络错误走另一条退避路径；HTTP 400/401/403/404 立即抛出，不重试（配置错重试无意义）。
4. **代码提取给四条规则**：优先带可执行语言标签的**最后一个**块（草稿往往在前、修正在后）→
   最后一个无标签块 → 只有外语种块时退而求其次 → 全文像代码则整段收下 → 否则返回空串
   （空串在 `run_samples` 里直接判 CE 并给出明确反馈，而不是让判题器报莫名错误）。
5. **fail-fast 与 fail-soft 分工**：`stress` 的生成器/暴力解跑挂不算反例（返回 `None`）；
   对拍命中后做**贪心删行最小化**，每轮最多 12 个候选、最多 5 轮，每轮只花 2 次沙箱调用
   （分别批量跑暴力解与候选解），把"最小反例"的成本压到可接受。
6. **reflect 只吃精简反馈**：`verdict` + 首个失败/最小反例（各截断 600 字），并要求一行 JSON
   `{"kind": "rethink"|"fix"}`；解析失败默认 `fix`（更省 token、更少跑偏）。
7. **每个 prompt 都有硬上限**：statement ≤ 8000 字符、analysis/plan ≤ 3000、上一版代码 ≤ 4000、
   反馈 ≤ 1800 字符、样例最多 3 个——防止迭代时上下文无界膨胀（这是两次运行 token 未失控的原因）。
8. **计费不编造**：没配单价就只报 token 数，`cost_estimate` 为 `null`。单测
   `test_meter_cost_without_prices` 固定了这个行为。
9. **全离线可测**：`MockClient` 记录每次调用的 messages 与 kwargs，20 个单测覆盖所有条件边，
   不需要网络、Key 或 GPU，`unittest discover` 5.5 秒跑完 66 个测试。

---

## 5. 测试证据

本次重跑（2026-12-16，`~/venvs/cpagent/bin/python -m unittest discover -s tests`）：

```
Ran 66 tests in 5.514s
OK
```

其中 `tests/test_agent.py`：`Ran 20 tests in 1.254s  OK`；`tests/test_sandbox.py` 46 个。合计 66。

20 个 agent 用例与它们锁住的行为：

| 用例 | 锁住的行为 |
|---|---|
| `test_tagged_python` | 带 `python` 标签的块可提取 |
| `test_last_block_wins` | 多块时取最后一个（忽略草稿） |
| `test_untagged_block` | 无标签块可提取 |
| `test_no_fence_but_code` | 裸代码（无围栏）可提取 |
| `test_prose_only_returns_empty` | 纯散文返回空串 → CE 分支 |
| `test_extract_two_blocks` | stress 用的（暴力解, 生成器）顺序 |
| `test_parse_kind` | reflect JSON 解析 + 默认 `fix` |
| `test_happy_path_passes_on_first_iteration` | 1 轮 AC 的节点序列与 `stop_reason=passed` |
| `test_failure_triggers_reflect_then_fix` | fix 回 `code`，`iteration=2` |
| `test_rethink_routes_back_to_plan` | rethink 回 `plan`，节点顺序精确匹配 |
| `test_max_iteration_stops_without_solving` | 达上限即停，`stop_reason=max_iter` |
| `test_reflect_disabled_retries_code_directly` | 关 reflect 时直接重试 `code` |
| `test_stress_runs_after_samples_pass` | 样例 AC 后才进 stress，反例触发再迭代 |
| `test_prompts_never_contain_hidden_tests` | 所有 prompt 中不出现 `holdout_tests`/`reward_tests`/`private_tests` |
| `test_trace_records_usage_per_step` | 每个 LLM 节点都有 usage 且 token 自洽 |
| `test_mock_records_calls` | mock 记录调用次数 |
| `test_mock_repeat_last` | mock 末条重复语义 |
| `test_mask_key_never_leaks` | `mask_key` 不泄露完整 Key |
| `test_usage_add` | `Usage.add` 累加（含 reasoning） |
| `test_meter_cost_without_prices` | 无单价时 `cost_estimate=None` |

覆盖结论：6 条条件边（`route_samples` 3 分支 + `route_stress` + `route_reflect`）全部走到；
"隐藏测试隔离"与"Key 不泄露"两个安全属性有独立断言。

---

## 6. 真实运行结果（两次，同题单 n=20）

数据：`data/processed/valid.clean.jsonl`，`seed=3` 抽 20 题；判分用每题 `holdout_tests`（≤10 个），
`time_limit 2.0 s`、`mem 256 MB`；模型 `deepseek-v4.1-flash`（阿里云百炼，OpenAI 兼容端点）。

| 项 | 第一次 | 第二次 |
|---|---|---|
| 时间 | 22:33 前后 | 23:00 前后 |
| thinking / max_tokens / max_iter | 关 / 4096 / 3 | 关 / 4096 / 3 |
| enable_stress / enable_reflect | False / True | False / True |
| **pass@1** | **10/20 = 50.0%** | **9/20 = 45.0%** |
| 95% bootstrap CI | 25.0% – 70.0% | 25.0% – 65.0% |
| 判决分布 | AC 10、WA 5、CE 5 | AC 9、WA 6、RE 2、CE 3 |
| 分桶 | 800-1600：8/10；other_rated：2/10 | 800-1600：8/10；other_rated：1/10 |
| 平均轮数 | 2.05（1 轮 9、2 轮 1、3 轮 10） | 2.2（1 轮 8、3 轮 12） |
| 平均 token/题 | prompt 6005.1、completion 4617.9 | prompt 6557.6、completion 9946.5 |
| 累计 token | prompt 120,102 / completion 92,359 | prompt 131,153 / completion 198,929 |
| LLM 调用 | 106 次，0 失败 | 117 次，**12 次失败触发重试** |
| 墙钟 | 533.1 s（26.7 s/题） | 1578.3 s（78.9 s/题） |
| 单题延迟 | 中位 13.0 s，3.8–72.9 s | 中位 20.3 s，4.0–**375.5 s** |
| 费用 | 未估算（未配单价） | 未估算（未配单价） |

轨迹：`runs/agent_traces/` 21 个文件（20 题 + `summary.json`），共 2014.5 KB，平均 95.9 KB/题；
第一次的轨迹保留在 `runs/agent_traces_prev/`。`runs/` 已在 `.gitignore` 中，不入库。

### 结论

1. **两次差异（50% vs 45%）落在 CI 内**，是采样噪声，不能当作"改坏了"。
   真正稳定的信号是：**800-1600 桶两次都是 8/10**，而 `other_rated`（1800–3400 分）只有 1–2/10。
2. **45–50% 的绝对数不能外推**：CodeContests 来自公开竞赛站，基座模型预训练可能已覆盖这些题。
   该数字只用于同一套题、同一判分下的**相对比较**（P4/P5 前后、P6 消融开关之间）。
3. **"样例 AC ≠ 通过"确有其事**：第二次运行里 `codeforces_1548_D1` 样例全过但 holdout 失败
   （1 例）；反过来 `codeforces_1567_B`、`1560_D` 在 graph 内未达 AC，最终代码却过了 holdout
   （2 例）。所以 `run_samples` 的 AC **不能**当结论，最终分数只能来自 holdout。
4. **成本几乎全在重试上**：第二次 117 次调用有 12 次因长度被打断，墙钟为第一次的 3 倍，
   单题最长 375 s（该题 completion 累计 49,891 token）。

---

## 7. 问题与修复记录

| # | 现象 | 根因 | 处理 |
|---|---|---|---|
| 1 | 思考模式开启时 `max_tokens=2048` 返回**空回答** | reasoning token 吃满预算（实测某题 4833/5375），`content` 为空且 `finish_reason=length` | 客户端识别后翻倍重试；**批量评测默认 `--thinking 0`**，预算 ≥4096 |
| 2 | 5 个 CE 全是"回答 13–16 k 字符、代码块在注释中间被切断" | 输出超长被截断 → 语法错误 → CE，不是模型不会写 | 翻倍重试后抽样重跑 5 题，CE 消失 |
| 3 | 重试后仍有 2 次到 16384 上限仍被截断 | 超长解法（>16k token）目前无解 | 标记 `truncated`；见 §8 限制 2 |
| 4 | 小样本 thinking 开启时 2 题耗时约 11 分钟 | 同上，重试叠加 | 中止该配置，改关思考重跑 |
| 5 | `stress` 的生成器可能只产极小数据 | 对拍质量取决于模型写的生成器 | 作为已知限制记录，P6 消融时再评估 |
| 6 | 最小化是贪心删行，不保证最小反例 | 成本与最优性的折中 | 记录在 `agent/README.md` |

---

## 8. 已知限制（写进结论时必须一起写）

1. **样本量 20**，CI 宽达 25–70 个百分点；任何 ≤10 个百分点的差距都不显著。真正做 P6 消融时
   至少要到 n≥60–100，或改用配对设计（同题比较）来压方差。
2. **超长解法（>16k token）仍会失败**，表现为 CE/RE；这是解码上限问题，不是模型能力问题。
3. **绝对通过率不可外推**：预训练可能含公开竞赛题，只能相对比较。
4. **判分只用 holdout（≤10 个测试点）**，比正式评测宽松，绝对通过率偏高。
5. **`stress` 与 `reflect` 的消融尚未跑**（P6 做），本报告只覆盖默认配置；`stress` 从头到尾
   只有单测覆盖，没有真实模型上的实测数据。
6. **单题延迟 4–70 s（触发重试时可达 375 s）**，批量评测必须关思考 + 给足 `max_tokens`，
   否则成本涨 5–10 倍。
7. **未做并发实测**：`LLM_CONCURRENCY` 默认 4，但 `run_one.py` 是串行循环，串行跑才是实测口径。

---

## 9. 复现命令

```bash
cd ~/cp-agent
V=~/venvs/cpagent/bin/python

# 离线单测（不需要 Key / 网络 / GPU）
$V -m unittest discover -s tests          # 66 个
$V -m unittest tests.test_agent -v        # 只看 agent 的 20 个

# 真实评测（脚本会 source .env，但从不打印 Key）
bash scripts/run_agent_val.sh 5  valid --thinking 0 --max-tokens 4096 --max-iter 3   # 冒烟
bash scripts/run_agent_val.sh 20 valid --thinking 0 --max-tokens 4096 --max-iter 3   # 本报告口径
bash scripts/run_agent_val.sh 20 valid --thinking 0 --max-tokens 8192 --max-iter 3   # 抗截断
bash scripts/run_agent_val.sh 20 valid --stress                                      # 打开对拍
```

汇总写在 `runs/agent_traces/summary.json`；每题轨迹 `runs/agent_traces/<id>.json`。

---

## 10. 对后续阶段的输入

- **P4 SFT**：只训练 `content`，`reasoning_content` 一律丢弃；轨迹里 `truncated=true` 的样本
  必须过滤（否则会把"半截代码"当正样本）。`runs/agent_traces/*.json` 可直接做拒绝采样的原料，
  但要按 `eval.verdict == "AC"` 与 `config` 过滤，并注意 `runs/` 已 gitignore。
- **P5 GRPO**：`graph.py` 的 `run_agent` 就是 rollout 策略入口，返回 `final["code"]`；
  奖励函数用 `tools.judge` + `reward_tests`，与评测链路同源但不同测试集，避免泄漏。
- **P6 消融**：开关已经就位（`AgentConfig` 的 4 个字段 + `--thinking` / `--max-tokens`）。
  建议优先跑：thinking 开/关、`max_tokens` 4096/8192、`reflect` 开/关、`stress` 开/关；
  每组 n≥60 并配 95% CI，否则噪声会盖过效应。
- **P7 服务**：客户端 `from_env("student")` 已支持本地 vLLM 端点，`serve/` 起服务后把
  `VLLM_BASE_URL` / `VLLM_MODEL` 指过去即可复用整条链路。

---

## 11. 未完成与风险项

1. `agent/` 与 `docs/agent-eval.md` **尚未提交 git**（当前为 untracked）；建议与 P4 一起提交，
   提交前确认 `.env`、`runs/` 仍被忽略。
2. `README.md` 顶部状态行仍写"P1 已完成"，未同步到 P3；`HANDOFF.md` 已记录 P3 完成。
3. `stress` 路径只有单测与设计说明，**缺真实模型上的实测**（建议 P6 补一组 n=20 对照）。
4. `dev` 保留集（200 题）的 agent 评测未跑；目前只有 `valid` 的 20 题。
5. 费用只能给 token 数：`.env` 未配 `LLM_PRICE_IN_PER_M/OUT_PER_M`，客户端按设计**不估算**。