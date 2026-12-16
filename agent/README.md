# agent/ — LLM 客户端与 LangGraph 工作流

一条流水线：**题面 + 公开样例 → analyze → plan → code → 沙箱跑样例 →（可选对拍）→ 反思 → 重写**，
最终代码交给调用方用 `holdout_tests`（评测）或 `reward_tests`（训练奖励）打分。

Agent 内部**只接触 statement 与 sample_tests**；隐藏测试由调用方在 graph 返回之后才读入，
因此模型无法通过 prompt 看到答案。

---

## 1. 组成

| 文件 | 作用 |
|---|---|
| `llm.py` | OpenAI 兼容客户端：强模型（百炼）/ 本地 vLLM / mock；重试、并发、token 与费用统计 |
| `extract.py` | 从回答里稳健提取代码块（多块取最后、无标记块、纯代码） |
| `prompts/*.md` | 五个节点的提示词，`string.Template` 的 `$var` 占位 |
| `tools.py` | 判题 / 原始输出捕获 / 随机对拍与最小化 |
| `graph.py` | LangGraph 状态机、条件边、轨迹记录 |
| `run_one.py` | 命令行：跑 N 题、打分、写轨迹与汇总 |

---

## 2. LLM 客户端

```python
from agent.llm import OpenAICompatClient
client = OpenAICompatClient.from_env("strong")     # LLM_BASE_URL / LLM_MODEL / LLM_API_KEY
resp = client.chat([{"role": "user", "content": "..."}])
resp.text        # 正式回答 —— 只有它能用来提取代码
resp.reasoning   # 思考过程（reasoning_content），记录但不进 SFT 数据
resp.usage       # prompt / completion / reasoning tokens
client.summary() # 累计用量与费用估算
```

环境变量：

| 变量 | 默认 | 说明 |
|---|---|---|
| `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` | — | 强模型（OpenAI 兼容） |
| `VLLM_BASE_URL` / `VLLM_MODEL` / `VLLM_API_KEY` | — | 本地学生模型（vLLM 服务） |
| `LLM_ENABLE_THINKING` | 强模型 1 | `0` 关闭思考模式（`extra_body` 透传） |
| `LLM_MAX_TOKENS` | 2048 | 单次上限 |
| `LLM_CONCURRENCY` | 4 | 并发信号量 |
| `LLM_TIMEOUT_SEC` | 180 | 单次请求超时 |
| `LLM_MAX_RETRIES` | 5 | 指数退避重试次数 |
| `LLM_PRICE_IN_PER_M` / `LLM_PRICE_OUT_PER_M` | 0 | 每百万 token 单价；不填则**只统计 token 不估算费用**（不编造价格） |

处理过的两个真实坑：

1. **思考模式默认开启**，答案在 `message.content`，思维链在 `message.reasoning_content`。
   只用 `content` 提取代码。
2. **`max_tokens` 太小**时 `content` 为空且 `finish_reason=length`：客户端识别后把预算翻倍
   （上限 16384）重试一次并记录日志。

Key 只出现在 HTTP 头里；日志、轨迹、报告里只有 `mask_key()` 的结果（`abcd...yz`）。

---

## 3. 工作流

```
analyze ──> plan ──> code ──> run_samples ──AC──> [stress] ──> END
                                │                    │
                              非AC              发现反例
                                ↓                    ↓
                            [reflect] <──────────────┘
                                │
                    rethink ────┴──── fix ──> code
                        │
                       plan
```

条件边（`graph.py` 的 `route_samples` / `route_stress` / `route_reflect`）：

| 起点 | 条件 | 去向 |
|---|---|---|
| `run_samples` | verdict == AC 且未开 stress | END（solved） |
| `run_samples` | verdict == AC 且开 stress | `stress` |
| `run_samples` | 非 AC 且 `iteration >= max_iter` | END（max_iter） |
| `run_samples` | 非 AC 且关闭 reflect | `code` |
| `run_samples` | 其余 | `reflect` |
| `stress` | 无反例 | END（solved） |
| `stress` | 有反例且达上限 | END（max_iter） |
| `stress` | 有反例 | `reflect` |
| `reflect` | `kind == "rethink"` | `plan` |
| `reflect` | 其余 | `code` |
| `reflect` | 已到 `max_iter` | END |

`AgentConfig`：`max_iter`(3)、`enable_stress`(False)、`enable_reflect`(True)、`lang`("python")、
`time_limit_s`(2.0)、`mem_limit_mb`(256)、`stress_rounds`(8)。这四项就是后续消融的开关。

### stress（对拍）

让模型一次输出两个代码块：暴力解 + 随机数据生成器。用 `sandbox.run_many` 在一个沙箱里
跑生成器 8 次、再分别跑暴力解与候选解，逐输出比对；发现差异后做**贪心删除行**的最小化
（每轮最多 12 个候选、每轮只用 2 次沙箱调用，最多 5 轮）。生成器或暴力解本身跑挂不算反例。

### reflect（反思）

只吃精简反馈：`verdict` + 最小反例（输入/期望/实际，各自截断 600 字）。模型输出
`{"kind": "rethink"|"fix"}`，决定回到 `plan` 还是 `code`。解析失败默认 `fix`（更省 token）。

---

## 4. 轨迹格式

每题一个 `runs/agent_traces/<id>.json`：

```json
{
  "id": "codeforces_1555_C_edbc9758",
  "rating_bucket": "800-1600",
  "config": {"max_iter": 3, "enable_stress": false, ...},
  "eval_tests_used": "holdout",
  "graph": [
    {"node": "analyze", "prompt": "...", "response": "...", "reasoning": "...",
     "usage": {"prompt_tokens": 659, "completion_tokens": 1398, "reasoning_tokens": 1279,
               "total_tokens": 2057}, "latency_ms": 8864.8},
    {"node": "code", "...": "...", "code": "import sys..."},
    {"node": "run_samples", "verdict": "AC", "passed": 3, "total": 3, "time_ms": 41.2},
    {"node": "reflect", "kind": "fix", "usage": {...}}
  ],
  "final_code": "...",
  "eval": {"verdict": "AC", "passed": 10, "total": 10, "first_fail": null},
  "usage_total": {"prompt_tokens": 2333, "completion_tokens": 5375, "reasoning_tokens": 4833}
}
```

轨迹里没有 API Key，也没有 reward/holdout 测试内容（只有最终判分结果与首个失败的摘要）。

---

## 5. 运行

```bash
cd ~/cp-agent

# 离线单测（mock 后端，不联网）
~/venvs/cpagent/bin/python -m unittest tests.test_agent -v

# 真实调用（脚本会 source .env，但不会打印任何密钥）
bash scripts/run_agent_val.sh 5 valid            # 小样本
bash scripts/run_agent_val.sh 20 valid           # 目标量
bash scripts/run_agent_val.sh 20 dev --stress    # 开对拍
bash scripts/run_agent_val.sh 5 valid --thinking 0 --max-iter 2   # 关思考、少迭代
```

`run_one.py` 汇总里会打印：pass@1 与 **95% bootstrap 置信区间**、平均轮数、平均 token
（prompt/completion/reasoning）、总耗时、客户端累计用量与费用估算。

---

## 6. 已知限制

1. **`max_tokens` 与思考模式强耦合**：开启思考时 reasoning token 占大头（实测 4833/5375），
   预算不足会得到空回答；客户端会翻倍重试，但更省事的做法是关掉思考或调大上限。
2. **对拍质量取决于生成器**：模型写的生成器可能只产合法但极小的数据，覆盖不到边界。
3. **最小化是贪心删行**，不保证最小反例。
4. **单题延迟高**：开启思考时单次调用 8–40 s，5 题耗时约 30 分钟；批量评测建议关思考或并发。
5. **Agent 只看样例**，所以"样例通过但隐藏测试失败"是正常且必然存在的状态，评测必须用
   holdout，不能拿 run_samples 的 AC 当结论。
6. **基座模型预训练数据可能包含公开竞赛题**：绝对分数只能用于相对对比，不能当作真实泛化能力。