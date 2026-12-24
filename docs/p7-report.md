# P7 报告：vLLM + FastAPI + 沙箱服务 + 单页前端

> 日期：2026-12-20。硬件：WSL2 Ubuntu 22.04 / RTX 4060 Laptop **8 GiB** / 驱动 617.42。
> 本文数字全部来自实际运行（`runs/p7_bench*.json`、`runs/vllm.log`、`runs/api.log`）。

---

## 1. 目标与范围

P6 的结论是负结果（1.5B 学生模型不可用），因此 P7 **只部署 base 模型**，不挂任何 LoRA adapter；
推理路径固定为 `agent/single_turn.py`（与训练 prompt 逐字节一致的单轮管线），不启用 multi_turn graph。

交付物：

| 组件 | 文件 | 说明 |
|---|---|---|
| vLLM 服务 | `scripts/start_vllm.sh` | OpenAI 兼容接口，8 GiB 显存调优 |
| FastAPI | `serve/app.py` | `POST /solve` SSE 流式、`/health`、`/judge`、单页 UI |
| 沙箱服务 | `serve/sandbox_service.py` | 进程内线程池 + 并发上限，不依赖 Docker |
| 前端 | `serve/static/index.html` | 粘贴题面 → 实时看每轮 思路/代码/判题 |
| 一键启动 | `scripts/start_all.sh` | vLLM + API，健康检查后打印 URL |
| 压测 | `eval/p7_bench.py` | QPS / P50 / P95 / TTFT |
| 自检 | `scripts/check_vllm.py`、`scripts/check_solve.py` | 部署验收 |

---

## 2. vLLM 部署

### 2.1 版本与兼容性（踩坑记录）

| 项 | 值 |
|---|---|
| vLLM | **0.8.5**（pip 直连 PyPI 解析极慢 → 改用清华镜像 + 固定版本） |
| torch | 2.6.0+cu124（vLLM wheel 自带） |
| transformers | **4.51.3**（默认装的 5.20.2 与 vLLM 0.8.5 不兼容：`Qwen2Tokenizer has no attribute all_special_tokens_extended`） |
| 环境隔离 | 独立 venv `~/venvs/vllm`，不污染训练环境（torch 2.14/cu130） |

### 2.2 启动参数与理由

```bash
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --served-model-name Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --host 127.0.0.1 --port 8001 \
  --gpu-memory-utilization 0.62 \    # 8 GiB 卡：权重 2.89 + KV 1.78 + 余量
  --max-model-len 4096 \             # 单轮 prompt p90 ≈1.4k + 回答 ~0.5k + 重试反馈
  --max-num-seqs 8 \                 # 批大小上限，保证 API 层响应
  --dtype float16 \
  --disable-log-requests
```

**启动实测**（`runs/vllm.log`）：

| 指标 | 值 |
|---|---|
| 模型加载 | **2.74 s**（权重 2.89 GiB，命中本地 HF 缓存） |
| 引擎初始化（profile + KV cache + warmup） | **19.38 s** |
| CUDA graph 捕获 | 4 s（0.05 GiB） |
| 总启动耗时（到 `/v1/models` 可用） | **约 25 s** |
| GPU 显存占用（`nvidia-smi`） | **5212 MiB / 8188 MiB** |
| KV cache | 1.78 GiB（4167 blocks，4096 上下文下最大并发 **16.28x**） |

> 注意：vLLM 的 HTTP 端口在引擎 warmup 完成前就已经 listen，但连接会被拒绝 ——
> `start_vllm.sh` 因此用 `/v1/models` 轮询而不是只看端口。

### 2.3 连通性自检

```
$ python scripts/check_vllm.py
OK   /models -> ['Qwen/Qwen2.5-Coder-1.5B-Instruct']
OK   completion 2455ms usage={'prompt_tokens': 43, 'completion_tokens': 2} text='2'
OK   stream ttft=40ms total=56ms usage={'prompt_tokens': 43, 'completion_tokens': 2} text='2'
```

（首个 completion 2455 ms 含冷启动；流式 TTFT 40 ms 为短回答的真实值。）

---

## 3. 服务接口

### 3.1 `POST /solve`（SSE）

请求：

```json
{
  "statement": "输入两个整数 a 和 b（同一行或分行均可），输出它们的和。",
  "samples": [{"input": "1 2\n", "output": "3\n"}],
  "lang": "python",
  "max_iter": 3
}
```

`lang` 支持 `python`（默认）与 `cpp`：它会同时影响 **prompt 中的语言要求**（`agent/prompting.py`
的 `INSTRUCTIONS`）、**代码块抽取**（```python vs ```cpp）与**沙箱判题语言**（Python 3 / C++17）。

响应为 `text/event-stream`，事件序列：

| 事件 | 字段 | 含义 |
|---|---|---|
| `round_start` | `round`, `max_iter` | 新的一轮开始 |
| `token` | `round`, `text` | 模型流式输出（用于前端打字机效果 + TTFT） |
| `code` | `round`, `code`, `finish_reason`, `latency_ms`, `completion_tokens` | 本轮抽取到的代码 |
| `judge` | `round`, `verdict`, `passed`, `total` | 沙箱判题结果 |
| `done` | `verdict`, `rounds`, `code`, `wall_ms` | 最终结果 |
| `error` | `message` | 服务端异常 |

实现要点：推理跑在后台线程（`single_turn.run_single_turn` 是同步函数），事件经
`asyncio.Queue` + `call_soon_threadsafe` 送回事件循环，**不复制任何推理逻辑**——
`run_single_turn` 新增的 `on_event` 回调是唯一入口。

### 3.2 其它端点

- `GET /health`：vLLM 连通性 + 沙箱统计（判题数、AC 数、并发、平均耗时）；
- `POST /judge`：单独调用沙箱（便于外部工具复用）；
- `GET /api/config`：模型/管线/并发配置；
- `GET /`：单页前端。

---

## 4. 沙箱服务（无 Docker）

`serve/sandbox_service.py` 把 `sandbox/batched.py` 包成有界并发服务：

| 机制 | 值/说明 |
|---|---|
| 执行模型 | `ThreadPoolExecutor(max_workers=4)` |
| 并发上限 | 4 个在飞；额外最多排队 16，超出直接 **429**（不无限排队） |
| 超时/内存 | 每测试点 2 s / 256 MB（可经请求覆盖） |
| 统计 | `judged` / `ac` / `rejected` / `avg_ms` / `max_inflight` |
| 隔离 | 每个测试跑在独立子进程 + namespace/seccomp/rlimit（见 `sandbox/README.md`） |

压测期间 `/health` 的沙箱统计：判题 **32 次**，平均 **73.5 ms/题**，`max_inflight=1`（串行压测下）。

---

## 5. 压测结果（实测）

命令：`python eval/p7_bench.py --n N --concurrency C`
（题目从 dev 集固定种子抽取，走完整 `/solve` 流程：最多 3 轮生成 + 判题）

| 模式 | N | 并发 | 墙钟 | **QPS** | AC | P50 延迟 | P95 延迟 | **TTFT P50** | TTFT P95 |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| 串行 | 10 | 1 | 212.89 s | **0.047** | 1/10 | **21.8 s** | 29.8 s | **105.7 ms** | 454.1 ms |
| 并发 | 8 | 2 | 89.85 s | **0.089** | 1/8 | **24.3 s** | 30.0 s | **131.7 ms** | 545.1 ms |

解读：

1. **QPS 随并发近似线性提升（1.9×）**，说明瓶颈在单序列解码而非服务层；
2. **端到端延迟 ~22–24 s**，因为每题最多 3 轮、每轮平均 ~500–700 token（单轮 TTFT 只有 ~100 ms，
   时间几乎全花在逐 token 解码上）；
3. AC 1/10 与 1/8，和 P6 测得的 base 在 800–1600 上 ~5% 的单次成功率一致；
4. TTFT 与题目难度无关（首个 token 在 ~100 ms 内返回），适合做流式 UI。

> 8 GiB 笔记本卡的绝对吞吐很低（~0.05–0.09 QPS），这是硬件限制不是实现问题：
> vLLM 报告 4096 上下文下理论并发 16.28x，但总解码带宽被单卡限制。

---

## 6. 前端

`serve/static/index.html`（零依赖单文件）：

- 左栏：题面 textarea；**样例两种输入方式**——简单模式（粘贴 Example 的 Input / Output 原文，
  换行与空格原样保留，前端拼成 JSON）、高级模式（原始 JSON，可放多组样例）；
- **语言选择**：Python 3 / C++17（选 C++ 时页面显式提示"模型只在 Python 上训练过"）；
- 右栏：每轮一个卡片，实时 token 流、抽取到的代码、判题徽章（AC/WA/RE/TLE/CE）；
- 顶栏：vLLM 健康状态（15 s 轮询）；
- 状态行：总耗时 / 轮数 / 最终判定 / TTFT。

**语言路径实测**（同一道 A+B，`max_iter=1`）：

| `lang` | 模型输出 | 判题 |
|---|---|---|
| `python` | `# 读取用户输入的两个整数 / a = int(input())` | RE（因为两次 `input()` 读一行两个数） |
| `cpp` | `#include <iostream>` | **AC 1/1** |

注意：`cpp` 的 AC 只说明"语言参数贯通、沙箱支持 C++17"，不说明模型具备 C++ 能力——
学生模型**只在 Python 上训练与评测**（P5 拒绝采样仅 Python，P6 失败分析也全基于 Python），
C++ 表现差属预期，不需要当成 bug 修。

SSE 解析用 `fetch` + `ReadableStream` 手写（不引入第三方库）。

### 6a. 前端渲染细节（2026-12-24）

- **思路 / plan / 反思** 改为渲染后的 Markdown：页面从 cdnjs 引入 `marked@12.0.2` +
  `DOMPurify@3.2.4`（模型输出先 sanitize 再插入 DOM；CDN 不可达时回退为转义纯文本）。
  列表、行内代码（等宽 + 浅色底）、加粗、围栏代码块、表格等正常显示，不再出现裸 `1.` / 反引号。
- **代码块复制按钮**：每轮代码块右上角「复制」，写入剪贴板后按钮变「已复制」2 秒再恢复；
  支持 `navigator.clipboard` 与 `execCommand` 双路径（非安全上下文可用）。
- **轮数上限** 从 3 扩到 5（后端 `max_iter` 校验本就是 `1..5`，无需改动）；费用提示里的
  "最坏上限"随所选轮数动态计算（N 轮 × ¥0.2：3 轮 ¥0.6、5 轮 ¥1.0）。
- 浏览器验证（无头 Edge + playwright-core，路由拦截伪造 SSE 事件，不花钱）：20 项断言全过，
  覆盖 4/5 轮选项、强模型二次确认、Markdown 结构（`<ol><li>` / `<code>` / `<pre><code>` / `<strong>`）、
  剪贴板内容、2 秒后按钮恢复、本地路径真实请求与费用累计。

---

## 6b. 双后端：本地 1.5B + 强模型（付费）

`/solve` 的 `model` 字段选择后端，前端下拉框对应两个选项：

| `model` | 后端 | 工作流 | 费用 |
|---|---|---|---|
| `local`（默认） | Qwen2.5-Coder-1.5B @ vLLM | `single_turn.py` | 免费（本地 GPU） |
| `strong` | deepseek-v4.1-flash @ API（`.env`） | `agent/graph.py` 的 **multi_turn** | 按 token 计费（¥2/M 入、¥8/M 出） |

**强模型分支的实现**：`serve/app.py` 直接调用 `agent/graph.py:run_agent`，没有复制工作流逻辑；
唯一新增的是 `run_agent(..., on_event=)` 回调（`graph.py` 每个节点结束后 emit 一个 dict，
默认 `None` 时行为与 P4 完全一致，已由 `tests/test_p7_serve.py` 覆盖）。

**事件映射**（前端按同一套卡片渲染）：

| 事件 | 来源节点 | 前端表现 |
|---|---|---|
| `analyze` | analyze | 第 1 轮「分析完成」 |
| `plan` | plan | 追加「思路 / plan」文本 |
| `code` | code | 代码块 |
| `judge` | run_samples | AC/WA/RE 徽章 + 通过数 |
| `reflect` | reflect | 追加「反思 / fix」文本 |
| `done` | 汇总 | 最终判定 + 轮数 + token + 费用 |

**费用核算**：每个强模型请求使用独立的 `OpenAICompatClient`（构造无网络 IO），
请求结束后用 `client.summary()` 的 token 数 × `.env` 单价计算；服务端累计值在 `/health.cost_totals`，
页面右上角另有「本次会话已花费」的前端累计。

**二次确认**：选中强模型时显示费用提示（预计 ¥0.01–0.1，上限约 ¥0.6），
必须勾选「我知道这会花钱」才启用提交按钮；未配置 API Key 时该选项直接置灰。

**实测**（同一道 A+B，`max_iter=1`）：

| 后端 | 事件序列 | 耗时 | 结果 | 费用 |
|---|---|---|---:|---:|
| local | round_start / token×170 / code / judge / done | 3.1 s | RE | ¥0 |
| strong | analyze / plan / code / judge / done | 20.6 s | **AC** | **¥0.0201**（678+2341 tokens） |

---

## 7. 已知问题

1. **首次请求慢**：vLLM 冷启动后的第一个 completion 约 2.5 s（warmup 已覆盖大部分，但仍有一次额外开销）；
2. **端口预热窗口**：vLLM listen 早于引擎 ready，客户端需轮询 `/v1/models`（脚本已处理）；
3. **代理干扰**：环境里 `http_proxy` 指向本地代理，访问 `127.0.0.1` 时需 `trust_env=False`
   （`agent/vllm_client.py`、`eval/p7_bench.py`、自检脚本都已处理）；
4. **测试题质量**：base 模型对"同一行输入"这类细节不敏感（A+B 样例曾因 `input()` 两次而 RE），
   属于模型能力问题，不是管线问题；
5. **GPU 只有 8 GiB**：`gpu_memory_utilization=0.62` 是经验值，换卡需重调。

---

## 7b. 修复记录：multi_turn 路径的 C++ 语言未透传

**现象**：网页选 C++17 后，强模型 multi_turn 仍输出 Python 代码（`for _ in range(n)`、
`sys.stdout.write`），判题必然 CE。

**根因**：`lang` 只传到了 `extract_code()` 与 `tools.judge()`，而 `agent/prompts/{plan,code,reflect,stress}.md`
是**硬编码 Python 的静态模板**（"Python 3 解法"、` ```python `、`sys.stdin`）。单轮路径的
`agent/prompting.py` 早已语言化，所以本地 1.5B 的 C++ 正常；multi_turn 从未验证过 C++。

**修复**：模板改为 `string.Template` 占位符（`$lang` / `$fence` / `$io_hint` / `$lib_hint` /
`$lang_note`），`agent/graph.py` 新增 `LANG_PROFILES` 与 `lang_profile()`，各节点用 `**profile`
渲染。**Python 的渲染结果与修改前逐字节一致**（回归测试 `tests/test_p7_serve.py::TestMultiTurnLanguage`
断言 C++ 提示词含 `C++17`/```` ```cpp ```` 且不含 `sys.stdin`，Python 提示词保持不变）。

**验证**（本地 vLLM，免费，`--lang cpp`，`max_iter=1`）：
模型输出 `#include <iostream> ...`，沙箱编译通过并 **AC 2/2**。

> 注意：这修复的是"指令未透传"的工程 bug，**不代表 1.5B 具备 C++ 能力**——模型只在 Python 上
> 训练过，C++ 表现仍属未验证路径（UI/README 已声明）。

---

## 8. 复现

```bash
# 1) vLLM（独立 venv）
bash scripts/install_vllm.sh                  # 若已装可跳过
bash scripts/start_vllm.sh --daemon           # 端口 8001
python scripts/check_vllm.py                  # 验收

# 2) API + UI
bash scripts/start_all.sh                     # http://127.0.0.1:8000/
python scripts/check_solve.py                 # SSE 全链路验收

# 3) 压测
python eval/p7_bench.py --n 10 --concurrency 1 --tag c1
python eval/p7_bench.py --n 8  --concurrency 2 --tag c2

# 4) 关闭
bash scripts/start_all.sh --stop
```