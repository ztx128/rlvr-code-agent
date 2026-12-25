# cp-agent

> 一个面向算法题的 **RLVR 风格**智能体工程：沙箱判题 → 强模型 Agent 评测 → 拒绝采样数据 → SFT/GRPO 训练 → 服务化部署。
>
> **项目定位（先读这一段）**：本项目**系统性验证了一条 RLVR 训练链路在资源受限条件下的能力边界**，**而非**提供一个生产可用的本地解题模型。生产级效果通过**强模型 API 路径**验证达成——800–1600 难度桶 **82.7%** 通过率（n=260）。
>
> 本地学生模型（1.5B，以及追加对比的 3B base）在 **8 GiB 显存 + 689 条数据 + 余额约 ¥18** 的条件下**始终停留在 5%（1/20）**，无法"稳做 800–1600"；负结果、排查过程与归因在 [docs/p6-full-report.md](docs/p6-full-report.md) 完整记录，不做美化。

[![Python](https://img.shields.io/badge/python-3.10-blue)]()
[![Tests](https://img.shields.io/badge/tests-120%20passing-brightgreen)]()
[![Cost](https://img.shields.io/badge/API%20cost-%C2%A531.88-informational)]()
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

---

## 1. 背景与动机

把大模型当"算法题选手"是很实际的场景，但真正做一个**可复现、可度量、端到端**的系统，需要同时解决四件事：

1. **判题必须可信**：模型生成的代码要在一个隔离沙箱里跑，多测试点、限时限内存，结果可复现。
2. **评测必须可信**：温度、重试、并发都会影响数字，需要配对统计与置信区间，而不是"跑一次看个准确率"。
3. **数据生产必须可信**：用强模型生成训练数据时，要过滤、去重、防泄漏（训练集与评测集零交集），并记录 sha256 与成本。
4. **训练必须有边界**：1.5B 学生模型能学到什么、学不到什么，要用实验回答，而不是假设。

本项目把这条链路完整走了一遍，并**在明确边界条件下诚实报告了结果**：评测链路可用且指标稳定；蒸馏训练链路在现有数据规模与模型规模下不可用。

---

## 2. 架构总览

```mermaid
flowchart TB
    subgraph DATA["数据管道 P2"]
        CF["Codeforces 题库<br/>1917 题"] --> CLEAN["清洗 / 去重 / 难度分桶"]
        CLEAN --> SPLIT["train / valid / dev / test<br/>id 零交集"]
        CLEAN --> BUCKET["buckets/grpo_800_1600.jsonl"]
    end

    subgraph JUDGE["沙箱判题 P1"]
        SB["Namespaces + seccomp + rlimit<br/>（无 Docker）"] --> BJ["batched judge<br/>多测试点 / 限时限内存"]
    end

    subgraph AGENT["Agent 评测 P3–P4"]
        STRONG["强模型<br/>deepseek-v4.1-flash"] --> G["LangGraph 工作流<br/>analyze→plan→code→reflect→stress"]
        G --> BJ
        BJ --> MET["采样 / 重试 / 并发执行"]
        MET --> STATS["配对统计<br/>bootstrap CI / McNemar"]
        CACHE["回放缓存<br/>逐字节复现"] --> MET
    end

    subgraph SFT["拒绝采样 + SFT P5–P6"]
        STRONG --> RS["拒绝采样<br/>reward_tests AC 过滤"]
        RS --> SFTD["689 条单轮样本<br/>sha256 固定"]
        SFTD --> LORA["LoRA SFT<br/>r=16 / r=64"]
        LORA --> EVAL6["5 种 SFT 配方评测<br/>dev 20 + 训练召回"]
        EVAL6 --> NEG["负结论 + 归因"]
    end

    subgraph GRPO["GRPO P6"]
        GRPO_P["base + LoRA<br/>组内相对优势"] --> BJ
        GRPO_P --> SPARSE["奖励稀疏分析<br/>采样温度对比"]
    end

    subgraph SERVE["服务化 P7"]
        VLLM["vLLM OpenAI API<br/>1.5B fp16"] --> API["FastAPI<br/>POST /solve (SSE)"]
        API --> SBS["沙箱服务<br/>并发上限"]
        API --> UI["单页前端<br/>实时逐轮过程"]
        API --> BENCH["QPS / P95 / TTFT 实测"]
    end

    BJ --> RS
    BUCKET --> GRPO_P
    SPLIT --> MET
    BENCH --> REPORT["README + docs/*.md"]
```

**分层说明**

| 层 | 目录 | 职责 |
|---|---|---|
| 数据 | `data/build.py`、`data/processed/` | 清洗、去重、分桶、切分（数据不入库） |
| 沙箱 | `sandbox/` | 无 Docker 的判题：namespace 隔离 + seccomp + rlimit + 批量判题 |
| Agent | `agent/` | LLM 客户端、prompt、单轮/多轮工作流、代码抽取、回放缓存 |
| 评测 | `eval/` | P4 评测、统计、P5 采样、P6 训练召回与 checkpoint 快筛、P7 压测 |
| 训练 | `train/` | LoRA SFT（含 epoch checkpoint / 断点续训）、最小化 GRPO |
| 服务 | `serve/` | FastAPI + SSE + 单页前端 + 有界并发沙箱服务 |
| 脚本 | `scripts/` | 一键启动、一键复现、密钥扫描 |

---

## 3. 快速开始

### 3.1 不需要 GPU 的部分（评审最省事）

```bash
git clone <repo> && cd cp-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 沙箱自检（无 GPU、无 API Key）
pytest -q tests/test_sandbox.py

# 评测框架的 mock 测试（无 GPU、无 API Key）
pytest -q tests/test_p4.py tests/test_p5.py tests/test_single_turn.py

# 一键跑全部离线检查
bash scripts/check_offline.sh
```

### 3.2 端到端演示（需要 8 GiB GPU）

```bash
# 1) 装 vLLM（独立 venv，避免污染训练环境）
bash scripts/install_vllm.sh

# 2) 一键启动 vLLM + FastAPI + 沙箱
bash scripts/start_all.sh

# 3) 打开浏览器
#    http://127.0.0.1:8000/    粘贴题面 → 实时看每轮 思路/代码/判题

# 4) 压测（QPS / P50 / P95 / TTFT）
python eval/p7_bench.py --n 10 --concurrency 1

# 关闭
bash scripts/start_all.sh --stop
```

### 3.3 复现评测与训练实验结果

```bash
# P4：Agent 评测（需要强模型 API Key，写入 .env）
python eval/p4.py --split dev --n 200

# P5：拒绝采样 + 数据完整性审计（需要 API Key，约 ¥32）
bash scripts/run_p5_full.sh
python eval/p5_acceptance.py

# P6：SFT + 训练召回 + checkpoint 快筛（纯本地 GPU）
bash scripts/run_sft.sh --epochs 3
python eval/p6_train_recall.py --n 20 --seed 7
python eval/screen_checkpoints.py --run-dir outputs/<run> --include-final
```

试一道**不在数据集里**的新题（强模型 + multi_turn 工作流，只用你给的样例判题）：

```bash
# 题目 JSON：{"statement": "...", "samples": [{"input": "1 2\n", "output": "3\n"}]}
python eval/solve_new.py --problem /tmp/my_problem.json --max-iter 3

# 免费预演（本地 vLLM，不花钱）
python eval/solve_new.py --problem /tmp/my_problem.json --backend vllm
```

输出：每轮的思路 / 代码 / 样例判题，外加真实 token 用量与按 `.env` 单价折算的费用；
完整轨迹写到 `runs/new_problem/*.json`。

---

## 4. 环境要求

| 项 | 要求 | 说明 |
|---|---|---|
| OS | WSL2 Ubuntu 22.04 | 沙箱依赖 Linux namespace，Windows 原生跑不了 |
| Python | **3.10**（仅测试过 3.10；3.9+ 理论可用但未验证） | |
| GPU | **8 GiB**（实测 RTX 4060 Laptop） | 1.5B fp16 推理 3.1 GiB；SFT 峰值 5.36 GiB |
| 容器 | **不需要 Docker** | 沙箱用 `unshare` + seccomp + rlimit；vLLM 独立 venv |
| 磁盘 | ~10 GiB | 模型权重 + 数据 + 输出 |
| 网络 | 需要 HuggingFace / PyPI | 国内可设 `HF_ENDPOINT=https://hf-mirror.com`、pip 用清华镜像 |

**为什么不用 Docker**：8 GiB 显存 + WSL2 环境下，Docker-in-WSL 的 GPU 透传与开销都不划算；而且判题只需要*用户态*隔离（网络/文件/进程/资源），namespace + seccomp + rlimit 已经足够，启动延迟从 ~300 ms 降到 ~5 ms。

---

## 5. 数据与评测方法（P2–P4）

### 5.1 数据

- 来源：Codeforces 1917 题，清洗后按难度分桶；
- 切分：train / valid / dev / test，**id 零交集**（脚本内断言）；
- 每题保存 `sample_tests`（题面样例）、`holdout_tests`（保留测试）、`reward_tests`（训练判分用，20 个）；
- 数据不进库（`data/processed/` 已 gitignore），入库的是**构建脚本 + 统计 + 清单**。

### 5.2 评测口径

| 概念 | 定义 |
|---|---|
| 判分 | 沙箱内跑 `holdout_tests`，全部通过 = AC |
| 主指标 | **pass@1**（单次提交通过率），多次重试的 Task2 单独报告 |
| 难度桶 | **统一按 800–1600 报告**（其他桶样本少、噪声大，不单独引用） |
| 置信区间 | bootstrap 95% CI（2000 次重采样） |
| 配对比较 | 同一批题上比较两个配置，用 McNemar 精确检验 + 配对 Δ 的 CI |
| 一致性 | 回放缓存保证同 prompt 同响应，用于验证串行/并发是否引入竞态 |

---

## 6. 完整实验结果

### 6.1 Agent 评测（P4）

| 实验 | 结果 |
|---|---|
| 串行 vs 并发一致性（两次运行） | **100% / 100% / 100%**（回放命中，证明无竞态） |
| 规模评测：800–1600 桶（n=260） | **82.7%**（215/260，95% CI 78.1–87.3） |
| dev 200 全量 | 84.5%（169/200，CI 79.0–89.5） |
| 消融：thinking 开/关（dev40 配对） | **+17.5pp**（7:0，p=0.0156） |
| 消融：max_tokens / reflect / stress | 各 −5pp，p=0.73（**无显著差异**） |
| 噪声地板（同配置重跑） | 77.5%（单次 40 题 CI 宽，只能检出 ≥15pp 效应） |
| 复现：test50 | **+16.0pp**（8:0，p=0.0078）；合计 15:0，p=6.1e-5 |

> 注：预训练污染无法完全排除，绝对数字只能作相对比较；thinking 的收益在两个独立样本上方向一致。

### 6.2 SFT 与 GRPO（P5–P6）：负结果

**数据**：689 条拒绝采样样本（97.6% 保留率，pass@1 98.9%），花费 ¥31.88，sha256 固定，与 dev/valid/test 零交集。

**5 种 SFT 配方**（dev 20 题上对比 base 的 1/20；下表 6 行中另 1 行为 base 对照）：

| # | 配方 | 训练量 | loss 末值 | A+B 自检 | 训练召回 | dev 20 |
|---|---|---|---:|---|---:|---:|
| 1 | 思路+代码，lr 1e-4 | 3 ep / 246 步 | 0.68 | AC | 0/4 | 1/20 |
| 2 | 思路+代码，lr 1e-4 | 10 ep / 821 步 | 0.149 | **WA** | 0–1/4 | 0/20 |
| 3 | 思路+代码，lr 4e-5 | 4 ep / 332 步 | ~0.30 | AC | 0–1/4 | 未做 |
| 4 | code-only，lr 1e-4 | 3 ep / 258 步 | ~0.26 | AC | 0–1/4 | 未做 |
| 5 | code-only，rank 64 | 4 ep / 341 步 | 0.145 | AC | **0/4** | 未做 |
| — | base 对照 | — | — | — | — | **1/20** |

**GRPO 最小验证**（直接对 base 做 RL，无 SFT 冷启动）：

| 项 | 结果 |
|---|---|
| 实现 | LoRA r=16 + 组内标准化优势，G=4，lr 1e-6，奖励 = `passed/total` |
| 训练 | 40 个样本 **reward 全 0**；额外探针 16 个样本也全 0 |
| 采样对比（30 题 × 4 采样 × 3 配置） | temp 0.9：**5.00%**；temp 0.2：**4.17%**；greedy：**0.00%** |
| 组内出现 ≥1 个 AC 的概率 | 16.7%（temp 0.9） |

**归因**（证据链见 [docs/p6-full-report.md](docs/p6-full-report.md)）：

1. **不是训练代码问题**：手写 CE 与 HF 内置 loss 完全一致（0.2240 vs 0.2240）；
2. **不是超参问题**：rank ×4、lr ÷2.5、去思路、10 epoch 全部无效；
3. **不是 rollout 参数问题**：温度对比证明 0.2/0.9 同量级，greedy 最差；
4. **是 base 能力 + 数据规模**：base 在 800–999 桶也只有 15%，单次采样成功率 ~5%，奖励太稀疏；
   689 条单解数据对 1.5B 学竞赛算法远不够（典型蒸馏需 1e4 量级）。

**P6 扩展：1600–2000 区间探测（本地 GPU，零 API 费用）**

SFT 训练集只覆盖到 1600（689 条中 1600 占 94 条，**>1600 为 0**）；train split 里 1700–1999 有 64 题
（`optional_other_rated.jsonl`），**均未进入 SFT**。同一口径（单轮 / `reward_tests` 20 个测试点 / `max_iter=3` / greedy / seed=7，
adapter = 3 epoch 的 r16）：

| 组 | 难度 | 池 / 抽样 | 通过 | 判决分布 | 最好单题 |
|---|---|---:|---:|---|---:|
| `sft1600`（训练集内，见过） | 1600 | 78 / 20 | **0/20** | WA 12、RE 7、TLE 1 | 1/20 测试点（3 题各过 1 个） |
| `other_rated`（未见，零样本） | 1700–1999 | 64 / 20 | **0/20** | WA 13、RE 6、TLE 1 | **0/20 测试点** |

即：模型在训练范围最上沿（1600、训练时见过）就已经 0/20，1700–1999 连一个测试点都拿不到。

### 6.3 3B vs 1.5B 天花板对比（P6 扩展）

参数翻倍能否抬升 dev-20 天花板？同一批 **dev 20（seed=3）**、同样 **`single_turn` + greedy + `max_iter=3`**、
`max_new_tokens=1024`、本地 HF 推理（离线），均为 **base 模型、不挂任何 adapter**：

| 模型（base） | 通过（dev 20） | 判决分布 | AC 题 | 平均轮数 | 墙钟 |
|---|---:|---|---|---:|---:|
| Qwen2.5-Coder-1.5B | **1/20 = 5.0%** | WA 13、RE 6、AC 1 | `codeforces_2_A` | 2.85 | 625.3 s |
| Qwen2.5-Coder-3B | **1/20 = 5.0%** | WA 14、RE 5、AC 1 | `codeforces_2_A`（同一道） | 2.9 | 980.2 s（≈1.57× 慢） |
| 参照：强模型（dev 200） | 169/200 = 84.5% | — | — | — | — |

逐题只有 6 题有差异（2 题 RE→WA、1 题 WA→RE、2 题部分分回落、1 题 RE→WA），**通过题完全相同，没有任何净提升**。

> **一句话结论**：**参数量翻倍未能抬升 dev-20 天花板——瓶颈不是单纯的模型容量不足**，而是"689 条单解数据 + 该级别 base 的算法能力"共同作用；3B 同样不值得用这批数据去 SFT。要"稳做 800–1600"（80% 量级）需要 7B/14B+ 基座与万级数据，超出当前 8 GiB 显存与余额约 ¥18 的条件；生产级效果由强模型 API 路径（82.7%）验证达成。

### 6.4 服务化（P7）

见 §8「实测数据」。

---

## 7. 工程亮点

### 7.1 完整的 RLVR 链路搭建能力

- **沙箱**：无 Docker 的用户态隔离（namespace + seccomp + rlimit），支持批量测试点、超时/超内存判定，单次判题 ~5 ms 启动；
- **数据管道**：拒绝采样 → 去重 → 泄漏检查（id 交集断言）→ sha256 清单 → 成本核算；
- **训练**：LoRA SFT（epoch checkpoint、断点续训、4-bit 尝试与放弃记录）、最小化 GRPO（组内优势、KL 监控、显存优化）；
- **评测**：回放缓存、配对统计、bootstrap CI、McNemar 检验。

### 7.2 严谨的问题排查能力（具体案例）

| 现象 | 根因 | 定位手段 | 结果 |
|---|---|---|---|
| SFT 训练 12.4 GiB / 39 s per step，远超 8 GiB | 模型 `device_map` 加载后又 `.to("cuda")`，**权重被复制** | 逐步二分：去掉 `.to()` 后显存 5.36 GiB、6.4 s/step | 修复 |
| loss 卡在 13.1 不降 | 手写 CE **少了一次 token shift** | 用 HF 内置 loss 交叉验证 | 修复后 1.07 |
| 4-bit QLoRA 反而 94 s/step | 本机 bitsandbytes 走慢路径 | 对比 fp16 与 4-bit 的 step 时间 | 放弃 4-bit |
| 训练 loss 降到 0.149，训练集却做不出题 | 学习到"思路"文风，未学到算法 | 原始 prompt 生成对比 + 训练召回测试 | 负结论 |
| GRPO 40 个样本 reward 全 0 | 奖励稀疏 vs 实现 bug？ | 采样对比实验（0.9/0.2/greedy）排除参数因素 | 归因 base 能力 |
| 单测在无网络环境挂起 | tokenizer 从 Hub 拉取 | 改 `local_files_only=True` + skip | 修复 |

### 7.3 诚实报告负结果

项目没有把 P6 包装成"成功案例"。README 与报告明确写出：**全部 SFT 配方失败、GRPO 无信号、3B 扩容无提升、瓶颈在 base 能力与数据规模**，并给出可复现的证据文件路径。负结果同样是工程能力的一部分——它说明团队知道**如何判断一条路走不通**，而不是无限调参。

### 7.4 完整证据链：从 SFT 失败到能力边界（按时间顺序）

> 口径说明：SFT 实际测了 **5 种配方**（§6.2 表格 6 行中另 1 行是 base 对照），另有 **1 组 GRPO 最小验证**，合称 6 组训练实验。

1. **SFT 5 种配方全部失败**：思路+代码（3ep / 10ep）、低 lr、code-only（r16 / r64）——dev 20 始终 0–1/20，从未超过 base 的 1/20（5%）；
2. **训练召回 0/4**：改测"见过的题"（seed=7 抽样、`max_iter=1` 快筛）仍为 0/4——不是泛化问题，是模型连训练样本都做不出来；
3. **loss 一致性验证**：手写 CE 与 HF 内置 loss 完全一致（0.2240 vs 0.2240，diff 0.0000）——排除"训练目标写错"；
4. **GRPO 零奖励**：直接对 base 做 RL（G=4、lr=1e-6、`passed/total` 奖励），40 个训练样本 + 16 个探针样本 reward 全 0，组内优势恒 0 → 无梯度；
5. **采样参数排除法**：30 题 × 4 采样 × 3 配置——temp 0.9 **5.00%**、temp 0.2 **4.17%**、greedy **0.00%**，同一量级 → 不是 rollout 参数问题；
6. **800–1600 区间负结果确认**：dev 20 为 1/20（5%）；800–999 桶 base 也只有 15%；训练集上 0/4；
7. **1600 边界 / 1700–1999 零样本探测**：`sft1600`（训练集内）**0/20**、`other_rated`（未见）**0/20**（0 个测试点通过）；
8. **3B 天花板对比**：同 dev 20、同协议，3B base **1/20 = 5.0%**（同一道 `2_A` 通过，逐题差异仅在判决类型，无净提升）；
9. **最终结论**：在 **8 GiB 显存 + 689 条单解数据**下，1.5B/3B 级别模型存在**明确的能力边界**；突破需要 **7B+ 基座 + 万级数据量**，超出当前预算/硬件条件；生产级效果由强模型 API 路径（**82.7%**）达成。

---

## 8. 实测数据（P7 服务化）

> 以下数字全部来自 `eval/p7_bench.py` 对运行中的服务实测，原始记录见 `runs/p7_bench*.json`。

**前端能力**（`serve/static/index.html`）：

- **双后端并存**：`本地 1.5B（免费，single_turn）` 与 `强模型 deepseek-v4.1-flash（付费，multi_turn 工作流）`；
  选强模型时页面显示 **预计 ¥0.01–0.1 / 上限约 ¥0.6** 的费用提示，并强制勾选「我知道这会花钱」才能提交，
  页头实时显示「本次会话已花费 ¥X.XXXX」；
- **样例输入两种方式**：简单模式直接粘贴题目页 Example 的 Input / Output 原文（无需转义换行），
  前端自动拼成后端需要的 `[{"input","output"}]`；高级模式保留原始 JSON，可放多组样例；
- **语言选择**：Python 3 / C++17，随请求以 `lang` 传给 `/solve`；**两条后端**（本地 single_turn
  与强模型 multi_turn）的 prompt、代码抽取、沙箱判题都会按所选语言执行（`agent/prompts/*.md`
  已参数化，Python 渲染结果与改造前逐字节一致）。

**实测两条路径**（同一道 A+B，`max_iter=1`）：

| 后端 | 事件 | 耗时 | 结果 | 费用 |
|---|---|---|---:|---:|
| 本地 1.5B | round_start / token×170 / code / judge / done | 3.1 s | RE | ¥0（本地推理） |
| 强模型 | analyze / plan / code / judge / done | 20.6 s | **AC** | **¥0.0201**（678 输入 + 2341 输出 token） |

> ⚠️ **C++ 是未验证路径**：学生模型只在 Python 上训练与评测（P5 拒绝采样仅 Python，
> P6 的失败分析也全基于 Python）。切到 C++ 时格式与正确率都会明显变差，属预期行为。
> 服务层支持 C++ 是为了验证"语言参数贯通"，不代表模型具备 C++ 能力。

<!-- P7_BENCH_START -->
**部署**：vLLM 0.8.5（OpenAI 兼容，端口 8001）+ FastAPI（端口 8000）+ 有界并发沙箱。
硬件：RTX 4060 Laptop **8 GiB**。启动到可用约 **25 s**，显存占用 **5212 MiB**。

| 模式 | 题数 | 并发 | 墙钟 | **QPS** | AC | P50 延迟 | P95 延迟 | **TTFT P50** | TTFT P95 |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| 串行 | 10 | 1 | 212.89 s | **0.047** | 1/10 | **21.8 s** | 29.8 s | **105.7 ms** | 454.1 ms |
| 并发 | 8 | 2 | 89.85 s | **0.089** | 1/8 | **24.3 s** | 30.0 s | **131.7 ms** | 545.1 ms |

解读：

- QPS 随并发近似线性提升（**1.9×**），瓶颈在单序列解码而不是服务层；
- 端到端延迟 ~22–24 s 是"最多 3 轮 × 每轮 500–700 token"的必然结果；**单轮 TTFT 仅 ~100 ms**，适合流式 UI；
- AC 1/10 与 P6 测得的 base ~5% 单次成功率一致——服务层没有引入额外损耗；
- 8 GiB 卡的绝对吞吐（~0.05–0.09 QPS）是硬件限制，vLLM 报告 4096 上下文下理论并发 16.28×。

原始记录：`runs/p7_bench_c1.json`、`runs/p7_bench_c2.json`；完整说明见 [docs/p7-report.md](docs/p7-report.md)。
<!-- P7_BENCH_END -->

---

## 9. 已知局限

1. **预训练污染**：Codeforces 题目广泛存在于预训练语料中，绝对数字只能作相对比较（P3 已记录）；
2. **holdout 口径偏宽**：每题 10–20 个测试点，弱解可能偶然通过，绝对分数偏乐观；
3. **样本量限制**：消融实验单次 40 题，只能检出 ≥15pp 的效应；噪声地板 77.5%；
4. **学生模型能力天花板**：1.5B 在 800–999 桶只有 15%、800–1600 只有 5%；1600 / 1700–1999 探测均 **0/20**；换 3B base 仍为 **1/20（5%）**——能力边界见 §7.4；
5. **数据规模**：689 条单解样本，远低于蒸馏所需量级（1e4+）；补数据受预算限制（余额 ¥18 vs 需 ¥56）；
6. **单轮 vs 多轮不可直接比较**：P4 的多轮 graph 结果与 P6 单轮结果口径不同，报告中已标注；
7. **沙箱不是强隔离**：namespace + seccomp 能挡住常见逃逸，但不是安全边界，不应跑不可信代码；
8. **GPU 限制**：8 GiB 显存下 vLLM 并发能力有限，压测数字仅代表该硬件；
9. **本地模型不可用于生产**：本仓库的 1.5B/3B 模型只是链路验证载体，**不能"稳做 800–1600"**；
   生产级解题效果请使用强模型 API 路径（82.7%），本地模型仅用于演示与边界刻画。

---

## 10. 复现步骤与详细报告

| 阶段 | 报告 | 内容 |
|---|---|---|
| P1 | [sandbox/README.md](sandbox/README.md) | 沙箱设计、syscall 过滤、无 Docker 方案 |
| P2 | [docs/dataset-stats.json](docs/dataset-stats.json) | 清洗、去重、分桶统计 |
| P3 | [docs/p3-report.md](docs/p3-report.md) | LLM 客户端、LangGraph 工作流、66 单测 |
| P4 | [docs/agent-eval-p4.md](docs/agent-eval-p4.md) | 并发一致性、规模评测、消融、复现 |
| P5 | [docs/p5-dataset.md](docs/p5-dataset.md) | 拒绝采样、成本、sha256、泄漏检查 |
| P6 | [docs/p6-full-report.md](docs/p6-full-report.md) | **完整调试记录（负结果）** |
| P7 | [docs/p7-report.md](docs/p7-report.md) | 部署、接口、压测、显存实测 |

测试：`pytest -q`（120 个用例，离线可跑）。

---

## 11. 目录结构

```
cp-agent/
├── agent/            # LLM 客户端、prompt、单轮/多轮工作流、回放缓存
├── sandbox/          # 无 Docker 判题沙箱 + 批量判题
├── data/             # 数据构建脚本（数据本身不入库）
├── eval/             # P4 评测、P5 采样、P6 快筛、P7 压测
├── train/            # LoRA SFT、GRPO 最小实现、训练配置
├── serve/            # FastAPI + SSE + 单页前端 + 沙箱服务
├── scripts/          # 一键启动 / 复现 / 密钥扫描
├── tests/            # 120 个离线测试
└── docs/             # 各阶段报告（含完整负结果）
```

---

## 12. License

本项目采用 **Apache License 2.0**，全文见 [LICENSE](LICENSE)。

选择理由：包含专利授权与专利报复条款，允许商用与修改，适合希望展示工程能力同时保留
后续商业可能的场景。备选方案（MIT / BSD-3 / AGPL）的对比记录在
[docs/license-options.md](docs/license-options.md)。