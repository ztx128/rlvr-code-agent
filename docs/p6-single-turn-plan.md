# P6 学生模型：单轮推理路径（方案，待确认）

> 目的：消除「训练是单轮、推理是多节点」的分布错位（P5 数据集风险 3）。
> 范围：**只改「用学生模型做推理/评测」的路径**，不动 P5 强模型拒绝采样的多节点 workflow。

## 1. 现状与问题

`agent/graph.py` 的 workflow 是 `analyze → plan → code → run_samples →(reflect)→ plan|code`，
一道题平均 2.05–2.43 轮、每轮 3–4 次模型调用。但 SFT 数据是单轮：

```
prompt     = 题面 + 样例 + 「先说明思路，再给代码」
completion = 思路：… + ```python code```
```

如果学生模型仍走多节点，会出现两个错位：

1. **分布错位**：训练时模型只见过「一次输出思路+代码」，推理时却被要求先只输出分析、再只输出计划；
2. **成本错位**：analyze/plan 两次额外调用（约占 token 的 40%），而训练数据里没有这两个任务。

## 2. 新路径（单轮）

```
statement + samples ─────────────► student model ──► 思路 + ```python code```
        ▲                                   │
        │                            sandbox 判 sample_tests
        │                                   │
   追加失败反馈 ◄── 非 AC 且 iter < max_iter ─┘
                   AC → END
```

- **第 1 次调用**：prompt 与训练时**逐字节一致**（同一个构造函数，见 §4）。
- **第 k 次重试**：prompt = 训练 prompt + `\n\n## 上一轮失败信息\n<verdict + 首个失败点摘要>`，
  只追加尾部，不改前半段；最多 `max_iter` 次。
- 不再有 analyze/plan 节点；「思路」由模型在同一次回答里给出，`extract_code` 从回答里取代码。

## 3. 实现方式（不破坏现有 graph）

| 文件 | 改动 |
|---|---|
| `agent/prompting.py` | **新增**：`single_turn_prompt(statement, samples, feedback=None)`，训练与推理共用同一函数（唯一真源） |
| `agent/single_turn.py` | **新增**：`run_single_turn(client, cfg, statement, samples)`，循环「调用 → 抽代码 → 判样例 → 失败追加反馈」，返回与 `run_agent` 相同形状的 `final`（含 `trace`、`code`、`iteration`、`stop_reason`） |
| `agent/run_one.py` | 增加 `--pipeline {graph,single_turn}`（默认 `graph`，学生模型评测用 `single_turn`） |
| `tests/test_single_turn.py` | **新增**：mock 后端覆盖首轮 AC、失败重试、达上限、以及「prompt 与训练构造逐字节一致」 |
| `docs/p6-single-turn.md` | 新增说明（本文件的定稿版） |
| **不改** | `agent/graph.py`、`agent/caching.py`、`eval/p5_sft.py`、SFT 数据、P4 的评测口径 |

复用现有件：`extract_code`、`tools.judge`、`tools.format_feedback`、`AgentConfig`、
`run_one.evaluate_one` 的判分逻辑、`runs/` 轨迹格式（每轮一个 `code` entry）。

## 4. 关键约束：prompt 只有一处定义

训练脚本与推理都必须调用 `agent/prompting.single_turn_prompt(...)`。
`train/sft.py` 生成 prompt、`agent/single_turn.py` 生成 prompt 时引用同一函数，
并有单测断言两者对同一道题输出**完全相同**。这是防漂移的唯一可靠办法。

## 5. 影响面与代价

| 维度 | 影响 |
|---|---|
| 推理调用次数 | 由 2–3 次/轮降到 1 次/轮（首轮 AC 时从 ~3 次降到 1 次） |
| token 成本 | 学生模型侧约降 40%（省掉 analyze/plan 的 prompt 与输出） |
| 评测可比性 | **与 P4 的 graph 口径不可直接比较**：P6 报告必须标注 `pipeline=single_turn` |
| 重试分布 | 训练数据没有「带失败反馈」的样本，重试时分布略偏；缓解：反馈只给 verdict+首个失败摘要，必要时后续补采样 |
| 现有资产 | P4/P5 的强模型结果、Bootstrap CI、判题器、轨迹格式全部不变 |

## 6. 已确认的配置

1. 重试上限 **3**（与 P4/P5 的 `max_iter` 一致）；
2. `--pipeline` 默认 **single_turn**，`multi_turn` 作为可选对比项保留（`agent/graph.py` 未改动）。

## 7. 实现与连通性检查（2026-12-19）

| 文件 | 作用 |
|---|---|
| `agent/prompting.py` | 单轮 prompt 的唯一真源；`tests/test_sft.py` 断言它逐字节复现 689 条训练 prompt |
| `agent/single_turn.py` | 单轮循环：调用 → 抽代码 → 沙盒判样例 → 失败把反馈追加到同一 prompt 后再试，最多 3 次 |
| `agent/hf_client.py` | 本地 HF 推理客户端（base + LoRA adapter，贪婪解码，无 API） |
| `agent/run_one.py` | `--pipeline {single_turn,multi_turn}`，默认 single_turn；`evaluate_one(..., pipeline=)` 供脚本调用，默认仍是 graph（P4/P5 复现不受影响） |
| `tests/test_single_turn.py` | 9 个用例：首次即 AC、重试、达到上限、无代码→CE、prompt 前缀不变、pipeline 分派 |

**连通性检查**（`python eval/smoke_sft.py --n 3`，dev seed=3，本地推理、零 API 成本）：

| 题 | rating | 结果 | 轮数 | 耗时 |
|---|---|---:|---:|---:|
| codeforces_1184_D1 | 1600 | WA 0/10 | 3 | 64.5 s |
| codeforces_818_A | 800 | WA 2/10 | 3 | 73.5 s |
| codeforces_1443_C | 1400 | WA 0/10 | 3 | 60.5 s |

base 模型（不挂 adapter）在同样 3 题上同样是 0/3（其中 818_A 为 0/10），说明**不是适配器或管线坏了**，
而是这 3 题本身对 1.5B 偏难。

**功能性自检**（`scripts` 临时脚本）：给一道 A+B 题，模型输出 `思路 + ```python code``` `，
代码被正确抽取，沙盒判 **AC 2/2**——训练格式、抽取、判题链路全部正常。

结论：管线可用，但 3 题**不足以判断模型强弱**。下一步建议先跑 20 题试点估算通过率，
再决定是否做 dev 200 题全量（按当前 ~60 s/题，200 题约 3.3 小时）。

## 8. 20 题配对试点（2026-12-19，dev seed=3）

固定种子从 dev 抽 20 题（题号见 `runs/p6_pilot_compare.json` 的 `ids`），同一批题分别跑
SFT 模型与 base 模型（不挂 adapter），单轮管线、贪婪解码、最多 3 次重试。

| 模型 | 通过 | pass@1 | 平均轮数 | 墙钟 | 每题 |
|---|---:|---:|---:|---:|---:|
| base | 1/20 | 5.0% | 2.85 | 625.3 s | 31.3 s |
| **SFT** | **1/20** | **5.0%** | 2.95 | 1141.7 s | 57.1 s |

配对检验（同一批题）：**Δ 0.0pp（95% CI −15 – +15），McNemar p=1.0**，
1 题 base 独有通过、1 题 SFT 独有通过。**没有测出任何提升。**

逐题差异值得注意：base 常返回"裸函数"（`def f(...):`，不读 stdin）→ RE；
SFT 稳定输出 `import sys` + 从 stdin 读入的完整脚本 → 失败多为 WA。
另外单独做了**格式对照**（同一道 800 分题）：
训练格式 → WA 1/10 且代码读 stdin；英文"只输出代码" → RE 0/10（裸函数）；
中文"写出解法" → RE 2/10（裸函数）。
说明 **SFT 确实教会了输出格式，但没教会算法**。

## 9. 训练集召回测试（2026-12-19，seed=7，20 题）

从**训练时实际用到的 657 条**里固定种子抽 20 题（题号见 `runs/p6_pilot_train_recall.json`），
用 `reward_tests` 判分（与建数据集时的口径一致）：

| 指标 | 值 |
|---|---|
| 训练集召回 | **0/20 = 0.0%** |
| 判决分布 | WA 16、TLE 2、CE 1、ERROR 1（判题器在该题 infra 失败） |
| 平均轮数 | 2.75 |
| 墙钟 | 1087.6 s（约 54 s/题） |
| 最好单题 | 3 题各 1/20 测试点 |

**判读：模型连训练集都做不出 → 不是泛化问题，是严重欠拟合。**
佐证：训练末段 loss 停在 0.68–0.69 且 cosine 已衰减到 0，说明它在 246 步时已经"停住"，
需要的是**更多步数 + 更长的高 lr 区间**，而不是调 prompt 或换数据格式。

## 10. 10 epoch 重训（2026-12-19）——加步数后反而变差

训练：657 条 × 10 epoch = 821 步，82 分钟，峰值 5.36 GiB，checkpoint 存 ep2/4/6/8。

| epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| loss | .991 | .783 | .660 | .540 | .430 | .333 | .257 | .200 | .165 | .149 |

loss 单调下降、第 10 轮仍在降（斜率变小），但**指标全面退化**：

| 评测 | base | ep3 | **ep10** |
|---|---:|---:|---:|
| dev 20 题（seed=3） | 1/20 | 1/20 | **0/20** |
| 训练集召回 20 题（seed=7） | — | 0/20 | **0/20** |
| 平凡 A+B 自检 | — | **AC 2/2** | **WA 1/2** |

**决定性证据**：用训练集第 1 条的原始 prompt 生成，模型输出的开头与目标一致（`思路：1. `），
随后立刻发散成另一套（错误的）解法；A+B 题上甚至写出"去重后累加"这种与题意无关的思路。
即：**模型学到了"思路"的文风，没有学到"解题"，并且把基础的读题/写代码能力盖掉了**。
dev 判决分布也从 WA 为主变成 RE 6 题（代码更常崩）。

## 11. checkpoint 快筛 + 完整评测（2026-12-19，方案 A′）

快筛口径：每次只生成 1 次（`max_iter=1`）、贪婪解码；训练召回探针用 seed=7 抽样里的前 4 题。

| checkpoint | A+B 自检 | 训练召回（4 题，首答） |
|---|---|---|
| ep2 | AC 2/2 | 0/4（80 个测试点全挂） |
| ep4 | AC 2/2 | 0/4 |
| ep6 | AC 2/2 | 1/4（最好一题 4/20 测试点） |
| ep8 | AC 2/2 | 1/4（最好一题 2/20） |
| ep10（对照） | **WA 1/2** | 0/4 |

完整 dev 20 题（3 次重试，seed=3）：

| 模型 | 通过 | Δ vs base | 配对 |
|---|---:|---|---|
| base | 1/20 | — | — |
| ep3 | 1/20 | 0pp | — |
| ep6 | **0/20** | −5pp（CI −15–0） | base 独有 1，SFT 独有 0，p=1.0 |
| ep8 | **0/20** | −5pp（CI −15–0） | 同上 |
| ep10 | 0/20 | −5pp | — |

判读：**没有任何 checkpoint 优于 base**；能力随 epoch 单调退化（ep3 1/20 → ep6/8/10 0/20），
而 A+B 直到 ep10 才崩。快筛与完整评测结论一致——问题不是"停在哪一步"，而是这条配方本身。

按预定的判据（所有 checkpoint 都重复"loss 降、能力不涨"），**直接切到低 lr 配置**
（`train/configs/sft_lora_lowlr.yaml`：lr 4e-5、4 epoch、warmup 5%），而不是继续在中段找折中。

B′ 的数据集已备好但未训练：`data/processed/sft/sft_code_only.jsonl`（689 条，completion 只有
```python 代码块```），用 `eval/build_sft_code_only.py` 生成，训练时用
`python train/sft.py --data data/processed/sft/sft_code_only.jsonl --skip-contract --epochs 3`。

## 12. 低 lr 重训（4e-5 / 4 epoch）与 B′（code-only）

| 配置 | 训练 | A+B 快筛 | 训练召回快筛（4 题首答） | 结论 |
|---|---|---|---|---|
| 思路+代码，lr 1e-4，ep2/4/6/8 | 821 步 | AC | 0–1/4（无一题 AC） | 淘汰 |
| 思路+代码，lr 1e-4，ep10 | 821 步 | **WA 1/2** | 0/4 | 淘汰 |
| 思路+代码，lr 4e-5，4 epoch | 332 步 | AC | final 1/4、ep2 0/4 | 按规则 1 淘汰，未做完整 dev |
| **代码-only（B′），lr 1e-4，3 epoch** | 258 步 | AC | final 1/4、ep1/ep2 0/4 | 按规则淘汰 |

B′ 训练本身很省：682 条、258 步、峰值 4.72 GiB，单题推理也快（5–9 s，对比"思路"版的 60–90 s）。

**训练目标正确性验证**（关键）：对一条训练样本，用 HF 内置 loss 与我们的手写 CE 对比：

```
prompt_tokens=879 answer_tokens=211
built_in_loss=0.2240  manual_loss=0.2240  diff=0.0000  -> MATCH
```

即 loss 实现与官方完全一致，没有错位。同一样本 CE=0.224（困惑度≈1.25，token 准确率约 80%），
说明模型**连训练样本都还没拟合**——它不是"学会了但不会用"，而是"没学会"。

## 13. 决策点（按预定决策树走到 C′）

规则：快筛召回 0/4 → 直接转 B′；B′ 仍不行 → 判断问题在 657 条数据本身 → 考虑 C′（扩数据）。

当前事实：三条配方（思路 1e-4、思路 4e-5、code-only 1e-4）快筛召回都是 0/4（最好只有单题
沾到 1–4 个测试点），A+B 全部仍 AC。按树应进入 C′。

**但 C′ 被预算卡住**：P5 已花 ¥31.88，账户余额约 ¥18；把剩余 1228 题（1917−689）补齐约需
1228 × ¥0.046 ≈ **¥56**，超出余额三倍。因此 C′ 目前不可执行，除非降规模（例如只补 300 题 ≈ ¥14，
对 1.5B 的边际收益也存疑）。

原结论（继续加 epoch 没有意义）**已被数据修正**：

结论：这条配方（思路+代码、657 条、10 epoch）已经**过拟合到表面格式并发生灾难性遗忘**，
继续加 epoch 没有意义。下一步候选：
1. **回看 checkpoint**：ep2/ep4/ep6/ep8 已存，用同一批 dev 20 题选最佳点（每个 20 分钟）；
2. **改格式**：只训代码（丢 `思路`），把容量让给算法；3 epoch 即可（约 25 分钟）；
3. 改数据规模/模型规模（成本最高）。

判读：两者都贴近下限，20 题样本只能排除"大幅提升"；当前训练量（246 步 / 657 条 / 3 epoch）
远不足以让 1.5B 在 800–1600 上可用。下一步候选（按性价比）：
1. **先查训练集召回**：拿 20 道**训练集内**的题跑同一管线，看模型是否连见过都做不出；
2. 训练加长（10–15 epoch，约 1.5–2.5 h）后重跑同一批 20 题配对试点；
3. 数据扩容（P5 只覆盖 689/1917 题），或降 bucket 先做 800–999。