# P5 SFT 数据集（拒绝采样产出）

> 生成方式：强模型 `deepseek-v4.1-flash`（thinking 开、`max_tokens=8192`）对 `grpo_800_1600` 池
> 逐题跑一次 Agent 轨迹（N=1），用**每题 20 个 `reward_tests`** 判分，只保留 AC 且未截断的样本。
> 审计脚本 `eval/p5_acceptance.py`，审计结果 `docs/p5-acceptance.json`。

## 1. 数量与花费

| 项 | 值 |
|---|---|
| 采样题数（attempted） | **706** |
| 判分成功（scored） | 704 |
| **保留（kept）** | **689** |
| pass@1（reward_tests） | 696/704 = **98.9%**（95% CI 98.0–99.6） |
| 丢弃 | truncated 7、not_ac_re 3、not_ac_wa 3、not_ac_ce 2、error 2（网络超时） |
| 真实花费 | **¥31.88**（2 元/百万输入、8 元/百万输出） |

## 2. 文件

| 文件 | 行数 | 用途 |
|---|---:|---|
| `data/processed/sft/sft_single_turn.jsonl` | **689** | **训练用**：单轮 `题面+样例 → 思路+代码` |
| `data/processed/sft/sft_800_1600.jsonl` | 689 | 原始形态：代码节点原始 prompt（含强模型 plan）+ 模型原始回答（留档/对照） |

两个文件都不入库（`data/processed/` 已 gitignore），但可由
`python3 eval/p5_acceptance.py` 从 `runs/p5/results.jsonl` + `runs/p5/traces/` 完整重建。

### 字段

```json
{
  "id": "codeforces_1004_C_53e91360",
  "rating": 1400,
  "rating_bucket": "800-1600",
  "prompt": "<题面>\n\n## 样例\n[样例 1]...\n\n## 要求\n先用一两句话说明思路，再给出完整、可直接运行的 Python 3 代码块（从 stdin 读入，向 stdout 输出）。",
  "completion": "思路：<最后一次成功的 plan 节点文本>\n\n```python\n<final_code>\n```",
  "code": "<final_code 原文，便于评测时单独取用>",
  "source": "p5_rejection_sampling",
  "judged_on": "reward_tests"
}
```

## 3. 单轮化怎么来的（与“整条多轮轨迹”的区别）

多轮轨迹里有 analyze / plan / code / run_samples / reflect 五种节点，训练不能直接吃这种格式
（推理时学生不会自己跑沙盒）。提取规则：

1. **prompt**：只用 `题面 + 公开样例`，重渲一次，不包含强模型的 plan、不包含判题反馈；
2. **completion**：`最后一次成功的 code 节点所对应的 plan` + 该次 `final_code`；
   - plan 取轨迹里 final_code 之前**最后一个 plan 节点的 `response`**（`reflect→rethink` 会重新规划，
     取最后一次才和最终代码对应）；
   - 若最后一轮是 `reflect→fix`（没有再跑 plan），沿用它前面那次 plan —— 此时“思路”与代码
     可能存在极小偏差（见 §6 风险 4）；
   - 只包含 content，**不含 reasoning_content**（思维链 750k+ token 全部丢弃）。
3. 丢弃 `run_samples` / `reflect` 的中间输出与判题反馈，避免把沙盒结论泄漏成“提示”。

## 4. 完整性审计（`docs/p5-acceptance.json`）

| 检查 | 结果 |
|---|---|
| 保留样本是否都由 `reward_tests` 判为 AC | ✅ 0 例外（`not_reward_judged=0`、`not_ac=0`） |
| 是否混入 truncated 样本 | ✅ 0（`truncated` 字段在前 7 条已被丢弃，文件里搜不到） |
| 是否泄漏 reasoning_content | ✅ 0（文件里不存在 `reasoning` 字段，且思维链片段未出现在 completion/code 中） |
| 题面/样例/代码是否齐全 | ✅ 689/689 有非空 `code` |
| id 是否重复 | ✅ 689 个唯一 id |
| 轨迹是否缺失 | ✅ 0（`missing_trace=0`） |

## 5. 清洗与长度统计

| 阶段 | 数量 |
|---|---|
| 原始轨迹 | 706 |
| − error（网络超时） | −2 |
| − truncated | −7 |
| − 非 AC（CE/RE/WA） | −8 |
| **最终可用** | **689** |

长度（`n=689`，单轮形态）：

| 指标 | 均值 | 中位 | p90 | 最大 |
|---|---:|---:|---:|---:|
| prompt 字符数 | 1830.7 | 1737 | 2696 | 5209 |
| completion 字符数 | 1017.0 | 934 | 1512 | 4345 |

API 侧实测量（每题，含思维链，仅用于成本核算）：

| 指标 | 均值 | 中位 | p90 | 最大 |
|---|---:|---:|---:|---:|
| prompt token（代码节点完整 prompt） | 2203.2 | 2125 | 2975 | 6606 |
| completion token（含 reasoning） | 5093.7 | 3354.5 | 9805 | 82633 |
| completion token（**去掉 reasoning 后**） | **526.4** | 504 | 713 | 1494 |

> 单轮 prompt/completion 的精确 token 数要用 Qwen 分词器才能算，等写 `train/sft.py` 时用
> 真实 tokenizer 统计一次再定 `max_seq_len`（按字符数粗看，单轮样本都 < 2k token）。

## 6. 难度覆盖

| rating 区间 | 池内占比 | 采样数 | 保留 | 保留率 |
|---|---:|---:|---:|---:|
| 800–999 | 22.0% | 147 | 147 | **100.0%** |
| 1000–1199 | 18.8% | 125 | 123 | 98.4% |
| 1200–1399 | 21.0% | 168 | 163 | 97.0% |
| 1400–1600 | 38.1% | 266 | 256 | 96.2% |

采样分布与池内分布基本一致（最大偏差 2.8pp），**没有集中在某个窄区间**；
保留率随难度单调下降（100% → 96.2%），符合预期。

## 7. 最终使用方式（已锁定）

清单文件：`docs/sft-manifest.json`（含 sha256 与交集断言），由
`python3 eval/sft_manifest.py` 重新生成。

| 用途 | 文件 | 数量 | 规则 |
|---|---|---:|---|
| **训练** | `data/processed/sft/sft_single_turn.jsonl` | **689** | 全量使用，**不切分** |
| 评测（正式） | `data/processed/test.clean.jsonl` | 130 | 只在最终报告用一次 |
| 评测（选参） | `data/processed/buckets/dev_heldout.jsonl` | 200 | 唯一的超参选择集 |
| 快速检查 | `data/processed/valid.clean.jsonl` | 85 | 训练中途抽查，不进报告 |

已核验：三个评测集与训练集的 **id 交集均为 0**。

四条硬规则（写进 `train/sft.py` 的断言里）：

1. 689 条**全部**进训练，一个 epoch 内不切分、不做 train/val 二次划分；
2. 超参数只允许在 `dev` 上选；`test` 全过程只在最后评一次；
3. `valid` 只用于「训练没崩」的冒烟检查，不作为选参依据；
4. 训练脚本启动时必须断言 `eval_ids ∩ train_ids == ∅`，并校验文件 sha256
   （清单里是 `0624607718a94068…`），防止误把 SFT 文件切分或替换。

加载契约（训练脚本按此实现即可）：

```python
import json, hashlib

rows = [json.loads(l) for l in open("data/processed/sft/sft_single_turn.jsonl", encoding="utf-8")]
# 689 条，字段：id / rating / rating_bucket / prompt / completion / code / source / judged_on
train = rows                      # 不做 split
# 评测侧
eval_ids = {r["id"] for r in load_records("dev")} | {r["id"] for r in load_records("test")}
assert not (eval_ids & {r["id"] for r in train}), "leak: SFT id appears in an eval set"
```

与 P6 的关系：SFT 后学生模型在 `dev`/`test` 上评测，与 P3/P4 的强模型基线同口径对比。

## 8. 已知风险

1. **预训练污染**：题目来自公开竞赛站，强模型可能记得原题；这批数据是“强模型的解法”，
   不是“唯一正确解法”，用于蒸馏没问题，但不能据此声称学生模型具备同等泛化能力。
2. **每题只有一条解法**（N=1，预算所限）：P4 实测同一题两次采样的方法签名相同率 65%，
   即多样性本来就不高；本数据集覆盖 689 道不同的题，但**同一套路会跨题重复**。
3. **17 条被丢弃**（7 截断、8 非 AC、2 网络错误），丢弃率 2.4%，属正常。
4. **`思路` 与代码可能轻微不一致**：最后一轮若是 `reflect→fix`，plan 没有重跑，
   思路描述的是上一版计划。若训练时希望严格对齐，可改用 `sft_800_1600.jsonl` 的 code-only 形态。
5. **单轮格式与多轮推理链路不同**：若 P6 推理仍走 plan→code 两个节点，需要把 completion 里的
   `思路` 部分拆出来单独训练，否则提示分布与训练分布不一致。
6. **成本**：689 条有效样本花 ¥31.88，平均 ¥0.046/条；按此推算，每 1000 条约 ¥46。