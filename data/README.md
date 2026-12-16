# data/ — 数据集获取、清洗、切分

把 CodeContests 变成训练/评测可用的统一 jsonl，并保证三件事：

1. **可判**：每题至少 2 个参考解，在 P1 沙箱里对所有保留测试全部 AC，且耗时留有余量；
2. **无泄漏**：train 与 valid/test 做 MinHash 近似去重；reward 与 holdout 不相交；
   样例答案不会混进评测集；
3. **可复现**：所有数量来自实际运行输出（`docs/dataset-stats.json`、`docs/validation-report.json`）。

---

## 1. 数据源（实测，2026-12-16）

| 项 | 实测值 |
|---|---|
| 仓库 | `deepmind/code_contests`（HuggingFace，public，非 gated） |
| 许可证 | **CC BY 4.0** |
| 格式 | parquet：train ×39 分片、valid ×1、test ×1 |
| 体积 | train **6.99 GiB**、valid 49.4 MiB、test 60.2 MiB，合计 7.10 GiB |
| 题量 | train 13328、valid 117、test 165 |
| 下载 | **6990 MiB / 1267.5 s = 5.5 MiB/s**（直连，未设 HF_TOKEN） |

许可限制：Codeforces 素材来自 codeforces.com；Description2Code 部分 MIT；CodeNet 部分
Apache 2.0。引用需注明 AlphaCode 论文（arXiv:2203.07814）。数据只用于本地研究，
`data/raw`、`data/processed`、`data/backup` 均已 gitignore。

### 实测字段（22 列）

```
name / description
public_tests / private_tests / generated_tests   struct<input: list<string>, output: list<string>>
solutions / incorrect_solutions                  struct<language: list<int64>, solution: list<string>>
source:int32  difficulty:int32  cf_contest_id  cf_index  cf_points  cf_rating  cf_tags
is_description_translated  untranslated_description
time_limit struct<seconds,nanos>   memory_limit_bytes   input_file   output_file
```

**坑 1**：成对列表是**并行数组的 struct**，不是 `list<struct>`，按后者解析直接 `AttributeError`。
**坑 2**：`language` 枚举里 `1 = PYTHON2`、`3 = PYTHON3`，只取 3 和 2(CPP)。

### 测试类型（train 第 1 分片 342 行实测）

| 类型 | 语义 | 每题 min/p50/max |
|---|---|---|
| `public_tests` | 题面公开样例 → `sample_tests` | 0 / 2 / 5 |
| `private_tests` | 人工隐藏 → `source: official` | 0 / 2 / 221 |
| `generated_tests` | 变异生成 → `source: synthetic` | 0 / 94 / 200 |
| 合计 | | 1 / **101** / 280 |

不设上限的话单题要跑 100+ 次判题，因此默认 reward ≤20、holdout ≤10。

---

## 2. 目录与脚本

| 文件 | 作用 |
|---|---|
| `download.py` | 分片下载、断点续传；强制 `HF_HUB_DISABLE_XET=1` + 4 次退避重试 |
| `probe_schema.py` | 打印真实 schema / 首行 / 单分片统计 |
| `common.py` | 分片枚举、流式读取、枚举映射、struct 解包 |
| `dedup.py` | bottom-k MinHash + LSH banding |
| `build.py` | 主流水线（目标量、桶优先级、断点续跑、进度文件、`--force` 保护） |
| `batch_verify.py` | 用 `sandbox.judge_many` 做参考解验证（一个沙箱跑完全部测试点） |
| `validate.py` | 不变量校验 + 样例重叠清理（写 `*.clean.jsonl`，不覆盖原文件） |
| `stats.py` | 统计报告 → `docs/dataset-stats.json` |
| `select_bucket.py` | 生成 SFT / GRPO 的桶清单与可选 jsonl |
| `verify_sample.py` | 随机抽 N 题用沙箱复验参考解 |

产物：

```
data/processed/{train,valid,test}.jsonl           原始构建结果（2520/85/130）
data/processed/{train,valid,test}.clean.jsonl     校验清理后（当前全部统计用这一份）
data/processed/buckets/                           grpo_800_1600.* / sft_all.* / optional_*
docs/dataset-stats.json                           统计
docs/validation-report.json                       校验与清理报告
```

---

## 3. 统一格式

```jsonc
{
  "id": "codeforces_143_A_a70be47b",
  "statement": "…题面原文…",
  "sample_tests":  [{"input": "…", "output": "…"}],                        // ≤3，来自 public_tests
  "reward_tests":  [{"input": "…", "output": "…", "source": "official"}],  // ≤20，仅 train
  "holdout_tests": [{"input": "…", "output": "…", "source": "synthetic"}], // ≤10
  "rating": 800,
  "tags": ["implementation", "math"],
  "ref_solutions": [{"lang": "PYTHON3", "code": "…"}, {"lang": "CPP", "code": "…"}],
  "split": "train",
  "filter_notes": ["refs=PYTHON3+PYTHON3", "verified_on:30_tests", "ref_time_ratio:0.31"],
  // 扩展字段
  "source": "CODEFORCES", "rating_bucket": "800-1600", "difficulty": "A",
  "time_limit_s": 1.0, "mem_limit_mb": 256, "n_tests": 33, "float_tol": 0.0
}
```

---

## 4. 过滤规则与剔除数量（全量 2520 题那次构建）

> **来源说明**：这一次构建的 `dropped_train.jsonl` 被后续一次误触发的重复构建覆盖，
> 无法逐条还原。下表数字来自那次运行的构建日志汇总（用户提供的日志数字），
> 记录在此以便审计；`data/processed/dropped_train.jsonl` 当前不对应本次结果，
> 不要把它当作 2520 题的剔除明细。

| 规则 | 剔除数 |
|---|---|
| 参考解未全部 AC（`reference_not_ac`） | **960** |
| 可用评测测试 < 4（`too_few_eval_tests`） | 124 |
| 可用参考解 < 2（`insufficient_references`） | 119 |
| 剔除后 reward 或 holdout 为空（`empty_reward_or_holdout`） | 48 |
| 使用 `input_file`/`output_file`（非 stdin/stdout） | 17 |
| 题面 < 120 字符 | 10 |
| 没有可用公开样例 | 9 |
| 参考解耗时 > 0.5×有效时限 | 8 |
| **合计剔除** | **1295** |

分桶（保留题）：`800-1600 = 2117`、`other_rated = 243`、`unrated = 160`，合计 2520。

规则细节：
- **多解题**是 `reference_not_ac` 的主要来源：两个独立参考解对同一测试给出不同但都合法的输出
  （例如期望 `1 2 7` 得到 `1 2 3`），说明输出不唯一，整题剔除。
- **样例重复测试**：`private/generated` 里输入与 `public_tests` 完全相同的测试点在建库时丢弃
  （答案印在题面里，等于白送分）。
- **耗时余量**：参考解耗时必须 < 0.5 × 有效时限（`--slow-ref-margin`），否则判题会随机器负载翻转。

---

## 5. 泄漏控制与校验结果

三道防线：

1. **跨 split**：train 题面 word 5-gram 的 bottom-k（k=256）MinHash，与 valid+test 的
   **215 条**原始题面逐一比 Jaccard，≥0.80 即剔除。
2. **题内**：reward 与 holdout 从同一候选池按索引切分（前 20 / 后 10），构造上不相交。
3. **提示词**：只有 `statement + sample_tests` 允许进 prompt。

`data/validate.py --write-clean` 的实际输出：

```
== composition ==
  [train] problems=2520 reward={'synthetic': 32175, 'official': 18225}
                      holdout={'synthetic': 16204, 'official': 8900}
          reward/prob={min:20, p50:20, max:20}  holdout/prob={min:1, p50:10, max:10}
  [valid] problems=85  holdout={'synthetic': 643, 'official': 202}   holdout/prob={min:5, p50:10, max:10}
  [test ] problems=130 holdout={'synthetic': 990, 'official': 308}   holdout/prob={min:8, p50:10, max:10}

== cross-split similarity ==
  held-out docs: 215, threshold: 0.8
  top-5 max similarity: [0.113, 0.108, 0.101, 0.096, 0.094]
  violations: 0

== sample-overlap cleaning ==
  [train] in=2520 out=2520 problems_touched=0 tests_removed=0 dropped=0
  [valid] in=85   out=85   problems_touched=0 tests_removed=0 dropped=0
  [test ] in=130  out=130  problems_touched=0 tests_removed=0 dropped=0

== structural problems ==
  none
```

逐条对应验收项：

| 验收项 | 结果 |
|---|---|
| (a) 各 split 之间 id 与近似题面不重叠 | id 冲突 **0**；最高相似度 **0.113**（阈值 0.80） |
| (b) 每题 reward 与 holdout 输入不相交 | **0 例**重叠 |
| (c) sample 输入不得出现在 reward/holdout | **0 例**（建库时已剔除）；清理器已实现并跑过，处理后写 `*.clean.jsonl` |
| (d) valid/test 评测集构成 | 见下 |

**(d) 口径说明**：`train` 的评测测试拆成 `reward_tests`（≤20，用于 GRPO 奖励）与
`holdout_tests`（≤10，只用于评估）；`valid`/`test` **不拆**，全部测试进 `holdout_tests`
（各 ≤10），`reward_tests` 为空。也就是说 valid/test 与 train 的 holdout 口径一致：
都是"模型不可见、只在评估时使用"的 holdout 集合，只是 valid/test 没有 reward 分区。
两边都由同一套过滤（长度上限、样例去重、source 标注）产生，因此可以直接比较。

---

## 6. 最终统计（`docs/dataset-stats.json`，来自 `*.clean.jsonl`）

| | train | valid | test |
|---|---|---|---|
| 题量 | **2520** | **85** | **130** |
| 800-1600 | 2117 | 37 | 50 |
| other_rated | 243 | 48 | 80 |
| unrated | 160 | 0 | 0 |
| 参考解组合 | PYTHON3×2 2332 / CPP×2 147 / 混合 41 | 64 / 19 / 2 | 93 / 33 / 4 |
| 来源 | CODEFORCES 2360、AIZU 88、ATCODER 72 | 全 CF | 全 CF |
| 测试点 official / synthetic | **27125 / 48379（35.9% / 64.1%）** | 202 / 643 | 308 / 990 |
| 每题测试点 | p50 32（3 样例 + 20 reward + 10 holdout） | p50 11 | p50 11 |
| rating（有评级的题） | p25 1000 / p50 1300 / p75 1500，max 3500 | p50 1800 | p50 1900 |
| 题面长度 | p50 1625 / max 8623 字符 | p50 2012 | p50 1860 |
| 标签数 | 37 种，top: implementation 1128、math 698、greedy 677、brute force 439 | | |

`verify_sample.py --n 50 --seed 7 --suffix .clean`：**50/50 AC，35.5 s**（每题 30 个测试点，
逐个参考解复跑；含 CPP 参考解与 unrated 题）。

---

## 7. 难度桶在 SFT / GRPO 中怎么用

| 桶 | 题量 | SFT | GRPO |
|---|---|---|---|
| `800-1600` | 2117 | ✅ 用 | ✅ **唯一使用的桶** |
| `other_rated` | 243 | ✅ 可选 | ❌ 默认不用 |
| `unrated` | 160 | ✅ 可选 | ❌ 默认不用 |

理由：
- GRPO 依赖**组内奖励有区分度**。`800-1600` 的题对 1.5B 学生"有时能做对、有时做不对"，
  advantage 不为零；`unrated`（AtCoder/Aizu）难度分布未知且参考解语言混杂，容易整组全 0 或全 1。
- SFT 只需要 (输入, 输出) 对，难度分布不会造成训练不稳定，因此可以全部使用，
  多出来的 403 道题对 1.5B 模型是有效补充。

**实现方式**（`data/select_bucket.py`）：

```bash
$V data/select_bucket.py --suffix .clean --write-jsonl
# 产出（dev 先从 800-1600 池子里切走，剩下的才进训练）
#   data/processed/buckets/dev_heldout.txt / .jsonl         200 题（seed=11，只做评测）
#   data/processed/buckets/grpo_train.txt                   1917 题
#   data/processed/buckets/grpo_800_1600.jsonl              1917 题（GRPO 训练唯一入口）
#   data/processed/buckets/sft_all.txt                      2320 题
#   data/processed/buckets/sft_other_rated_optional.txt      243 题
#   data/processed/buckets/sft_unrated_optional.txt          160 题
#   data/processed/buckets/summary.json                     计数与策略
```

**dev 集的约束**：从 800-1600 桶随机（seed=11）抽 200 题，**不出现在任何 SFT 数据与
GRPO 训练集**里，评测时用它们的 `holdout_tests`。因此训练集是 2117-200 = **1917**。

**评测集约定**：

| 集合 | 题量 | 用途 |
|---|---|---|
| `test` | 130（其中 800-1600 共 50） | 主评测，重点看那 50 题 |
| `dev` | 200 | 主评测（留出集） |
| `valid` | 85 | 仅训练中途的快速检查 |

下游按文件取用，不靠运行时过滤，避免"忘记过滤把 unrated 混进 GRPO"：

```python
# GRPO（train/grpo.py，P5 使用）
records = read_jsonl("data/processed/buckets/grpo_800_1600.jsonl")
# SFT（train/sft.py，P4 使用）
records = read_jsonl("data/processed/train.clean.jsonl")      # 全量 2520
#   只想要主桶：按 buckets/sft_all.txt 与可选清单自行组合
```

---

## 8. 运行命令

```bash
cd ~/cp-agent
V=~/venvs/cpagent/bin/python

# 依赖（首次）
python3 -m venv ~/venvs/cpagent && ~/venvs/cpagent/bin/pip install pyarrow huggingface_hub tqdm

# 下载
$V data/download.py --splits all

# 构建（分档，tmux）
tmux new -s p2 'bash scripts/run_p2_stages.sh 2>&1 | tee -a data/processed/stages.log'
# 单档：
$V data/build.py --split train --target 3000 --workers 4 --out-dir data/processed
# 已有结果时必须显式覆盖：
$V data/build.py --split train --target 3000 --workers 4 --out-dir data/processed --force
# 中断续跑：
$V data/build.py --split train --target 3000 --workers 4 --append --shard-offset 20

# 校验（不覆盖原文件，写出 *.clean.jsonl）
$V data/validate.py --write-clean

# 统计 / 分桶 / 复验（都读 .clean）
$V data/stats.py --suffix .clean
$V data/select_bucket.py --suffix .clean --write-jsonl
$V data/verify_sample.py --n 50 --seed 7 --suffix .clean
```

`build.py` 保护：输出目录已存在非空 `<split>.jsonl` 且未给 `--force`/`--append` 时，
直接报错退出，不会静默覆盖：

```
refusing to overwrite data/processed/train.jsonl (25362146 bytes).
  pass --force to rebuild from scratch, or --append to extend it.
```

---

## 9. 并发与基础设施

WSL2 在短时间内创建大量 user namespace 会进入降级状态，`bwrap` 全部失败
（`Creating new namespace failed: No space left on device`），且需约 25 分钟恢复。
实测：串行 300 次 0 失败、8 路并发 400/400 失败。`user.max_user_namespaces = 62892`。

应对：`sandbox/batched.py` 的 `judge_many` 让**一道题只用一个 namespace**；
`sandbox/ns_guard.py` 维护预算（`CPAGENT_NS_BUDGET=40000`），接近上限自动降速，
捕获到失败则指数退避冷却并用单次 `bwrap` 探测恢复。2520 题实际消耗约 5000 次，安全。

---

## 10. 已知风险

1. **`dropped_train.jsonl` 与最终结果不一致**（被误触发构建覆盖），剔除明细以 §4 的日志汇总为准。
2. **时限抖动**：0.5 余量下机器重载仍可能让个别题复验 TLE；`verify_sample` 用独立路径复跑。
3. **`float_tol` 默认 0**：浮点格式差异会整题剔除；放宽用 `--float-tol 1e-6`，该值写入记录且判题需一致。
4. **难度分桶只看 `cf_rating`**：非 CF 题一律 `unrated`，其 `difficulty` 枚举跨来源不可比。
5. **synthetic 测试点占 64%**：已按 official/synthetic 各半抽样，但合成测试仍是主体。
6. **测试上限弱化评测**：每题 30 个测试点，错误解法仍可能蒙混；`--reward-max/--holdout-max` 可调大。
7. **验证只证明"两个解在保留测试上一致且 AC"**，不证明题面描述正确。
8. **题内去重默认关闭**：train 内部可能仍有近似重复（不同比赛重出）。

---

## 11. P2 验收清单

| # | 要求 | 状态 |
|---|---|---|
| 1a | 跨 split id / 近似题面不重叠 | ✅ 0 冲突，最高相似度 0.113 |
| 1b | reward 与 holdout 输入不相交 | ✅ 0 例 |
| 1c | sample 输入不得进 reward/holdout，剔除并统计，不足则整题剔除，另存新文件 | ✅ 清理器已实现；本次 0 例；输出 `*.clean.jsonl`，原文件未动 |
| 1d | valid/test 评测集构成说明 | ✅ §5(d)：与 train holdout 同口径，只是没有 reward 分区 |
| 2 | 各 split 题量 / rating / 标签 / source 比例 | ✅ §6 + `docs/dataset-stats.json` |
| 3 | `verify_sample.py --n 50` | ✅ 50/50 AC，35.5 s |
| 4 | other_rated / unrated 单独打标 + 使用策略 + 实现 | ✅ §7 + `select_bucket.py` 产出清单 |
| 5 | build.py 非空目录保护 | ✅ 需 `--force`，已实测拦截 |
| 6 | processed/raw/backup 进 gitignore，报告进 docs | ✅ `.gitignore` 含三者；报告在 `docs/` |
| 7 | README 验收清单与风险 | ✅ 本节与 §10 |