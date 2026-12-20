# HANDOFF — cp-agent 当前状态（供新会话接手）

> 本文件是跨会话交接说明。新会话先读这里，再读 `docs/` 与各目录 README。

## 进度

| 阶段 | 状态 | 证据 |
|---|---|---|
| P0 骨架 / 环境 | 完成 | `docs/env-report.md` |
| P1 sandbox 判题器 | 完成，**46 个单测** | `sandbox/README.md`、`docs/sandbox_bench*.json` |
| P2 数据 | 完成，train 2520 / valid 85 / test 130 | `data/README.md`、`docs/dataset-stats.json`、`docs/validation-report.json` |
| P3 LLM 客户端 + Agent | 完成，**20 个单测**，full test suite **66/66** | `agent/README.md`、`docs/agent-eval.md`、`docs/p3-report.md` |
| P4 并发 / 放大样本 / 消融评测 | 完成：270 题 80.0%（CI 75.2–84.8）、消融 thinking 唯一显著 +17.5pp | `docs/agent-eval-p4.md`、`docs/p4-stats.json`、`docs/p4-baseline-analysis.json` |
| P5 SFT | 数据集 689 条完成；**6 种配方均未超过 base（负结果）** | `docs/p6-full-report.md`（调试全记录）、`docs/p5-dataset.md`、`train/sft.py` |
| P6 GRPO | **已试最小验证并失败**：直接对 base 做 GRPO（G=4、lr 1e-6），40+16 个样本 reward 全 0 → 组内无优势、无可学信号；结论 G 成立，暂缓 | `docs/p6-full-report.md` §11b、`train/grpo_min.py`、`runs/p6_grpo_min.json` |
| P7 vLLM 服务 | **完成**：vLLM 0.8.5 + FastAPI SSE + 有界并发沙箱 + 单页前端；实测 QPS 0.047（串行）/0.089（并发2），TTFT p50 ~106 ms，显存 5212 MiB | `docs/p7-report.md`、`serve/`、`scripts/start_all.sh`、`docs/p7-bench-c1.json` |

## 环境事实（实测，勿重复探测）

- WSL2 Ubuntu 22.04，Python 3.10.12，`~/venvs/cpagent`（pyarrow 25.0.1、huggingface_hub 2.7.0、langgraph 1.2.25、langchain-core 1.7.7）
- RTX 4060 Laptop **8188 MiB**，驱动 617.42，CUDA UMD 13.4
- **WSL2 的 user namespace 总数上限 62892，回收极慢**：短时间创建大量 namespace 会进入降级
  （`bwrap: Creating new namespace failed: No space left on device`），需约 25 分钟恢复。
  已用 `sandbox/batched.py::judge_many`（一道题一个沙箱）+ `sandbox/ns_guard.py` 规避。
- `systemd-run --user -p MemoryMax` 在 WSL **静默失效**，内存只能用 RSS 轮询近似限制。

## 数据约定（P4 起必须遵守）

- 只读 `data/processed/*.clean.jsonl` 与 `data/processed/buckets/`，不读未 clean 的原文件。
- GRPO **只用** `buckets/grpo_800_1600.jsonl`（1917 题）。
- SFT 默认 800-1600 桶，`other_rated`(243) / `unrated`(160) 仅可选。
- `buckets/dev_heldout.txt`（200 题，seed=11）**不得进入任何 SFT/GRPO 训练集**。
- 评测集：`test`（130，重点 800-1600 的 50 题）+ `dev`（200）；`valid` 只做中途快速检查。
- 所有评测报告必须给样本量与 95% 置信区间，并注明"预训练可能含公开竞赛题，绝对数只能相对比较"。
- 数据文件不入库；只提交脚本、清单生成逻辑与统计报告（`docs/`）。

## 常用命令

```bash
cd ~/cp-agent
V=~/venvs/cpagent/bin/python

$V -m unittest discover -s tests          # 81 个测试（P3 66 + P4 15）
bash scripts/run_agent_val.sh 5 valid --thinking 0 --max-tokens 8192 --max-iter 3
bash scripts/run_p4.sh jobs               # P4 作业列表
bash scripts/run_p4_all.sh 4              # P4 全流程：并发 → 270 题 → 4 组消融（可断点续跑）
python3 eval/p4_baseline.py               # P4 口径差异专项分析（80% vs 45-50%）
bash scripts/run_p5_full.sh 37 49.7      # P5 拒绝采样：剩余 37 元熔断、总量 49.7 元封顶
python3 eval/p5_acceptance.py             # 重建 SFT 文件 + 完整性审计
python3 eval/smoke_sft.py --n 20 --seed 3 --adapter <ckpt>   # 单轮 dev 评测
python3 eval/p6_train_recall.py --n 20 --seed 7              # 训练集召回
python3 eval/screen_checkpoints.py --run-dir <dir> --include-final   # checkpoint 快筛
python3 train/grpo_min.py --train-n 60 --rating-min 800 --rating-max 999   # GRPO 最小验证
bash scripts/run_sft.sh                   # LoRA SFT 全量（~24 min，峰值 5.4 GiB）
python3 train/sft.py --smoke 16 --steps 8  # 冒烟（约 1 min）
python3 eval/p5_sft.py --limit 200 --max-cost-cny 5   # 小批量校准（旧用例，预算按本进程算）
python3 eval/p5_aggregate.py              # 跨续跑汇总（cost 由 token 重算）
$V data/validate.py --write-clean         # 校验 + 写 *.clean.jsonl
$V data/stats.py --suffix .clean
$V data/select_bucket.py --suffix .clean --write-jsonl
```

### P7 服务

```bash
bash scripts/start_vllm.sh --daemon     # vLLM :8001（独立 venv ~/venvs/vllm）
bash scripts/start_all.sh               # vLLM + FastAPI :8000 + UI
python scripts/check_vllm.py            # vLLM 验收
python scripts/check_solve.py           # SSE 全链路验收
python eval/p7_bench.py --n 10 --concurrency 1
bash scripts/start_all.sh --stop
```

坑：vLLM venv 里 transformers 必须固定在 4.51.3（5.x 与 vLLM 0.8.5 不兼容）；
本机 `http_proxy` 会干扰 127.0.0.1，客户端统一 `trust_env=False`；
vLLM 端口在引擎 warmup 前就 listen，必须轮询 `/v1/models` 判断就绪。

## 已知坑

1. `.env` 只能被脚本 source，**不得打印**；`scripts/run_agent_val.sh` 已处理。
2. 覆盖 `data/processed` 需 `--force`（build.py 有保护）。
3. 强模型 thinking 模式吃满 `max_tokens` → 空回答；客户端会翻倍重试，但很慢。
4. 长解法 >16k token 仍会被截断，表现为 CE/RE。
5. 编辑器工具无法覆盖 `\\wsl.localhost` 上的已存在文件，需先 `rm` 再写。

## 下一步（P7 已完成）

- 数据：`data/processed/train.clean.jsonl` 或 `buckets/grpo_800_1600.jsonl`（SFT 用前者）
- 模型：Qwen2.5-Coder-1.5B-Instruct；LoRA（r=16/32），8 GiB 内跑通并打印峰值显存
- 产出：`train/sft.py` + `train/configs/sft_lora.yaml` + 显存/耗时实测日志
