# HANDOFF — cp-agent 当前状态（供新会话接手）

> 本文件是跨会话交接说明。新会话先读这里，再读 `docs/` 与各目录 README。

## 进度

| 阶段 | 状态 | 证据 |
|---|---|---|
| P0 骨架 / 环境 | 完成 | `docs/env-report.md` |
| P1 sandbox 判题器 | 完成，**46 个单测** | `sandbox/README.md`、`docs/sandbox_bench*.json` |
| P2 数据 | 完成，train 2520 / valid 85 / test 130 | `data/README.md`、`docs/dataset-stats.json`、`docs/validation-report.json` |
| P3 LLM 客户端 + Agent | 完成，**20 个单测**，full test suite **66/66** | `agent/README.md`、`docs/agent-eval.md`、`docs/p3-report.md` |
| P4 SFT | 未开始 | — |
| P5 GRPO | 未开始 | — |
| P6 评测与消融 | 未开始 | — |
| P7 vLLM 服务 | 未开始 | — |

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

$V -m unittest discover -s tests          # 66 个测试
bash scripts/run_agent_val.sh 5 valid --thinking 0 --max-tokens 8192 --max-iter 3
$V data/validate.py --write-clean         # 校验 + 写 *.clean.jsonl
$V data/stats.py --suffix .clean
$V data/select_bucket.py --suffix .clean --write-jsonl
```

## 已知坑

1. `.env` 只能被脚本 source，**不得打印**；`scripts/run_agent_val.sh` 已处理。
2. 覆盖 `data/processed` 需 `--force`（build.py 有保护）。
3. 强模型 thinking 模式吃满 `max_tokens` → 空回答；客户端会翻倍重试，但很慢。
4. 长解法 >16k token 仍会被截断，表现为 CE/RE。
5. 编辑器工具无法覆盖 `\\wsl.localhost` 上的已存在文件，需先 `rm` 再写。

## 下一步（P4 SFT）

- 数据：`data/processed/train.clean.jsonl` 或 `buckets/grpo_800_1600.jsonl`（SFT 用前者）
- 模型：Qwen2.5-Coder-1.5B-Instruct；LoRA（r=16/32），8 GiB 内跑通并打印峰值显存
- 产出：`train/sft.py` + `train/configs/sft_lora.yaml` + 显存/耗时实测日志
