# cp-agent

Codeforces 风格题目求解 Agent + 基于可验证奖励（判题）的 GRPO 训练。

> 状态：**P1（sandbox 判题器）已完成并通过全部自检**。其余阶段按顺序推进，未做的不写。

## 目录

```
sandbox/  代码执行与判题        ← P1 完成
data/     数据集获取与清洗
agent/    LangGraph 工作流
train/    sft.py, grpo.py, rewards.py, configs/
eval/     评测与消融
serve/    vLLM + FastAPI
scripts/  环境检查、自检、压测、一键启动
docs/     环境报告与实测记录
```

## 快速开始

```bash
cd ~/cp-agent
cp .env.example .env && chmod 600 .env   # 填 LLM_* ，绝不提交
bash scripts/check_env.sh                # GPU / bwrap / 工具链体检

python3 -m unittest discover -s tests -v # 38 个判题单元测试
python3 scripts/sandbox_selftest.py      # 9 个安全场景
python3 scripts/sandbox_bench.py         # 吞吐压测（输出 docs/sandbox_bench.json）
```

## 硬件目标

RTX 4060 Laptop（8 GiB 显存）、WSL2 Ubuntu 22.04、16 GiB 内存。
学生模型 Qwen2.5-Coder-1.5B-Instruct。所有训练脚本必须在 8 GiB 内跑通并打印峰值显存，
通过 gradient checkpointing / 更小 batch / 更短序列 / 更小 G 降级。

## 密钥

代码与 git 历史中不出现任何明文 Key。凭据只从 `.env`（已 gitignore）或进程环境读取，
见 `.env.example`。

## 文档

- [docs/env-report.md](docs/env-report.md)：本机实测环境、systemd/cgroup 结论、强模型 API 约束
- [sandbox/README.md](sandbox/README.md)：判题器接口、隔离设计、限制精确性、已知风险