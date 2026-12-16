# Environment report

探测时间 2026-12-16 18:10~18:40 Asia/Shanghai。可用 `bash scripts/check_env.sh` 复现。
标注"实测"的条目来自本机实际输出；标注"用户提供"的来自用户陈述，未在本机复核。

## 1. 主机

| 项 | 实测值 |
|---|---|
| 内核 | `5.15.167.4-microsoft-standard-WSL2` (x86_64) |
| 发行版 | Ubuntu 22.04 |
| Python | 3.10.12（系统解释器） |
| 内存 | 15 GiB + 4 GiB swap，空闲约 14 GiB |
| 磁盘 | 项目所在挂载点可用 954 GiB |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU，**8188 MiB**，空闲占用 357 MiB |
| 驱动 | 617.42，CUDA UMD 13.4 |
| CPU | `os.cpu_count() = 8`（WSL2 与 Windows 共享，非独占） |

## 2. 工具链

`g++ 11.4.0`（Ubuntu 11.4.0-1ubuntu1~22.04.5）、`make`、`git`、`bubblewrap` 已装。
`cmake`、`nsjail`、`firejail` 未装（当前方案不需要）。
`~/venvs/cpagent` 在 P1 阶段仍不存在；torch / transformers / trl / peft / vllm 均未安装。

## 3. 隔离能力（决定沙箱设计）

- `bwrap --ro-bind / / --dev /dev --proc /proc --unshare-all --die-with-parent` **通过**。
- `bwrap --unshare-net` **通过**：网络隔离可用，不需要 Docker。
- `bwrap ... /bin/bash -c 'ulimit -u 8'` 后 fork 返回 `EAGAIN`，宿主进程数回到基线 →
  **`RLIMIT_NPROC` 在 user namespace 内生效，且不污染宿主 uid**。fork 炸弹可兜住。
- cgroup 是 **v1 hybrid**：`/sys/fs/cgroup/memory/`（v1 memory 控制器）存在，
  `/sys/fs/cgroup/unified` 是空的 cgroup2。`systemd` 是 PID 1（`/etc/wsl.conf` 有 `systemd=true`）。
- 用户 `ztx` 对 cgroup v1 memory 根目录**不可写**，无法自建子组。

### systemd-run 硬内存上限：实测不可用

```
$ systemd-run --user --scope -p MemoryMax=200M --unit=probe /bin/true
Running scope as unit: probe.scope          # rc=0，看起来成功
$ systemd-run --user --scope -p MemoryMax=200M --unit=probe2 \
    python3 -c 'b=bytearray(400*1024*1024); ...'
ALLOC_OK 419430400                          # 400MB 在 200MB 的 scope 里分配成功
```

结论：WSL 的 cgroup v1 hybrid 没有把 memory 控制器委派给 user manager，`MemoryMax` 被
**静默忽略**。因此本机没有可用的"硬内存上限"，内存限制只能采用
**宽松 `RLIMIT_AS`（防失控）+ 轮询 `/proc/<pid>/status` 的 `VmHWM`（超限即杀）**，
并且必须在文档里标注为**近似限制**。systemd 本身是启用的，无需修改 `/etc/wsl.conf`。

## 4. 对后续阶段的约束

1. Python 3.10.12 → 选择的 torch / trl / vllm 版本必须支持 cp310。
2. 驱动是 CUDA 13.4（UMD）→ 装 torch 前先核对 wheel 的 CUDA 版本与驱动兼容性，
   装完用 `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"` 复核。
3. 可用显存按 **7.5 GiB** 做预算（系统已占 ~0.35 GiB），所有训练脚本必须打印
   `torch.cuda.max_memory_allocated()`。
4. 8 核共享 CPU：判题/rollout 的吞吐数字受 Windows 侧负载影响，只能相对比较。

## 5. 强模型 API（用户提供，未在本机复核）

- 平台：阿里云百炼，OpenAI 兼容接口；模型名 `deepseek-v4.1-flash`；已用 `curl` 调通。
- **默认开启思考模式**：思考过程在 `message.reasoning_content`，正式回答在 `message.content`。
  提取代码**只能**用 `content`。
- `max_tokens` 过小会导致 `content` 为空且 `finish_reason=length`。
- 客户端要求（P3 实现）：
  - `enable_thinking` 可开关（OpenAI SDK 走 `extra_body`），`max_tokens` 可配置；
  - 并发上限、指数退避重试、超时；
  - 统计 prompt / completion / reasoning token 用量；
  - 日志与轨迹中**不得出现 API Key**。
- 拒绝采样的 SFT 数据只保留 `content`，不含 `reasoning_content`（除非另行要求）。

## 6. 操作注意事项（DSH + `\\wsl.localhost`）

- 通过编辑器工具**新建**文件正常；**覆盖**已存在文件失败，报
  `GetFileSecurityW EIO`（9p 共享不提供 Windows 安全描述符）。
  规避：先 `rm` 再写，或写临时文件后 `mv` 覆盖。
- 通过 `wsl.exe` 内联 `bash -c '...'` 会丢双引号、`$?` 也会被传坏；
  复杂命令一律写成脚本文件再执行。