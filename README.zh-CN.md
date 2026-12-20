# Adaptive PD · vLLM V1

[English](README.md) · **简体中文**

Adaptive PD 在一台配备三张 PCIe GPU 的服务器上运行 vLLM。GPU 0 负责预填充（Prefill，P），GPU 1 负责解码（Decode，D）。GPU 2 保持模型常驻，按负载切换角色。长输入较多时，它协助预填充，组成 2P1D。生成压力上升时，它协助解码，组成 1P2D。

网关还会为每个请求选择执行路径。例如，多轮对话中，如果解码卡已经缓存了大部分历史上下文，就可以直接在这张卡上处理简短的追问，省去跨卡传输 KV 的开销。

本项目基于 [freelulul/vllm-ppd](https://github.com/freelulul/vllm-ppd/tree/28aaa63c6d7a0a0e00d97f8c958291bb6b6a4367) 扩展，保留了[上游项目说明与论文引用](UPSTREAM.md)。仓库聚焦单机三卡 NIXL 配置，不包含旧版 NCCL 部署脚本。

```text
                          ┌ GPU 0   Prefill
客户端 → 统一网关 :10000 ──┼ GPU 1   Decode
           ↑              └ GPU 2   Prefill / Decode
     KV 事件与负载
                          Prefill ── NIXL / UCX ──▶ Decode
```

| 机制 | 实现 |
| --- | --- |
| KV 事件订阅、缺失事件重放与前缀定位 | [kv_index.py](ppd/kv_index.py) |
| 根据缓存命中、计算量、排队时间和传输成本选择路径 | [path_cost.py](ppd/path_cost.py) |
| 根据请求到达窗口和队列压力切换角色，用双向滞回减少频繁切换 | [adaptive_policy.py](ppd/adaptive_policy.py) |
| 渐进式角色迁移与最早截止时间优先（EDF）调度 | [migration.py](ppd/migration.py) · [deadline.py](ppd/deadline.py) |
| 单进程网关与代理 | [embedded_gateway.py](ppd/embedded_gateway.py) · [comprehensive_proxy.py](ppd/comprehensive_proxy.py) |
| 同构 GQA 整行传输 | [NIXL 补丁](patches/nixl-packed-row.patch) |

## 快速开始

### 1. 准备运行环境

参考环境为 Linux、Python 3.12、三张 RTX 6000D、vLLM 0.35.0、PyTorch 2.14.0、NIXL 1.6.0 和 FlashInfer 0.7.6.post1。请在独立的 Python 环境中安装 GPU 依赖，确保 UCX 支持 CUDA IPC，且显卡驱动、CUDA、PyTorch 和 FlashInfer 版本相互兼容。启动脚本还需要 Bash、`ss`、`setsid` 和 `curl`。

请提前在本地准备 Llama-3.1-8B-Instruct 的 NVFP4 权重和分词器（tokenizer），并自行取得模型和数据集的使用许可。

```bash
git clone https://github.com/qihao207/adaptive-pd.git
cd adaptive-pd
# 在上述 GPU 环境中安装网关依赖
python -m pip install -r requirements.txt
python -m unittest discover -s scripts/tests
```

### 2. 安装补丁并启动服务

**安装前请审阅 [NIXL 补丁](patches/nixl-packed-row.patch)，并停止所有使用当前 Python 环境的推理服务。** 安装器会直接修改该环境中已安装的 vLLM，首次运行时会在原文件所在目录保留备份。补丁仅在上述参考版本上验证过。

将下方 `MODEL_PATH` 的示例值替换为本地模型目录。启动后，最后一条命令会检查网关是否就绪。

```bash
python scripts/server/install_nixl_packed_row_xfer.py
export MODEL_PATH=/path/to/your/local-nvfp4-checkpoint
export PPD_KV_CACHE_DTYPE=nvfp4
export PPD_BLOCK_SIZE=32
export VLLM_KV_CACHE_LAYOUT=BLHNC
export PPD_NIXL_PACKED_ROW_XFER=1
bash scripts/server/start_nixl_adaptive.sh
curl -fsS http://127.0.0.1:10000/ready
```

### 3. 发送请求

HTTP 网关默认仅监听本机。首次启动时，脚本会在 `.secrets/` 下分别生成客户端密钥和管理员密钥。请在隔离网络中运行，避免对外暴露后端和控制端口。如果就绪检查失败，可查看 `logs/nixl_adaptive/` 下的网关日志和 `logs/nixl_1P_2D/` 下的推理实例日志。

在仓库根目录、同一终端中运行以下示例。它会读取客户端密钥，发送一条对话请求并打印模型回复。

```bash
python - <<'PY'
from pathlib import Path
import json, os, urllib.request
key = Path(".secrets/1P_2D_client.key").read_text().strip()
body = {"model": os.getenv("PPD_SERVED_MODEL_NAME", os.environ["MODEL_PATH"]),
        "messages": [{"role": "user", "content": "Explain KV caching briefly."}],
        "max_tokens": 64}
req = urllib.request.Request("http://127.0.0.1:10000/v1/chat/completions",
    data=json.dumps(body).encode(), headers={"Content-Type": "application/json",
    "Authorization": "Bearer " + key})
with urllib.request.urlopen(req, timeout=120) as resp:
    print(json.load(resp)["choices"][0]["message"])
PY
```

## 对比 KV 传输布局

BLHNC 将同一块中各层的 KV 数据放在一段连续的 GPU 地址空间内。对于配置一致、使用分组查询注意力（GQA）的实例，当张量并行度和流水线并行度均为 1（TP=1、PP=1）时，补丁会把这一整行注册为一个 NIXL 内存区域。发送端和接收端必须使用相同的布局和块大小。

参考模型采用 NVFP4 KV Cache，共 32 层，每块容纳 32 个 Token。一个块在单层占用 36 KiB，合并全部 32 层后，整行占用 1.125 MiB。不同块仍然可以独立分配，因此合并传输保留了分页管理的灵活性。

| 实验配置 | `VLLM_KV_CACHE_LAYOUT` | `PPD_NIXL_PACKED_ROW_XFER` |
| --- | --- | --- |
| 逐层传输（基线） | `LBHNC` | `0` |
| 跨层整行传输 | `BLHNC` | `1` |

切换实验配置时，先停止服务，按表格重新设置两个环境变量，再启动服务。**仅关闭整行传输开关不会让布局自动切回 `LBHNC`。**

两轮实验应使用相同的模型、请求序列、预热流程和网关策略。除拷贝次数和传输总字节数外，还应比较客户端测得的首 Token 延迟（TTFT）和每个输出 Token 的平均生成耗时（TPOT）。

### 运行小规模混合负载

准备以下两份数据。生成的工作负载会保留原文，请勿将其提交到 Git。

- **LongBench Qasper** 使用 JSONL 格式，每行包含 `_id`、`context` 和 `input` 字段。
- **ShareGPT** 使用 JSON 数组，每个元素包含 `conversations` 字段。

以下命令先生成包含 8 个长文本样本和 8 个短对话样本的工作负载，再运行压测，将结果写入 `results/run.json`，最后停止服务。

```bash
python scripts/benchmark/bench_adaptive_mix.py prepare \
  --qasper data/qasper_e.jsonl --sharegpt data/sharegpt.json \
  --model "$MODEL_PATH" --long-count 8 --short-count 8 --output results/mix.json
python scripts/benchmark/bench_adaptive_mix.py run \
  --workload results/mix.json --model "$MODEL_PATH" --output results/run.json
bash scripts/server/stop_nixl_adaptive.sh
```

### 回滚补丁

停止服务后，确认备份文件 `base_worker.py.orig_before_ppd_packed_row` 与当前安装的 vLLM 版本匹配，再用备份覆盖同目录下的 `base_worker.py`。也可以重新创建独立的 Python 环境。

回归测试仅验证软件逻辑。完整的性能验证需要在三卡机器上进行。

## 许可

[Apache-2.0](LICENSE) · [来源与修改说明](NOTICE)。模型权重、数据集和第三方依赖遵循各自许可。
