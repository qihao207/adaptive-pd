# Adaptive PD · vLLM V1

[English](README.md) · **简体中文**

Adaptive PD 在单机三张 PCIe GPU 上运行 vLLM。GPU 0 负责 Prefill，GPU 1 负责 Decode。GPU 2 常驻模型，长输入增加时可加入 Prefill（2P1D），生成压力上升时可切回 Decode（1P2D）。

网关还会为每个请求选择执行路径。如果 Decode 卡已缓存大部分前缀，在本地处理短续写可以省去跨卡 KV 传输。

基于 [freelulul/vllm-ppd](https://github.com/freelulul/vllm-ppd/tree/28aaa63c6d7a0a0e00d97f8c958291bb6b6a4367) 的研究扩展。保留上游 [项目说明与论文引用](UPSTREAM.md)。本仓库聚焦单机三卡 NIXL 路径，不含旧版 NCCL 部署矩阵。

```text
                          ┌ GPU 0   Prefill
客户端 → 统一网关 :10000 ──┼ GPU 1   Decode
                          └ GPU 2   Prefill / Decode（常驻）
           ↑ KV 事件与负载       P ── NIXL / UCX ──▶ D
```

| 机制 | 实现 |
| --- | --- |
| KV 事件订阅、缺失事件重放与前缀定位 | [kv_index.py](ppd/kv_index.py) |
| 比较缓存命中、计算、队列与传输成本 | [path_cost.py](ppd/path_cost.py) |
| 到达窗口、队列压力与双向滞回 | [adaptive_policy.py](ppd/adaptive_policy.py) |
| 渐进迁移、截止时间优先调度 | [migration.py](ppd/migration.py) · [deadline.py](ppd/deadline.py) |
| 单进程网关与代理 | [embedded_gateway.py](ppd/embedded_gateway.py) · [comprehensive_proxy.py](ppd/comprehensive_proxy.py) |
| 同构 GQA 整行传输 | [NIXL 补丁](patches/nixl-packed-row.patch) |

## 快速开始

参考环境为 Linux、Python 3.12、三张 RTX 6000D、vLLM 0.35.0、PyTorch 2.14.0、NIXL 1.6.0、FlashInfer 0.7.6.post1。使用支持 CUDA IPC 的 UCX 和相互兼容的驱动、CUDA、PyTorch 与 FlashInfer 构建。请在独立环境内安装 GPU 依赖，并准备本地可用的 Llama-3.1-8B-Instruct NVFP4 权重和 tokenizer。模型与数据需自行取得使用许可。

```bash
git clone https://github.com/qihao207/adaptive-pd.git
cd adaptive-pd
# 在上述 GPU 环境中安装网关依赖
python -m pip install -r requirements.txt
python -m unittest discover -s scripts/tests
```

**安装前请审阅补丁。** 安装器会修改当前 Python 环境中的 vLLM，并在同目录保留首次备份。仅对上述参考版本验证过。请先停止这个环境中的推理服务。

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

启动脚本使用 Bash、ss、setsid 和 curl。HTTP 默认监听本机，启动时在 `.secrets/` 生成客户端和管理密钥。请在隔离网络内运行，避免公开后端或控制端口。日志位于 `logs/nixl_adaptive/` 和 `logs/nixl_1P_2D/`。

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

## 传输与对照实验

BLHNC 将同一块的各层 KV 放进同一段连续地址。补丁让同构 TP=1、PP=1 的 GQA 实例按整行注册 NIXL 区域。两端需使用一致的布局和块大小。以 32 层、32 tokens/block 的参考模型为例，单层页面为 36 KiB，整行为 1.125 MiB。不同块仍可独立分配。

要比较传输方式，请每轮先停止服务，在相同模型、请求序列和预热条件下分别使用 `LBHNC + PPD_NIXL_PACKED_ROW_XFER=0` 和 `BLHNC + PPD_NIXL_PACKED_ROW_XFER=1`，保持网关策略一致。记录拷贝次数、总字节数与客户端 TTFT、TPOT。仅关闭整行开关时布局不会自动切回 LBHNC。

以下是小规模流程验证。Qasper 输入为含 `_id`、`context`、`input` 的 LongBench JSONL，ShareGPT 输入为含 `conversations` 的 JSON 数组。生成的工作负载含原文，不应提交到 Git。

```bash
python scripts/benchmark/bench_adaptive_mix.py prepare \
  --qasper data/qasper_e.jsonl --sharegpt data/sharegpt.json \
  --model "$MODEL_PATH" --long-count 8 --short-count 8 --output results/mix.json
python scripts/benchmark/bench_adaptive_mix.py run \
  --workload results/mix.json --model "$MODEL_PATH" --output results/run.json
bash scripts/server/stop_nixl_adaptive.sh
```

要撤销补丁，在停止服务后检查 `base_worker.py.orig_before_ppd_packed_row` 与当前环境版本一致，再从该备份恢复，或重建独立环境。回归测试仅覆盖软件逻辑，完整性能验证需三卡实机。

## 许可

[Apache-2.0](LICENSE) · [来源与修改说明](NOTICE)。模型权重、数据集和第三方依赖遵循各自许可。
