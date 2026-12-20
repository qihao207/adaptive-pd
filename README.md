# Adaptive PD · vLLM V1

**English** · [简体中文](README.zh-CN.md)

Adaptive PD runs vLLM on three PCIe GPUs in a single host. GPU 0 handles prefill and GPU 1 handles decode. GPU 2 keeps the model loaded and switches roles as demand changes. It can join prefill for long prompts (2P1D) or decode for long generations (1P2D).

The gateway also chooses an execution path for each request. For example, when a decode GPU already has most of a conversation in its KV cache, processing a short follow-up locally can avoid a cross-GPU transfer.

This research project extends [freelulul/vllm-ppd](https://github.com/freelulul/vllm-ppd/tree/28aaa63c6d7a0a0e00d97f8c958291bb6b6a4367). See the [upstream README and paper citation](UPSTREAM.md). This repository covers the three-GPU NIXL configuration and omits the legacy NCCL deployment scripts.

```text
                             ┌ GPU 0   Prefill
Client → Gateway :10000 ─────┼ GPU 1   Decode
             ↑               └ GPU 2   Prefill or decode
       KV events & load
                             Prefill ── NIXL / UCX ──▶ Decode
```

| Component | Implementation |
| --- | --- |
| KV event subscription, replay and prefix lookup | [kv_index.py](ppd/kv_index.py) |
| Routing based on cache hits, compute, queueing and transfer costs | [path_cost.py](ppd/path_cost.py) |
| Arrival windows, queue pressure and switching hysteresis | [adaptive_policy.py](ppd/adaptive_policy.py) |
| Gradual role migration and earliest-deadline-first scheduling | [migration.py](ppd/migration.py) · [deadline.py](ppd/deadline.py) |
| Single-process gateway and proxy | [embedded_gateway.py](ppd/embedded_gateway.py) · [comprehensive_proxy.py](ppd/comprehensive_proxy.py) |
| Whole-row KV transfers for matching GQA instances | [NIXL patch](patches/nixl-packed-row.patch) |

## Quick start

### 1. Prepare the environment

The reference setup uses Linux, Python 3.12, three RTX 6000D GPUs, vLLM 0.35.0, PyTorch 2.14.0, NIXL 1.6.0 and FlashInfer 0.7.6.post1. Install the GPU stack in an isolated environment with CUDA IPC support in UCX and compatible driver, CUDA, PyTorch and FlashInfer builds. The launch scripts require Bash, `ss`, `setsid` and `curl`.

Provide a local NVFP4 checkpoint and tokenizer for Llama-3.1-8B-Instruct. Obtain permission to use your chosen model and datasets separately.

```bash
git clone https://github.com/qihao207/adaptive-pd.git
cd adaptive-pd
# Install gateway dependencies in the prepared GPU environment.
python -m pip install -r requirements.txt
python -m unittest discover -s scripts/tests
```

### 2. Install the patch and start the service

**Review the [patch](patches/nixl-packed-row.patch) before installation.** Stop any inference services using this Python environment. The installer edits the installed vLLM package and saves the original file alongside it on the first run. The patch has only been verified against the reference version above.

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

### 3. Send a request

The HTTP gateway binds to localhost by default. Startup generates separate client and admin keys under `.secrets/`. Use an isolated network and keep backend and control ports private. Check `logs/nixl_adaptive/` and `logs/nixl_1P_2D/` if the readiness check fails.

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

## Compare KV transfer layouts

BLHNC stores all layers of a KV block in one contiguous address range. The patch registers that entire row as one NIXL region for matching grouped-query attention (GQA) instances with TP=1 and PP=1. Both endpoints must use the same layout and block size.

For the reference NVFP4 model with 32 layers and 32 tokens per block, each layer occupies 36 KiB per block. A complete row spans 1.125 MiB. The allocator can still place different blocks independently.

| Configuration | `VLLM_KV_CACHE_LAYOUT` | `PPD_NIXL_PACKED_ROW_XFER` |
| --- | --- | --- |
| Per-layer baseline | `LBHNC` | `0` |
| Whole-row transfer | `BLHNC` | `1` |

Stop the service between runs, export both settings, then restart it. Disabling whole-row transfers alone leaves the layout unchanged. Keep the model, request sequence, warm-up and gateway policy fixed. Compare copy counts and bytes transferred alongside client-side time to first token (TTFT) and time per output token (TPOT).

### Run a small mixed workload

Use LongBench Qasper JSONL records with `_id`, `context` and `input` fields, and a ShareGPT JSON array with a `conversations` field in each entry. The generated workload includes source text. Keep it out of Git.

```bash
python scripts/benchmark/bench_adaptive_mix.py prepare \
  --qasper data/qasper_e.jsonl --sharegpt data/sharegpt.json \
  --model "$MODEL_PATH" --long-count 8 --short-count 8 --output results/mix.json
python scripts/benchmark/bench_adaptive_mix.py run \
  --workload results/mix.json --model "$MODEL_PATH" --output results/run.json
bash scripts/server/stop_nixl_adaptive.sh
```

### Roll back the patch

Stop the service and verify that `base_worker.py.orig_before_ppd_packed_row` matches the installed vLLM version. Restore that backup over `base_worker.py` or recreate the isolated environment. The regression tests cover software behavior. Performance validation requires the three-GPU setup.

## License

[Apache-2.0](LICENSE) · [Attribution and modifications](NOTICE). Model weights, datasets and third-party dependencies retain their respective licenses.
