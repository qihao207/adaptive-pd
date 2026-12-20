#!/usr/bin/env python3
"""L2-safe CUDA Event Effective Bandwidth microbenchmark for Llama-3.1-8B on SM120.

Measures algorithmic Effective Bandwidth (theoretical minimum memory traffic / pure
kernel time) using torch.cuda.Event + CUDA Graph replay for:
  1. Hardware reference ceiling (1 GiB read-only sum & copy bandwidth)
  2. 32-layer Llama-3.1-8B W8A8-FP8 Linear:
       - cuBLASLt torch._scaled_mm (pure GEMM & with dynamic FP8 act quant)
       - vLLM ops.cutlass_scaled_mm (baseline comparison)
       - PyTorch BF16 F.linear
  3. 32-layer Llama-3.1-8B FlashInfer PagedAttention Decode (FP8 KV & BF16 KV)

Safeguards against common microbenchmark pitfalls:
  - Refuses to run on a busy GPU unless --force is passed (protects shared servers).
  - Full 32 independent layers (6.98 GB FP8 weights >> 112 MiB L2) ensure cold L2.
  - Explicit >=256 MiB L2 cache flush before any sub-256 MiB KV configuration
    (strictly excluded from CUDA Event timing).
  - CUDA Graph capture removes CPU Python launch overhead for small kernels.
  - Warmup iterations + P50 median across repeated runs eliminate jitter.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any, Callable


# Llama-3.1-8B architecture constants
NUM_LAYERS = 32
HIDDEN_SIZE = 4096
INTERMEDIATE_SIZE = 14336
NUM_QO_HEADS = 32
NUM_KV_HEADS = 8
HEAD_DIM = 128
QKV_OUT = (NUM_QO_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM  # 6144
GATE_UP_OUT = 2 * INTERMEDIATE_SIZE                     # 28672

# (in_features, out_features) for the 4 linear projections per transformer layer
LAYER_LINEAR_SHAPES = [
    ("qkv", HIDDEN_SIZE, QKV_OUT),
    ("o", HIDDEN_SIZE, HIDDEN_SIZE),
    ("gate_up", HIDDEN_SIZE, GATE_UP_OUT),
    ("down", INTERMEDIATE_SIZE, HIDDEN_SIZE),
]


def check_gpu_idle(gpu_idx: int, force: bool) -> dict[str, Any]:
    """Query nvidia-smi before initializing CUDA to protect shared GPU workloads."""
    try:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu_idx}",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in raw.split(",")]
        info = {
            "gpu_index": gpu_idx,
            "name": parts[0],
            "memory_used_mib": float(parts[1]),
            "memory_total_mib": float(parts[2]),
            "utilization_pct": float(parts[3]),
        }
    except Exception as exc:
        if not force:
            raise SystemExit(f"Failed to query nvidia-smi for GPU {gpu_idx}: {exc}")
        return {"gpu_index": gpu_idx, "error": str(exc)}

    if (not force) and (info["utilization_pct"] > 5.0 or info["memory_used_mib"] > 1024.0):
        raise SystemExit(
            f"[ABORT] GPU {gpu_idx} ({info['name']}) is currently busy: "
            f"{info['memory_used_mib']:.0f} MiB used, {info['utilization_pct']:.0f}% util.\n"
            f"Wait until a GPU is idle (<=5% util and <=1024 MiB) or pass --force."
        )
    return info


def time_cuda_fn(
    fn: Callable[[], None],
    *,
    warmup: int,
    iters: int,
    flush_fn: Callable[[], None] | None = None,
) -> dict[str, float]:
    import torch

    for _ in range(warmup):
        if flush_fn is not None:
            flush_fn()
        fn()
    torch.cuda.synchronize()

    times_ms: list[float] = []
    for _ in range(iters):
        if flush_fn is not None:
            flush_fn()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times_ms.append(start.elapsed_time(end))

    times_ms.sort()
    p50 = statistics.median(times_ms)
    p10 = times_ms[max(0, int(0.10 * len(times_ms)))]
    p90 = times_ms[min(len(times_ms) - 1, int(0.90 * len(times_ms)))]
    return {
        "p50_ms": round(p50, 4),
        "p10_ms": round(p10, 4),
        "p90_ms": round(p90, 4),
        "mean_ms": round(statistics.mean(times_ms), 4),
    }


def capture_cuda_graph(fn: Callable[[], None], warmup: int = 3) -> Callable[[], None]:
    import torch

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g.replay


def bench_hardware_reference(warmup: int, iters: int) -> dict[str, Any]:
    import torch

    props = torch.cuda.get_device_properties(0)
    l2_bytes = int(getattr(props, "L2_cache_size", 0) or 0)
    # Query theoretical peak bandwidth via ctypes libcudart if available
    peak_bw_gbs = None
    try:
        import ctypes
        cudart = ctypes.CDLL("libcudart.so")
        mem_clock_khz = ctypes.c_int(0)
        bus_width_bits = ctypes.c_int(0)
        # cudaDevAttrMemoryClockRate=36, cudaDevAttrGlobalMemoryBusWidth=37
        rc1 = cudart.cudaDeviceGetAttribute(ctypes.byref(mem_clock_khz), 36, 0)
        rc2 = cudart.cudaDeviceGetAttribute(ctypes.byref(bus_width_bits), 37, 0)
        if rc1 == 0 and rc2 == 0 and mem_clock_khz.value > 0 and bus_width_bits.value > 0:
            peak_bw_gbs = round(
                2.0 * mem_clock_khz.value * 1e3 * (bus_width_bits.value / 8.0) / 1e9, 2
            )
    except Exception:
        pass

    # 1 GiB buffer (> 9x 112 MiB L2)
    n_bytes = 1024 * 1024 * 1024
    buf_a = torch.ones(n_bytes // 4, dtype=torch.float32, device="cuda")
    buf_b = torch.empty_like(buf_a)

    # Read-only reduction: reads 1 GiB
    ro_stats = time_cuda_fn(lambda: buf_a.sum(), warmup=warmup, iters=iters)
    ro_bw_gbs = (n_bytes / 1e9) / (ro_stats["p50_ms"] / 1e3)

    # Device-to-device copy: reads 1 GiB + writes 1 GiB = 2 GiB
    cp_stats = time_cuda_fn(lambda: buf_b.copy_(buf_a), warmup=warmup, iters=iters)
    cp_bw_gbs = (2.0 * n_bytes / 1e9) / (cp_stats["p50_ms"] / 1e3)

    del buf_a, buf_b
    torch.cuda.empty_cache()

    return {
        "device_name": props.name,
        "sm": f"{props.major}.{props.minor}",
        "sm_count": props.multi_processor_count,
        "l2_cache_mib": round(l2_bytes / (1024 * 1024), 2),
        "theoretical_peak_bw_gbs": peak_bw_gbs,
        "empirical_readonly_bw_gbs": round(ro_bw_gbs, 2),
        "empirical_readonly_p50_ms": ro_stats["p50_ms"],
        "empirical_copy_bw_gbs": round(cp_bw_gbs, 2),
        "empirical_copy_p50_ms": cp_stats["p50_ms"],
    }


def bench_32l_linear(
    batches: list[int],
    ref_ro_bw: float,
    peak_bw: float | None,
    *,
    warmup: int,
    iters: int,
    use_cuda_graph: bool,
    include_cutlass: bool,
    include_bf16: bool,
) -> list[dict[str, Any]]:
    import torch
    import torch.nn.functional as F

    ops = None
    if include_cutlass:
        try:
            from vllm import _custom_ops as vllm_ops
            ops = vllm_ops
        except Exception as exc:
            print(f"[WARN] Could not import vllm._custom_ops ({exc}); skipping cutlass/act_quant.", file=sys.stderr)

    # Allocate 32 independent FP8 weight layers (6.98 GB >> 112 MiB L2 => naturally cold L2)
    fp8_dtype = torch.float8_e4m3fn
    w_fp8_layers = []
    w_scale_layers = []
    for _ in range(NUM_LAYERS):
        layer_w = []
        layer_s = []
        for _, in_f, out_f in LAYER_LINEAR_SHAPES:
            # Column-major [in_f, out_f] via contiguous (out_f, in_f).t() as required by torch._scaled_mm
            w = torch.randn((out_f, in_f), dtype=torch.bfloat16, device="cuda").to(fp8_dtype).t()
            s = torch.full((1, out_f), 1.0, dtype=torch.float32, device="cuda")
            layer_w.append(w)
            layer_s.append(s)
        w_fp8_layers.append(layer_w)
        w_scale_layers.append(layer_s)

    results: list[dict[str, Any]] = []

    for b in batches:
        # Prepare activations per shape
        x_bf16 = [torch.randn((b, in_f), dtype=torch.bfloat16, device="cuda") for _, in_f, _ in LAYER_LINEAR_SHAPES]
        x_fp8 = [x.to(fp8_dtype) for x in x_bf16]
        x_scale = [torch.full((b, 1), 1.0, dtype=torch.float32, device="cuda") for _ in LAYER_LINEAR_SHAPES]

        # Theoretical minimum bytes for 32 layers of W8A8-FP8 Linear:
        # Read W (FP8, 1B) + Read X (FP8, 1B) + Read scales (FP32, 4B) + Write Y (BF16, 2B)
        gemm_bytes_1l = sum(
            in_f * out_f * 1 + b * in_f * 1 + (b + out_f) * 4 + b * out_f * 2
            for _, in_f, out_f in LAYER_LINEAR_SHAPES
        )
        gemm_bytes_32l = NUM_LAYERS * gemm_bytes_1l

        # With dynamic activation quant (reads BF16 X (2B) + writes FP8 X (1B) + scale (4B))
        quant_extra_bytes_32l = NUM_LAYERS * sum(
            b * in_f * (2 + 1) + b * 4 for _, in_f, _ in LAYER_LINEAR_SHAPES
        )

        # 1) Pure cuBLASLt torch._scaled_mm
        def run_cublaslt_pure() -> None:
            for l_idx in range(NUM_LAYERS):
                lw = w_fp8_layers[l_idx]
                ls = w_scale_layers[l_idx]
                for j in range(4):
                    torch._scaled_mm(
                        x_fp8[j], lw[j],
                        scale_a=x_scale[j], scale_b=ls[j],
                        out_dtype=torch.bfloat16,
                    )

        fn_pure = capture_cuda_graph(run_cublaslt_pure) if use_cuda_graph else run_cublaslt_pure
        st_pure = time_cuda_fn(fn_pure, warmup=warmup, iters=iters)
        bw_pure = (gemm_bytes_32l / 1e9) / (st_pure["p50_ms"] / 1e3)
        results.append({
            "op": "fp8_32l_cublaslt_pure",
            "batch": b,
            "cuda_graph": use_cuda_graph,
            "min_bytes_gb": round(gemm_bytes_32l / 1e9, 4),
            **st_pure,
            "effective_bw_gbs": round(bw_pure, 2),
            "pct_of_empirical_ro": round(100.0 * bw_pure / ref_ro_bw, 2),
            "pct_of_theoretical_peak": round(100.0 * bw_pure / peak_bw, 2) if peak_bw else None,
        })

        # 2) Dynamic FP8 act quant + cuBLASLt torch._scaled_mm (matches live vLLM W8A8 path)
        if ops is not None and hasattr(ops, "scaled_fp8_quant"):
            def run_cublaslt_e2e() -> None:
                for l_idx in range(NUM_LAYERS):
                    lw = w_fp8_layers[l_idx]
                    ls = w_scale_layers[l_idx]
                    for j in range(4):
                        q_x, s_x = ops.scaled_fp8_quant(x_bf16[j], use_per_token_if_dynamic=True)
                        torch._scaled_mm(
                            q_x, lw[j],
                            scale_a=s_x, scale_b=ls[j],
                            out_dtype=torch.bfloat16,
                        )

            fn_e2e = capture_cuda_graph(run_cublaslt_e2e) if use_cuda_graph else run_cublaslt_e2e
            st_e2e = time_cuda_fn(fn_e2e, warmup=warmup, iters=iters)
            tot_bytes = gemm_bytes_32l + quant_extra_bytes_32l
            bw_e2e = (tot_bytes / 1e9) / (st_e2e["p50_ms"] / 1e3)
            results.append({
                "op": "fp8_32l_cublaslt_with_act_quant",
                "batch": b,
                "cuda_graph": use_cuda_graph,
                "min_bytes_gb": round(tot_bytes / 1e9, 4),
                **st_e2e,
                "effective_bw_gbs": round(bw_e2e, 2),
                "pct_of_empirical_ro": round(100.0 * bw_e2e / ref_ro_bw, 2),
                "pct_of_theoretical_peak": round(100.0 * bw_e2e / peak_bw, 2) if peak_bw else None,
            })

        # 3) Baseline vLLM ops.cutlass_scaled_mm (pure)
        if ops is not None and hasattr(ops, "cutlass_scaled_mm"):
            out_bufs = [torch.empty((b, out_f), dtype=torch.bfloat16, device="cuda") for _, _, out_f in LAYER_LINEAR_SHAPES]

            def run_cutlass_pure() -> None:
                for l_idx in range(NUM_LAYERS):
                    lw = w_fp8_layers[l_idx]
                    ls = w_scale_layers[l_idx]
                    for j in range(4):
                        ops.cutlass_scaled_mm(out_bufs[j], x_fp8[j], lw[j], x_scale[j], ls[j])

            try:
                fn_cut = capture_cuda_graph(run_cutlass_pure) if use_cuda_graph else run_cutlass_pure
                st_cut = time_cuda_fn(fn_cut, warmup=warmup, iters=iters)
                bw_cut = (gemm_bytes_32l / 1e9) / (st_cut["p50_ms"] / 1e3)
                results.append({
                    "op": "fp8_32l_cutlass_pure",
                    "batch": b,
                    "cuda_graph": use_cuda_graph,
                    "min_bytes_gb": round(gemm_bytes_32l / 1e9, 4),
                    **st_cut,
                    "effective_bw_gbs": round(bw_cut, 2),
                    "pct_of_empirical_ro": round(100.0 * bw_cut / ref_ro_bw, 2),
                    "pct_of_theoretical_peak": round(100.0 * bw_cut / peak_bw, 2) if peak_bw else None,
                })
            except Exception as exc:
                print(f"[WARN] cutlass_scaled_mm failed at B={b}: {exc}", file=sys.stderr)

    del w_fp8_layers, w_scale_layers
    torch.cuda.empty_cache()

    # Optional BF16 reference (13.96 GB weights)
    if include_bf16:
        w_bf16_layers = [
            [torch.randn((out_f, in_f), dtype=torch.bfloat16, device="cuda") for _, in_f, out_f in LAYER_LINEAR_SHAPES]
            for _ in range(NUM_LAYERS)
        ]
        for b in batches:
            x_bf16 = [torch.randn((b, in_f), dtype=torch.bfloat16, device="cuda") for _, in_f, _ in LAYER_LINEAR_SHAPES]
            bf16_bytes_32l = NUM_LAYERS * sum(
                (in_f * out_f + b * in_f + b * out_f) * 2
                for _, in_f, out_f in LAYER_LINEAR_SHAPES
            )

            def run_bf16() -> None:
                for l_idx in range(NUM_LAYERS):
                    lw = w_bf16_layers[l_idx]
                    for j in range(4):
                        F.linear(x_bf16[j], lw[j])

            fn_b16 = capture_cuda_graph(run_bf16) if use_cuda_graph else run_bf16
            st_b16 = time_cuda_fn(fn_b16, warmup=warmup, iters=iters)
            bw_b16 = (bf16_bytes_32l / 1e9) / (st_b16["p50_ms"] / 1e3)
            results.append({
                "op": "bf16_32l_cublas",
                "batch": b,
                "cuda_graph": use_cuda_graph,
                "min_bytes_gb": round(bf16_bytes_32l / 1e9, 4),
                **st_b16,
                "effective_bw_gbs": round(bw_b16, 2),
                "pct_of_empirical_ro": round(100.0 * bw_b16 / ref_ro_bw, 2),
                "pct_of_theoretical_peak": round(100.0 * bw_b16 / peak_bw, 2) if peak_bw else None,
            })
        del w_bf16_layers
        torch.cuda.empty_cache()

    return results


def bench_32l_flashinfer_decode(
    configs: list[tuple[int, int]],
    kv_dtypes: list[str],
    ref_ro_bw: float,
    peak_bw: float | None,
    *,
    page_size: int = 16,
    warmup: int,
    iters: int,
    use_cuda_graph: bool,
    tensor_core_modes: list[bool],
) -> list[dict[str, Any]]:
    import torch
    import flashinfer

    # 256 MiB L2 flush buffer (> 2x 112 MiB SM120 L2) used whenever total KV < 512 MiB
    l2_flush_buf = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.float32, device="cuda")

    def flush_l2() -> None:
        l2_flush_buf.zero_()

    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    results: list[dict[str, Any]] = []

    for kv_dt_name in kv_dtypes:
        kv_dtype = torch.float8_e4m3fn if kv_dt_name == "fp8" else torch.bfloat16
        kv_elem_bytes = 1 if kv_dt_name == "fp8" else 2

        for batch, seq_len in configs:
            pages_per_req = (seq_len + page_size - 1) // page_size
            last_page_len_val = ((seq_len - 1) % page_size) + 1
            total_pages = batch * pages_per_req

            # Allocate 32 independent KV cache layers: (total_pages, 2, page_size, num_kv_heads, head_dim)
            kv_layers = [
                torch.randn(
                    (total_pages, 2, page_size, NUM_KV_HEADS, HEAD_DIM),
                    dtype=torch.bfloat16,
                    device="cuda",
                ).to(kv_dtype)
                for _ in range(NUM_LAYERS)
            ]
            q = torch.randn((batch, NUM_QO_HEADS, HEAD_DIM), dtype=torch.bfloat16, device="cuda")

            indptr = torch.arange(0, batch + 1, dtype=torch.int32, device="cuda") * pages_per_req
            indices = torch.arange(0, total_pages, dtype=torch.int32, device="cuda")
            last_page_len = torch.full((batch,), last_page_len_val, dtype=torch.int32, device="cuda")

            # Exact theoretical minimum traffic across 32 layers:
            # Read K,V (batch * seq_len * 2 * NUM_KV_HEADS * HEAD_DIM * kv_elem_bytes)
            # + Read Q (batch * NUM_QO_HEADS * HEAD_DIM * 2)
            # + Write O (batch * NUM_QO_HEADS * HEAD_DIM * 2)
            kv_bytes_1l = batch * seq_len * 2 * NUM_KV_HEADS * HEAD_DIM * kv_elem_bytes
            qo_bytes_1l = batch * NUM_QO_HEADS * HEAD_DIM * 2 * 2
            total_bytes_32l = NUM_LAYERS * (kv_bytes_1l + qo_bytes_1l)

            # Only need explicit L2 flush if total 32-layer KV footprint < 512 MiB
            need_flush = (total_bytes_32l < 512 * 1024 * 1024)
            flusher = flush_l2 if need_flush else None

            for use_tc in tensor_core_modes:
                tag = f"flashinfer_32l_{kv_dt_name}_{'tc' if use_tc else 'cuda'}"
                try:
                    if use_cuda_graph:
                        wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                            workspace,
                            kv_layout="NHD",
                            use_cuda_graph=True,
                            use_tensor_cores=use_tc,
                            paged_kv_indptr_buffer=indptr,
                            paged_kv_indices_buffer=indices,
                            paged_kv_last_page_len_buffer=last_page_len,
                        )
                    else:
                        wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                            workspace,
                            kv_layout="NHD",
                            use_cuda_graph=False,
                            use_tensor_cores=use_tc,
                        )

                    wrapper.plan(
                        indptr,
                        indices,
                        last_page_len,
                        NUM_QO_HEADS,
                        NUM_KV_HEADS,
                        HEAD_DIM,
                        page_size,
                        pos_encoding_mode="NONE",
                        q_data_type=torch.bfloat16,
                        kv_data_type=kv_dtype,
                    )

                    def run_32l_attn() -> None:
                        for l_idx in range(NUM_LAYERS):
                            wrapper.run(q, kv_layers[l_idx], k_scale=1.0, v_scale=1.0)

                    fn_attn = capture_cuda_graph(run_32l_attn) if use_cuda_graph else run_32l_attn
                    st = time_cuda_fn(fn_attn, warmup=warmup, iters=iters, flush_fn=flusher)
                    eff_bw = (total_bytes_32l / 1e9) / (st["p50_ms"] / 1e3)
                    results.append({
                        "op": tag,
                        "kv_dtype": kv_dt_name,
                        "use_tensor_cores": use_tc,
                        "batch": batch,
                        "seq_len": seq_len,
                        "cuda_graph": use_cuda_graph,
                        "l2_flushed": need_flush,
                        "min_bytes_gb": round(total_bytes_32l / 1e9, 4),
                        **st,
                        "effective_bw_gbs": round(eff_bw, 2),
                        "pct_of_empirical_ro": round(100.0 * eff_bw / ref_ro_bw, 2),
                        "pct_of_theoretical_peak": round(100.0 * eff_bw / peak_bw, 2) if peak_bw else None,
                    })
                except Exception as exc:
                    print(f"[WARN] {tag} B={batch} L={seq_len} failed: {exc}", file=sys.stderr)

            del kv_layers, q, indptr, indices, last_page_len
            torch.cuda.empty_cache()

    del l2_flush_buf, workspace
    torch.cuda.empty_cache()
    return results


def parse_attn_configs(raw: str) -> list[tuple[int, int]]:
    out = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        b_s, l_s = item.lower().split("x")
        out.append((int(b_s), int(l_s)))
    return out


def print_summary(hw: dict[str, Any], linear: list[dict[str, Any]], attn: list[dict[str, Any]]) -> None:
    print("\n================ HARDWARE REFERENCE ================")
    print(
        f"GPU: {hw['device_name']} (SM {hw['sm']}, {hw['sm_count']} SMs, L2={hw['l2_cache_mib']} MiB)\n"
        f"Theoretical Peak BW: {hw['theoretical_peak_bw_gbs']} GB/s | "
        f"Empirical 1GiB Read-Only: {hw['empirical_readonly_bw_gbs']} GB/s ({hw['empirical_readonly_p50_ms']} ms) | "
        f"Empirical 1GiB Copy: {hw['empirical_copy_bw_gbs']} GB/s ({hw['empirical_copy_p50_ms']} ms)"
    )

    if linear:
        print("\n================ 32L LINEAR (LLAMA-3.1-8B) ================")
        print(f"{'Op':<34} {'B':>4} {'Bytes(GB)':>10} {'P50(ms)':>9} {'EffBW(GB/s)':>12} {'%EmpRO':>8} {'%Peak':>7}")
        print("-" * 92)
        for r in linear:
            pk = f"{r['pct_of_theoretical_peak']:6.1f}%" if r["pct_of_theoretical_peak"] is not None else "   n/a"
            print(
                f"{r['op']:<34} {r['batch']:>4} {r['min_bytes_gb']:>10.3f} {r['p50_ms']:>9.3f} "
                f"{r['effective_bw_gbs']:>12.1f} {r['pct_of_empirical_ro']:>7.1f}% {pk}"
            )

    if attn:
        print("\n================ 32L FLASHINFER DECODE (LLAMA-3.1-8B GQA 32Q/8KV) ================")
        print(f"{'Op':<28} {'BxL':>10} {'Bytes(GB)':>10} {'P50(ms)':>9} {'EffBW(GB/s)':>12} {'%EmpRO':>8} {'%Peak':>7} {'Flush'}")
        print("-" * 96)
        for r in attn:
            pk = f"{r['pct_of_theoretical_peak']:6.1f}%" if r["pct_of_theoretical_peak"] is not None else "   n/a"
            bxl = f"{r['batch']}x{r['seq_len']}"
            print(
                f"{r['op']:<28} {bxl:>10} {r['min_bytes_gb']:>10.3f} {r['p50_ms']:>9.3f} "
                f"{r['effective_bw_gbs']:>12.1f} {r['pct_of_empirical_ro']:>7.1f}% {pk}  {r['l2_flushed']}"
            )


def main() -> None:
    ap = argparse.ArgumentParser(description="L2-safe CUDA Event effective bandwidth microbenchmark")
    ap.add_argument("--gpu", type=int, default=0, help="Physical GPU index to benchmark (default: 0)")
    ap.add_argument("--force", action="store_true", help="Run even if GPU is currently busy (NOT recommended)")
    ap.add_argument("--batches", type=str, default="1,8,16,32,64,128", help="Comma-separated GEMM batch sizes")
    ap.add_argument(
        "--attn-configs",
        type=str,
        default="32x512,64x1024,64x2048,100x1800,100x2500",
        help="Comma-separated BxL configs for FlashInfer Decode",
    )
    ap.add_argument("--kv-dtypes", type=str, default="fp8,bf16", help="KV dtypes: fp8,bf16")
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graph capture")
    ap.add_argument("--no-cutlass", action="store_true", help="Skip vLLM ops.cutlass_scaled_mm comparison")
    ap.add_argument("--no-bf16-linear", action="store_true", help="Skip BF16 F.linear reference")
    ap.add_argument("--tc-only", action="store_true", help="Only run FlashInfer with use_tensor_cores=True")
    ap.add_argument(
        "--output",
        type=Path,
        default=Path("results/effective_bw_microbench/result.json"),
    )
    args = ap.parse_args()

    pre_gpu = check_gpu_idle(args.gpu, args.force)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(0)

    hw = bench_hardware_reference(warmup=args.warmup, iters=args.iters)
    batches = [int(x.strip()) for x in args.batches.split(",") if x.strip()]
    attn_cfgs = parse_attn_configs(args.attn_configs)
    kv_dtypes = [x.strip().lower() for x in args.kv_dtypes.split(",") if x.strip()]
    use_cg = not args.no_cuda_graph
    tc_modes = [True] if args.tc_only else [False, True]

    linear_res = bench_32l_linear(
        batches,
        hw["empirical_readonly_bw_gbs"],
        hw["theoretical_peak_bw_gbs"],
        warmup=args.warmup,
        iters=args.iters,
        use_cuda_graph=use_cg,
        include_cutlass=not args.no_cutlass,
        include_bf16=not args.no_bf16_linear,
    )
    attn_res = bench_32l_flashinfer_decode(
        attn_cfgs,
        kv_dtypes,
        hw["empirical_readonly_bw_gbs"],
        hw["theoretical_peak_bw_gbs"],
        warmup=args.warmup,
        iters=args.iters,
        use_cuda_graph=use_cg,
        tensor_core_modes=tc_modes,
    )

    print_summary(hw, linear_res, attn_res)

    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pre_gpu_check": pre_gpu,
        "hardware": hw,
        "linear_32l": linear_res,
        "flashinfer_decode_32l": attn_res,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved full JSON results -> {args.output}")


if __name__ == "__main__":
    main()

