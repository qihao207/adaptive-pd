#!/usr/bin/env python3
# Modified for Adaptive PD. Based on freelulul/vllm-ppd (Apache-2.0).
"""
Comprehensive Proxy Server for All 17 GPU Configurations.

This proxy handles routing for:
- Pure Replica (4R)
- Pure Disaggregated (1P+3D, 2P+2D, etc.)
- Hybrid (1R+1P+2D, etc.)

Key features:
- Automatic instance discovery via ZMQ
- Cache affinity for multi-turn conversations
- Flexible routing based on server types (P, D, pD, R)
- Statistics collection
- Dynamic PPD mode: Uses benchmark data to decide when PPD is beneficial

Usage:
    python comprehensive_proxy.py --config 2P_2D --http-port 10001 --zmq-port 30001

    # With dynamic PPD mode:
    python comprehensive_proxy.py --config 2P_2D --enable-ppd-mode --ppd-benchmark-path results/comprehensive
"""

import argparse
import asyncio
from collections import deque
import json
import hashlib
import hmac
import logging
import os
import random
import socket
import sys
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import aiohttp
import msgpack
import zmq
from quart import Quart, request, Response, g

# Add project root to path for optimizer imports
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
from ppd.inflight_load import InflightLoad
from ppd.kv_index import KVBlockIndex
from ppd.deadline import PacedDispatchQueue, default_ttft_deadline_ms
from ppd.migration import ProgressiveRoleMigrator
from ppd.path_cost import KVCachePathCostRouter
from ppd.embedded_gateway import (
    EmbeddedAdaptiveGateway,
    GatewayRequestContext,
    _normalize_token_ids,
    extract_tokens_and_lengths,
    extract_usage_from_dict,
)


# Global state - instances by type
prefill_instances: Dict[str, Tuple[str, float]] = {}  # http_addr -> (zmq_addr, stamp)
decode_instances: Dict[str, Tuple[str, float]] = {}   # D instances
ppd_decode_instances: Dict[str, Tuple[str, float]] = {}  # pD instances
replica_instances: Dict[str, float] = {}  # http_addr -> stamp

# Locks
prefill_cv = threading.Condition()
decode_cv = threading.Condition()
ppd_decode_cv = threading.Condition()
replica_cv = threading.Condition()

# Conversation tracking
# Key: conv_hash, Value: (turn_count, last_access, assigned_servers)
# assigned_servers: {"prefill": addr, "decode": addr, "replica": addr}
conversation_state: Dict[str, Tuple[int, float, Dict[str, str]]] = {}
conversation_short_flags: Dict[str, bool] = {}
conversation_lock = threading.Lock()

# Statistics
stats = {
    "total_requests": 0,
    "turn1_requests": 0,
    "turn2plus_requests": 0,
    "pd_requests": 0,
    "ppd_requests": 0,
    "ppd_direct_requests": 0,
    "ppd_dynamic_requests": 0,  # PPD mode enabled by dynamic decision engine
    "replica_requests": 0,
    "cache_affinity_hits": 0,
    "cache_affinity_misses": 0,
    "adaptive_prefix_likely": 0,
    "adaptive_prefix_unavailable": 0,
    "load_router_affinity": 0,
    "load_router_least_inflight": 0,
    "load_router_overloaded_owner": 0,
    "load_router_skipped_short": 0,
    "load_router_short_first_local": 0,
    "load_router_short_first_fallback_pd": 0,
    "dual_gpu2_p_offload": 0,
}
stats_lock = threading.Lock()

# Instantaneous routing load estimate used by the server's C experiments.
_request_arrivals = deque(maxlen=10000)
QPS_WINDOW_SEC = 10.0


def _record_arrival():
    _request_arrivals.append(time.time())


def _estimate_current_qps() -> float:
    now = time.time()
    cutoff = now - QPS_WINDOW_SEC
    while _request_arrivals and _request_arrivals[0] < cutoff:
        _request_arrivals.popleft()
    span = min(QPS_WINDOW_SEC, max(1.0, now - (_request_arrivals[0] if _request_arrivals else now)))
    return len(_request_arrivals) / span

# Configuration
CONFIG_NAME = "2P_2D"
_CONFIG_EPOCH = 0
PROGRESSIVE_MIGRATION_DEFAULT = os.environ.get("PPD_PROGRESSIVE_MIGRATION", "0") == "1"
ROLE_MIGRATOR = ProgressiveRoleMigrator(
    tpot_soft_ms=float(os.environ.get("PPD_MIGRATION_TPOT_SOFT_MS", "27.5")),
    tpot_hard_ms=float(os.environ.get("PPD_MIGRATION_TPOT_HARD_MS", "30.0")),
    max_duration_s=float(os.environ.get("PPD_MIGRATION_MAX_SEC", "12.0")),
    reverse_max_duration_s=float(os.environ.get("PPD_MIGRATION_REVERSE_MAX_SEC", "3.0")),
    max_cost_bias_ms=float(os.environ.get("PPD_MIGRATION_COST_BIAS_MS", "0.0")),
)


def _gpu2_addr_from_registries() -> Optional[str]:
    with prefill_cv:
        for addr in prefill_instances:
            if _get_port_from_addr(addr) == 8201:
                return addr
    with decode_cv:
        for addr in decode_instances:
            if _get_port_from_addr(addr) == 8201:
                return addr
    return None

DEADLINE_SCHED_ENABLED = os.environ.get("PPD_DEADLINE_SCHED_ENABLED", "0") == "1"
DEADLINE_SHORT_SLO_MS = float(os.environ.get("PPD_SHORT_TTFT_SLO_MS", "500.0"))
DEADLINE_LONG_SLO_MS = float(os.environ.get("PPD_LONG_TTFT_SLO_MS", "3000.0"))
DEADLINE_SHORT_MAX_TOKENS = int(os.environ.get("PPD_DEADLINE_SHORT_MAX_TOKENS", "512"))

_GPU2_MIG_ACTIVE_DISPATCH = 0
_GPU2_MIG_QUEUE = PacedDispatchQueue()


async def _acquire_gpu2_migration_slot(
    gpu2_addr: str,
    *,
    deadline_mono: Optional[float] = None,
) -> tuple[bool, str]:
    """Strict FIFO (or EDF when DEADLINE_SCHED_ENABLED) paced dispatch for GPU2 migration."""
    global _GPU2_MIG_ACTIVE_DISPATCH
    priority = deadline_mono if (DEADLINE_SCHED_ENABLED and deadline_mono is not None) else None
    entry = _GPU2_MIG_QUEUE.enqueue(priority=priority)
    waited_once = False
    try:
        while True:
            rem_dec = LOAD_ROUTER.snapshot().get(gpu2_addr, {}).get("requests", 0)
            ti = LOAD_ROUTER.tpot_summary().get(gpu2_addr)
            g2_tpot = ti["tpot_ewma_ms"] if (ti and ti.get("samples", 0) >= 2) else None
            active, cap, gap_ms, stage = ROLE_MIGRATOR.get_pacing_policy(
                legacy_decode=rem_dec, gpu2_tpot_ms=g2_tpot
            )
            if not active or cap is None:
                _GPU2_MIG_QUEUE.pop_head_if(entry)
                _GPU2_MIG_QUEUE.wake_all()
                return False, "steady"

            if _GPU2_MIG_QUEUE.is_head(entry) and _GPU2_MIG_ACTIVE_DISPATCH < cap:
                rem_gap = ROLE_MIGRATOR.remaining_gap_sec(gap_ms)
                if rem_gap <= 0.002:
                    _GPU2_MIG_QUEUE.pop_head_if(entry)
                    _GPU2_MIG_ACTIVE_DISPATCH += 1
                    ROLE_MIGRATOR.consume_gpu2_prefill()
                    with stats_lock:
                        stats["migration_gpu2_p_admitted"] = stats.get("migration_gpu2_p_admitted", 0) + 1
                    if _GPU2_MIG_ACTIVE_DISPATCH < cap:
                        _GPU2_MIG_QUEUE.wake_head()
                    return True, stage
                if not waited_once:
                    waited_once = True
                    ROLE_MIGRATOR.record_paced_wait()
                await asyncio.sleep(min(rem_gap, 0.08))
                continue

            if not waited_once:
                waited_once = True
                ROLE_MIGRATOR.record_paced_wait()
                with stats_lock:
                    stats["migration_gpu2_p_paced"] = stats.get("migration_gpu2_p_paced", 0) + 1
            fut = entry[2]
            if fut.done():
                # Re-arm fresh future while preserving exact heap position (no starvation!).
                new_fut = asyncio.get_running_loop().create_future()
                new_entry = (entry[0], entry[1], new_fut)
                _GPU2_MIG_QUEUE.pop_head_if(entry)
                import heapq as _hq
                _hq.heappush(_GPU2_MIG_QUEUE._waiters, new_entry)
                entry = new_entry
                fut = new_fut
            try:
                await asyncio.wait_for(asyncio.shield(fut), timeout=0.08)
            except asyncio.TimeoutError:
                pass
    except BaseException:
        _GPU2_MIG_QUEUE.pop_head_if(entry)
        _GPU2_MIG_QUEUE.wake_head()
        raise


async def _release_gpu2_migration_slot(gpu2_addr: str) -> None:
    global _GPU2_MIG_ACTIVE_DISPATCH
    ROLE_MIGRATOR.notify_gpu2_prefill_done(gpu2_addr)
    _GPU2_MIG_ACTIVE_DISPATCH = max(0, _GPU2_MIG_ACTIVE_DISPATCH - 1)
    _GPU2_MIG_QUEUE.wake_head()
CONVERSATION_TTL = 3600
DEFAULT_PING_SECONDS = 5

# Dynamic PPD mode configuration
ENABLE_PPD_MODE = False
PPD_DECISION_ENGINE = None
PPD_DECISION_LOG: List[dict] = []  # Log of PPD decisions for analysis
PPD_LOG_LOCK = threading.Lock()

# Three-GPU length-aware hybrid. Thresholds use the proxy's token estimate.
HYBRID_SHORT_THRESHOLD = 512
HYBRID_LOCAL_APPEND_THRESHOLD = 512
HYBRID_PROMOTE_THRESHOLD = 1024
C_DECODE_BALANCE = os.environ.get("C_DECODE_BALANCE", "hash")
C_DECODE_GPU1_WEIGHT = int(os.environ.get("C_DECODE_GPU1_WEIGHT", "2"))
C_FIRST_LOCAL_THRESHOLD = int(os.environ.get("C_FIRST_LOCAL_THRESHOLD", "0"))
C_DECODE_NEXT = 0
C_DECODE_LOCK = threading.Lock()
LOAD_ROUTER_ENABLED = os.environ.get("PPD_LOAD_AWARE_ROUTING") == "1"
LOAD_ROUTER_MIN_INPUT_TOKENS = int(os.environ.get("PPD_LOAD_AWARE_MIN_INPUT_TOKENS", "1024"))
LOAD_ROUTER_FIRST_LOCAL_MAX_TOKENS = int(os.environ.get("PPD_LOAD_ROUTER_FIRST_LOCAL_MAX_TOKENS", "256"))
LOAD_ROUTER_FIRST_LOCAL_MAX_REQS = int(os.environ.get("PPD_LOAD_ROUTER_FIRST_LOCAL_MAX_REQS", "32"))
LOAD_ROUTER_FIRST_LOCAL_MAX_TPOT_MS = float(os.environ.get("PPD_LOAD_ROUTER_FIRST_LOCAL_MAX_TPOT_MS", "24.0"))
LOAD_ROUTER = InflightLoad(gpu2_weight=float(os.environ.get("PPD_GPU2_LOAD_WEIGHT", "1")))
DUAL_GPU2_OFFLOAD_P = (os.environ.get("PPD_DUAL_ROLE_GPU2") == "1"
                       and os.environ.get("PPD_DUAL_GPU2_OFFLOAD_P") == "1")
DUAL_GPU2_OFFLOAD_MIN_TOKENS = int(os.environ.get("PPD_DUAL_GPU2_OFFLOAD_MIN_TOKENS", "2048"))
DUAL_GPU2_MAX_P_INFLIGHT = int(os.environ.get("PPD_DUAL_GPU2_MAX_P_INFLIGHT", "1"))
DUAL_GPU2_MAX_TPOT_MS = float(os.environ.get("PPD_DUAL_GPU2_MAX_TPOT_MS", "30.0"))
PD_LOCAL_LONG_OFFLOAD = os.environ.get("PPD_PD_LOCAL_LONG_OFFLOAD", "0") == "1"
PD_LOCAL_LONG_MIN_TOKENS = int(os.environ.get("PPD_PD_LOCAL_LONG_MIN_TOKENS", "512"))
PD_LOCAL_LONG_MAX_TPOT_MS = float(os.environ.get("PPD_PD_LOCAL_LONG_MAX_TPOT_MS", "24.0"))
SHORT_LOCAL_2P1D = os.environ.get("PPD_2P1D_SHORT_LOCAL", "0") == "1"
SHORT_LOCAL_2P1D_MAX_TOKENS = int(os.environ.get("PPD_2P1D_SHORT_LOCAL_MAX_TOKENS", "512"))
SHORT_LOCAL_2P1D_MAX_TPOT_MS = float(os.environ.get("PPD_2P1D_SHORT_LOCAL_MAX_TPOT_MS", "25.0"))
PATH_COST_ROUTER_ENABLED = os.environ.get("PPD_PATH_COST_ROUTER", "0") == "1"
PATH_COST_PREFILL_KV_DTYPE = os.environ.get(
    "PPD_PREFILL_KV_DTYPE", os.environ.get("PPD_KV_CACHE_DTYPE", "auto")
)
PATH_COST_DECODE_KV_DTYPE_DEFAULT = os.environ.get("PPD_KV_CACHE_DTYPE", "auto")
# KV transfer connector backend: "p2p_nccl" (vLLM 0.13 legacy) or "nixl" (vLLM V1 NixlConnector)
KV_CONNECTOR_MODE = os.environ.get("PPD_KV_CONNECTOR", "p2p_nccl").strip().lower()
PATH_COST_MAX_LOCAL_DELTA_EXPLICIT = "PPD_PATH_COST_MAX_LOCAL_DELTA" in os.environ
_DEFAULT_PCIE_BW_GBS = "11.8" if KV_CONNECTOR_MODE == "nixl" else "24.0"
_DEFAULT_KV_BASE_MS = "95.0" if KV_CONNECTOR_MODE == "nixl" else "8.0"
PATH_COST_ROUTER = KVCachePathCostRouter(
    prefill_rate_tok_s=float(os.environ.get("PPD_PATH_COST_PREFILL_RATE", "15600")),
    decode_prefill_rate_tok_s=float(os.environ.get("PPD_PATH_COST_DECODE_RATE", "15600")),
    kv_base_ms=float(os.environ.get("PPD_PATH_COST_KV_BASE_MS", _DEFAULT_KV_BASE_MS)),
    pcie_bw_gb_s=float(os.environ.get("PPD_PATH_COST_PCIE_BW_GBS", _DEFAULT_PCIE_BW_GBS)),
    tpot_slo_ms=float(os.environ.get("PPD_PATH_COST_TPOT_SLO_MS", "30.0")),
    local_tpot_guard_ms=float(os.environ.get("PPD_PATH_COST_LOCAL_TPOT_GUARD_MS", "24.5")),
    tiny_tpot_guard_ms=float(os.environ.get("PPD_PATH_COST_TINY_TPOT_GUARD_MS", "26.5")),
    tiny_tpot_hard_ms=float(os.environ.get("PPD_PATH_COST_TINY_TPOT_HARD_MS", "29.5")),
    tiny_soft_penalty_max_ms=float(os.environ.get("PPD_PATH_COST_TINY_SOFT_MAX_MS", "220.0")),
    tiny_local_delta_tokens=int(os.environ.get("PPD_PATH_COST_TINY_DELTA", "256")),
    max_local_delta_tokens=int(os.environ.get("PPD_PATH_COST_MAX_LOCAL_DELTA", "1536")),
    short_local_max_delta_tokens=int(os.environ.get("PPD_PATH_COST_SHORT_LOCAL_MAX_DELTA", "768")),
    short_local_tpot_guard_ms=float(os.environ.get("PPD_PATH_COST_SHORT_LOCAL_TPOT_GUARD_MS", "24.0")),
    stall_weight=float(os.environ.get("PPD_PATH_COST_STALL_WEIGHT", "0.08")),
    reroute_hysteresis_ms=float(os.environ.get("PPD_PATH_COST_REROUTE_HYSTERESIS_MS", "25.0")),
    busy_window_sec=float(os.environ.get("PPD_PATH_COST_BUSY_WINDOW_SEC", "0.75")),
)


_GPU2_PREDRAIN_ACTIVE = False
NIXL_PREFILL_ENDPOINTS_RAW = os.environ.get("PPD_NIXL_PREFILL_ENDPOINTS", "").strip()
NIXL_DECODE_ENDPOINTS_RAW = os.environ.get("PPD_NIXL_DECODE_ENDPOINTS", "").strip()


def build_nixl_prefill_payload(data: dict) -> dict:
    """Build vLLM V1 NixlConnector prefill request payload (max_tokens=1, do_remote_decode=True)."""
    prefill_req = data.copy()
    prefill_req["max_tokens"] = 1
    prefill_req.pop("min_tokens", None)
    if "max_completion_tokens" in prefill_req:
        prefill_req["max_completion_tokens"] = 1
    prefill_req["stream"] = False
    prefill_req.pop("stream_options", None)
    prefill_req["kv_transfer_params"] = {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "remote_engine_id": None,
        "remote_block_ids": None,
        "remote_host": None,
        "remote_port": None,
    }
    return prefill_req


def attach_nixl_decode_payload(data: dict, prefill_resp_bytes: bytes) -> tuple[dict, bool]:
    """Attach kv_transfer_params returned by a NixlConnector prefill node onto the decode request.

    Returns (decode_payload, attached_ok). Safely degrades to a plain request if
    kv_transfer_params is absent so the decode node still completes the request.
    """
    decode_req = data.copy()
    decode_req.pop("kv_transfer_params", None)
    if not prefill_resp_bytes:
        return decode_req, False
    try:
        parsed = json.loads(prefill_resp_bytes.decode("utf-8", errors="replace"))
    except ValueError:
        return decode_req, False
    kv_params = parsed.get("kv_transfer_params") if isinstance(parsed, dict) else None
    if isinstance(kv_params, dict) and kv_params:
        decode_req["kv_transfer_params"] = kv_params
        return decode_req, True
    return decode_req, False


ADAPTIVE_DECODE_DEWEIGHT_ENABLED = os.environ.get("PPD_ADAPTIVE_DECODE_DEWEIGHT", "1") == "1"
ADAPTIVE_DECODE_SLOW_RATIO = float(os.environ.get("PPD_DECODE_SLOW_RATIO", "1.12"))
ADAPTIVE_DECODE_SLOW_DIFF_MS = float(os.environ.get("PPD_DECODE_SLOW_DIFF_MS", "2.5"))
ADAPTIVE_DECODE_SLOW_SLOPE = float(os.environ.get("PPD_DECODE_SLOW_SLOPE", "5.0"))
ADAPTIVE_DECODE_SLOW_MAX_PENALTY = float(os.environ.get("PPD_DECODE_SLOW_MAX_PENALTY", "3.0"))
ADAPTIVE_DECODE_FAST_PROTECT_TPOT_MS = float(os.environ.get("PPD_DECODE_FAST_PROTECT_TPOT_MS", "26.5"))

KV_EVENT_ENDPOINTS_RAW = os.environ.get("PPD_KV_EVENT_ENDPOINTS", "").strip()
KV_EVENT_TOPIC = os.environ.get("PPD_KV_EVENT_TOPIC", "kv-events").encode("utf-8")
KV_BLOCK_INDEX: Optional[KVBlockIndex] = None
_PROXY_TOKENIZER = None
_PROXY_TOKENIZER_LOCK = threading.Lock()
_PROXY_TOKENIZER_INIT_TRIED = False


def _init_kv_event_index() -> None:
    global KV_BLOCK_INDEX
    if not KV_EVENT_ENDPOINTS_RAW or KV_BLOCK_INDEX is not None:
        return
    idx = KVBlockIndex(stale_seconds=3600.0)
    started = 0
    for item in KV_EVENT_ENDPOINTS_RAW.split(","):
        item = item.strip()
        if not item or "=" not in item:
            continue
        node_addr, endpoints = item.split("=", 1)
        node_addr = node_addr.strip()
        parts = [p.strip() for p in endpoints.split("|") if p.strip()]
        if not node_addr or not parts:
            continue
        pub_ep = parts[0]
        rep_ep = parts[1] if len(parts) > 1 else None
        idx.start_subscriber(node_addr, pub_ep, replay_endpoint=rep_ep, topic=KV_EVENT_TOPIC)
        started += 1
    if started > 0:
        KV_BLOCK_INDEX = idx
        PATH_COST_ROUTER.set_kv_index(idx)
        _get_proxy_tokenizer()  # Pre-load tokenizer at startup so first request never stalls event loop.
        print(f"[PROXY] KVBlockIndex started for {started} node(s)", flush=True)


def _get_proxy_tokenizer():
    global _PROXY_TOKENIZER, _PROXY_TOKENIZER_INIT_TRIED
    if _PROXY_TOKENIZER is not None or _PROXY_TOKENIZER_INIT_TRIED:
        return _PROXY_TOKENIZER
    with _PROXY_TOKENIZER_LOCK:
        if _PROXY_TOKENIZER is not None or _PROXY_TOKENIZER_INIT_TRIED:
            return _PROXY_TOKENIZER
        _PROXY_TOKENIZER_INIT_TRIED = True
        tok_path = (
            os.environ.get("PPD_TOKENIZER_PATH", "").strip()
            or os.environ.get("PPD_SERVED_MODEL_NAME", "").strip()
        )
        if tok_path and os.path.isdir(tok_path):
            try:
                from transformers import AutoTokenizer
                _PROXY_TOKENIZER = AutoTokenizer.from_pretrained(tok_path)
                print(f"[PROXY] Loaded tokenizer for KVBlockIndex: {tok_path}", flush=True)
            except Exception as exc:
                print(f"[PROXY] Tokenizer load skipped ({tok_path}): {exc}", flush=True)
    return _PROXY_TOKENIZER


def _extract_prompt_token_ids(payload: dict) -> Optional[list[int]]:
    if isinstance(payload.get("prompt_token_ids"), list):
        return payload["prompt_token_ids"]
    if KV_BLOCK_INDEX is None:
        return None
    tok = _get_proxy_tokenizer()
    if tok is None:
        return None
    try:
        messages = payload.get("messages")
        if isinstance(messages, list):
            return _normalize_token_ids(
                tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            )
        prompt = payload.get("prompt")
        if isinstance(prompt, str) and prompt:
            return _normalize_token_ids(tok.encode(prompt))
    except Exception:
        return None
    return None


def _apply_path_cost_topology_defaults(config_name: str) -> None:
    if PATH_COST_MAX_LOCAL_DELTA_EXPLICIT:
        return
    if config_name == "2P_1D":
        PATH_COST_ROUTER.max_local_delta_tokens = 256
    elif config_name == "1P_2D":
        PATH_COST_ROUTER.max_local_delta_tokens = 1536
_P_INFLIGHT: Dict[str, int] = {}
_P_INFLIGHT_LOCK = threading.Lock()


def _parse_decode_kv_dtypes(raw: str) -> Dict[int, str]:
    result: Dict[int, str] = {}
    for item in (raw or "").split(","):
        item = item.strip()
        if not item or ":" not in item:
            continue
        port_s, dtype_s = item.split(":", 1)
        try:
            port = int(port_s.strip())
        except ValueError:
            continue
        ds = dtype_s.strip().lower()
        if ds.startswith("fp8"):
            dtype_norm = "fp8"
        elif "nvfp4" in ds or "fp4" in ds:
            dtype_norm = "nvfp4"
        elif "turboquant" in ds or "int4" in ds:
            dtype_norm = "int4"
        else:
            dtype_norm = "bf16"
        result[port] = dtype_norm
    return result


DECODE_KV_DTYPES_BY_PORT = _parse_decode_kv_dtypes(
    os.environ.get("PPD_DECODE_KV_DTYPES", "")
)
PRECISION_BF16_SOFT_REQS = int(os.environ.get("PPD_PRECISION_BF16_SOFT_REQS", "8"))
PRECISION_BF16_SOFT_TPOT_MS = float(os.environ.get("PPD_PRECISION_BF16_SOFT_TPOT_MS", "22.0"))


def _get_decode_kv_dtype(addr: Optional[str]) -> str:
    if not addr:
        return "bf16"
    port = _get_port_from_addr(addr)
    return DECODE_KV_DTYPES_BY_PORT.get(port, "bf16")


def _is_heterogeneous_decode_pool(candidates: List[str]) -> bool:
    dtypes = {_get_decode_kv_dtype(addr) for addr in candidates}
    return len(dtypes) > 1

# Static configuration for replica ports (replicas don't use ZMQ registration)
REPLICA_PORTS_BY_CONFIG = {
    "4R": [8300, 8400, 8500, 8600],
    "3R": [8300, 8400, 8500],
    "1R_1P_1D": [8300],
    "1R_1P_2D": [8300],
    "1R_1P_1D_1pD": [8300],
    "1R_1P_2pD": [8300],
    "1R_2P_1D": [8300],
    "1R_2P_1pD": [8300],
    "2R_1P_1D": [8300, 8400],
    "2R_1P_1pD": [8300, 8400],
}

# Explicit decode port mapping: config_name -> {"D": [ports], "pD": [ports]}
# This ensures precise D vs pD distinction for mixed configurations
DECODE_PORTS_BY_CONFIG = {
    # Pure PD mode (all decode servers are D)
    "1P_1D": {"D": [8200], "pD": []},
    "2P_1D": {"D": [8200], "pD": []},
    "1P_2D": {"D": [8200, 8201], "pD": []},
    "1R_1P_1D": {"D": [8200], "pD": []},
    "1P_3D": {"D": [8200, 8201, 8202], "pD": []},
    "2P_2D": {"D": [8200, 8201], "pD": []},
    "3P_1D": {"D": [8200], "pD": []},
    "1R_1P_2D": {"D": [8200, 8201], "pD": []},
    "1R_2P_1D": {"D": [8200], "pD": []},
    "2R_1P_1D": {"D": [8200], "pD": []},

    # Pure PPD mode (all decode servers are pD)
    "1P_1pD": {"D": [], "pD": [8200]},
    "1P_3pD": {"D": [], "pD": [8200, 8201, 8202]},
    "2P_2pD": {"D": [], "pD": [8200, 8201]},
    "3P_1pD": {"D": [], "pD": [8200]},
    "1R_1P_2pD": {"D": [], "pD": [8200, 8201]},
    "1R_2P_1pD": {"D": [], "pD": [8200]},
    "2R_1P_1pD": {"D": [], "pD": [8200]},

    # Mixed D/pD configurations
    "1P_1D_1pD": {"D": [8200], "pD": [8201]},
    "1P_2D_1pD": {"D": [8200, 8201], "pD": [8202]},
    "1P_1D_2pD": {"D": [8200], "pD": [8201, 8202]},
    "2P_1D_1pD": {"D": [8200], "pD": [8201]},
    "1R_1P_1D_1pD": {"D": [8200], "pD": [8201]},
}

app = Quart(__name__)
EMBEDDED_GATEWAY: Optional[EmbeddedAdaptiveGateway] = None


def _configured_api_keys() -> List[str]:
    return [key.strip() for key in os.environ.get("PPD_API_KEYS", "").split(",")
            if key.strip()]


@app.before_request
async def authenticate_request():
    if request.path in ("/health", "/ready"):
        return None
    keys = _configured_api_keys()
    admin_key = os.environ.get("PPD_ADMIN_API_KEY", "")
    if not keys and not admin_key:
        g.tenant_id = "legacy"
        return None
    authorization = request.headers.get("Authorization", "")
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token:
        return {"error": {"message": "Bearer API key required", "code": 401}}, 401
    is_admin = bool(admin_key and hmac.compare_digest(token, admin_key))
    is_client = any(hmac.compare_digest(token, key) for key in keys)
    if not (is_admin or is_client):
        return {"error": {"message": "Invalid API key", "code": 401}}, 401
    if request.path in ("/status", "/stats", "/conversations",
                        "/conversations/reset", "/ppd-decisions",
                        "/ppd-decisions/reset", "/ppd-performance",
                        "/adaptive/config", "/adaptive/predrain",
                        "/adaptive/status", "/adaptive/switch") and not is_admin:
        return {"error": {"message": "Admin API key required", "code": 403}}, 403
    g.tenant_id = hashlib.sha256(token.encode()).hexdigest()
    return None


def _remove_oldest_instances(instances: dict, is_replica: bool = False) -> None:
    """Remove expired instances from the registry."""
    current_time = time.time()
    expired = []
    for key, value in instances.items():
        stamp = value if is_replica else value[1]
        if stamp < current_time:
            expired.append(key)
    for key in expired:
        print(f"[PROXY] Remove expired: {key}")
        instances.pop(key, None)


def _get_port_from_addr(addr: str) -> int:
    """Extract port number from address string (ip:port format)."""
    try:
        return int(addr.split(":")[-1])
    except (ValueError, IndexError):
        return 0


def _active_ports(config: str) -> tuple[set[int], set[int]]:
    if os.environ.get("PPD_DUAL_ROLE_GPU2") == "1":
        return ({8100, 8201}, {8200}) if config == "2P_1D" else ({8100}, {8200, 8201})
    return ({8100, 8101}, {8200}) if config == "2P_1D" else ({8100}, {8200, 8201})


def _is_ppd_port(port: int) -> bool:
    """Check if the given port is configured as pD (prefill-capable decode).

    Uses explicit port mapping from DECODE_PORTS_BY_CONFIG for precise D/pD distinction.
    """
    config = DECODE_PORTS_BY_CONFIG.get(CONFIG_NAME, {})
    ppd_ports = config.get("pD", [])
    return port in ppd_ports


def _listen_for_register(poller, router_socket):
    """Listen for instance registration messages."""
    while True:
        try:
            socks = dict(poller.poll(timeout=1000))
            if router_socket not in socks:
                continue

            remote_address, message = router_socket.recv_multipart()
            data = msgpack.loads(message)
            http_addr = data.get("http_address", "")
            zmq_addr = data.get("zmq_address", "")
            server_type = data.get("type", "")

            stamp = time.time() + DEFAULT_PING_SECONDS

            if server_type == "P":
                with prefill_cv:
                    if http_addr not in prefill_instances:
                        print(f"[PROXY] Add [P] HTTP:{http_addr}, ZMQ:{zmq_addr}")
                    prefill_instances[http_addr] = (zmq_addr, stamp)
                    _remove_oldest_instances(prefill_instances)

            elif server_type == "D":
                # Use explicit port mapping to determine D vs pD
                port = _get_port_from_addr(http_addr)
                is_ppd = _is_ppd_port(port)

                if is_ppd:
                    with ppd_decode_cv:
                        if http_addr not in ppd_decode_instances:
                            print(f"[PROXY] Add [pD] HTTP:{http_addr}, ZMQ:{zmq_addr}")
                        ppd_decode_instances[http_addr] = (zmq_addr, stamp)
                        _remove_oldest_instances(ppd_decode_instances)
                else:
                    with decode_cv:
                        if http_addr not in decode_instances:
                            print(f"[PROXY] Add [D] HTTP:{http_addr}, ZMQ:{zmq_addr}")
                        decode_instances[http_addr] = (zmq_addr, stamp)
                        _remove_oldest_instances(decode_instances)

            elif server_type == "R":
                with replica_cv:
                    if http_addr not in replica_instances:
                        print(f"[PROXY] Add [R] HTTP:{http_addr}")
                    replica_instances[http_addr] = stamp
                    _remove_oldest_instances(replica_instances, is_replica=True)

        except Exception as e:
            print(f"[PROXY] Registration error: {e}")


def start_service_discovery(hostname: str, port: int):
    """Start the ZMQ service discovery listener."""
    if not hostname:
        hostname = socket.gethostname()

    context = zmq.Context()
    router_socket = context.socket(zmq.ROUTER)
    router_socket.bind(f"tcp://{hostname}:{port}")

    poller = zmq.Poller()
    poller.register(router_socket, zmq.POLLIN)

    thread = threading.Thread(
        target=_listen_for_register,
        args=[poller, router_socket],
        daemon=True
    )
    thread.start()
    return thread


def register_static_replicas():
    """Register replica instances based on static configuration.

    Replicas don't use KV transfer, so they don't register via ZMQ.
    We register them statically based on the config name.
    """
    replica_ports = REPLICA_PORTS_BY_CONFIG.get(CONFIG_NAME, [])
    if not replica_ports:
        return

    # Get local IP
    local_ip = socket.gethostbyname(socket.gethostname())

    with replica_cv:
        for port in replica_ports:
            http_addr = f"{local_ip}:{port}"
            # Use a far-future timestamp so they don't expire
            replica_instances[http_addr] = time.time() + 86400 * 365
            print(f"[PROXY] Add [R] HTTP:{http_addr} (static)")


def register_static_nixl_endpoints() -> None:
    """Register P/D endpoints statically when using vLLM V1 NixlConnector.

    Unlike P2pNcclConnector, NixlConnector instances do not register over Proxy ZMQ;
    they exchange side-channel metadata via kv_transfer_params per request.
    """
    if KV_CONNECTOR_MODE != "nixl":
        return

    far_future = time.time() + 86400 * 365
    p_eps = [ep.strip() for ep in NIXL_PREFILL_ENDPOINTS_RAW.split(",") if ep.strip()]
    d_eps = [ep.strip() for ep in NIXL_DECODE_ENDPOINTS_RAW.split(",") if ep.strip()]

    dual_gpu2 = os.environ.get("PPD_DUAL_ROLE_GPU2") == "1"
    if not p_eps and not d_eps:
        if CONFIG_NAME == "1P_2D":
            p_eps = ["127.0.0.1:8100"]
            if dual_gpu2:
                p_eps.append("127.0.0.1:8201")
            d_eps = ["127.0.0.1:8200", "127.0.0.1:8201"]
        elif CONFIG_NAME == "2P_1D":
            p_eps = ["127.0.0.1:8100", "127.0.0.1:8201" if dual_gpu2 else "127.0.0.1:8101"]
            d_eps = ["127.0.0.1:8200"]
            if dual_gpu2:
                d_eps.append("127.0.0.1:8201")

    with prefill_cv:
        for ep in p_eps:
            prefill_instances[ep] = ("nixl", far_future)
            print(f"[PROXY] Add [P/NIXL] HTTP:{ep} (static)")
    with decode_cv:
        for ep in d_eps:
            decode_instances[ep] = ("nixl", far_future)
            print(f"[PROXY] Add [D/NIXL] HTTP:{ep} (static)")


def estimate_token_count(text: str) -> int:
    """Estimate token count from text (rough approximation: ~4 chars per token)."""
    if not text:
        return 0
    return len(text) // 4


def extract_request_features(data: dict) -> Tuple[int, int, int]:
    """Extract request features for PPD decision.

    Returns:
        (input_tokens, output_tokens, context_tokens)
        - input_tokens: Estimated new tokens in current turn
        - output_tokens: max_tokens parameter (expected output)
        - context_tokens: Estimated tokens from conversation history
    """
    # Get output tokens from max_tokens parameter
    output_tokens = data.get("max_tokens", 128)
    if "max_completion_tokens" in data:
        output_tokens = data.get("max_completion_tokens", output_tokens)

    # Extract prompt/messages
    if "messages" in data:
        messages = data.get("messages", [])
        # Count context from previous messages
        context_tokens = 0
        current_input_tokens = 0
        for i, msg in enumerate(messages):
            content = msg.get("content", "")
            tokens = estimate_token_count(content)
            if i == len(messages) - 1 and msg.get("role") == "user":
                current_input_tokens = tokens
            else:
                context_tokens += tokens
        return current_input_tokens, output_tokens, context_tokens
    else:
        prompt = data.get("prompt", "")
        if isinstance(prompt, list):
            prompt = " ".join(str(p) for p in prompt)

        # For continuation prompts, estimate based on "User:" markers
        # The last "User:" section is the new input, everything before is context
        if "User:" in prompt:
            parts = prompt.rsplit("User:", 1)
            if len(parts) == 2:
                context_part = parts[0]
                current_part = parts[1]
                # Find where the current input ends (at "Assistant:" or end)
                if "Assistant:" in current_part:
                    current_part = current_part.split("Assistant:", 1)[0]
                context_tokens = estimate_token_count(context_part)
                current_input_tokens = estimate_token_count(current_part)
                return current_input_tokens, output_tokens, context_tokens

        # Fallback: treat entire prompt as context + small input
        total_tokens = estimate_token_count(prompt)
        return min(total_tokens, 256), output_tokens, max(0, total_tokens - 256)


def estimate_first_turn_tokens(data: dict) -> int:
    """Estimate all prompt tokens on a new conversation, including system text."""
    if "prompt_token_ids" in data:
        return len(data["prompt_token_ids"])
    if "messages" in data:
        return sum(estimate_hybrid_text_tokens(str(m.get("content", ""))) for m in data["messages"])
    prompt = data.get("prompt", "")
    if isinstance(prompt, list):
        return sum(estimate_hybrid_text_tokens(str(part)) for part in prompt)
    return estimate_hybrid_text_tokens(str(prompt))


def estimate_hybrid_text_tokens(text: str) -> int:
    """Cheap UTF-8 estimate, including Chinese text in the routing signal."""
    return len(text.encode("utf-8")) // 4


def estimate_hybrid_append_tokens(data: dict) -> int:
    """Estimate new user text without counting earlier conversation history."""
    if "messages" in data:
        messages = data.get("messages", [])
        for msg in reversed(messages):
            if msg.get("role") == "user":
                return estimate_hybrid_text_tokens(str(msg.get("content", "")))
    if "prompt_token_ids" in data:
        return len(data["prompt_token_ids"])
    prompt = data.get("prompt", "")
    if isinstance(prompt, list):
        prompt = " ".join(str(part) for part in prompt)
    prompt = str(prompt)
    markers = (("User:", "Assistant:"), ("Question:", "Answer:"),
               ("<|user|>", "<|assistant|>"))
    marker, end_marker, position = "", "", -1
    for candidate, candidate_end in markers:
        found = prompt.rfind(candidate)
        if found > position:
            marker, end_marker, position = candidate, candidate_end, found
    if position >= 0:
        current = prompt[position + len(marker):]
        if end_marker in current:
            current = current.split(end_marker, 1)[0]
        return estimate_hybrid_text_tokens(current)
    return estimate_hybrid_text_tokens(prompt)


def should_first_turn_run_on_d(config: str, turn: int, input_tokens: int) -> bool:
    """Try short first turns on their assigned D without P or KV transfer."""
    return (config == "1P_2D" and turn == 1 and C_FIRST_LOCAL_THRESHOLD > 0
            and input_tokens < C_FIRST_LOCAL_THRESHOLD)


def log_ppd_decision(
    conv_hash: str,
    turn: int,
    input_tokens: int,
    output_tokens: int,
    context_tokens: int,
    decision: bool,
    routing_mode: str,
):
    """Log a PPD decision for later analysis."""
    global PPD_DECISION_LOG

    entry = {
        "timestamp": time.time(),
        "conv_hash": conv_hash[:8],
        "turn": turn,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "context_tokens": context_tokens,
        "ppd_decision": decision,
        "actual_mode": routing_mode,
    }

    with PPD_LOG_LOCK:
        PPD_DECISION_LOG.append(entry)
        # Keep only last 10000 entries
        if len(PPD_DECISION_LOG) > 10000:
            PPD_DECISION_LOG = PPD_DECISION_LOG[-10000:]


def get_conversation_hash(data: dict, tenant_id: str = "legacy",
                          conversation_id: Optional[str] = None) -> str:
    """Use an explicit tenant-scoped ID when provided."""
    if conversation_id is not None:
        return hashlib.sha256(f"{tenant_id}\0{conversation_id}".encode()).hexdigest()
    if CONFIG_NAME in ("1P_2D", "2P_1D"):
        # A request without a conversation ID is independent. Never infer a
        # tenant's identity from prompt text or client-controlled headers.
        identity = uuid.uuid4().hex
        return hashlib.sha256(f"{tenant_id}\0{identity}".encode()).hexdigest()
    if "messages" in data:
        messages = data.get("messages", [])
        first_user = next((m for m in messages if m.get("role") == "user"), None)
        if first_user:
            history_str = first_user.get("content", "")
        else:
            history_str = ""
    else:
        prompt = data.get("prompt", "")
        if isinstance(prompt, list):
            prompt = " ".join(str(p) for p in prompt)

        if "User:" in prompt:
            start = prompt.find("User:")
            end = prompt.find("Assistant:", start)
            if end > start:
                history_str = prompt[start:end].strip()
            else:
                history_str = prompt[start:start+200]
        else:
            history_str = prompt[:200]

    return hashlib.md5(history_str.encode()).hexdigest()


def get_conversation_info(conv_hash: str) -> Tuple[int, Dict[str, str]]:
    """Get turn number and assigned servers for a conversation."""
    with conversation_lock:
        if conv_hash in conversation_state:
            turn_count, _, assigned = conversation_state[conv_hash]
            return turn_count, assigned.copy()
        return 0, {}


def update_conversation(
    conv_hash: str,
    assigned: Optional[Dict[str, str]] = None
) -> Tuple[int, Dict[str, str]]:
    """Update conversation state and return new turn number."""
    with conversation_lock:
        # Clean up expired conversations
        current_time = time.time()
        expired = [k for k, v in conversation_state.items()
                   if current_time - v[1] > CONVERSATION_TTL]
        for k in expired:
            del conversation_state[k]

        if conv_hash in conversation_state:
            turn_count, _, existing_assigned = conversation_state[conv_hash]
            turn_count += 1
            # Merge new assignments with existing
            if assigned:
                if CONFIG_NAME == "1R_1P_1D" and assigned.get("decode"):
                    existing_assigned.pop("replica", None)
                existing_assigned.update(assigned)
            final_assigned = existing_assigned
        else:
            turn_count = 1
            final_assigned = assigned or {}

        conversation_state[conv_hash] = (turn_count, current_time, final_assigned)
        return turn_count, final_assigned


def select_servers(
    conv_hash: str,
    current_turn: int,
    assigned: Dict[str, str],
    use_ppd_dynamic: bool = False,
    input_tokens: int = 0,
) -> Tuple[Optional[str], Optional[str], Optional[str], str]:
    """
    Select servers based on configuration and cache affinity.

    Args:
        conv_hash: Conversation hash for cache affinity
        current_turn: Current turn number (1, 2, 3, ...)
        assigned: Previously assigned servers for this conversation
        use_ppd_dynamic: If True, enable PPD mode for Turn 2+ even on D servers
                         (determined by PPD decision engine)

    Returns: (prefill_addr, decode_addr, replica_addr, routing_mode)
    routing_mode: "pd", "ppd", "ppd_direct", "ppd_dynamic", "replica"
    - "pd": Standard prefill-decode mode with KV transfer every turn
    - "ppd": PPD mode Turn 1 (KV transfer to pD server)
    - "ppd_direct": PPD mode Turn 2+ (direct to pD, uses prefix cache)
    - "ppd_dynamic": Dynamic PPD mode (Turn 2+ direct to D, decision engine enabled)
    - "replica": Request routed to replica server

    Routing Strategy:
    1. Pure Replica (4R): All requests to replica, hash-based selection
    2. Pure Disagg (1P_3D, 2P_2pD, etc.): All requests through P->D/pD
    3. Hybrid (1R_1P_2pD, etc.): Distribute requests between replica and disagg
       - Use conversation hash to deterministically assign mode
       - Once assigned, cache affinity keeps same mode for Turn 2+
    4. Dynamic PPD: When enabled, Turn 2+ requests can bypass prefill even on D servers
    """
    global C_DECODE_NEXT
    prefill_addr = None
    decode_addr = None
    replica_addr = None
    routing_mode = "pd"

    # Check available instances
    with prefill_cv:
        p_ports, d_ports = _active_ports(CONFIG_NAME)
        prefill_list = [addr for addr in prefill_instances
                        if _get_port_from_addr(addr) in p_ports] if CONFIG_NAME in ("1P_2D", "2P_1D") else list(prefill_instances)
    with decode_cv:
        decode_list = [addr for addr in decode_instances
                       if _get_port_from_addr(addr) in d_ports] if CONFIG_NAME in ("1P_2D", "2P_1D") else list(decode_instances)
    with ppd_decode_cv:
        ppd_list = list(ppd_decode_instances.keys())
    with replica_cv:
        replica_list = list(replica_instances.keys())

    has_prefill = len(prefill_list) > 0
    has_decode = len(decode_list) > 0 or len(ppd_list) > 0
    has_replica = len(replica_list) > 0

    promote_replica = (CONFIG_NAME == "1R_1P_1D" and current_turn > 1
                       and assigned.get("replica")
                       and input_tokens >= HYBRID_PROMOTE_THRESHOLD)

    # Check if this conversation already has an assigned mode
    cache_affinity_hit = False
    if assigned:
        if (assigned.get("replica") and assigned["replica"] in replica_list
                and not promote_replica):
            # Continue with replica mode
            routing_mode = "replica"
            replica_addr = assigned["replica"]
            cache_affinity_hit = True

        elif assigned.get("decode"):
            # Continue with disagg mode
            all_decode = decode_list + ppd_list
            if assigned["decode"] in all_decode:
                decode_addr = assigned["decode"]
                if assigned.get("prefill") and assigned["prefill"] in prefill_list:
                    prefill_addr = assigned["prefill"]
                else:
                    prefill_addr = prefill_list[hash(conv_hash) % len(prefill_list)] if prefill_list else None

                if decode_addr in ppd_list:
                    routing_mode = "ppd_direct" if current_turn > 1 else "ppd"
                else:
                    routing_mode = "pd"
                cache_affinity_hit = True

    # New conversation - determine routing mode (only if no cache affinity hit)
    if not cache_affinity_hit:
        if has_replica and not has_prefill and not has_decode:
            # Pure replica mode (4R)
            routing_mode = "replica"
            idx = hash(conv_hash) % len(replica_list)
            replica_addr = replica_list[idx]

        elif has_prefill and has_decode and not has_replica:
            # Pure disaggregated mode (1P_3D, 2P_2pD, 1P_2D_1pD, etc.)
            # Select prefill
            idx = hash(conv_hash) % len(prefill_list)
            prefill_addr = prefill_list[idx]

            # Select decode - distribute across ALL decode servers (D + pD) by capacity
            # This ensures mixed configs like 1P_2D_1pD use all 3 servers, not just pD
            all_decode = decode_list + ppd_list
            if CONFIG_NAME == "1P_2D" and C_DECODE_BALANCE == "round_robin":
                with C_DECODE_LOCK:
                    decode_idx = C_DECODE_NEXT % len(all_decode)
                    C_DECODE_NEXT += 1
            elif (CONFIG_NAME == "1P_2D" and C_DECODE_BALANCE == "weighted"
                  and len(all_decode) == 2
                  and {_get_port_from_addr(addr) for addr in all_decode} == {8200, 8201}):
                slot = int(conv_hash[:8], 16) % (C_DECODE_GPU1_WEIGHT + 1)
                chosen_port = 8200 if slot < C_DECODE_GPU1_WEIGHT else 8201
                decode_idx = next(i for i, addr in enumerate(all_decode)
                                  if _get_port_from_addr(addr) == chosen_port)
            else:
                decode_idx = hash(conv_hash) % len(all_decode)
            decode_addr = all_decode[decode_idx]

            if decode_addr in ppd_list:
                routing_mode = "ppd"
            else:
                routing_mode = "pd"

        elif has_prefill and has_decode and has_replica:
            # Hybrid mode (1R_1P_2pD, 2R_1P_1D, etc.)
            # Distribute requests between replica and disagg based on capacity
            # Calculate total capacity slots
            num_replica_slots = len(replica_list)
            all_decode = decode_list + ppd_list
            num_disagg_slots = len(all_decode)  # One slot per decode server
            total_slots = num_replica_slots + num_disagg_slots

            # The three-GPU hybrid sends short new conversations to R and
            # longer ones to P->D. Other hybrid configs keep hash routing.
            if CONFIG_NAME == "1R_1P_1D":
                slot = (num_replica_slots if promote_replica or
                        input_tokens >= HYBRID_SHORT_THRESHOLD else 0)
            else:
                slot = hash(conv_hash) % total_slots

            if slot < num_replica_slots:
                # Route to replica
                routing_mode = "replica"
                replica_addr = replica_list[slot]
            else:
                # Route to disagg
                decode_idx = slot - num_replica_slots
                if decode_idx < len(ppd_list):
                    decode_addr = ppd_list[decode_idx]
                    routing_mode = "ppd"
                else:
                    decode_addr = decode_list[decode_idx - len(ppd_list)]
                    routing_mode = "pd"

                # Select prefill
                prefill_addr = prefill_list[hash(conv_hash) % len(prefill_list)]

        elif has_replica:
            # Only replica available
            routing_mode = "replica"
            idx = hash(conv_hash) % len(replica_list)
            replica_addr = replica_list[idx]

    # For pD nodes: Turn 2+ always goes directly to pD (static x=1)
    # pD nodes always use local prefix cache, no decision engine needed
    if routing_mode == "ppd" and current_turn > 1:
        routing_mode = "ppd_direct"

    # For D nodes with dynamic PPD (--enable-ppd on D configs):
    # Decision engine determines if Turn 2+ should bypass prefill
    # and use local prefix cache instead of routing through P
    if routing_mode == "pd" and use_ppd_dynamic and current_turn > 1:
        routing_mode = "ppd_dynamic"

    # On a long conversation, short later turns reuse the D prefix locally.
    if (CONFIG_NAME == "1R_1P_1D" and routing_mode == "pd"
            and current_turn > 1 and input_tokens < HYBRID_LOCAL_APPEND_THRESHOLD):
        routing_mode = "ppd_dynamic"

    return prefill_addr, decode_addr, replica_addr, routing_mode


AIOHTTP_TIMEOUT = aiohttp.ClientTimeout(total=6 * 60 * 60)
PROXY_KEEPALIVE_TIMEOUT = float(os.environ.get("PPD_PROXY_KEEPALIVE_TIMEOUT", "2.5"))
BACKEND_MAX_RETRIES = max(0, int(os.environ.get("PPD_BACKEND_MAX_RETRIES", "2")))
RETRYABLE_BACKEND_ERRORS = (
    aiohttp.ServerDisconnectedError,
    aiohttp.ClientConnectorError,
    aiohttp.ClientOSError,
)
_RECENT_ERRORS: deque = deque(maxlen=50)
_RECENT_ERRORS_LOCK = threading.Lock()
_HTTP_SESSION: Optional[aiohttp.ClientSession] = None


def _record_proxy_error(entry: dict) -> None:
    with _RECENT_ERRORS_LOCK:
        _RECENT_ERRORS.append(entry)


def _get_http_session() -> aiohttp.ClientSession:
    global _HTTP_SESSION
    if _HTTP_SESSION is None or _HTTP_SESSION.closed:
        connector = aiohttp.TCPConnector(
            limit=512,
            limit_per_host=256,
            keepalive_timeout=PROXY_KEEPALIVE_TIMEOUT,
            enable_cleanup_closed=True,
        )
        _HTTP_SESSION = aiohttp.ClientSession(timeout=AIOHTTP_TIMEOUT, connector=connector)
    return _HTTP_SESSION


@app.before_serving
async def _start_embedded_gateway():
    if EMBEDDED_GATEWAY is not None:
        await EMBEDDED_GATEWAY.start()


@app.after_serving
async def _close_http_session():
    global _HTTP_SESSION
    if EMBEDDED_GATEWAY is not None:
        await EMBEDDED_GATEWAY.stop()
    if _HTTP_SESSION is not None and not _HTTP_SESSION.closed:
        await _HTTP_SESSION.close()
    _HTTP_SESSION = None


def _parse_positive_int_header(name: str) -> Optional[int]:
    raw = request.headers.get(name)
    if raw is None:
        return None
    try:
        val = int(raw)
        return val if val > 0 else None
    except ValueError:
        return None
STAGE_TRACE_PATH = os.environ.get("PPD_STAGE_TRACE_PATH")
STAGE_TRACE_LOCK = threading.Lock()
_STAGE_TRACE_FH = None
_STAGE_TRACE_INO = None


def backend_url(addr: str, path: str) -> str:
    if CONFIG_NAME in ("1P_2D", "2P_1D") and os.environ.get("PPD_LOCAL_BACKEND_HTTP") == "1":
        return f"http://127.0.0.1:{_get_port_from_addr(addr)}{path}"
    return f"http://{addr}{path}"


def write_stage_trace(record: dict) -> None:
    global _STAGE_TRACE_FH, _STAGE_TRACE_INO
    if not STAGE_TRACE_PATH:
        return
    line = json.dumps(record, separators=(",", ":")) + "\n"
    with STAGE_TRACE_LOCK:
        try:
            st = os.stat(STAGE_TRACE_PATH) if os.path.exists(STAGE_TRACE_PATH) else None
            if _STAGE_TRACE_FH is None or _STAGE_TRACE_FH.closed or st is None or st.st_ino != _STAGE_TRACE_INO or st.st_size == 0:
                if _STAGE_TRACE_FH is not None and not _STAGE_TRACE_FH.closed:
                    try:
                        _STAGE_TRACE_FH.close()
                    except Exception:
                        pass
                _STAGE_TRACE_FH = open(STAGE_TRACE_PATH, "a", encoding="utf-8", buffering=1)
                _STAGE_TRACE_INO = os.fstat(_STAGE_TRACE_FH.fileno()).st_ino
            _STAGE_TRACE_FH.write(line)
        except OSError:
            pass


def chunk_has_token(line: str) -> bool:
    if not line.startswith("data: ") or line == "data: [DONE]":
        return False
    try:
        event = json.loads(line[6:])
        return any(choice.get("text") or choice.get("delta", {}).get("content")
                   for choice in event.get("choices", []))
    except (ValueError, AttributeError, TypeError):
        return False


async def traced_forward(url: str, data: dict, request_id: str, record: dict,
                         started: float, prefill_end: float | None,
                         chunks=None):
    """Measure D's first byte and first actual streamed token."""
    d_start = time.perf_counter()
    first_byte = None
    first_token = None
    pending = ""
    try:
        async for chunk in (chunks if chunks is not None else forward_request(url, data, request_id)):
            now = time.perf_counter()
            if first_byte is None:
                first_byte = now
            if first_token is None:
                pending += chunk.decode("utf-8", errors="ignore")
                while "\n" in pending:
                    line, pending = pending.split("\n", 1)
                    if chunk_has_token(line.strip()):
                        first_token = now
                        break
            yield chunk
    finally:
        finished = time.perf_counter()
        kv_xfer_ms = (
            round((first_token - prefill_end) * 1000, 3)
            if (first_token and prefill_end) else (0.0 if prefill_end is None else None)
        )
        first_tok_total_ms = round((first_token - started) * 1000, 3) if first_token else None
        record.update({
            "d_first_byte_ms": round((first_byte - d_start) * 1000, 3) if first_byte else None,
            "d_first_token_ms": round((first_token - d_start) * 1000, 3) if first_token else None,
            "p_end_to_first_token_ms": round((first_token - prefill_end) * 1000, 3)
            if first_token and prefill_end else None,
            "kv_transfer_ms": kv_xfer_ms,
            "first_token_ms": first_tok_total_ms,
            "proxy_total_ms": round((finished - started) * 1000, 3),
        })
        write_stage_trace(record)


class BackendResponseError(Exception):
    def __init__(self, status: int, body: bytes, content_type: str):
        self.status = status
        self.body = body
        self.content_type = content_type
        super().__init__(f"Backend returned HTTP {status}")


def backend_headers(request_id: str) -> dict:
    headers = {"X-Request-Id": request_id}
    backend_key = os.environ.get("OPENAI_API_KEY", "")
    if backend_key:
        headers["Authorization"] = f"Bearer {backend_key}"
    return headers


async def forward_request(url: str, data: dict, request_id: str):
    """Forward request to vLLM with streaming support."""
    session = _get_http_session()
    async with session.post(url=url, json=data, headers=backend_headers(request_id)) as response:
        if response.status >= 400:
            raise BackendResponseError(response.status, await response.read(),
                                       response.headers.get("Content-Type", "application/json"))
        async for chunk_bytes in response.content.iter_any():
            if chunk_bytes:
                yield chunk_bytes


async def open_backend_stream(url: str, data: dict, request_id: str):
    """Inspect backend status before Quart commits streaming response headers."""
    session = _get_http_session()
    response = await session.post(url=url, json=data, headers=backend_headers(request_id))
    if response.status >= 400:
        error = BackendResponseError(response.status, await response.read(),
                                     response.headers.get("Content-Type", "application/json"))
        response.close()
        raise error

    async def chunks():
        try:
            async for chunk in response.content.iter_any():
                if chunk:
                    yield chunk
        finally:
            response.close()

    return chunks()


async def _release_after_stream(chunks, ticket: Optional[str], on_done=None,
                                decode_addr: Optional[str] = None,
                                gw: Optional[EmbeddedAdaptiveGateway] = None,
                                gw_ctx: Optional[GatewayRequestContext] = None,
                                gw_meta: Optional[dict] = None):
    saw_done = False
    tail = b""
    first_chunk_at = None
    last_chunk_at = None
    win_start_at = None
    win_events = 0
    data_events = 0
    gw_first_token_ms = None
    gw_usage_tail = b""
    actual_prompt_tokens = None
    actual_completion_tokens = None
    cached_tokens = None
    try:
        async for chunk in chunks:
            if gw_ctx is not None and gw_first_token_ms is None and chunk:
                gw_first_token_ms = round((time.monotonic() - gw_ctx.start_mono) * 1000.0, 3)
            if decode_addr is not None:
                cnt = chunk.count(b"data: {")
                if cnt:
                    now = time.perf_counter()
                    if first_chunk_at is None:
                        first_chunk_at = now
                        win_start_at = now
                    else:
                        win_events += cnt
                        # Report rolling mid-stream TPOT every 32 events so migration/guards
                        # detect stalls in <0.5s rather than waiting for stream completion.
                        if win_events >= 32 and win_start_at is not None and now > win_start_at:
                            LOAD_ROUTER.observe_tpot(
                                decode_addr, (now - win_start_at) * 1000.0 / win_events
                            )
                            win_start_at = now
                            win_events = 0
                    last_chunk_at = now
                    data_events += cnt
            if not saw_done:
                window = tail + chunk
                if b"data: [DONE]" in window:
                    saw_done = True
                else:
                    tail = window[-32:]
            if gw_ctx is not None:
                # Single-pass fast bytes scan: skip UTF-8 decode & json.loads for ~99.7% chunks
                if b"\n" in chunk:
                    buf = gw_usage_tail + chunk
                    if b"usage" in buf:
                        lines_b = buf.split(b"\n")
                        gw_usage_tail = lines_b.pop()
                        for lb in lines_b:
                            lb_s = lb.strip()
                            if b"usage" in lb_s and lb_s.startswith(b"data: "):
                                try:
                                    p_t, c_t, cached = extract_usage_from_dict(json.loads(lb_s[6:]))
                                    if p_t is not None:
                                        actual_prompt_tokens = p_t
                                    if c_t is not None:
                                        actual_completion_tokens = c_t
                                    if cached is not None:
                                        cached_tokens = cached
                                except (ValueError, TypeError):
                                    pass
                    else:
                        gw_usage_tail = buf.rsplit(b"\n", 1)[-1]
                else:
                    gw_usage_tail += chunk
            yield chunk
    finally:
        try:
            await chunks.aclose()
        finally:
            if saw_done:
                if on_done is not None:
                    on_done()
                if (decode_addr is not None and data_events >= 8
                        and first_chunk_at is not None and last_chunk_at is not None
                        and last_chunk_at > first_chunk_at):
                    obs_tpot = (last_chunk_at - first_chunk_at) * 1000.0 / (data_events - 1)
                    LOAD_ROUTER.observe_tpot(decode_addr, obs_tpot)
            if ticket is not None:
                LOAD_ROUTER.release(ticket)
            if gw is not None and gw_ctx is not None:
                meta = gw_meta or {}
                gw.finish(
                    gw_ctx,
                    success=saw_done,
                    actual_prompt_tokens=actual_prompt_tokens,
                    actual_completion_tokens=actual_completion_tokens,
                    cached_tokens=cached_tokens,
                    first_token_ms=gw_first_token_ms,
                    topology_epoch=meta.get("topology_epoch"),
                    migration_stage=meta.get("migration_stage"),
                    selected_prefill=meta.get("selected_prefill"),
                    selected_decode=meta.get("selected_decode"),
                    retry_count=meta.get("retry_count", 0),
                )


@app.route("/v1/completions", methods=["POST"])
@app.route("/v1/chat/completions", methods=["POST"])
async def handle_request():
    """Handle inference requests with automatic routing."""
    load_ticket = None
    gw_ctx: Optional[GatewayRequestContext] = None
    precomputed_prompt_token_ids: Optional[list[int]] = None
    gw_err_status = 200
    gw_err_str: Optional[str] = None
    try:
        trace_started = time.perf_counter()
        client_request_id = request.headers.get("X-Request-Id") or f"req_{uuid.uuid4().hex[:12]}"
        try:
            _gw_q_raw = request.headers.get("X-PPD-Gateway-Queue-Ms")
            gateway_queue_ms_hdr = round(float(_gw_q_raw), 3) if _gw_q_raw is not None else None
        except ValueError:
            gateway_queue_ms_hdr = None
        trace_record = None
        if STAGE_TRACE_PATH:
            trace_record = {
                "request_id": client_request_id,
                "backend_request_id": None,
                "conversation_id": None,
                "topology_epoch": None,
                "gateway_queue_ms": gateway_queue_ms_hdr,
                "selected_prefill": None,
                "selected_decode": None,
                "kv_transfer_ms": None,
                "first_token_ms": None,
                "connection_error": None,
                "retry_count": 0,
                "migration_stage": "steady",
                "mode": None,
                "turn": None,
                "decode": None,
                "client_to_proxy_ms": None,
                "proxy_to_p_ms": None,
                "p_elapsed_ms": None,
            }
            try:
                client_started = float(request.headers.get("X-Benchmark-Start-Monotonic", ""))
                trace_record["client_to_proxy_ms"] = round(
                    (trace_started - client_started) * 1000, 3)
            except ValueError:
                pass
        req_retry_count = 0
        req_migration_stage = "steady"
        req_deadline_mono = None
        req_config_epoch = _CONFIG_EPOCH
        conversation_id = None
        prefill_addr = None
        decode_addr = None
        data = await request.get_json(silent=True)
        if not isinstance(data, dict):
            return {"error": {"message": "A JSON object is required", "code": 400}}, 400
        if not isinstance(data.get("model"), str) or not data["model"]:
            return {"error": {"message": "model is required", "code": 400}}, 400
        if request.path.endswith("/chat/completions"):
            if not isinstance(data.get("messages"), list) or not data["messages"]:
                return {"error": {"message": "messages must be a nonempty list", "code": 400}}, 400
        elif not isinstance(data.get("prompt"), (str, list)):
            return {"error": {"message": "prompt is required", "code": 400}}, 400
        for field in ("max_tokens", "max_completion_tokens"):
            if field in data and (type(data[field]) is not int or data[field] < 1):
                return {"error": {"message": f"{field} must be a positive integer", "code": 400}}, 400
        conversation_id = request.headers.get("X-Conversation-Id") or data.pop("conversation_id", None)
        if conversation_id is not None and (not isinstance(conversation_id, str)
                                           or not 1 <= len(conversation_id) <= 128):
            return {"error": {"message": "conversation_id must be 1-128 characters", "code": 400}}, 400
        data.pop("conversation_id", None)
        if EMBEDDED_GATEWAY is not None:
            if data.get("stream") and not isinstance(data.get("stream_options", {}), dict):
                return {"error": {"message": "stream_options must be an object", "code": 400}}, 400
            if not conversation_id:
                conversation_id = uuid.uuid4().hex
            precomputed_prompt_token_ids, _gw_total_toks, _gw_new_toks, _gw_out_toks = (
                await asyncio.to_thread(
                    extract_tokens_and_lengths,
                    data,
                    _get_proxy_tokenizer(),
                    KV_BLOCK_INDEX is not None,
                )
            )
            try:
                gw_ctx = await EMBEDDED_GATEWAY.admit(
                    authorization=request.headers.get("Authorization", ""),
                    request_id=client_request_id,
                    conversation_id=conversation_id,
                    payload=data,
                    total_tokens=_gw_total_toks,
                    new_tokens=_gw_new_toks,
                    output_tokens=_gw_out_toks,
                )
            except asyncio.TimeoutError:
                return (
                    {"error": "Topology switch in progress"},
                    503,
                    {"Retry-After": "5"},
                )
            gateway_queue_ms_hdr = round(gw_ctx.gateway_queue_ms, 3)
            if trace_record is not None:
                trace_record["gateway_queue_ms"] = gateway_queue_ms_hdr
        conv_hash = get_conversation_hash(data, g.tenant_id, conversation_id)

        # Capture topology epoch so in-flight requests finishing across a
        # non-blocking soft switch never write stale affinity into the new epoch.
        req_config_epoch = _CONFIG_EPOCH
        # Get conversation state
        current_turn, assigned = get_conversation_info(conv_hash)

        # Dynamic PPD decision
        use_ppd_dynamic = False
        ppd_decision = None
        input_tokens, output_tokens, context_tokens = 0, 0, 0

        if CONFIG_NAME == "1P_2D" and ENABLE_PPD_MODE and PPD_DECISION_ENGINE is not None:
            # Extract request features for PPD decision
            input_tokens, output_tokens, context_tokens = extract_request_features(data)

            # Call decision engine (returns False for Turn 1)
            ppd_decision = PPD_DECISION_ENGINE.should_use_ppd(
                turn=current_turn + 1,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                current_qps=_estimate_current_qps(),
                context_tokens=context_tokens,
            )
            use_ppd_dynamic = ppd_decision

        # The stable adaptive gateway checks that the current prompt extends a
        # completed request in this session. Affinity alone is not a KV hit.
        if (CONFIG_NAME == "1P_2D" and (EMBEDDED_GATEWAY is not None or os.environ.get("PPD_ADAPTIVE_GATEWAY") == "1")
                and current_turn > 0):
            prefix_hint = (
                ("1" if gw_ctx.prefix_likely else "0")
                if gw_ctx is not None
                else request.headers.get("X-PPD-Prefix-Likely")
            )
            if prefix_hint == "0":
                use_ppd_dynamic = False
            elif prefix_hint == "1":
                append_tokens = (
                    gw_ctx.new_tokens
                    if (gw_ctx is not None and gw_ctx.new_tokens > 0)
                    else (_parse_positive_int_header("X-PPD-Append-Tokens")
                          or estimate_hybrid_append_tokens(data))
                )
                if append_tokens < int(os.environ.get("PPD_BYPASS_THRESHOLD", "512")):
                    use_ppd_dynamic = True

        if CONFIG_NAME == "1R_1P_1D":
            if current_turn == 0:
                input_tokens = estimate_first_turn_tokens(data)
            else:
                input_tokens = estimate_hybrid_append_tokens(data)
        elif CONFIG_NAME == "1P_2D" and C_FIRST_LOCAL_THRESHOLD > 0 and current_turn == 0:
            input_tokens = estimate_first_turn_tokens(data)

        # Select servers
        prefill_addr, decode_addr, replica_addr, routing_mode = select_servers(
            conv_hash, current_turn + 1, assigned,
            use_ppd_dynamic=use_ppd_dynamic, input_tokens=input_tokens,
        )
        if should_first_turn_run_on_d(CONFIG_NAME, current_turn + 1, input_tokens):
            routing_mode = "ppd_dynamic"

        # Progressive reverse migration guard (2P_1D -> 1P_2D): while GPU2 finishes
        # trailing legacy Prefills, steer new Decode arrivals to GPU1 (8200).
        if ROLE_MIGRATOR.is_active() and CONFIG_NAME == "1P_2D" and decode_addr:
            _g2_addr = ROLE_MIGRATOR.gpu2_addr()
            if _g2_addr:
                with _P_INFLIGHT_LOCK:
                    _g2_rem_p = _P_INFLIGHT.get(_g2_addr, 0)
                with decode_cv:
                    _g1_addr = next((a for a in decode_instances if _get_port_from_addr(a) == 8200), None)
                _g1_reqs = LOAD_ROUTER.snapshot().get(_g1_addr, {}).get("requests", 0) if _g1_addr else 0
                _g1_ti = LOAD_ROUTER.tpot_summary().get(_g1_addr) if _g1_addr else None
                _g1_tpot = _g1_ti["tpot_ewma_ms"] if (_g1_ti and _g1_ti.get("samples", 0) >= 2) else None
                _rev_dec = ROLE_MIGRATOR.evaluate_decode_gate(
                    legacy_prefill=_g2_rem_p,
                    gpu1_active_reqs=_g1_reqs,
                    gpu1_tpot_ms=_g1_tpot,
                )
                req_migration_stage = _rev_dec.stage
                if (not _rev_dec.allow_gpu2) and _g1_addr and decode_addr == _g2_addr:
                    decode_addr = _g1_addr
                    with stats_lock:
                        stats["migration_reverse_steered_d"] = stats.get("migration_reverse_steered_d", 0) + 1

        # Bottleneck 2 Optimization (Proactive GPU2 Pre-drain):
        # When Gateway detects an incoming Prefill wave in 1P_2D before the full switch fires,
        # steer NEW non-affinity Decode conversations away from GPU2 (8201) to D1 (8200) while
        # D1 TPOT stays healthy (<24ms), cutting GPU2 legacy Decode backlog in half at switch time.
        if (_GPU2_PREDRAIN_ACTIVE and CONFIG_NAME == "1P_2D"
                and decode_addr and not ROLE_MIGRATOR.is_active()):
            with decode_cv:
                _, _pd_active_ports = _active_ports(CONFIG_NAME)
                _pd_cands = [a for a in decode_instances if _get_port_from_addr(a) in _pd_active_ports]
                _pd_g1 = next((a for a in _pd_cands if _get_port_from_addr(a) == 8200), None)
                _pd_g2 = next((a for a in _pd_cands if _get_port_from_addr(a) == 8201), None)
            _pd_has_aff = bool(assigned.get("decode") and assigned["decode"] in _pd_cands)
            if (not _pd_has_aff) and _pd_g1 and _pd_g2 and decode_addr == _pd_g2:
                _pd_g1_ti = LOAD_ROUTER.tpot_summary().get(_pd_g1)
                _pd_g1_tpot = (
                    _pd_g1_ti["tpot_ewma_ms"]
                    if (_pd_g1_ti and _pd_g1_ti.get("samples", 0) >= 3)
                    else None
                )
                _pd_g1_reqs = LOAD_ROUTER.snapshot().get(_pd_g1, {}).get("requests", 0)
                # Soft 75:25 pre-drain (steer ~50% of new GPU2 sessions via hash parity)
                # only while D1 has plenty of Decode headroom (<21ms TPOT, <55 active reqs).
                _pd_steer_slot = (int(hashlib.md5(conv_hash.encode()).hexdigest()[:8], 16) % 2 == 0)
                if _pd_steer_slot and _pd_g1_reqs < 55 and (_pd_g1_tpot is None or _pd_g1_tpot < 21.0):
                    decode_addr = _pd_g1
                    with stats_lock:
                        stats["gpu2_predrain_steered_d"] = stats.get("gpu2_predrain_steered_d", 0) + 1

        # Bottleneck 2 fix: In steady 1P_2D, automatically de-weight a contended/slow
        # Decode node (e.g., GPU2 under 99% external load) for NEW conversations so
        # D1:GPU2 shifts smoothly from 50:50 toward ~70:30, reducing both steady-state
        # external interference and legacy Decode pileup on 1P_2D->2P_1D switches.
        if (ADAPTIVE_DECODE_DEWEIGHT_ENABLED and CONFIG_NAME == "1P_2D"
                and decode_addr and not LOAD_ROUTER_ENABLED
                and not ROLE_MIGRATOR.is_active() and not _GPU2_PREDRAIN_ACTIVE):
            with decode_cv:
                _, _active_d_ports = _active_ports(CONFIG_NAME)
                _d_cands = [a for a in decode_instances if _get_port_from_addr(a) in _active_d_ports]
            _has_active_affinity = bool(assigned.get("decode") and assigned["decode"] in _d_cands)
            if (not _has_active_affinity) and len(_d_cands) >= 2:
                _w_chosen, _, _deweighted = LOAD_ROUTER.choose_tpot_weighted_decode(
                    _d_cands,
                    preferred=decode_addr,
                    slow_ratio_threshold=ADAPTIVE_DECODE_SLOW_RATIO,
                    slow_diff_ms=ADAPTIVE_DECODE_SLOW_DIFF_MS,
                    slope=ADAPTIVE_DECODE_SLOW_SLOPE,
                    max_penalty=ADAPTIVE_DECODE_SLOW_MAX_PENALTY,
                    fast_node_protect_tpot_ms=ADAPTIVE_DECODE_FAST_PROTECT_TPOT_MS,
                )
                decode_addr = _w_chosen
                if _deweighted:
                    with stats_lock:
                        stats["decode_slow_deweighted"] = stats.get("decode_slow_deweighted", 0) + 1

        route_input_tokens = (
            gw_ctx.total_tokens
            if (gw_ctx is not None and gw_ctx.total_tokens > 0)
            else (_parse_positive_int_header("X-PPD-Prompt-Tokens")
                  or estimate_first_turn_tokens(data))
        )
        route_output_tokens = data.get("max_completion_tokens", data.get("max_tokens", 128))
        precision_pref = (request.headers.get("X-PPD-Precision", "auto") or "auto").strip().lower()

        def _apply_precision_filter(cands: List[str]) -> Tuple[List[str], str]:
            if not cands or not _is_heterogeneous_decode_pool(cands):
                return cands, "homogeneous"
            dtype_map = {addr: _get_decode_kv_dtype(addr) for addr in cands}
            filtered, prec_reason = LOAD_ROUTER.filter_by_precision(
                cands,
                node_kv_dtypes=dtype_map,
                precision=precision_pref,
                owner=assigned.get("decode"),
                bf16_soft_max_reqs=PRECISION_BF16_SOFT_REQS,
                bf16_soft_max_tpot_ms=PRECISION_BF16_SOFT_TPOT_MS,
            )
            with stats_lock:
                stats[prec_reason] = stats.get(prec_reason, 0) + 1
            return filtered, prec_reason

        if (LOAD_ROUTER_ENABLED and CONFIG_NAME == "1P_2D" and decode_addr
                and current_turn == 0 and LOAD_ROUTER_FIRST_LOCAL_MAX_TOKENS > 0
                and route_input_tokens < LOAD_ROUTER_FIRST_LOCAL_MAX_TOKENS):
            with decode_cv:
                _, active_d_ports = _active_ports(CONFIG_NAME)
                candidates = [addr for addr in decode_instances
                              if _get_port_from_addr(addr) in active_d_ports]
            all_candidates = list(candidates)
            candidates, _ = _apply_precision_filter(candidates)
            if candidates:
                pref_d = decode_addr if decode_addr in candidates else candidates[0]
                decode_addr, use_local, load_reason, load_ticket = (
                    LOAD_ROUTER.choose_short_first_local(
                        candidates, preferred=pref_d,
                        input_tokens=route_input_tokens,
                        output_tokens=route_output_tokens,
                        max_active_requests=LOAD_ROUTER_FIRST_LOCAL_MAX_REQS,
                        max_tpot_ms=LOAD_ROUTER_FIRST_LOCAL_MAX_TPOT_MS))
                # For elastic 'auto' tiny Turn-1 prompts, if the precision-filtered
                # node is saturated, try any other healthy D node locally before
                # kicking a short prompt into P0's long-prefill queue.
                if (not use_local and precision_pref not in ("high", "bf16", "strict", "low", "fp8", "fast")
                        and len(all_candidates) > len(candidates)):
                    other_cands = [a for a in all_candidates if a not in candidates]
                    if other_cands:
                        alt_d, alt_local, alt_reason, alt_ticket = (
                            LOAD_ROUTER.choose_short_first_local(
                                other_cands, preferred=other_cands[0],
                                input_tokens=route_input_tokens,
                                output_tokens=route_output_tokens,
                                max_active_requests=LOAD_ROUTER_FIRST_LOCAL_MAX_REQS,
                                max_tpot_ms=LOAD_ROUTER_FIRST_LOCAL_MAX_TPOT_MS))
                        if alt_local:
                            LOAD_ROUTER.release(load_ticket)
                            decode_addr, use_local, load_reason, load_ticket = (
                                alt_d, True, "short_first_local_overflow", alt_ticket)
                        else:
                            LOAD_ROUTER.release(alt_ticket)
                if use_local:
                    routing_mode = "ppd_dynamic"
                with stats_lock:
                    stats[f"load_router_{load_reason}"] = stats.get(f"load_router_{load_reason}", 0) + 1
        elif (LOAD_ROUTER_ENABLED and CONFIG_NAME == "1P_2D" and decode_addr
                and route_input_tokens < LOAD_ROUTER_MIN_INPUT_TOKENS):
            # Keep short-request local affinity, but still respect explicit precision on Turn 1.
            if current_turn == 0 and DECODE_KV_DTYPES_BY_PORT:
                with decode_cv:
                    _, active_d_ports = _active_ports(CONFIG_NAME)
                    candidates = [addr for addr in decode_instances
                                  if _get_port_from_addr(addr) in active_d_ports]
                candidates, _ = _apply_precision_filter(candidates)
                if candidates and decode_addr not in candidates:
                    decode_addr = candidates[0]
            load_ticket = LOAD_ROUTER.reserve_fixed(
                decode_addr, input_tokens=route_input_tokens,
                output_tokens=route_output_tokens)
            with stats_lock:
                stats["load_router_skipped_short"] += 1
        elif (LOAD_ROUTER_ENABLED and CONFIG_NAME == "1P_2D" and decode_addr
                and route_input_tokens >= LOAD_ROUTER_MIN_INPUT_TOKENS):
            with decode_cv:
                _, active_d_ports = _active_ports(CONFIG_NAME)
                candidates = [addr for addr in decode_instances
                              if _get_port_from_addr(addr) in active_d_ports]
            candidates, _ = _apply_precision_filter(candidates)
            if candidates:
                old_decode = decode_addr
                pref_d = old_decode if old_decode in candidates else candidates[0]
                owner_d = assigned.get("decode") if assigned.get("decode") in candidates else None
                decode_addr, load_reason, load_ticket = LOAD_ROUTER.choose_and_reserve(
                    candidates, preferred=pref_d,
                    owner=owner_d,
                    input_tokens=route_input_tokens,
                    output_tokens=route_output_tokens)
                if decode_addr != old_decode and routing_mode in ("ppd_direct", "ppd_dynamic"):
                    # The other D has no confirmed prefix. Rebuild KV via P.
                    routing_mode = "pd"
                with stats_lock:
                    stats[f"load_router_{load_reason}"] += 1
        elif (CONFIG_NAME == "1P_2D" and decode_addr and DECODE_KV_DTYPES_BY_PORT):
            # Direct 1P_2D mode (without adaptive gateway): still honor precision-aware routing.
            with decode_cv:
                _, active_d_ports = _active_ports(CONFIG_NAME)
                candidates = [addr for addr in decode_instances
                              if _get_port_from_addr(addr) in active_d_ports]
            candidates, _ = _apply_precision_filter(candidates)
            if candidates:
                old_decode = decode_addr
                pref_d = old_decode if old_decode in candidates else candidates[0]
                owner_d = assigned.get("decode") if assigned.get("decode") in candidates else None
                decode_addr, _, load_ticket = LOAD_ROUTER.choose_and_reserve(
                    candidates, preferred=pref_d,
                    owner=owner_d,
                    input_tokens=route_input_tokens,
                    output_tokens=route_output_tokens)
                if decode_addr != old_decode and routing_mode in ("ppd_direct", "ppd_dynamic"):
                    routing_mode = "pd"

        # Optional 1P_1D_1(pD) local chunked-prefill offload: when P0 is busy and
        # an elastic request is already routed to D1 (port 8201, FP8 pD), execute
        # Prefill+Decode locally on D1 using small-chunk chunked prefill instead
        # of queuing behind P0 (high-precision D0:8200 remains 100% isolated).
        if (PD_LOCAL_LONG_OFFLOAD and CONFIG_NAME == "1P_2D"
                and routing_mode == "pd" and decode_addr
                and _get_port_from_addr(decode_addr) == 8201
                and route_input_tokens >= PD_LOCAL_LONG_MIN_TOKENS):
            tpot_info = LOAD_ROUTER.tpot_summary().get(decode_addr)
            d1_tpot_ok = (tpot_info is None or tpot_info["samples"] < 3
                          or tpot_info["tpot_ewma_ms"] <= PD_LOCAL_LONG_MAX_TPOT_MS)
            with _P_INFLIGHT_LOCK:
                p0_busy = prefill_addr is not None and _P_INFLIGHT.get(prefill_addr, 0) >= 1
            if p0_busy and d1_tpot_ok:
                routing_mode = "ppd_dynamic"
                with stats_lock:
                    stats["pd_local_long_offload"] = stats.get("pd_local_long_offload", 0) + 1

        # Optional 2P_1D short-request local bypass: keep short conversations (<512 tok)
        # directly on D0 when D0 has TPOT headroom so they avoid 2P long-prefill queues.
        if (SHORT_LOCAL_2P1D and CONFIG_NAME == "2P_1D"
                and routing_mode == "pd" and decode_addr
                and route_input_tokens < SHORT_LOCAL_2P1D_MAX_TOKENS):
            tpot_info = LOAD_ROUTER.tpot_summary().get(decode_addr)
            d0_tpot_ok = (tpot_info is None or tpot_info["samples"] < 3
                          or tpot_info["tpot_ewma_ms"] <= SHORT_LOCAL_2P1D_MAX_TPOT_MS)
            if d0_tpot_ok:
                routing_mode = "ppd_dynamic"
                with stats_lock:
                    stats["short_local_2p1d"] = stats.get("short_local_2p1d", 0) + 1

        # Optimization 3: KV-cache & queue-aware path cost predictor (FP8/BF16 aware)
        pc_decision = None
        if PATH_COST_ROUTER_ENABLED and CONFIG_NAME in ("1P_2D", "2P_1D") and decode_addr:
            if load_ticket is None:
                load_ticket = LOAD_ROUTER.reserve_fixed(
                    decode_addr,
                    input_tokens=route_input_tokens,
                    output_tokens=route_output_tokens,
                )
            with prefill_cv:
                active_p_ports, _ = _active_ports(CONFIG_NAME)
                p_candidates = [
                    addr for addr in prefill_instances
                    if _get_port_from_addr(addr) in active_p_ports
                ]
            with conversation_lock:
                _conv_is_short = conversation_short_flags.get(conv_hash)
                if _conv_is_short is None and current_turn == 0:
                    _conv_is_short = route_input_tokens < DEADLINE_SHORT_MAX_TOKENS
                    conversation_short_flags[conv_hash] = _conv_is_short
                    if len(conversation_short_flags) > 10000:
                        conversation_short_flags.clear()
            _hdr_dl = (
                gw_ctx.ttft_deadline_ms
                if gw_ctx is not None
                else request.headers.get("X-PPD-TTFT-Deadline-Ms")
            )
            try:
                if _hdr_dl is not None:
                    _req_ttft_deadline_ms = float(_hdr_dl)
                elif _conv_is_short:
                    _req_ttft_deadline_ms = DEADLINE_SHORT_SLO_MS
                else:
                    _req_ttft_deadline_ms = default_ttft_deadline_ms(
                        route_input_tokens,
                        short_threshold_tokens=DEADLINE_SHORT_MAX_TOKENS,
                        short_slo_ms=DEADLINE_SHORT_SLO_MS,
                        long_slo_ms=DEADLINE_LONG_SLO_MS,
                    )
            except ValueError:
                _req_ttft_deadline_ms = default_ttft_deadline_ms(route_input_tokens)
            _req_is_short = bool(
                _conv_is_short
                or _req_ttft_deadline_ms <= 600.0
                or route_input_tokens <= PATH_COST_ROUTER.short_local_max_delta_tokens
            )

            mig_prefill_penalties = None
            mig_gpu2_candidate = None
            if ROLE_MIGRATOR.is_active() and CONFIG_NAME == "2P_1D":
                _g2_addr = ROLE_MIGRATOR.gpu2_addr()
                if _g2_addr and _g2_addr in p_candidates and len(p_candidates) > 1:
                    _g2_rem_dec = LOAD_ROUTER.snapshot().get(_g2_addr, {}).get("requests", 0)
                    _g2_ti = LOAD_ROUTER.tpot_summary().get(_g2_addr)
                    _g2_tpot = _g2_ti["tpot_ewma_ms"] if (_g2_ti and _g2_ti.get("samples", 0) >= 2) else None
                    _mig_act, _mig_cap, _mig_gap_ms, _mig_stage = ROLE_MIGRATOR.get_pacing_policy(
                        legacy_decode=_g2_rem_dec, gpu2_tpot_ms=_g2_tpot
                    )
                    req_migration_stage = _mig_stage
                    if _mig_act:
                        if _req_is_short:
                            # Bottleneck 1 fix: never enqueue tight-SLO short requests
                            # into GPU2's migration-paced Prefill queue.
                            p_candidates = [a for a in p_candidates if a != _g2_addr]
                            with stats_lock:
                                stats["migration_short_bypass_gpu2"] = stats.get("migration_short_bypass_gpu2", 0) + 1
                        else:
                            # Account for GPU2's breathing gap per queued request so PathCostRouter
                            # balances P0 vs GPU2 accurately while Proxy paces dispatch into GPU2.
                            with _P_INFLIGHT_LOCK:
                                _g2_q_reqs = _P_INFLIGHT.get(_g2_addr, 0)
                            mig_prefill_penalties = {_g2_addr: min(220.0, _mig_gap_ms * min(3, _g2_q_reqs + 1))}
            d_snap = LOAD_ROUTER.snapshot().get(decode_addr, {})
            d_active_reqs = max(0, int(d_snap.get("requests", 1)) - 1)
            d_tpot_info = LOAD_ROUTER.tpot_summary().get(decode_addr)
            d_tpot_ewma = (
                d_tpot_info["tpot_ewma_ms"]
                if (d_tpot_info is not None and d_tpot_info.get("samples", 0) >= 3)
                else None
            )
            d_kv_dt = (
                _get_decode_kv_dtype(decode_addr)
                if DECODE_KV_DTYPES_BY_PORT
                else PATH_COST_DECODE_KV_DTYPE_DEFAULT
            )
            if KV_BLOCK_INDEX is not None:
                _prompt_tok_ids = (
                    precomputed_prompt_token_ids
                    if precomputed_prompt_token_ids is not None
                    else await asyncio.to_thread(_extract_prompt_token_ids, data)
                )
            else:
                _prompt_tok_ids = None
            _req_elapsed_ms = (gateway_queue_ms_hdr or 0.0) + (time.perf_counter() - trace_started) * 1000.0
            req_deadline_mono = time.monotonic() + max(0.0, (_req_ttft_deadline_ms - _req_elapsed_ms) / 1000.0)
            pc_decision = PATH_COST_ROUTER.decide(
                conv_hash=conv_hash,
                input_tokens=route_input_tokens,
                decode_addr=decode_addr,
                prefill_candidates=p_candidates,
                preferred_prefill=assigned.get("prefill") or prefill_addr,
                decode_kv_dtype=d_kv_dt,
                prefill_kv_dtype=PATH_COST_PREFILL_KV_DTYPE,
                decode_active_reqs=d_active_reqs,
                decode_tpot_ewma_ms=d_tpot_ewma,
                allow_local=True,
                prompt_token_ids=_prompt_tok_ids,
                prefill_penalties=mig_prefill_penalties,
                ttft_deadline_ms=_req_ttft_deadline_ms,
                elapsed_ms=_req_elapsed_ms,
                deadline_aware=DEADLINE_SCHED_ENABLED,
                is_short_request=_req_is_short,
            )
            if pc_decision.use_local:
                routing_mode = "ppd_dynamic"
            else:
                routing_mode = "pd"
                if pc_decision.chosen_prefill:
                    if prefill_addr and pc_decision.chosen_prefill != prefill_addr:
                        with stats_lock:
                            stats["path_cost_p_rerouted"] = stats.get("path_cost_p_rerouted", 0) + 1
                    prefill_addr = pc_decision.chosen_prefill
                    if mig_gpu2_candidate and prefill_addr == mig_gpu2_candidate:
                        ROLE_MIGRATOR.consume_gpu2_prefill()
                        with stats_lock:
                            stats["migration_gpu2_p_admitted"] = stats.get("migration_gpu2_p_admitted", 0) + 1
            with stats_lock:
                stats[pc_decision.reason] = stats.get(pc_decision.reason, 0) + 1
                _k = "path_cost_local" if pc_decision.use_local else "path_cost_remote"
                stats[_k] = stats.get(_k, 0) + 1

        if (not PATH_COST_ROUTER_ENABLED and ROLE_MIGRATOR.is_active()
                and CONFIG_NAME == "2P_1D" and routing_mode == "pd"):
            _g2_addr = ROLE_MIGRATOR.gpu2_addr()
            if _g2_addr and prefill_addr == _g2_addr:
                _g2_rem_dec = LOAD_ROUTER.snapshot().get(_g2_addr, {}).get("requests", 0)
                _g2_ti = LOAD_ROUTER.tpot_summary().get(_g2_addr)
                _g2_tpot = _g2_ti["tpot_ewma_ms"] if (_g2_ti and _g2_ti.get("samples", 0) >= 2) else None
                with _P_INFLIGHT_LOCK:
                    _g2_p_inf = _P_INFLIGHT.get(_g2_addr, 0)
                _mig_dec = ROLE_MIGRATOR.evaluate_prefill_gate(
                    legacy_decode=_g2_rem_dec,
                    gpu2_prefill_inflight=_g2_p_inf,
                    gpu2_tpot_ms=_g2_tpot,
                )
                req_migration_stage = _mig_dec.stage
                if not _mig_dec.allow_gpu2:
                    with prefill_cv:
                        _p0 = next((a for a in prefill_instances if _get_port_from_addr(a) == 8100), None)
                    if _p0:
                        prefill_addr = _p0
                        with stats_lock:
                            stats["migration_gpu2_p_throttled"] = stats.get("migration_gpu2_p_throttled", 0) + 1
                else:
                    ROLE_MIGRATOR.consume_gpu2_prefill()
                    with stats_lock:
                        stats["migration_gpu2_p_admitted"] = stats.get("migration_gpu2_p_admitted", 0) + 1

        if decode_addr and DECODE_KV_DTYPES_BY_PORT:
            with stats_lock:
                _rk = f"routed_kv_{_get_decode_kv_dtype(decode_addr)}"
                stats[_rk] = stats.get(_rk, 0) + 1

        # Prepare conversation assignment; commit only after successful completion.
        new_assigned = {}
        if prefill_addr:
            new_assigned["prefill"] = prefill_addr
        if decode_addr:
            new_assigned["decode"] = decode_addr
        if replica_addr:
            new_assigned["replica"] = replica_addr

        turn_number = current_turn + 1
        def _commit_conversation():
            if _CONFIG_EPOCH == req_config_epoch:
                update_conversation(conv_hash, new_assigned)
            if PATH_COST_ROUTER_ENABLED:
                PATH_COST_ROUTER.record_completion(
                    conv_hash,
                    decode_addr=decode_addr,
                    prefill_addr=prefill_addr,
                    input_tokens=route_input_tokens,
                    output_tokens=route_output_tokens,
                    used_local=(routing_mode != "pd"),
                )

        # Update statistics
        _record_arrival()
        with stats_lock:
            stats["total_requests"] += 1
            if turn_number == 1:
                stats["turn1_requests"] += 1
            else:
                stats["turn2plus_requests"] += 1
                if assigned:
                    stats["cache_affinity_hits"] += 1
                else:
                    stats["cache_affinity_misses"] += 1

            if CONFIG_NAME == "1P_2D" and (EMBEDDED_GATEWAY is not None or os.environ.get("PPD_ADAPTIVE_GATEWAY") == "1"):
                _is_pfx_likely = (
                    gw_ctx.prefix_likely
                    if gw_ctx is not None
                    else (request.headers.get("X-PPD-Prefix-Likely") == "1")
                )
                if _is_pfx_likely:
                    stats["adaptive_prefix_likely"] += 1
                else:
                    stats["adaptive_prefix_unavailable"] += 1

            if routing_mode == "pd":
                stats["pd_requests"] += 1
            elif routing_mode == "ppd":
                stats["ppd_requests"] += 1
            elif routing_mode == "ppd_direct":
                stats["ppd_direct_requests"] += 1
            elif routing_mode == "ppd_dynamic":
                stats["ppd_dynamic_requests"] += 1
            elif routing_mode == "replica":
                stats["replica_requests"] += 1

        # Log PPD decision for analysis
        if ENABLE_PPD_MODE and ppd_decision is not None:
            log_ppd_decision(
                conv_hash=conv_hash,
                turn=turn_number,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                context_tokens=context_tokens,
                decision=ppd_decision,
                routing_mode=routing_mode,
            )

        is_streaming = data.get("stream", False)
        prefill_end = None
        if trace_record is not None:
            trace_record.update({
                "conversation_id": conversation_id or conv_hash[:12],
                "topology_epoch": req_config_epoch,
                "selected_prefill": prefill_addr if routing_mode == "pd" else None,
                "selected_decode": decode_addr or replica_addr,
                "migration_stage": req_migration_stage,
                "mode": routing_mode,
                "turn": turn_number,
                "decode": decode_addr,
                "input_tokens_est": input_tokens,
            })

        def _build_attempt_route():
            nonlocal routing_mode, prefill_addr
            if routing_mode == "replica":
                return f"replica_{uuid.uuid4().hex}", backend_url(replica_addr, request.path), None
            if routing_mode == "ppd_direct":
                return f"ppd_direct_{uuid.uuid4().hex}", backend_url(decode_addr, request.path), None
            if routing_mode == "ppd_dynamic":
                return f"ppd_dynamic_{uuid.uuid4().hex}", backend_url(decode_addr, request.path), None
            if prefill_addr and decode_addr and prefill_addr == decode_addr:
                routing_mode = "ppd_dynamic"
                return f"ppd_dynamic_{uuid.uuid4().hex}", backend_url(decode_addr, request.path), None
            with prefill_cv:
                p_zmq = prefill_instances.get(prefill_addr, ("", 0))[0]
            with decode_cv:
                d_zmq = decode_instances.get(decode_addr, ("", 0))[0]
            if not d_zmq:
                with ppd_decode_cv:
                    d_zmq = ppd_decode_instances.get(decode_addr, ("", 0))[0]
            kv_dtype_tag = "___kv_fp8___" if _get_decode_kv_dtype(decode_addr) == "fp8" else ""
            if (DUAL_GPU2_OFFLOAD_P and CONFIG_NAME == "1P_2D"
                    and _get_port_from_addr(decode_addr) == 8200
                    and route_input_tokens >= DUAL_GPU2_OFFLOAD_MIN_TOKENS):
                with prefill_cv:
                    gpu2_p = next((a for a in prefill_instances if _get_port_from_addr(a) == 8201), None)
                if gpu2_p is not None:
                    tpot_info = LOAD_ROUTER.tpot_summary().get(gpu2_p)
                    gpu2_tpot_ok = (tpot_info is None or tpot_info["samples"] < 3
                                    or tpot_info["tpot_ewma_ms"] <= DUAL_GPU2_MAX_TPOT_MS)
                    with _P_INFLIGHT_LOCK:
                        p0_busy = _P_INFLIGHT.get(prefill_addr, 0) >= 1
                        gpu2_p_free = _P_INFLIGHT.get(gpu2_p, 0) < DUAL_GPU2_MAX_P_INFLIGHT
                        if p0_busy and gpu2_p_free and gpu2_tpot_ok:
                            prefill_addr = gpu2_p
                            with prefill_cv:
                                p_zmq = prefill_instances.get(prefill_addr, ("", 0))[0]
                            with stats_lock:
                                stats["dual_gpu2_p_offload"] += 1
            if KV_CONNECTOR_MODE == "nixl":
                rid = f"nixl_{uuid.uuid4().hex}"
                p_req = build_nixl_prefill_payload(data)
                return rid, backend_url(decode_addr, request.path), p_req
            rid = f"___prefill_addr_{p_zmq}___decode_addr_{d_zmq}{kv_dtype_tag}_{uuid.uuid4().hex}"
            p_req = data.copy()
            p_req["max_tokens"] = 1
            p_req.pop("min_tokens", None)
            if "max_completion_tokens" in p_req:
                p_req["max_completion_tokens"] = 1
            return rid, backend_url(decode_addr, request.path), p_req

        # Bounded safe pre-first-token retry on transient backend connection drops
        # (e.g., idle HTTP/1.1 socket close before vLLM accepts the request).
        # Never retries once streaming headers / first token are opened.
        stream_chunks = None
        response_bytes = None
        request_id = None
        target_url = None
        for attempt in range(BACKEND_MAX_RETRIES + 1):
            request_id, target_url, prefill_request = _build_attempt_route()
            if trace_record is not None:
                trace_record["backend_request_id"] = request_id
                trace_record["selected_prefill"] = prefill_addr if prefill_request is not None else None
                trace_record["retry_count"] = attempt
            try:
                if prefill_request is not None:
                    prefill_start = time.perf_counter()
                    if trace_record is not None:
                        trace_record["proxy_to_p_ms"] = round((prefill_start - trace_started) * 1000, 3)
                    p_cost_ticket = None
                    if PATH_COST_ROUTER_ENABLED and prefill_addr:
                        _eff_p_toks = pc_decision.delta_p if pc_decision is not None else route_input_tokens
                        p_cost_ticket = PATH_COST_ROUTER.reserve_prefill(prefill_addr, _eff_p_toks)
                    with _P_INFLIGHT_LOCK:
                        _P_INFLIGHT[prefill_addr] = _P_INFLIGHT.get(prefill_addr, 0) + 1
                    _held_mig_slot = False
                    _dispatch_start = prefill_start
                    try:
                        if (ROLE_MIGRATOR.is_active() and CONFIG_NAME == "2P_1D"
                                and prefill_addr == ROLE_MIGRATOR.gpu2_addr()):
                            _held_mig_slot, _slot_stage = await _acquire_gpu2_migration_slot(prefill_addr, deadline_mono=req_deadline_mono)
                            if _held_mig_slot:
                                req_migration_stage = _slot_stage
                                if trace_record is not None:
                                    trace_record["migration_stage"] = _slot_stage
                        _dispatch_start = time.perf_counter()
                        _prefill_resp_buf = bytearray() if KV_CONNECTOR_MODE == "nixl" else None
                        async for _p_chunk in forward_request(
                            backend_url(prefill_addr, request.path),
                            prefill_request,
                            request_id,
                        ):
                            if _prefill_resp_buf is not None:
                                _prefill_resp_buf.extend(_p_chunk)
                    finally:
                        _pf_ms = (time.perf_counter() - _dispatch_start) * 1000.0
                        if _held_mig_slot:
                            await _release_gpu2_migration_slot(prefill_addr)
                        if p_cost_ticket is not None:
                            PATH_COST_ROUTER.release_prefill(p_cost_ticket, elapsed_ms=_pf_ms)
                        with _P_INFLIGHT_LOCK:
                            _P_INFLIGHT[prefill_addr] = max(0, _P_INFLIGHT.get(prefill_addr, 0) - 1)
                    prefill_end = time.perf_counter()
                    if trace_record is not None:
                        trace_record["p_elapsed_ms"] = round((prefill_end - prefill_start) * 1000, 3)
                    if KV_CONNECTOR_MODE == "nixl":
                        decode_payload, _nixl_ok = attach_nixl_decode_payload(
                            data, bytes(_prefill_resp_buf or b"")
                        )
                        with stats_lock:
                            _nk = "nixl_kv_params_forwarded" if _nixl_ok else "nixl_kv_params_missing"
                            stats[_nk] = stats.get(_nk, 0) + 1
                    else:
                        decode_payload = data
                else:
                    if KV_CONNECTOR_MODE == "nixl" and "kv_transfer_params" in data:
                        decode_payload = data.copy()
                        decode_payload.pop("kv_transfer_params", None)
                    else:
                        decode_payload = data

                if is_streaming:
                    stream_chunks = await open_backend_stream(target_url, decode_payload, request_id)
                else:
                    buf = bytearray()
                    async for chunk in forward_request(target_url, decode_payload, request_id):
                        buf.extend(chunk)
                    response_bytes = bytes(buf)
                req_retry_count = attempt
                break
            except RETRYABLE_BACKEND_ERRORS as exc:
                if attempt < BACKEND_MAX_RETRIES:
                    req_retry_count = attempt + 1
                    with stats_lock:
                        stats["backend_retries"] = stats.get("backend_retries", 0) + 1
                    _record_proxy_error({
                        "ts": round(time.time(), 3),
                        "request_id": client_request_id,
                        "conversation_id": conversation_id or conv_hash[:12],
                        "topology_epoch": req_config_epoch,
                        "gateway_queue_ms": gateway_queue_ms_hdr,
                        "selected_prefill": prefill_addr if prefill_request is not None else None,
                        "selected_decode": decode_addr or replica_addr,
                        "connection_error": f"{type(exc).__name__}: {exc}",
                        "retry_attempt": attempt + 1,
                        "recovered": True,
                    })
                    await asyncio.sleep(0.015 + random.uniform(0.0, 0.025))
                    continue
                raise

        resp_trace_headers = {
            "X-Request-Id": client_request_id,
            "X-PPD-Topology-Epoch": str(req_config_epoch),
            "X-PPD-Selected-Prefill": prefill_addr if routing_mode == "pd" else "local",
            "X-PPD-Selected-Decode": decode_addr or replica_addr or "",
            "X-PPD-Migration-Stage": req_migration_stage,
            "X-PPD-Retry-Count": str(req_retry_count),
        }
        if EMBEDDED_GATEWAY is not None:
            resp_trace_headers["X-PPD-Topology"] = CONFIG_NAME

        _gw_meta = {
            "topology_epoch": req_config_epoch,
            "migration_stage": req_migration_stage,
            "selected_prefill": prefill_addr if routing_mode == "pd" else "local",
            "selected_decode": decode_addr or replica_addr or "",
            "retry_count": req_retry_count,
        }

        if is_streaming:
            stream_chunks = _release_after_stream(
                stream_chunks, load_ticket, on_done=_commit_conversation,
                decode_addr=decode_addr if (LOAD_ROUTER_ENABLED or PATH_COST_ROUTER_ENABLED) else None,
                gw=EMBEDDED_GATEWAY, gw_ctx=gw_ctx, gw_meta=_gw_meta)
            load_ticket = None
            gw_ctx = None  # Ownership transferred to stream generator finally block.
            return Response(
                traced_forward(target_url, data, request_id, trace_record,
                               trace_started, prefill_end, stream_chunks)
                if trace_record is not None else stream_chunks,
                mimetype="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                    "Transfer-Encoding": "chunked",
                    **resp_trace_headers,
                }
            )
        else:
            _commit_conversation()
            if EMBEDDED_GATEWAY is not None and gw_ctx is not None:
                _p_t = _c_t = _cached_t = None
                try:
                    _p_t, _c_t, _cached_t = extract_usage_from_dict(json.loads(response_bytes))
                except (ValueError, TypeError):
                    pass
                EMBEDDED_GATEWAY.finish(
                    gw_ctx,
                    success=True,
                    actual_prompt_tokens=_p_t,
                    actual_completion_tokens=_c_t,
                    cached_tokens=_cached_t,
                    first_token_ms=round((time.monotonic() - gw_ctx.start_mono) * 1000.0, 3),
                    **_gw_meta,
                )
                gw_ctx = None
            if trace_record is not None:
                trace_record["first_token_ms"] = round((time.perf_counter() - trace_started) * 1000, 3)
                trace_record["kv_transfer_ms"] = 0.0 if prefill_end is None else round(
                    (time.perf_counter() - prefill_end) * 1000, 3)
                write_stage_trace(trace_record)
            return response_bytes, 200, {"Content-Type": "application/json", **resp_trace_headers}

    except BackendResponseError as e:
        gw_err_status = e.status
        gw_err_str = f"HTTP {e.status}"
        return Response(e.body, status=e.status, content_type=e.content_type)
    except (aiohttp.ClientError, TimeoutError) as e:
        err_str = f"{type(e).__name__}: {e}"
        gw_err_status = 502
        gw_err_str = err_str
        with stats_lock:
            stats["backend_502"] = stats.get("backend_502", 0) + 1
        err_rec = {
            "ts": round(time.time(), 3),
            "request_id": locals().get("client_request_id"),
            "conversation_id": locals().get("conversation_id"),
            "topology_epoch": locals().get("req_config_epoch"),
            "gateway_queue_ms": locals().get("gateway_queue_ms_hdr"),
            "selected_prefill": locals().get("prefill_addr"),
            "selected_decode": locals().get("decode_addr"),
            "kv_transfer_ms": None,
            "first_token_ms": round((time.perf_counter() - locals().get("trace_started", time.perf_counter())) * 1000, 3),
            "connection_error": err_str,
            "retry_count": locals().get("req_retry_count", 0),
            "recovered": False,
        }
        _record_proxy_error(err_rec)
        if locals().get("trace_record") is not None:
            trace_record.update({"connection_error": err_str, "retry_count": locals().get("req_retry_count", 0)})
            write_stage_trace(trace_record)
        return {"error": {"message": f"Backend unavailable: {type(e).__name__}", "code": 502}}, 502
    except Exception as e:
        import traceback
        gw_err_status = 500
        gw_err_str = f"{type(e).__name__}: {e}"
        print(f"[PROXY] Error: {e}")
        traceback.print_exc()
        return {"error": str(e)}, 500
    finally:
        if load_ticket is not None:
            LOAD_ROUTER.release(load_ticket)
        if EMBEDDED_GATEWAY is not None and gw_ctx is not None:
            EMBEDDED_GATEWAY.finish(
                gw_ctx,
                success=False,
                topology_epoch=locals().get("req_config_epoch"),
                migration_stage=locals().get("req_migration_stage"),
                selected_prefill=locals().get("prefill_addr"),
                selected_decode=locals().get("decode_addr"),
                conn_error=gw_err_str,
                retry_count=locals().get("req_retry_count", 0),
                status_code=gw_err_status,
            )


@app.route("/health", methods=["GET"])
async def health():
    return {"status": "alive"}


@app.route("/ready", methods=["GET"])
async def ready():
    if CONFIG_NAME == "3R":
        with replica_cv:
            addrs = list(replica_instances)
        if len(addrs) != 3:
            return {"ready": False, "reason": "replica registration incomplete"}, 503
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3)) as session:
            async def probe(addr):
                try:
                    async with session.get(backend_url(addr, "/v1/models")) as response:
                        return response.status == 200
                except (aiohttp.ClientError, TimeoutError):
                    return False
            reachable = await asyncio.gather(*(probe(addr) for addr in addrs))
        if not all(reachable):
            return {"ready": False, "reason": "replica unavailable"}, 503
        return {"ready": True}
    expected = {"1P_2D": (1, 2), "2P_1D": (2, 1)}.get(CONFIG_NAME)
    if expected is None:
        return {"ready": False, "reason": "readiness not configured"}, 503
    with prefill_cv:
        p_ports, d_ports = _active_ports(CONFIG_NAME)
        p_addrs = [addr for addr in prefill_instances
                   if _get_port_from_addr(addr) in p_ports]
    with decode_cv:
        d_addrs = [addr for addr in decode_instances
                   if _get_port_from_addr(addr) in d_ports]
    if (len(p_addrs), len(d_addrs)) != expected:
        return {"ready": False, "reason": "P/D registration incomplete"}, 503
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3)) as session:
        async def probe(addr):
            try:
                async with session.get(backend_url(addr, "/v1/models")) as response:
                    return response.status == 200
            except (aiohttp.ClientError, TimeoutError):
                return False
        reachable = await asyncio.gather(*(probe(addr) for addr in p_addrs + d_addrs))
    if not all(reachable):
        return {"ready": False, "reason": "P/D backend unavailable"}, 503
    if EMBEDDED_GATEWAY is not None and not (EMBEDDED_GATEWAY.topology and EMBEDDED_GATEWAY.gate.is_set()):
        return {"ready": False, "reason": "embedded gateway draining or starting"}, 503
    return {"ready": True}


@app.route("/v1/models", methods=["GET"])
async def list_models():
    model_name = os.environ.get("PPD_SERVED_MODEL_NAME") or os.environ.get("MODEL_PATH")
    if not model_name:
        return {"error": {"message": "Model name not configured", "code": 503}}, 503
    return {"object": "list", "data": [{"id": model_name, "object": "model",
                                         "created": 0, "owned_by": "ppd"}]}


def _build_status_dict() -> dict:
    with prefill_cv:
        p_list = list(prefill_instances.keys())
    with decode_cv:
        d_list = list(decode_instances.keys())
    with ppd_decode_cv:
        pd_list = list(ppd_decode_instances.keys())
    with replica_cv:
        r_list = list(replica_instances.keys())

    with stats_lock:
        current_stats = stats.copy()

    return {
        "unified_gateway": EMBEDDED_GATEWAY is not None,
        "config": CONFIG_NAME,
        "kv_connector": KV_CONNECTOR_MODE,
        "config_epoch": _CONFIG_EPOCH,
        "load_router_enabled": LOAD_ROUTER_ENABLED,
        "load_router_min_input_tokens": LOAD_ROUTER_MIN_INPUT_TOKENS,
        "load_router_inflight": LOAD_ROUTER.snapshot() if (LOAD_ROUTER_ENABLED or PATH_COST_ROUTER_ENABLED) else {},
        "load_router_tpot": LOAD_ROUTER.tpot_summary() if (LOAD_ROUTER_ENABLED or PATH_COST_ROUTER_ENABLED) else {},
        "load_router_first_local_max_tokens": LOAD_ROUTER_FIRST_LOCAL_MAX_TOKENS,
        "path_cost_router_enabled": PATH_COST_ROUTER_ENABLED,
        "path_cost_router": PATH_COST_ROUTER.snapshot() if PATH_COST_ROUTER_ENABLED else None,
        "kv_index": KV_BLOCK_INDEX.snapshot() if KV_BLOCK_INDEX is not None else None,
        "decode_kv_dtypes_by_port": DECODE_KV_DTYPES_BY_PORT,
        "precision_bf16_soft_reqs": PRECISION_BF16_SOFT_REQS,
        "precision_bf16_soft_tpot_ms": PRECISION_BF16_SOFT_TPOT_MS,
        "c_decode_balance": C_DECODE_BALANCE if CONFIG_NAME == "1P_2D" else None,
        "c_decode_gpu1_weight": C_DECODE_GPU1_WEIGHT if CONFIG_NAME == "1P_2D" else None,
        "c_first_local_threshold": C_FIRST_LOCAL_THRESHOLD if CONFIG_NAME == "1P_2D" else None,
        "hybrid_short_threshold": HYBRID_SHORT_THRESHOLD if CONFIG_NAME == "1R_1P_1D" else None,
        "hybrid_local_append_threshold": HYBRID_LOCAL_APPEND_THRESHOLD if CONFIG_NAME == "1R_1P_1D" else None,
        "hybrid_promote_threshold": HYBRID_PROMOTE_THRESHOLD if CONFIG_NAME == "1R_1P_1D" else None,
        "instances": {
            "prefill": p_list,
            "decode": d_list,
            "ppd_decode": pd_list,
            "replica": r_list,
        },
        "conversations": len(conversation_state),
        "keepalive_timeout": PROXY_KEEPALIVE_TIMEOUT,
        "backend_max_retries": BACKEND_MAX_RETRIES,
        "migration": ROLE_MIGRATOR.snapshot(),
        "gpu2_predrain_active": _GPU2_PREDRAIN_ACTIVE,
        "deadline_sched_enabled": DEADLINE_SCHED_ENABLED,
        "deadline_mig_edf_reorders": _GPU2_MIG_QUEUE.edf_reorders,
        "recent_errors": list(_RECENT_ERRORS),
        "stats": current_stats,
    }


@app.route("/status", methods=["GET"])
async def get_status():
    """Get proxy status."""
    return _build_status_dict()


def _commit_adaptive_config_inplace(
    old: Optional[str],
    target: Optional[str],
    progressive: Optional[bool] = None,
) -> Tuple[dict, int]:
    global CONFIG_NAME, _CONFIG_EPOCH, _GPU2_PREDRAIN_ACTIVE
    if old != CONFIG_NAME or target not in ("1P_2D", "2P_1D") or old == target:
        return {"error": "topology mismatch", "config": CONFIG_NAME}, 409
    with prefill_cv, decode_cv, conversation_lock:
        p_ports = {_get_port_from_addr(addr) for addr in prefill_instances}
        d_ports = {_get_port_from_addr(addr) for addr in decode_instances}
        required_p, required_d = _active_ports(target)
        if not required_p.issubset(p_ports) or not required_d.issubset(d_ports):
            return {"error": "new GPU2 role has not registered",
                    "prefill_ports": sorted(p_ports), "decode_ports": sorted(d_ports)}, 409
        # Registration for the stopped GPU2 process can remain until TTL expiry.
        if os.environ.get("PPD_DUAL_ROLE_GPU2") != "1":
            for registry, obsolete in ((prefill_instances, required_p),
                                       (decode_instances, required_d)):
                for addr in list(registry):
                    if _get_port_from_addr(addr) not in obsolete:
                        registry.pop(addr, None)
        conversation_state.clear()  # Old GPU2 KV and affinity must not be reused.
        CONFIG_NAME = target
        _CONFIG_EPOCH += 1
        _GPU2_PREDRAIN_ACTIVE = False
        _apply_path_cost_topology_defaults(CONFIG_NAME)
    use_progressive = PROGRESSIVE_MIGRATION_DEFAULT if progressive is None else bool(progressive)
    mig_snap = None
    if use_progressive and os.environ.get("PPD_DUAL_ROLE_GPU2") == "1":
        _g2 = _gpu2_addr_from_registries()
        _rem_dec = LOAD_ROUTER.snapshot().get(_g2, {}).get("requests", 0) if _g2 else 0
        with _P_INFLIGHT_LOCK:
            _rem_p = _P_INFLIGHT.get(_g2, 0) if _g2 else 0
        mig_snap = ROLE_MIGRATOR.start(
            old, target, gpu2_addr=_g2, legacy_decode=_rem_dec, legacy_prefill=_rem_p
        )
    return {"config": CONFIG_NAME, "config_epoch": _CONFIG_EPOCH, "migration": mig_snap}, 200


def _set_predrain_inplace(enabled: bool) -> dict:
    global _GPU2_PREDRAIN_ACTIVE
    _GPU2_PREDRAIN_ACTIVE = bool(enabled) if CONFIG_NAME == "1P_2D" else False
    return {"predrain_gpu2": _GPU2_PREDRAIN_ACTIVE, "config": CONFIG_NAME}


@app.route("/adaptive/config", methods=["POST"])
async def set_adaptive_config():
    """Commit a drained 1P2D/2P1D role change without restarting the proxy."""
    if EMBEDDED_GATEWAY is None and os.environ.get("PPD_ADAPTIVE_GATEWAY") != "1":
        return {"error": "adaptive gateway is not enabled"}, 403
    body = await request.get_json(silent=True)
    old = body.get("old") if isinstance(body, dict) else None
    target = body.get("target") if isinstance(body, dict) else None
    prog = body.get("progressive") if (isinstance(body, dict) and "progressive" in body) else None
    res, code = _commit_adaptive_config_inplace(old, target, prog)
    if code == 200 and EMBEDDED_GATEWAY is not None:
        EMBEDDED_GATEWAY.topology = CONFIG_NAME
        EMBEDDED_GATEWAY.last_migration_state = res.get("migration")
    return res, code


@app.route("/adaptive/predrain", methods=["POST"])
async def set_adaptive_predrain():
    """Toggle proactive GPU2 Decode pre-draining in 1P_2D before a 2P_1D switch."""
    if EMBEDDED_GATEWAY is None and os.environ.get("PPD_ADAPTIVE_GATEWAY") != "1":
        return {"error": "adaptive gateway mode is not enabled"}, 403
    body = await request.get_json(silent=True) or {}
    return _set_predrain_inplace(bool(body.get("enabled", False)))


@app.route("/adaptive/status", methods=["GET"])
async def get_adaptive_status():
    """Get embedded adaptive gateway status (same schema as adaptive_gateway.py)."""
    if EMBEDDED_GATEWAY is None:
        return {"error": "embedded adaptive gateway is not enabled"}, 404
    return EMBEDDED_GATEWAY.status_dict()


@app.route("/adaptive/switch", methods=["POST"])
async def trigger_adaptive_switch():
    """Manually trigger an adaptive topology switch in unified mode."""
    if EMBEDDED_GATEWAY is None:
        return {"error": "embedded adaptive gateway is not enabled"}, 404
    body = await request.get_json(silent=True)
    if not isinstance(body, dict):
        return {"error": "Invalid JSON request"}, 400
    target = body.get("topology")
    if target not in ("1P_2D", "2P_1D"):
        return {"error": "Unsupported topology"}, 400
    await EMBEDDED_GATEWAY.switch_topology(target)
    return (
        {"topology": EMBEDDED_GATEWAY.topology, "error": EMBEDDED_GATEWAY.last_error},
        200 if EMBEDDED_GATEWAY.topology == target else 503,
    )


@app.route("/stats", methods=["GET"])
async def get_stats():
    """Get detailed statistics."""
    with stats_lock:
        return stats.copy()


@app.route("/conversations", methods=["GET"])
async def get_conversations():
    """Get active conversations."""
    with conversation_lock:
        return {
            "count": len(conversation_state),
            "conversations": [
                {
                    "hash": k[:8],
                    "turn": v[0],
                    "age": int(time.time() - v[1]),
                    "assigned": v[2],
                }
                for k, v in list(conversation_state.items())[:50]
            ]
        }


@app.route("/conversations/reset", methods=["POST"])
async def reset_conversations():
    """Clear session affinity between independent benchmark runs."""
    with conversation_lock:
        cleared = len(conversation_state)
        conversation_state.clear()
    return {"status": "reset", "cleared_conversations": cleared}


@app.route("/ppd-decisions", methods=["GET"])
async def get_ppd_decisions():
    """Get PPD decision log for analysis."""
    with PPD_LOG_LOCK:
        all_decisions = PPD_DECISION_LOG.copy()

    # Compute summary statistics using ALL decisions (not just last 100)
    total = len(all_decisions)
    ppd_count = sum(1 for d in all_decisions if d.get("ppd_decision"))
    pd_count = total - ppd_count

    # Only return recent decisions for display (last 100)
    recent_decisions = all_decisions[-100:] if len(all_decisions) > 100 else all_decisions

    return {
        "ppd_mode_enabled": ENABLE_PPD_MODE,
        "total_logged": total,
        "ppd_decisions": ppd_count,
        "pd_decisions": pd_count,
        "ppd_ratio": ppd_count / max(1, total),
        "recent_decisions": recent_decisions,
        "engine_stats": PPD_DECISION_ENGINE.get_decision_stats() if PPD_DECISION_ENGINE else None,
    }


@app.route("/ppd-decisions/reset", methods=["POST"])
async def reset_ppd_decisions():
    """Reset PPD decision log. Used to clear stats between test runs."""
    global PPD_DECISION_LOG

    with PPD_LOG_LOCK:
        old_count = len(PPD_DECISION_LOG)
        PPD_DECISION_LOG = []

    # Also reset engine stats if available
    if PPD_DECISION_ENGINE is not None:
        PPD_DECISION_ENGINE.stats = type(PPD_DECISION_ENGINE.stats)()

    print(f"[PROXY] PPD decision log reset (cleared {old_count} entries)")

    return {
        "status": "reset",
        "cleared_entries": old_count,
    }


@app.route("/ppd-performance", methods=["GET"])
async def get_ppd_performance():
    """Get PPD performance comparison from the decision engine."""
    if PPD_DECISION_ENGINE is None:
        return {"error": "PPD mode not enabled"}, 400

    return {
        "base_config": PPD_DECISION_ENGINE.base_config,
        "ppd_config": PPD_DECISION_ENGINE.ppd_config,
        "comparison": PPD_DECISION_ENGINE.get_performance_comparison(),
    }


def main():
    global CONFIG_NAME, ENABLE_PPD_MODE, PPD_DECISION_ENGINE, EMBEDDED_GATEWAY
    global HYBRID_SHORT_THRESHOLD, HYBRID_LOCAL_APPEND_THRESHOLD, HYBRID_PROMOTE_THRESHOLD

    parser = argparse.ArgumentParser(description="Comprehensive Proxy Server")
    parser.add_argument("--config", type=str, default="2P_2D",
                        help="Configuration name (e.g., 2P_2D, 1P_3D, 4R)")
    parser.add_argument("--http-port", type=int, default=10001,
                        help="HTTP port for the proxy")
    parser.add_argument("--zmq-port", type=int, default=30001,
                        help="ZMQ port for service discovery")
    parser.add_argument("--host", type=str, default="0.0.0.0",
                        help="Host to bind to")
    parser.add_argument("--http-host", type=str, default=None,
                        help="HTTP bind host; defaults to --host")

    # Dynamic PPD mode arguments
    parser.add_argument("--enable-ppd-mode", action="store_true",
                        help="Enable dynamic PPD routing with decision engine")
    parser.add_argument("--ppd-benchmark-path", type=str,
                        default=os.path.join(PROJECT_DIR, "results", "comprehensive"),
                        help="Path to benchmark results for PPD decision engine")
    parser.add_argument("--w-ttft", type=float, default=1.0,
                        help="Weight for TTFT improvement in PPD decision (default: 1.0)")
    parser.add_argument("--w-tpot", type=float, default=1.0,
                        help="Weight for TPOT degradation penalty in PPD decision (default: 1.0)")
    parser.add_argument("--ppd-default-route", choices=("pd", "ppd"), default="ppd",
                        help="Route to use when no benchmark lookup is available")
    parser.add_argument("--hybrid-short-threshold", type=int, default=512,
                        help="Estimated first-turn tokens below this value route to R")
    parser.add_argument("--hybrid-local-append-threshold", type=int, default=512,
                        help="Estimated later-turn tokens below this value run locally on D")
    parser.add_argument("--hybrid-promote-threshold", type=int, default=1024,
                        help="Estimated later-turn tokens at or above this value move R sessions to P->D")

    # Unified single-process adaptive gateway options (eliminates :10000 -> :10001 HTTP hop)
    parser.add_argument("--enable-adaptive-gateway", action="store_true",
                        help="Run adaptive gateway controller in-process (single-hop unified server)")
    parser.add_argument("--compat-http-port", type=int, default=0,
                        help="Optional secondary HTTP port (e.g. 10001) served by the same process for /status compatibility")
    parser.add_argument("--asgi-server", choices=("auto", "uvicorn", "hypercorn"),
                        default=os.environ.get("PPD_ASGI_SERVER", "auto"),
                        help="ASGI server backend (auto prefers uvicorn+uvloop+httptools)")
    parser.add_argument("--tokenizer-path", default=None)
    parser.add_argument("--enable-switching", action="store_true")
    parser.add_argument("--dual-role", action="store_true")
    parser.add_argument("--soft-switch", action="store_true")
    parser.add_argument("--progressive-migration", action="store_true")
    parser.add_argument("--deadline-sched", action="store_true")
    parser.add_argument("--arrival-trigger", action="store_true")
    parser.add_argument("--arrival-window-seconds", type=float, default=4.0)
    parser.add_argument("--prefill-queue-trigger-ms", type=float, default=500.0)
    parser.add_argument("--short-ttft-slo-ms", type=float, default=500.0)
    parser.add_argument("--long-ttft-slo-ms", type=float, default=3000.0)
    parser.add_argument("--long-tokens", type=int, default=4096)
    parser.add_argument("--window-seconds", type=int, default=10)
    parser.add_argument("--min-requests", type=int, default=16)
    parser.add_argument("--min-observation-seconds", type=int, default=4)
    parser.add_argument("--short-decode-waiting-threshold", type=int, default=4)
    parser.add_argument("--cooldown-seconds", type=int, default=10)
    parser.add_argument("--poll-seconds", type=float, default=1.0)
    parser.add_argument("--drain-seconds", type=float, default=120.0)
    parser.add_argument("--switch-wait-seconds", type=float, default=180.0)
    parser.add_argument("--max-backend-requests", type=int, default=256)
    parser.add_argument("--policy-mode", choices=("legacy", "io_ratio"), default="io_ratio")
    parser.add_argument("--io-ratio-crit", type=float, default=4.8)
    parser.add_argument("--io-ratio-up", type=float, default=5.6)
    parser.add_argument("--io-ratio-down", type=float, default=3.6)
    parser.add_argument("--min-output-tokens", type=int, default=1024)
    parser.add_argument("--trace-log", default=None)

    args = parser.parse_args()
    CONFIG_NAME = args.config
    _apply_path_cost_topology_defaults(CONFIG_NAME)
    _init_kv_event_index()
    if C_DECODE_BALANCE not in ("hash", "round_robin", "weighted"):
        parser.error("C_DECODE_BALANCE must be hash, round_robin, or weighted")
    if C_DECODE_GPU1_WEIGHT < 1:
        parser.error("C_DECODE_GPU1_WEIGHT must be positive")
    if C_FIRST_LOCAL_THRESHOLD < 0:
        parser.error("C_FIRST_LOCAL_THRESHOLD must be nonnegative")
    if min(args.hybrid_short_threshold, args.hybrid_local_append_threshold,
           args.hybrid_promote_threshold) < 1:
        parser.error("hybrid thresholds must be positive")
    HYBRID_SHORT_THRESHOLD = args.hybrid_short_threshold
    HYBRID_LOCAL_APPEND_THRESHOLD = args.hybrid_local_append_threshold
    HYBRID_PROMOTE_THRESHOLD = args.hybrid_promote_threshold

    # Get decode port configuration
    decode_config = DECODE_PORTS_BY_CONFIG.get(CONFIG_NAME, {"D": [], "pD": []})
    d_ports = decode_config.get("D", [])
    ppd_ports = decode_config.get("pD", [])

    print(f"[PROXY] Starting Comprehensive Proxy")
    print(f"[PROXY] Config: {CONFIG_NAME}")
    print(f"[PROXY] Decode ports: D={d_ports}, pD={ppd_ports}")
    print(f"[PROXY] HTTP: {args.http_host or args.host}:{args.http_port}")
    print(f"[PROXY] ZMQ: {args.host}:{args.zmq_port}")

    # Initialize dynamic PPD mode if enabled
    if args.enable_ppd_mode:
        print(f"[PROXY] Dynamic PPD mode: ENABLED")
        print(f"[PROXY] Benchmark path: {args.ppd_benchmark_path}")
        print(f"[PROXY] Weights: w_ttft={args.w_ttft}, w_tpot={args.w_tpot}")

        try:
            from ppd.optimizer.ppd_decision_engine import PPDDecisionEngine
            # PPD mode is designed for D-node configs (e.g., 3P_1D)
            # The decision engine compares PD (base) vs pD (ppd) configs
            PPD_DECISION_ENGINE = PPDDecisionEngine(
                benchmark_data_path=args.ppd_benchmark_path,
                base_config=CONFIG_NAME,
                default_use_ppd=args.ppd_default_route == "ppd",
                w_ttft=args.w_ttft,
                w_tpot=args.w_tpot,
            )
            ENABLE_PPD_MODE = True
            print(f"[PROXY] PPD Decision Engine initialized successfully")
            print(f"[PROXY] Comparing: {PPD_DECISION_ENGINE.base_config} vs {PPD_DECISION_ENGINE.ppd_config}")
        except Exception as e:
            print(f"[PROXY] ERROR: Failed to initialize PPD Decision Engine: {e}")
            print(f"[PROXY] Continuing without dynamic PPD mode")
            ENABLE_PPD_MODE = False
    else:
        print(f"[PROXY] Dynamic PPD mode: DISABLED")

    # Initialize stats start time
    with stats_lock:
        stats["start_time"] = time.time()

    # Start service discovery
    start_service_discovery(args.host, args.zmq_port)

    # Register static replicas (if any in this config) and NIXL endpoints
    register_static_replicas()
    register_static_nixl_endpoints()

    if args.enable_adaptive_gateway:
        logging.basicConfig(level=logging.INFO)
        if args.tokenizer_path and not os.environ.get("PPD_TOKENIZER_PATH"):
            os.environ["PPD_TOKENIZER_PATH"] = args.tokenizer_path
        _get_proxy_tokenizer()  # Pre-load once for both KVBlockIndex and TopologyPolicy
        os.environ["PPD_ADAPTIVE_GATEWAY"] = "1"
        EMBEDDED_GATEWAY = EmbeddedAdaptiveGateway(
            get_status_cb=_build_status_dict,
            apply_config_cb=_commit_adaptive_config_inplace,
            apply_predrain_cb=_set_predrain_inplace,
            get_http_session_cb=_get_http_session,
            enable_switching=args.enable_switching,
            dual_role=args.dual_role,
            soft_switch=args.soft_switch,
            progressive_migration=args.progressive_migration,
            deadline_sched=args.deadline_sched,
            arrival_trigger=args.arrival_trigger,
            arrival_window_seconds=args.arrival_window_seconds,
            prefill_queue_trigger_ms=args.prefill_queue_trigger_ms,
            short_ttft_slo_ms=args.short_ttft_slo_ms,
            long_ttft_slo_ms=args.long_ttft_slo_ms,
            long_tokens=args.long_tokens,
            window_seconds=args.window_seconds,
            min_requests=args.min_requests,
            min_observation_seconds=args.min_observation_seconds,
            short_decode_waiting_threshold=args.short_decode_waiting_threshold,
            cooldown_seconds=args.cooldown_seconds,
            poll_seconds=args.poll_seconds,
            drain_seconds=args.drain_seconds,
            switch_wait_seconds=args.switch_wait_seconds,
            max_backend_requests=args.max_backend_requests,
            policy_mode=args.policy_mode,
            io_ratio_crit=args.io_ratio_crit,
            io_ratio_up=args.io_ratio_up,
            io_ratio_down=args.io_ratio_down,
            min_output_tokens=args.min_output_tokens,
            trace_log_path=args.trace_log,
        )
        print(f"[PROXY] Embedded Adaptive Gateway: ENABLED (single-process one-hop mode)")

    # Run via uvicorn + uvloop + httptools when available (2-3x faster SSE I/O than h11)
    bind_host = args.http_host or args.host
    ports = [args.http_port]
    if args.compat_http_port and args.compat_http_port != args.http_port:
        ports.append(args.compat_http_port)

    use_uvicorn = False
    if args.asgi_server in ("auto", "uvicorn"):
        try:
            import uvicorn  # noqa: F401
            use_uvicorn = True
        except ImportError:
            use_uvicorn = False

    if use_uvicorn:
        import uvicorn
        http_impl = "httptools"
        try:
            import httptools  # noqa: F401
        except ImportError:
            http_impl = "h11"
        runner = asyncio.run
        loop_name = "asyncio"
        try:
            import uvloop
            runner = uvloop.run
            loop_name = "uvloop"
        except ImportError:
            pass

        async def _serve_uvicorn():
            servers = []
            for idx, port in enumerate(ports):
                cfg = uvicorn.Config(
                    app,
                    host=bind_host,
                    port=port,
                    http=http_impl,
                    lifespan="on" if idx == 0 else "off",
                    access_log=False,
                    log_level="warning",
                    backlog=2048,
                    timeout_keep_alive=75,
                )
                srv = uvicorn.Server(cfg)
                if idx > 0:
                    srv.install_signal_handlers = lambda: None
                servers.append(srv)
            if len(servers) == 1:
                await servers[0].serve()
            else:
                tasks = [asyncio.create_task(s.serve()) for s in servers]
                try:
                    done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                    for s in servers:
                        s.should_exit = True
                    await asyncio.gather(*tasks, return_exceptions=True)
                except asyncio.CancelledError:
                    for s in servers:
                        s.should_exit = True
                    await asyncio.gather(*tasks, return_exceptions=True)
                    raise

        binds_str = ", ".join(f"http://{bind_host}:{p}" for p in ports)
        print(f"[PROXY] Serving via Uvicorn ({loop_name}+{http_impl}) on {binds_str} (backlog=2048)", flush=True)
        runner(_serve_uvicorn())
    else:
        try:
            from hypercorn.asyncio import serve as hypercorn_serve
            from hypercorn.config import Config as HypercornConfig
            hc_cfg = HypercornConfig()
            hc_cfg.bind = [f"{bind_host}:{p}" for p in ports]
            hc_cfg.backlog = 2048
            hc_cfg.keep_alive_timeout = 75
            hc_cfg.graceful_shutdown_timeout = 10
            hc_cfg.accesslog = None
            binds_str = ", ".join(f"http://{bind_host}:{p}" for p in ports)
            print(f"[PROXY] Serving via Hypercorn ASGI on {binds_str} (backlog=2048)", flush=True)
            asyncio.run(hypercorn_serve(app, hc_cfg))
        except ImportError:
            app.run(host=bind_host, port=args.http_port)



def _raise_nofile_limit(target: int = 65536) -> None:
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        new_soft = min(max(soft, target), hard) if hard > 0 else max(soft, target)
        if new_soft > soft:
            resource.setrlimit(resource.RLIMIT_NOFILE, (new_soft, hard))
    except Exception:
        pass

if __name__ == "__main__":
    _raise_nofile_limit()
    main()
