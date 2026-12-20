"""In-process adaptive gateway controller embedded inside comprehensive_proxy.

Eliminates the localhost HTTP/SSE hop between adaptive_gateway (:10000) and
comprehensive_proxy (:10001), avoiding duplicate JSON parsing, duplicate
tokenization, and double-hop SSE chunk forwarding while preserving 100% API,
telemetry, and switching parity with standalone adaptive_gateway.py.
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
import hashlib
import json
import logging
import os
import re
import threading
import time
from typing import Any, Awaitable, Callable, Optional

import aiohttp

from ppd.adaptive_policy import (
    PromptSignature,
    Sample,
    TopologyPolicy,
    extends_prefix,
    request_lengths,
    signature,
)
from ppd.deadline import EDFSlotPool, default_ttft_deadline_ms

LOG = logging.getLogger("adaptive_gateway")
WAITING_RE = re.compile(r"^vllm:num_requests_waiting(?:\{[^}]*\})?\s+([0-9.]+)", re.M)


def _normalize_token_ids(raw: Any) -> Optional[list[int]]:
    """Handle list[int] or transformers >=4.48 BatchEncoding/dict returns."""
    if raw is None:
        return None
    if hasattr(raw, "input_ids"):
        raw = raw.input_ids
    elif isinstance(raw, dict) and "input_ids" in raw:
        raw = raw["input_ids"]
    if isinstance(raw, list):
        return raw
    try:
        return list(raw)
    except TypeError:
        return None


def extract_tokens_and_lengths(
    payload: dict,
    tokenizer: Any,
    need_token_ids: bool = True,
) -> tuple[Optional[list[int]], int, int, int]:
    """Single-pass tokenization shared by KVBlockIndex and TopologyPolicy.

    Returns (prompt_token_ids, total_tokens, new_tokens, output_tokens).
    """
    fallback_total, fallback_new, fallback_out = request_lengths(payload)
    raw_ids = payload.get("prompt_token_ids")
    if isinstance(raw_ids, list):
        return raw_ids, fallback_total, fallback_new, fallback_out

    if tokenizer is None:
        return None, fallback_total, fallback_new, fallback_out

    try:
        messages = payload.get("messages")
        if isinstance(messages, list):
            tok_ids = _normalize_token_ids(
                tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True
                )
            )
            if tok_ids is not None:
                total_len = len(tok_ids)
                newest = next(
                    (
                        str(item.get("content", ""))
                        for item in reversed(messages)
                        if isinstance(item, dict) and item.get("role") == "user"
                    ),
                    "",
                )
                new_ids = _normalize_token_ids(
                    tokenizer.encode(newest, add_special_tokens=False)
                )
                new_len = len(new_ids) if new_ids is not None else fallback_new
                return (tok_ids if need_token_ids else None), total_len, new_len, fallback_out

        prompt = payload.get("prompt")
        if isinstance(prompt, str) and prompt:
            tok_ids = _normalize_token_ids(tokenizer.encode(prompt))
            if tok_ids is not None:
                total_len = len(tok_ids)
                newest = prompt.rsplit("User:", 1)[-1] if "User:" in prompt else prompt
                newest = newest.split("Assistant:", 1)[0]
                if newest == prompt:
                    new_len = total_len
                else:
                    new_ids = _normalize_token_ids(
                        tokenizer.encode(newest, add_special_tokens=False)
                    )
                    new_len = len(new_ids) if new_ids is not None else fallback_new
                return (tok_ids if need_token_ids else None), total_len, new_len, fallback_out
    except (ValueError, TypeError, KeyError) as exc:
        LOG.warning("Unified tokenizer fallback: %s", exc)

    return None, fallback_total, fallback_new, fallback_out


def extract_usage_from_dict(data: dict) -> tuple[Optional[int], Optional[int], Optional[int]]:
    usage = data.get("usage") or {}
    if not isinstance(usage, dict):
        return None, None, None
    prompt_toks = usage.get("prompt_tokens")
    comp_toks = usage.get("completion_tokens")
    details = usage.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    return (
        prompt_toks if isinstance(prompt_toks, int) else None,
        comp_toks if isinstance(comp_toks, int) else None,
        cached if isinstance(cached, int) else None,
    )


@dataclass
class GatewayRequestContext:
    request_id: str
    conversation_id: str
    session_key: str
    start_mono: float
    gateway_queue_ms: float
    ttft_deadline_ms: float
    total_tokens: int
    new_tokens: int
    output_tokens: int
    prefix_likely: bool
    first_uncached: bool
    payload_for_sig: dict
    finished: bool = False


class EmbeddedAdaptiveGateway:
    """In-process replacement for standalone adaptive_gateway.py."""

    def __init__(
        self,
        *,
        get_status_cb: Callable[[], dict],
        apply_config_cb: Callable[[str, str, bool], tuple[dict, int]],
        apply_predrain_cb: Callable[[bool], dict],
        get_http_session_cb: Callable[[], aiohttp.ClientSession],
        enable_switching: bool = True,
        dual_role: bool = True,
        soft_switch: bool = True,
        progressive_migration: bool = True,
        deadline_sched: bool = True,
        arrival_trigger: bool = True,
        arrival_window_seconds: float = 4.0,
        prefill_queue_trigger_ms: float = 500.0,
        short_ttft_slo_ms: float = 500.0,
        long_ttft_slo_ms: float = 3000.0,
        long_tokens: int = 4096,
        window_seconds: int = 10,
        min_requests: int = 16,
        min_observation_seconds: int = 4,
        short_decode_waiting_threshold: int = 4,
        cooldown_seconds: int = 10,
        poll_seconds: float = 1.0,
        drain_seconds: float = 120.0,
        switch_wait_seconds: float = 180.0,
        max_backend_requests: int = 256,
        policy_mode: str = "io_ratio",
        io_ratio_crit: float = 4.8,
        io_ratio_up: float = 5.6,
        io_ratio_down: float = 3.6,
        min_output_tokens: int = 1024,
        trace_log_path: Optional[str] = None,
        decode_metrics_url: str = "http://127.0.0.1:8200/metrics",
    ) -> None:
        self._get_status = get_status_cb
        self._apply_config = apply_config_cb
        self._apply_predrain = apply_predrain_cb
        self._get_http_session = get_http_session_cb
        self._decode_metrics_url = decode_metrics_url

        self.enable_switching = bool(enable_switching)
        self.dual_role = bool(dual_role)
        self.soft_switch = bool(soft_switch)
        self.progressive_migration = bool(progressive_migration)
        self.deadline_sched = bool(deadline_sched)
        self.arrival_trigger = bool(arrival_trigger)
        self.short_ttft_slo_ms = float(short_ttft_slo_ms)
        self.long_ttft_slo_ms = float(long_ttft_slo_ms)
        self.poll_seconds = float(poll_seconds)
        self.drain_seconds = float(drain_seconds)
        self.switch_wait_seconds = float(switch_wait_seconds)
        self.trace_log_path = trace_log_path

        self.policy = TopologyPolicy(
            long_tokens=long_tokens,
            window_seconds=window_seconds,
            min_requests=min_requests,
            cooldown_seconds=cooldown_seconds,
            min_observation_seconds=min_observation_seconds,
            short_decode_waiting_threshold=short_decode_waiting_threshold,
            policy_mode=policy_mode,
            io_ratio_crit=io_ratio_crit,
            io_ratio_up=io_ratio_up,
            io_ratio_down=io_ratio_down,
            min_output_tokens=min_output_tokens,
            arrival_trigger=arrival_trigger,
            arrival_window_seconds=arrival_window_seconds,
            prefill_queue_trigger_ms=prefill_queue_trigger_ms,
        )

        self.topology: Optional[str] = None
        self.signatures: dict[str, PromptSignature] = {}
        self.gate = asyncio.Event()
        self.gate.set()
        self.active = 0
        self.backend_slots = EDFSlotPool(
            max_backend_requests, edf_enabled=self.deadline_sched
        )
        self.admission_lock = asyncio.Lock()
        self.switch_lock = asyncio.Lock()
        self.draining = False
        self.switch_task: Optional[asyncio.Task] = None

        self.last_error: Optional[str] = None
        self.last_decision: Optional[str] = None
        self.last_decode_tpot_ms: Optional[float] = None
        self.last_migration_state: Optional[dict] = None
        self.last_prefill_queue_ms: Optional[float] = None
        self.predrain_gpu2_active: bool = False
        self.switch_history: list[dict] = []

        self.cache_observed_requests = 0
        self.cached_tokens_total = 0
        self.prefix_likely_requests = 0
        self.max_gateway_queue_ms = 0.0
        self.gateway_retries = 0
        self.gateway_502 = 0
        self.recent_errors: deque[dict] = deque(maxlen=50)

        self._trace_lock = threading.Lock()
        self._trace_fh = None
        self._trace_ino = None

    @staticmethod
    def session_key(authorization: str, conversation_id: str) -> str:
        return hashlib.sha256(f"{authorization}\0{conversation_id}".encode()).hexdigest()

    async def start(self) -> None:
        status = self._get_status()
        self.topology = status.get("config")
        if self.topology not in ("1P_2D", "2P_1D"):
            raise RuntimeError(f"Unsupported backend topology: {self.topology}")
        self.switch_task = asyncio.create_task(self._controller())
        LOG.warning(
            "EmbeddedAdaptiveGateway started (single-process unified mode, topology=%s, switching=%s, progressive=%s, edf=%s)",
            self.topology,
            self.enable_switching,
            self.progressive_migration,
            self.deadline_sched,
        )

    async def stop(self) -> None:
        if self.switch_task:
            self.switch_task.cancel()
            try:
                await self.switch_task
            except asyncio.CancelledError:
                pass
            self.switch_task = None
        with self._trace_lock:
            if self._trace_fh is not None and not self._trace_fh.closed:
                try:
                    self._trace_fh.close()
                except Exception:
                    pass
                self._trace_fh = None

    async def _decode_waiting(self) -> int:
        try:
            session = self._get_http_session()
            async with session.get(
                self._decode_metrics_url, timeout=aiohttp.ClientTimeout(total=3)
            ) as response:
                response.raise_for_status()
                values = [
                    float(value)
                    for value in WAITING_RE.findall(await response.text())
                ]
                return int(max(values)) if values else 0
        except (aiohttp.ClientError, TimeoutError, OSError):
            return 999

    def _read_internal_telemetry(self) -> Optional[float]:
        """Read proxy telemetry directly in-process (zero HTTP overhead)."""
        data = self._get_status()
        cfg = data.get("config")
        if cfg in ("1P_2D", "2P_1D"):
            self.topology = cfg
        self.last_migration_state = data.get("migration")
        pc_info = data.get("path_cost_router") or {}
        p_nodes = pc_info.get("prefill_nodes") or {}
        p_q_vals = []
        for p_entry in p_nodes.values():
            if isinstance(p_entry, dict):
                inf_toks = float(p_entry.get("inflight_tokens", 0) or 0)
                rate = max(
                    1000.0, float(p_entry.get("rate_tok_s", 12000.0) or 12000.0)
                )
                p_q_vals.append((inf_toks / rate) * 1000.0)
        self.last_prefill_queue_ms = (
            round(max(p_q_vals), 1) if p_q_vals else 0.0
        )
        tpot_map = data.get("load_router_tpot") or {}
        vals = [
            float(entry["tpot_ewma_ms"])
            for entry in tpot_map.values()
            if isinstance(entry, dict)
            and entry.get("samples", 0) >= 3
            and entry.get("tpot_ewma_ms") is not None
        ]
        return round(max(vals), 2) if vals else None

    async def _controller(self) -> None:
        while True:
            await asyncio.sleep(self.poll_seconds)
            try:
                if self.draining or not self.topology:
                    continue
                now = time.monotonic()
                for key, sig in list(self.signatures.items()):
                    if now - sig.completed_at > 120:
                        self.signatures.pop(key, None)
                waiting = await self._decode_waiting()
                decode_tpot_ms = self._read_internal_telemetry()
                self.last_decode_tpot_ms = decode_tpot_ms
                desired = self.policy.desired(
                    self.topology,
                    now,
                    waiting,
                    decode_tpot_ms=decode_tpot_ms,
                    prefill_queue_ms=self.last_prefill_queue_ms,
                )
                self.last_decision = desired
                _win = self.policy.summary(now)
                if _win["requests"] > 0 or _win.get("arrival_requests", 0) > 0:
                    LOG.warning(
                        "controller topology=%s desired=%s src=%s io=%.2f arr_io=%.2f(n=%d) p0_q=%sms reqs=%d out=%d wait=%d tpot=%s",
                        self.topology,
                        desired,
                        self.policy.last_trigger_source,
                        _win["effective_io_ratio"],
                        _win.get("arrival_io_ratio", 0.0),
                        _win.get("arrival_requests", 0),
                        self.last_prefill_queue_ms,
                        _win["requests"],
                        _win["total_output_tokens"],
                        waiting,
                        decode_tpot_ms,
                    )
                _mig_active = bool(
                    (self.last_migration_state or {}).get("active", False)
                )
                if (
                    desired != self.topology
                    and self.enable_switching
                    and not _mig_active
                ):
                    await self.switch_topology(desired)
                elif (
                    self.enable_switching
                    and self.dual_role
                    and not _mig_active
                ):
                    want_pd = self.policy.should_predrain_gpu2(
                        self.topology,
                        now,
                        decode_tpot_ms=decode_tpot_ms,
                        prefill_queue_ms=self.last_prefill_queue_ms,
                    )
                    if want_pd != self.predrain_gpu2_active:
                        res = self._apply_predrain(want_pd)
                        self.predrain_gpu2_active = bool(
                            res.get("predrain_gpu2", want_pd)
                        )
                        LOG.warning(
                            "GPU2 pre-drain -> %s (topology=%s, p0_q=%s, tpot=%s)",
                            self.predrain_gpu2_active,
                            self.topology,
                            self.last_prefill_queue_ms,
                            self.last_decode_tpot_ms,
                        )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.last_error = f"controller: {type(exc).__name__}: {exc}"
                LOG.exception("Topology controller iteration failed")

    async def switch_topology(self, target: str) -> None:
        async with self.switch_lock:
            await self._switch_locked(target)

    async def _switch_locked(self, target: str) -> None:
        old = self.topology
        if old == target or old not in ("1P_2D", "2P_1D"):
            return
        switch_started = time.monotonic()

        if self.dual_role and (self.soft_switch or self.progressive_migration):
            inflight_before = self.active
            win_info = self.policy.summary(switch_started)
            try:
                res, status_code = self._apply_config(
                    old, target, self.progressive_migration
                )
                if status_code != 200:
                    raise RuntimeError(
                        f"In-process dual-role switch returned {status_code}: {res}"
                    )
                self.topology = res.get("config")
                if self.topology != target:
                    raise RuntimeError(f"Expected {target}, got {self.topology}")
                self.last_migration_state = res.get("migration")
                sw_now = time.monotonic()
                self.policy.samples.clear()
                self.policy.arrival_samples.clear()
                self.policy._predrain_active = False
                self.predrain_gpu2_active = False
                self.policy.last_switch_at = sw_now
                self.last_error = None
                total_s = round(sw_now - switch_started, 6)
                _sw_mode = (
                    "progressive_soft"
                    if self.progressive_migration
                    else "soft_nonblocking"
                )
                self.switch_history.append(
                    {
                        "mode": _sw_mode,
                        "from": old,
                        "to": target,
                        "wall_ts": round(time.time(), 3),
                        "drain_s": 0.0,
                        "total_s": round(total_s, 4),
                        "total_ms": round((sw_now - switch_started) * 1000.0, 3),
                        "inflight_at_switch": inflight_before,
                        "trigger_source": self.policy.last_trigger_source,
                        "io_ratio": win_info.get("effective_io_ratio"),
                        "arrival_io_ratio": win_info.get("arrival_io_ratio"),
                        "prefill_queue_ms": self.last_prefill_queue_ms,
                        "decode_tpot_ms": self.last_decode_tpot_ms,
                        "window_requests": win_info.get("requests"),
                    }
                )
                LOG.warning(
                    "Soft-switched topology %s -> %s in %.3fms (drain=0.00s, inflight=%d, io_ratio=%s)",
                    old,
                    target,
                    (sw_now - switch_started) * 1000.0,
                    inflight_before,
                    win_info.get("effective_io_ratio"),
                )
            except Exception as exc:
                self.last_error = f"soft_switch: {type(exc).__name__}: {exc}"
                LOG.exception("Soft topology switch failed")
            return

        # Drained switch fallback (non-soft dual-role)
        self.draining = True
        async with self.admission_lock:
            self.gate.clear()
        try:
            deadline = time.monotonic() + self.drain_seconds
            while self.active and time.monotonic() < deadline:
                await asyncio.sleep(0.25)
            if self.active:
                raise RuntimeError(
                    f"Drain timed out with {self.active} active requests"
                )
            drained_at = time.monotonic()
            res, status_code = self._apply_config(old, target, False)
            if status_code != 200:
                raise RuntimeError(
                    f"In-process drained switch returned {status_code}: {res}"
                )
            self.topology = res.get("config")
            if self.topology != target:
                raise RuntimeError(f"Expected {target}, got {self.topology}")
            sw_now = time.monotonic()
            win_info = self.policy.summary(sw_now)
            self.signatures.clear()
            self.policy.samples.clear()
            self.policy.arrival_samples.clear()
            self.policy.last_switch_at = sw_now
            self.last_error = None
            total_s = round(sw_now - switch_started, 3)
            drain_s = round(drained_at - switch_started, 3)
            self.switch_history.append(
                {
                    "mode": "drained",
                    "from": old,
                    "to": target,
                    "wall_ts": round(time.time(), 3),
                    "drain_s": drain_s,
                    "total_s": total_s,
                    "io_ratio": win_info.get("effective_io_ratio"),
                    "decode_tpot_ms": self.last_decode_tpot_ms,
                    "window_requests": win_info.get("requests"),
                }
            )
            LOG.warning(
                "Switched topology %s -> %s in %.2fs (drain=%.2fs, io_ratio=%s)",
                old,
                target,
                total_s,
                drain_s,
                win_info.get("effective_io_ratio"),
            )
        except Exception as exc:
            self.last_error = f"switch: {type(exc).__name__}: {exc}"
            LOG.exception("Topology switch failed")
        finally:
            self.draining = False
            self.gate.set()

    async def admit(
        self,
        *,
        authorization: str,
        request_id: str,
        conversation_id: str,
        payload: dict,
        total_tokens: int,
        new_tokens: int,
        output_tokens: int,
    ) -> GatewayRequestContext:
        queue_start = time.monotonic()
        req_ttft_deadline_ms = default_ttft_deadline_ms(
            total_tokens,
            short_slo_ms=self.short_ttft_slo_ms,
            long_slo_ms=self.long_ttft_slo_ms,
        )
        await self.backend_slots.acquire(
            deadline_mono=queue_start + req_ttft_deadline_ms / 1000.0
        )
        try:
            while True:
                await asyncio.wait_for(
                    self.gate.wait(), timeout=self.switch_wait_seconds
                )
                async with self.admission_lock:
                    if self.gate.is_set() and self.topology:
                        self.active += 1
                        break
        except BaseException:
            self.backend_slots.release()
            raise

        key = self.session_key(authorization, conversation_id)
        old_sig = self.signatures.get(key)
        prefix_likely = bool(old_sig and extends_prefix(old_sig, payload))
        first_uncached = not prefix_likely
        if prefix_likely:
            self.prefix_likely_requests += 1

        now = time.monotonic()
        _arr_new_in = (
            min(max(1, new_tokens), max(1, total_tokens))
            if prefix_likely
            else max(1, total_tokens)
        )
        self.policy.record_arrival(
            Sample(
                now,
                total_tokens,
                output_tokens,
                first_uncached,
                True,
                new_input_tokens=_arr_new_in,
            )
        )
        gateway_queue_ms = (now - queue_start) * 1000.0
        if gateway_queue_ms > self.max_gateway_queue_ms:
            self.max_gateway_queue_ms = gateway_queue_ms

        if payload.get("stream"):
            payload["stream_options"] = {
                **(payload.get("stream_options") or {}),
                "include_usage": True,
            }

        return GatewayRequestContext(
            request_id=request_id,
            conversation_id=conversation_id,
            session_key=key,
            start_mono=now,
            gateway_queue_ms=gateway_queue_ms,
            ttft_deadline_ms=req_ttft_deadline_ms,
            total_tokens=total_tokens,
            new_tokens=new_tokens,
            output_tokens=output_tokens,
            prefix_likely=prefix_likely,
            first_uncached=first_uncached,
            payload_for_sig=payload,
        )

    def _write_trace(self, record: dict) -> None:
        if not self.trace_log_path:
            return
        line = json.dumps(record, separators=(",", ":")) + "\n"
        with self._trace_lock:
            try:
                st = (
                    os.stat(self.trace_log_path)
                    if os.path.exists(self.trace_log_path)
                    else None
                )
                if (
                    self._trace_fh is None
                    or self._trace_fh.closed
                    or st is None
                    or st.st_ino != self._trace_ino
                    or st.st_size == 0
                ):
                    if self._trace_fh is not None and not self._trace_fh.closed:
                        try:
                            self._trace_fh.close()
                        except Exception:
                            pass
                    self._trace_fh = open(
                        self.trace_log_path, "a", encoding="utf-8", buffering=1
                    )
                    self._trace_ino = os.fstat(self._trace_fh.fileno()).st_ino
                self._trace_fh.write(line)
            except OSError:
                pass

    def finish(
        self,
        ctx: GatewayRequestContext,
        *,
        success: bool,
        actual_prompt_tokens: Optional[int] = None,
        actual_completion_tokens: Optional[int] = None,
        cached_tokens: Optional[int] = None,
        first_token_ms: Optional[float] = None,
        topology_epoch: Optional[Any] = None,
        migration_stage: Optional[str] = None,
        selected_prefill: Optional[str] = None,
        selected_decode: Optional[str] = None,
        conn_error: Optional[str] = None,
        retry_count: int = 0,
        status_code: int = 200,
    ) -> None:
        if ctx.finished:
            return
        ctx.finished = True
        self.active = max(0, self.active - 1)
        self.backend_slots.release()

        if status_code == 502:
            self.gateway_502 += 1
        if retry_count > 0:
            self.gateway_retries += retry_count
        if conn_error and not success:
            self.recent_errors.append(
                {
                    "ts": round(time.time(), 3),
                    "request_id": ctx.request_id,
                    "conversation_id": ctx.conversation_id,
                    "topology_epoch": topology_epoch,
                    "gateway_queue_ms": round(ctx.gateway_queue_ms, 3),
                    "selected_prefill": selected_prefill,
                    "selected_decode": selected_decode,
                    "first_token_ms": first_token_ms,
                    "connection_error": conn_error,
                    "retry_count": retry_count,
                    "recovered": False,
                }
            )

        eff_prompt = (
            actual_prompt_tokens
            if actual_prompt_tokens is not None
            else ctx.total_tokens
        )
        if ctx.prefix_likely:
            eff_new_in = min(max(1, ctx.new_tokens), max(1, eff_prompt))
        else:
            eff_new_in = max(1, eff_prompt)
        eff_out = (
            actual_completion_tokens
            if actual_completion_tokens is not None
            else ctx.output_tokens
        )
        now = time.monotonic()
        if ctx.start_mono >= self.policy.last_switch_at:
            self.policy.record(
                Sample(
                    now,
                    eff_prompt,
                    ctx.output_tokens,
                    ctx.first_uncached,
                    success,
                    new_input_tokens=eff_new_in,
                    actual_output_tokens=eff_out,
                )
            )
        if success:
            new_sig = signature(ctx.payload_for_sig)
            if new_sig is not None:
                self.signatures[ctx.session_key] = new_sig

        if self.trace_log_path:
            self._write_trace(
                {
                    "request_id": ctx.request_id,
                    "conversation_id": ctx.conversation_id,
                    "topology": self.topology,
                    "topology_epoch": str(topology_epoch)
                    if topology_epoch is not None
                    else None,
                    "migration_stage": migration_stage,
                    "gateway_queue_ms": round(ctx.gateway_queue_ms, 3),
                    "selected_prefill": selected_prefill,
                    "selected_decode": selected_decode,
                    "first_token_ms": first_token_ms,
                    "total_ms": round((now - ctx.start_mono) * 1000.0, 3),
                    "connection_error": conn_error,
                    "retry_count": retry_count,
                    "success": success,
                }
            )
        if cached_tokens is not None:
            self.cache_observed_requests += 1
            self.cached_tokens_total += cached_tokens

    def status_dict(self) -> dict:
        return {
            "unified_single_process": True,
            "topology": self.topology,
            "switching_enabled": self.enable_switching,
            "draining": self.draining,
            "active_requests": self.active,
            "tracked_prefixes": len(self.signatures),
            "prefix_likely_requests": self.prefix_likely_requests,
            "cache_observed_requests": self.cache_observed_requests,
            "cached_tokens_total": self.cached_tokens_total,
            "max_gateway_queue_ms": round(self.max_gateway_queue_ms, 2),
            "gateway_retries": self.gateway_retries,
            "gateway_502": self.gateway_502,
            "recent_errors": list(self.recent_errors),
            "window": self.policy.summary(time.monotonic()),
            "last_decode_tpot_ms": self.last_decode_tpot_ms,
            "progressive_migration": self.progressive_migration,
            "deadline_sched": self.deadline_sched,
            "arrival_trigger": self.arrival_trigger,
            "last_prefill_queue_ms": self.last_prefill_queue_ms,
            "predrain_gpu2_active": self.predrain_gpu2_active,
            "gateway_edf_reorders": self.backend_slots.edf_reorders,
            "migration": self.last_migration_state,
            "switch_history": self.switch_history,
            "last_decision": self.last_decision,
            "last_error": self.last_error,
        }
