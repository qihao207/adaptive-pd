#!/usr/bin/env python3
"""Stable API ingress and slow topology controller for three GPU P/D serving."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import re
import sys
import time
from collections import deque
import random
import uuid

import aiohttp
from aiohttp import web

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))
from ppd.deadline import EDFSlotPool, default_ttft_deadline_ms
from ppd.adaptive_policy import (PromptSignature, Sample, TopologyPolicy,
                                 extends_prefix, request_lengths, signature)

LOG = logging.getLogger("adaptive_gateway")
HOP_HEADERS = {"host", "content-length", "transfer-encoding", "connection"}
WAITING_RE = re.compile(r'^vllm:num_requests_waiting(?:\{[^}]*\})?\s+([0-9.]+)', re.M)


class Gateway:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.policy = TopologyPolicy(long_tokens=args.long_tokens,
                                     window_seconds=args.window_seconds,
                                     min_requests=args.min_requests,
                                     cooldown_seconds=args.cooldown_seconds,
                                     min_observation_seconds=args.min_observation_seconds,
                                     short_decode_waiting_threshold=args.short_decode_waiting_threshold,
                                     policy_mode=args.policy_mode,
                                     io_ratio_crit=args.io_ratio_crit,
                                     io_ratio_up=args.io_ratio_up,
                                     io_ratio_down=args.io_ratio_down,
                                     min_output_tokens=args.min_output_tokens,
                                     arrival_trigger=getattr(args, "arrival_trigger", False),
                                     arrival_window_seconds=getattr(args, "arrival_window_seconds", 4.0),
                                     prefill_queue_trigger_ms=getattr(args, "prefill_queue_trigger_ms", 500.0))
        self.session: aiohttp.ClientSession | None = None
        self.topology: str | None = None
        self.signatures: dict[str, PromptSignature] = {}
        self.gate = asyncio.Event()
        self.gate.set()
        self.active = 0
        self.backend_slots = EDFSlotPool(args.max_backend_requests, edf_enabled=getattr(args, 'deadline_sched', False))
        self.admission_lock = asyncio.Lock()
        self.switch_lock = asyncio.Lock()
        self.draining = False
        self.switch_task: asyncio.Task | None = None
        self.last_error: str | None = None
        self.last_decision: str | None = None
        self.last_decode_tpot_ms: float | None = None
        self.last_migration_state: dict | None = None
        self.last_prefill_queue_ms: float | None = None
        self.predrain_gpu2_active: bool = False
        self.switch_history: list[dict] = []
        self.cache_observed_requests = 0
        self.cached_tokens_total = 0
        self.prefix_likely_requests = 0
        self.max_gateway_queue_ms = 0.0
        self.gateway_retries = 0
        self.gateway_502 = 0
        self.recent_errors: deque[dict] = deque(maxlen=50)
        self.trace_log_path = getattr(args, "trace_log", None)
        self.admin_key = (PROJECT_DIR / ".secrets" / "1P_2D_admin.key").read_text().strip()
        self.tokenizer = None

    def _admin_headers(self) -> dict:
        return {"Authorization": f"Bearer {self.admin_key}"}

    async def start(self, app: web.Application):
        if self.args.tokenizer_path:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.args.tokenizer_path)
        self.session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(
                limit=512,
                keepalive_timeout=10.0,
                enable_cleanup_closed=True,
            ),
            timeout=aiohttp.ClientTimeout(total=6 * 60 * 60),
        )
        self.topology = await self._read_topology()
        if self.topology not in ("1P_2D", "2P_1D"):
            raise RuntimeError(f"Unsupported backend topology: {self.topology}")
        self.switch_task = asyncio.create_task(self._controller())

    async def stop(self, app: web.Application):
        if self.switch_task:
            self.switch_task.cancel()
            try:
                await self.switch_task
            except asyncio.CancelledError:
                pass
        if self.session:
            await self.session.close()

    async def _read_topology(self) -> str:
        assert self.session is not None
        async with self.session.get(f"{self.args.backend}/status",
                                    headers=self._admin_headers(),
                                    timeout=aiohttp.ClientTimeout(total=5)) as response:
            response.raise_for_status()
            return (await response.json())["config"]

    async def _decode_waiting(self) -> int:
        assert self.session is not None
        try:
            async with self.session.get("http://127.0.0.1:8200/metrics",
                                        timeout=aiohttp.ClientTimeout(total=3)) as response:
                response.raise_for_status()
                values = [float(value) for value in WAITING_RE.findall(await response.text())]
                return int(max(values)) if values else 0
        except (aiohttp.ClientError, TimeoutError):
            return 999

    async def _decode_tpot_ewma(self) -> float | None:
        assert self.session is not None
        try:
            async with self.session.get(f"{self.args.backend}/status",
                                        headers=self._admin_headers(),
                                        timeout=aiohttp.ClientTimeout(total=3)) as response:
                response.raise_for_status()
                data = await response.json()
                self.last_migration_state = data.get("migration")
                pc_info = data.get("path_cost_router") or {}
                p_nodes = pc_info.get("prefill_nodes") or {}
                p_q_vals = []
                for p_entry in p_nodes.values():
                    if isinstance(p_entry, dict):
                        inf_toks = float(p_entry.get("inflight_tokens", 0) or 0)
                        rate = max(1000.0, float(p_entry.get("rate_tok_s", 12000.0) or 12000.0))
                        p_q_vals.append((inf_toks / rate) * 1000.0)
                self.last_prefill_queue_ms = round(max(p_q_vals), 1) if p_q_vals else 0.0
                tpot_map = data.get("load_router_tpot") or {}
                vals = [
                    float(entry["tpot_ewma_ms"])
                    for entry in tpot_map.values()
                    if isinstance(entry, dict)
                    and entry.get("samples", 0) >= 3
                    and entry.get("tpot_ewma_ms") is not None
                ]
                return round(max(vals), 2) if vals else None
        except Exception:
            return None

    async def _controller(self):
        while True:
            await asyncio.sleep(self.args.poll_seconds)
            try:
                if self.draining or not self.topology:
                    continue
                now = time.monotonic()
                for key, sig in list(self.signatures.items()):
                    if now - sig.completed_at > 120:
                        self.signatures.pop(key, None)
                waiting = await self._decode_waiting()
                decode_tpot_ms = await self._decode_tpot_ewma()
                self.last_decode_tpot_ms = decode_tpot_ms
                desired = self.policy.desired(
                    self.topology, now, waiting,
                    decode_tpot_ms=decode_tpot_ms,
                    prefill_queue_ms=self.last_prefill_queue_ms,
                )
                self.last_decision = desired
                _win = self.policy.summary(now)
                if _win["requests"] > 0 or _win.get("arrival_requests", 0) > 0:
                    LOG.warning(
                        "controller topology=%s desired=%s src=%s io=%.2f arr_io=%.2f(n=%d) p0_q=%sms reqs=%d out=%d wait=%d tpot=%s",
                        self.topology, desired, self.policy.last_trigger_source,
                        _win["effective_io_ratio"], _win.get("arrival_io_ratio", 0.0),
                        _win.get("arrival_requests", 0), self.last_prefill_queue_ms,
                        _win["requests"], _win["total_output_tokens"], waiting, decode_tpot_ms,
                    )
                _mig_active = bool((self.last_migration_state or {}).get("active", False))
                if desired != self.topology and self.args.enable_switching and not _mig_active:
                    await self._switch(desired)
                elif self.args.enable_switching and self.args.dual_role and not _mig_active:
                    want_pd = self.policy.should_predrain_gpu2(
                        self.topology, now,
                        decode_tpot_ms=decode_tpot_ms,
                        prefill_queue_ms=self.last_prefill_queue_ms,
                    )
                    if want_pd != self.predrain_gpu2_active:
                        await self._set_predrain_gpu2(want_pd)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.last_error = f"controller: {type(exc).__name__}: {exc}"
                LOG.exception("Topology controller iteration failed")

    async def _run_script(self, name: str) -> None:
        path = PROJECT_DIR / "scripts" / "server" / name
        env = os.environ.copy()
        env["PPD_ADAPTIVE_GATEWAY"] = "1"
        process = await asyncio.create_subprocess_exec(
            "bash", str(path), cwd=str(PROJECT_DIR), env=env,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        try:
            output, _ = await asyncio.wait_for(process.communicate(), timeout=330)
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()
            raise RuntimeError(f"{name} timed out")
        if process.returncode:
            raise RuntimeError(f"{name} exited {process.returncode}: "
                               f"{output.decode(errors='replace')[-800:]}")
        LOG.warning("%s: %s", name, output.decode(errors="replace")[-1200:])

    async def _hot_switch(self, target: str) -> None:
        path = PROJECT_DIR / "scripts" / "server" / "switch_adaptive_gpu2.py"
        process = await asyncio.create_subprocess_exec(
            sys.executable, str(path), target, cwd=str(PROJECT_DIR),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        try:
            output, _ = await asyncio.wait_for(process.communicate(), timeout=390)
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()
            raise RuntimeError("GPU2 hot switch timed out")
        message = output.decode(errors="replace")[-1600:]
        if process.returncode:
            raise RuntimeError(f"GPU2 hot switch exited {process.returncode}: {message}")
        LOG.warning("GPU2 hot switch: %s", message)

    async def _set_predrain_gpu2(self, enabled: bool) -> None:
        assert self.session is not None
        try:
            async with self.session.post(
                f"{self.args.backend}/adaptive/predrain",
                json={"enabled": bool(enabled)},
                headers=self._admin_headers(),
                timeout=aiohttp.ClientTimeout(total=2),
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    self.predrain_gpu2_active = bool(data.get("predrain_gpu2", enabled))
                    LOG.warning(
                        "GPU2 pre-drain -> %s (topology=%s, p0_q=%s, tpot=%s)",
                        self.predrain_gpu2_active, self.topology,
                        self.last_prefill_queue_ms, self.last_decode_tpot_ms,
                    )
        except Exception as exc:
            LOG.warning("Failed to set GPU2 pre-drain=%s: %s", enabled, exc)

    async def _dual_switch(self, old: str, target: str) -> None:
        assert self.session is not None
        async with self.session.post(
                f"{self.args.backend}/adaptive/config",
                json={
                    "old": old,
                    "target": target,
                    "progressive": bool(getattr(self.args, "progressive_migration", False)),
                },
                headers=self._admin_headers(),
                timeout=aiohttp.ClientTimeout(total=10)) as response:
            body = await response.text()
            if response.status != 200:
                raise RuntimeError(f"Dual-role proxy switch returned {response.status}: {body[:500]}")
        for _ in range(20):
            try:
                async with self.session.get(
                        f"{self.args.backend}/ready",
                        timeout=aiohttp.ClientTimeout(total=3)) as response:
                    if response.status == 200:
                        return
            except (aiohttp.ClientError, TimeoutError):
                pass
            await asyncio.sleep(0.5)
        # The old role is still loaded; restore its routing if validation fails.
        async with self.session.post(
                f"{self.args.backend}/adaptive/config",
                json={"old": target, "target": old},
                headers=self._admin_headers(),
                timeout=aiohttp.ClientTimeout(total=10)):
            pass
        raise RuntimeError("Dual-role proxy did not become ready")

    async def _switch(self, target: str) -> None:
        async with self.switch_lock:
            await self._switch_locked(target)

    async def _switch_locked(self, target: str) -> None:
        old = self.topology
        if old == target or old not in ("1P_2D", "2P_1D"):
            return
        switch_started = time.monotonic()

        # Non-blocking soft switch for dual-role GPU2 (kv_both):
        # Never close self.gate or stall arriving requests for multi-second draining.
        # In-flight requests on GPU2 finish cleanly under their existing per-request
        # request_id role while new requests immediately route under the new topology.
        if self.args.dual_role and (
            getattr(self.args, "soft_switch", False)
            or getattr(self.args, "progressive_migration", False)
        ):
            inflight_before = self.active
            win_info = self.policy.summary(switch_started)
            try:
                await self._dual_switch(old, target)
                self.topology = await self._read_topology()
                if self.topology != target:
                    raise RuntimeError(f"Expected {target}, got {self.topology}")
                sw_now = time.monotonic()
                self.policy.samples.clear()
                self.policy.arrival_samples.clear()
                self.policy._predrain_active = False
                self.predrain_gpu2_active = False
                self.policy.last_switch_at = sw_now
                self.last_error = None
                total_s = round(sw_now - switch_started, 3)
                _sw_mode = (
                    "progressive_soft"
                    if getattr(self.args, "progressive_migration", False)
                    else "soft_nonblocking"
                )
                self.switch_history.append({
                    "mode": _sw_mode,
                    "from": old,
                    "to": target,
                    "wall_ts": round(time.time(), 3),
                    "drain_s": 0.0,
                    "total_s": total_s,
                    "inflight_at_switch": inflight_before,
                    "trigger_source": self.policy.last_trigger_source,
                    "io_ratio": win_info.get("effective_io_ratio"),
                    "arrival_io_ratio": win_info.get("arrival_io_ratio"),
                    "prefill_queue_ms": self.last_prefill_queue_ms,
                    "decode_tpot_ms": self.last_decode_tpot_ms,
                    "window_requests": win_info.get("requests"),
                })
                LOG.warning(
                    "Soft-switched topology %s -> %s in %.3fs (drain=0.00s, inflight=%d, io_ratio=%s)",
                    old, target, total_s, inflight_before, win_info.get("effective_io_ratio"),
                )
            except Exception as exc:
                self.last_error = f"soft_switch: {type(exc).__name__}: {exc}"
                LOG.exception("Soft topology switch failed")
            return

        self.draining = True
        async with self.admission_lock:
            self.gate.clear()
        try:
            deadline = time.monotonic() + self.args.drain_seconds
            while self.active and time.monotonic() < deadline:
                await asyncio.sleep(0.25)
            if self.active:
                raise RuntimeError(f"Drain timed out with {self.active} active requests")
            drained_at = time.monotonic()
            LOG.warning("Switch drain %s -> %s took %.2fs", old, target,
                        drained_at - switch_started)
            if self.args.dual_role:
                await self._dual_switch(old, target)
                self.topology = await self._read_topology()
                if self.topology != target:
                    raise RuntimeError(f"Expected {target}, got {self.topology}")
            elif self.args.hot_switch:
                await self._hot_switch(target)
                self.topology = await self._read_topology()
                if self.topology != target:
                    raise RuntimeError(f"Expected {target}, got {self.topology}")
            else:
                await self._run_script(f"stop_{old}.sh")
                try:
                    await self._run_script(f"start_{target}.sh")
                    self.topology = await self._read_topology()
                    if self.topology != target:
                        raise RuntimeError(f"Expected {target}, got {self.topology}")
                except Exception:
                    LOG.exception("Switch failed; restoring %s", old)
                    await self._run_script(f"stop_{target}.sh")
                    await self._run_script(f"start_{old}.sh")
                    self.topology = await self._read_topology()
                    raise
            sw_now = time.monotonic()
            win_info = self.policy.summary(sw_now)
            self.signatures.clear()  # Reset prefix tracking cleanly after drained/hard switch.
            self.policy.samples.clear()  # Start observing fresh post-switch demand cleanly.
            self.policy.arrival_samples.clear()
            self.policy.last_switch_at = sw_now
            self.last_error = None
            total_s = round(sw_now - switch_started, 3)
            drain_s = round(drained_at - switch_started, 3)
            self.switch_history.append({
                "mode": "drained",
                "from": old,
                "to": target,
                "wall_ts": round(time.time(), 3),
                "drain_s": drain_s,
                "total_s": total_s,
                "io_ratio": win_info.get("effective_io_ratio"),
                "decode_tpot_ms": self.last_decode_tpot_ms,
                "window_requests": win_info.get("requests"),
            })
            LOG.warning("Switched topology %s -> %s in %.2fs (drain=%.2fs, io_ratio=%s)",
                        old, target, total_s, drain_s, win_info.get("effective_io_ratio"))
        except Exception as exc:
            self.last_error = f"switch: {type(exc).__name__}: {exc}"
            LOG.exception("Topology switch failed")
        finally:
            self.draining = False
            self.gate.set()

    def _session_key(self, authorization: str, conversation_id: str) -> str:
        return hashlib.sha256(f"{authorization}\0{conversation_id}".encode()).hexdigest()

    @staticmethod
    def _extract_usage(data: dict) -> tuple[int | None, int | None, int | None]:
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

    def _measure_tokens(self, payload: dict) -> tuple[int, int, int]:
        fallback = request_lengths(payload)
        if self.tokenizer is None:
            return fallback
        try:
            if isinstance(payload.get("prompt_token_ids"), list):
                return fallback
            messages = payload.get("messages")
            if isinstance(messages, list):
                total = len(self.tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True))
                newest = next((str(item.get("content", ""))
                               for item in reversed(messages)
                               if isinstance(item, dict) and item.get("role") == "user"), "")
                return total, len(self.tokenizer.encode(newest, add_special_tokens=False)), fallback[2]
            prompt = payload.get("prompt")
            if isinstance(prompt, str):
                newest = prompt.rsplit("User:", 1)[-1] if "User:" in prompt else prompt
                newest = newest.split("Assistant:", 1)[0]
                total_len = len(self.tokenizer.encode(prompt))
                newest_len = total_len if newest == prompt else len(self.tokenizer.encode(newest, add_special_tokens=False))
                return (total_len, newest_len, fallback[2])
        except (ValueError, TypeError, KeyError) as exc:
            LOG.warning("Tokenizer fallback: %s", exc)
        return fallback

    async def infer(self, request: web.Request) -> web.StreamResponse:
        try:
            payload = await request.json()
            if not isinstance(payload, dict):
                raise ValueError("JSON object required")
        except (ValueError, json.JSONDecodeError):
            return web.json_response({"error": "Invalid JSON request"}, status=400)
        if payload.get("stream") and not isinstance(payload.get("stream_options", {}), dict):
            return web.json_response({"error": "stream_options must be an object"}, status=400)
        total_tokens, new_tokens, output_tokens = await asyncio.to_thread(
            self._measure_tokens, payload)
        conversation_id = (request.headers.get("X-Conversation-Id")
                           or payload.get("conversation_id") or uuid.uuid4().hex)
        if not isinstance(conversation_id, str) or len(conversation_id) > 128:
            return web.json_response({"error": "Invalid conversation ID"}, status=400)
        key = self._session_key(request.headers.get("Authorization", ""), conversation_id)
        queue_start = time.monotonic()
        req_ttft_deadline_ms = default_ttft_deadline_ms(
            total_tokens,
            short_slo_ms=getattr(self.args, "short_ttft_slo_ms", 500.0),
            long_slo_ms=getattr(self.args, "long_ttft_slo_ms", 3000.0),
        )
        await self.backend_slots.acquire(deadline_mono=queue_start + req_ttft_deadline_ms / 1000.0)
        try:
            while True:
                await asyncio.wait_for(self.gate.wait(), timeout=self.args.switch_wait_seconds)
                async with self.admission_lock:
                    if self.gate.is_set() and self.topology:
                        self.active += 1
                        break
        except asyncio.TimeoutError:
            self.backend_slots.release()
            return web.json_response({"error": "Topology switch in progress"}, status=503,
                                     headers={"Retry-After": "5"})
        except asyncio.CancelledError:
            self.backend_slots.release()
            raise
        old_sig = self.signatures.get(key)
        prefix_likely = bool(old_sig and extends_prefix(old_sig, payload))
        first_uncached = not prefix_likely
        if prefix_likely:
            self.prefix_likely_requests += 1
        _arr_new_in = min(max(1, new_tokens), max(1, total_tokens)) if prefix_likely else max(1, total_tokens)
        self.policy.record_arrival(Sample(
            time.monotonic(), total_tokens, output_tokens, first_uncached, True,
            new_input_tokens=_arr_new_in,
        ))
        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_HEADERS}
        gateway_queue_ms = (time.monotonic() - queue_start) * 1000
        if gateway_queue_ms > self.max_gateway_queue_ms:
            self.max_gateway_queue_ms = gateway_queue_ms
        req_id = request.headers.get("X-Request-Id") or f"req_{uuid.uuid4().hex[:12]}"
        headers["X-Request-Id"] = req_id
        headers["X-Conversation-Id"] = conversation_id
        headers["X-PPD-Gateway-Queue-Ms"] = f"{gateway_queue_ms:.3f}"
        headers["X-PPD-TTFT-Deadline-Ms"] = f"{req_ttft_deadline_ms:.1f}"
        headers["X-PPD-Prefix-Likely"] = "1" if prefix_likely else "0"
        headers["X-PPD-Prompt-Tokens"] = str(total_tokens)
        headers["X-PPD-Append-Tokens"] = str(new_tokens)
        if payload.get("stream"):
            payload["stream_options"] = {**(payload.get("stream_options") or {}),
                                         "include_usage": True}
        start = time.monotonic()
        success = False
        cached_tokens = None
        actual_prompt_tokens = None
        actual_completion_tokens = None
        downstream = None
        max_retries = max(0, int(getattr(self.args, "max_retries", 2)))
        retry_count = 0
        first_token_ms = None
        conn_error = None
        sel_prefill = None
        sel_decode = None
        topo_epoch = None
        mig_stage = None
        retryable_exc = (
            aiohttp.ServerDisconnectedError,
            aiohttp.ClientConnectorError,
            aiohttp.ClientOSError,
            ConnectionResetError,
        )
        try:
            assert self.session is not None
            for attempt in range(max_retries + 1):
                headers["X-PPD-Retry-Count"] = str(attempt)
                try:
                    async with self.session.post(f"{self.args.backend}{request.path}",
                                                 json=payload, headers=headers) as upstream:
                        topo_epoch = upstream.headers.get("X-PPD-Topology-Epoch")
                        sel_prefill = upstream.headers.get("X-PPD-Selected-Prefill")
                        sel_decode = upstream.headers.get("X-PPD-Selected-Decode")
                        mig_stage = upstream.headers.get("X-PPD-Migration-Stage")
                        if upstream.status in (502, 503) and downstream is None and attempt < max_retries:
                            err_body = (await upstream.read()).decode("utf-8", errors="replace")[:200]
                            conn_error = f"HTTP {upstream.status}: {err_body}"
                            retry_count = attempt + 1
                            self.gateway_retries += 1
                            self.recent_errors.append({
                                "ts": round(time.time(), 3),
                                "request_id": req_id,
                                "conversation_id": conversation_id,
                                "topology_epoch": topo_epoch,
                                "gateway_queue_ms": round(gateway_queue_ms, 3),
                                "selected_prefill": sel_prefill,
                                "selected_decode": sel_decode,
                                "connection_error": conn_error,
                                "retry_attempt": retry_count,
                                "recovered": True,
                            })
                            await asyncio.sleep(0.02 + random.uniform(0.0, 0.03))
                            continue
                        if upstream.status >= 400:
                            body = await upstream.read()
                            if upstream.status == 502:
                                self.gateway_502 += 1
                            conn_error = f"HTTP {upstream.status}"
                            return web.Response(body=body, status=upstream.status,
                                                content_type=upstream.content_type)
                        if not payload.get("stream"):
                            body = await upstream.read()
                            first_token_ms = round((time.monotonic() - start) * 1000, 3)
                            try:
                                p_t, c_t, cached = self._extract_usage(json.loads(body))
                                if p_t is not None:
                                    actual_prompt_tokens = p_t
                                if c_t is not None:
                                    actual_completion_tokens = c_t
                                if cached is not None:
                                    cached_tokens = cached
                            except (ValueError, TypeError):
                                pass
                            success = True
                            resp_hdrs = {"X-Request-Id": req_id}
                            if topo_epoch:
                                resp_hdrs["X-PPD-Topology-Epoch"] = topo_epoch
                            return web.Response(body=body, status=upstream.status,
                                                content_type=upstream.content_type,
                                                headers=resp_hdrs)
                        stream_hdrs = {
                            "Content-Type": "text/event-stream",
                            "Cache-Control": "no-cache",
                            "X-PPD-Topology": self.topology,
                            "X-Request-Id": req_id,
                        }
                        if topo_epoch:
                            stream_hdrs["X-PPD-Topology-Epoch"] = topo_epoch
                        if sel_prefill:
                            stream_hdrs["X-PPD-Selected-Prefill"] = sel_prefill
                        if sel_decode:
                            stream_hdrs["X-PPD-Selected-Decode"] = sel_decode
                        if mig_stage:
                            stream_hdrs["X-PPD-Migration-Stage"] = mig_stage
                        downstream = web.StreamResponse(status=upstream.status, headers=stream_hdrs)
                        await downstream.prepare(request)
                        tail_b = b""
                        done = False
                        async for chunk in upstream.content.iter_any():
                            if first_token_ms is None and chunk:
                                first_token_ms = round((time.monotonic() - start) * 1000, 3)
                            await downstream.write(chunk)
                            # Fast-path bytes scan: skip UTF-8 decode & json.loads for ~99.7% token chunks
                            # that contain neither [DONE] nor "usage".
                            if b"\n" in chunk:
                                buf = tail_b + chunk
                                if b"[DONE]" in buf or b"usage" in buf:
                                    lines_b = buf.split(b"\n")
                                    tail_b = lines_b.pop()
                                    for lb in lines_b:
                                        lb_s = lb.strip()
                                        if lb_s == b"data: [DONE]":
                                            done = True
                                        elif b"usage" in lb_s and lb_s.startswith(b"data: "):
                                            try:
                                                p_t, c_t, cached = self._extract_usage(json.loads(lb_s[6:]))
                                                if p_t is not None:
                                                    actual_prompt_tokens = p_t
                                                if c_t is not None:
                                                    actual_completion_tokens = c_t
                                                if cached is not None:
                                                    cached_tokens = cached
                                            except (ValueError, TypeError):
                                                pass
                                else:
                                    tail_b = buf.rsplit(b"\n", 1)[-1]
                            else:
                                tail_b += chunk
                        await downstream.write_eof()
                        success = done
                        return downstream
                except retryable_exc as exc:
                    if downstream is None and attempt < max_retries:
                        conn_error = f"{type(exc).__name__}: {exc}"
                        retry_count = attempt + 1
                        self.gateway_retries += 1
                        self.recent_errors.append({
                            "ts": round(time.time(), 3),
                            "request_id": req_id,
                            "conversation_id": conversation_id,
                            "topology_epoch": topo_epoch,
                            "gateway_queue_ms": round(gateway_queue_ms, 3),
                            "selected_prefill": sel_prefill,
                            "selected_decode": sel_decode,
                            "connection_error": conn_error,
                            "retry_attempt": retry_count,
                            "recovered": True,
                        })
                        await asyncio.sleep(0.02 + random.uniform(0.0, 0.03))
                        continue
                    raise
        except (aiohttp.ClientError, TimeoutError, ConnectionError) as exc:
            conn_error = f"{type(exc).__name__}: {exc}"
            self.gateway_502 += 1
            self.recent_errors.append({
                "ts": round(time.time(), 3),
                "request_id": req_id,
                "conversation_id": conversation_id,
                "topology_epoch": topo_epoch,
                "gateway_queue_ms": round(gateway_queue_ms, 3),
                "selected_prefill": sel_prefill,
                "selected_decode": sel_decode,
                "first_token_ms": first_token_ms,
                "connection_error": conn_error,
                "retry_count": retry_count,
                "recovered": False,
            })
            LOG.warning("Inference failed (req=%s retries=%d): %s", req_id, retry_count, exc)
            if downstream is not None:
                raise  # Headers are committed; close the incomplete stream.
            return web.json_response({"error": "Backend stream interrupted", "request_id": req_id}, status=502)
        finally:
            self.active -= 1
            self.backend_slots.release()
            eff_prompt = actual_prompt_tokens if actual_prompt_tokens is not None else total_tokens
            # In P->D disaggregation, the Decode node reports P2P-transferred blocks as
            # cached_tokens even for a cold Turn-1 prefill computed on P! Therefore:
            # - Turn 1 (not prefix_likely): full eff_prompt was freshly prefilled on P/D.
            # - Turn 2+ (prefix_likely): use newly appended user turn tokens (capped by eff_prompt).
            if prefix_likely:
                eff_new_in = min(max(1, new_tokens), max(1, eff_prompt))
            else:
                eff_new_in = max(1, eff_prompt)
            eff_out = actual_completion_tokens if actual_completion_tokens is not None else output_tokens
            if start >= self.policy.last_switch_at:
                self.policy.record(Sample(time.monotonic(), eff_prompt, output_tokens,
                                          first_uncached, success,
                                          new_input_tokens=eff_new_in,
                                          actual_output_tokens=eff_out))
            if success:
                new_sig = signature(payload)
                if new_sig is not None:
                    self.signatures[key] = new_sig
            # A negative/absent value is unknown, not proof of cache absence.
            if self.trace_log_path:
                try:
                    with open(self.trace_log_path, "a", encoding="utf-8") as tf:
                        tf.write(json.dumps({
                            "request_id": req_id,
                            "conversation_id": conversation_id,
                            "topology": self.topology,
                            "topology_epoch": topo_epoch,
                            "migration_stage": mig_stage,
                            "gateway_queue_ms": round(gateway_queue_ms, 3),
                            "selected_prefill": sel_prefill,
                            "selected_decode": sel_decode,
                            "first_token_ms": first_token_ms,
                            "total_ms": round((time.monotonic() - start) * 1000, 3),
                            "connection_error": conn_error,
                            "retry_count": retry_count,
                            "success": success,
                        }, separators=(",", ":")) + "\n")
                except OSError:
                    pass
            if cached_tokens is not None:
                self.cache_observed_requests += 1
                self.cached_tokens_total += cached_tokens
                LOG.info("cache observation topology=%s cached_tokens=%s likely=%s "
                         "new_tokens_est=%s gateway_queue_ms=%.1f latency_ms=%.1f", self.topology,
                         cached_tokens, prefix_likely, new_tokens,
                         gateway_queue_ms, (time.monotonic() - start) * 1000)

    async def status(self, request: web.Request) -> web.Response:
        authorization = request.headers.get("Authorization", "")
        expected = f"Bearer {self.admin_key}"
        if not hmac.compare_digest(authorization, expected):
            return web.json_response({"error": "Admin API key required"}, status=403)
        return web.json_response({"topology": self.topology,
                                  "switching_enabled": self.args.enable_switching,
                                  "draining": self.draining, "active_requests": self.active,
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
                                  "progressive_migration": bool(getattr(self.args, "progressive_migration", False)),
                                  "deadline_sched": bool(getattr(self.args, "deadline_sched", False)),
                                  "arrival_trigger": bool(getattr(self.args, "arrival_trigger", False)),
                                  "last_prefill_queue_ms": self.last_prefill_queue_ms,
            "predrain_gpu2_active": self.predrain_gpu2_active,
                                  "gateway_edf_reorders": self.backend_slots.edf_reorders,
                                  "migration": self.last_migration_state,
                                  "switch_history": self.switch_history,
                                  "last_decision": self.last_decision,
                                  "last_error": self.last_error})

    async def switch(self, request: web.Request) -> web.Response:
        authorization = request.headers.get("Authorization", "")
        if not hmac.compare_digest(authorization, f"Bearer {self.admin_key}"):
            return web.json_response({"error": "Admin API key required"}, status=403)
        try:
            body = await request.json()
        except (ValueError, json.JSONDecodeError):
            return web.json_response({"error": "Invalid JSON request"}, status=400)
        target = body.get("topology") if isinstance(body, dict) else None
        if target not in ("1P_2D", "2P_1D"):
            return web.json_response({"error": "Unsupported topology"}, status=400)
        await self._switch(target)
        return web.json_response({"topology": self.topology, "error": self.last_error},
                                 status=200 if self.topology == target else 503)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10000)
    parser.add_argument("--backend", default="http://127.0.0.1:10001")
    parser.add_argument("--tokenizer-path", default=None)
    parser.add_argument("--enable-switching", action="store_true")
    parser.add_argument("--hot-switch", action="store_true")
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
    parser.add_argument("--window-seconds", type=int, default=300)
    parser.add_argument("--min-requests", type=int, default=24)
    parser.add_argument("--min-observation-seconds", type=int, default=120)
    parser.add_argument("--short-decode-waiting-threshold", type=int, default=4)
    parser.add_argument("--cooldown-seconds", type=int, default=600)
    parser.add_argument("--poll-seconds", type=int, default=15)
    parser.add_argument("--drain-seconds", type=int, default=120)
    parser.add_argument("--switch-wait-seconds", type=int, default=180)
    parser.add_argument("--max-backend-requests", type=int, default=256)
    parser.add_argument("--policy-mode", choices=("legacy", "io_ratio"), default="legacy")
    parser.add_argument("--io-ratio-crit", type=float, default=4.8)
    parser.add_argument("--io-ratio-up", type=float, default=5.6)
    parser.add_argument("--io-ratio-down", type=float, default=3.6)
    parser.add_argument("--min-output-tokens", type=int, default=1024)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--trace-log", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    gateway = Gateway(args)
    app = web.Application(client_max_size=16 * 1024 * 1024)
    app.router.add_post("/v1/completions", gateway.infer)
    app.router.add_post("/v1/chat/completions", gateway.infer)
    app.router.add_get("/adaptive/status", gateway.status)
    app.router.add_post("/adaptive/switch", gateway.switch)
    app.router.add_get("/health", lambda request: web.json_response({"status": "alive"}))
    app.router.add_get("/ready", lambda request: web.json_response(
        {"ready": bool(gateway.topology and gateway.gate.is_set())},
        status=200 if gateway.topology and gateway.gate.is_set() else 503))
    app.on_startup.append(gateway.start)
    app.on_cleanup.append(gateway.stop)
    web.run_app(app, host=args.host, port=args.port)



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
