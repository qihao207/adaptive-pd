"""KV Cache and Queue-Aware Path Cost Predictor for FP8/BF16 PD Disaggregation.

Estimates local (Decode-side) vs. remote (Prefill -> KV transfer -> Decode)
execution cost using effective uncached compute (L - H_D vs L - H_P), live
in-flight Prefill token queues with unbiased busy-window throughput tracking,
FP8/BF16 PCIe KV transfer bytes, and an SLO-aware Decode interference penalty
with a soft guard for tiny short turns.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Any, Callable, Sequence
import uuid


@dataclass(frozen=True)
class PathCostDecision:
    use_local: bool
    chosen_prefill: str | None
    t_local_ms: float
    t_remote_ms: float
    h_d: int
    h_p: int
    delta_d: int
    delta_p: int
    t_queue_p_ms: float
    t_kv_ms: float
    stall_penalty_ms: float
    reason: str


@dataclass
class _PrefillReservation:
    node: str
    tokens: int
    started_at: float
    solo: bool = True


@dataclass
class _NodeBusyWindow:
    start_ts: float
    completed_tokens: int = 0
    completed_reqs: int = 0
    had_concurrency: bool = False


class KVCachePathCostRouter:
    """Online KV-cache-aware path cost predictor for multi-turn PD/PPD routing."""

    # Llama-3.1-8B KV cache bytes per token (32 layers * 2 * 8 kv_heads * 128 dim)
    KV_BYTES_PER_TOKEN = {
        "nvfp4": 36_864,   # 36 KiB/token (4-bit data + 1 FP8 scale / 16 elems)
        "fp4": 36_864,
        "fp8": 65_536,     # 64 KiB/token
        "bf16": 131_072,   # 128 KiB/token
        "auto": 131_072,
    }

    def __init__(
        self,
        *,
        prefill_rate_tok_s: float = 15_600.0,
        decode_prefill_rate_tok_s: float = 15_600.0,
        prefill_overhead_ms: float = 12.0,
        decode_local_overhead_ms: float = 6.0,
        kv_base_ms: float = 8.0,
        pcie_bw_gb_s: float = 24.0,
        tbq_ms_per_1k: float = 1.2,
        tpot_slo_ms: float = 30.0,
        local_tpot_guard_ms: float = 24.5,
        tiny_tpot_guard_ms: float = 26.5,
        tiny_tpot_hard_ms: float = 29.5,
        tiny_soft_penalty_max_ms: float = 220.0,
        tiny_local_delta_tokens: int = 256,
        max_local_delta_tokens: int = 1536,
        short_local_max_delta_tokens: int = 768,
        short_local_tpot_guard_ms: float = 24.0,
        stall_weight: float = 0.08,
        reroute_hysteresis_ms: float = 25.0,
        busy_window_sec: float = 0.75,
        cache_ttl_sec: float = 300.0,
        rate_ewma_alpha: float = 0.25,
        clock: Callable[[], float] | None = None,
        kv_index: Any = None,
    ):
        self.default_prefill_rate = max(1000.0, float(prefill_rate_tok_s))
        self.decode_prefill_rate = max(1000.0, float(decode_prefill_rate_tok_s))
        self.prefill_overhead_ms = float(prefill_overhead_ms)
        self.decode_local_overhead_ms = float(decode_local_overhead_ms)
        self.kv_base_ms = float(kv_base_ms)
        self.pcie_bw_bytes_per_ms = max(1e6, float(pcie_bw_gb_s) * 1e9 / 1000.0)
        self.tbq_ms_per_1k = float(tbq_ms_per_1k)
        self.tpot_slo_ms = float(tpot_slo_ms)
        self.local_tpot_guard_ms = float(local_tpot_guard_ms)
        self.tiny_tpot_guard_ms = float(tiny_tpot_guard_ms)
        self.tiny_tpot_hard_ms = max(
            self.tiny_tpot_guard_ms + 0.5, float(tiny_tpot_hard_ms)
        )
        self.tiny_soft_penalty_max_ms = max(40.0, float(tiny_soft_penalty_max_ms))
        self.tiny_local_delta_tokens = max(0, int(tiny_local_delta_tokens))
        self.max_local_delta_tokens = max(0, int(max_local_delta_tokens))
        self.short_local_max_delta_tokens = max(256, int(short_local_max_delta_tokens))
        self.short_local_tpot_guard_ms = float(short_local_tpot_guard_ms)
        self.stall_weight = max(0.0, float(stall_weight))
        self.reroute_hysteresis_ms = max(0.0, float(reroute_hysteresis_ms))
        self.busy_window_sec = max(0.05, float(busy_window_sec))
        self.cache_ttl_sec = max(1.0, float(cache_ttl_sec))
        self.rate_ewma_alpha = float(rate_ewma_alpha)
        self._clock = clock or time.monotonic

        self._lock = threading.Lock()
        # (conv_hash, node_addr) -> (cached_tokens, last_updated_monotonic)
        self._conv_cache: dict[tuple[str, str], tuple[int, float, int, int]] = {}
        # ticket -> _PrefillReservation
        self._p_inflight: dict[str, _PrefillReservation] = {}
        # node_addr -> active continuous busy window for unbiased throughput
        self._p_busy_windows: dict[str, _NodeBusyWindow] = {}
        # node_addr -> observed effective prefill service rate (tok/s)
        self._p_rate_ewma: dict[str, float] = {}
        self._p_rate_samples: dict[str, int] = {}
        self.kv_index: Any = kv_index
        self._kv_index_confirmed: int = 0
        self._kv_index_fallback: int = 0
        self._kv_index_evictions_caught: int = 0

    def set_kv_index(self, kv_index: Any) -> None:
        self.kv_index = kv_index

    @classmethod
    def _norm_dtype(cls, dtype: str | None) -> str:
        val = (dtype or "auto").strip().lower()
        if "nvfp4" in val or "fp4" in val:
            return "nvfp4"
        return "fp8" if val.startswith("fp8") else "bf16"

    def _record_rate_sample_locked(self, node_addr: str, obs_rate: float) -> None:
        clamped = min(max(float(obs_rate), 4_000.0), 45_000.0)
        prev = self._p_rate_ewma.get(node_addr)
        if prev is None:
            self._p_rate_ewma[node_addr] = clamped
        else:
            self._p_rate_ewma[node_addr] = (
                self.rate_ewma_alpha * clamped
                + (1.0 - self.rate_ewma_alpha) * prev
            )
        self._p_rate_samples[node_addr] = self._p_rate_samples.get(node_addr, 0) + 1

    def estimate_cached_prefix(
        self,
        conv_hash: str,
        node_addr: str | None,
        input_tokens: int,
        *,
        token_ids: Sequence[int] | None = None,
    ) -> int:
        """Return reusable cached prefix length H on node_addr.

        Prefers real block-level residency from KVBlockIndex when available and
        confirmed (immediately catching LRU evictions); safely falls back to the
        TTL session cache when KV events are unavailable or degraded ('unknown').
        """
        if not node_addr or input_tokens <= 1:
            return 0

        ttl_est = 0
        rec_epoch = 0
        rec_evicts = 0
        if conv_hash:
            now = self._clock()
            with self._lock:
                entry = self._conv_cache.get((conv_hash, node_addr))
                if entry is not None:
                    cached_tokens, ts, rec_epoch, rec_evicts = entry
                    if now - ts > self.cache_ttl_sec:
                        self._conv_cache.pop((conv_hash, node_addr), None)
                    else:
                        ttl_est = min(max(0, cached_tokens), max(0, input_tokens - 1))

        if self.kv_index is not None and token_ids:
            lookup = self.kv_index.lookup_prefix(node_addr, token_ids)
            if lookup.status == "confirmed":
                confirmed = min(max(0, int(lookup.matched_tokens)), max(0, input_tokens - 1))
                cur_epoch, cur_evicts = (
                    self.kv_index.node_eviction_state(node_addr)
                    if hasattr(self.kv_index, "node_eviction_state")
                    else (lookup.cache_epoch, 0)
                )
                # Note: On a P2P consumer D node, externally injected KV blocks may not
                # emit root BlockStored events, causing matched_tokens == 0 even though
                # the prefix is resident in VRAM. Only trust confirmed == 0 over a warm
                # TTL entry if the node actually experienced block evictions or cache clear.
                eviction_occurred = (cur_epoch > rec_epoch) or (cur_evicts > rec_evicts)
                with self._lock:
                    self._kv_index_confirmed += 1
                # If the node actually evicted blocks or cleared cache since recording,
                # trust exact KVBlockIndex residency (catches partial & full LRU evictions).
                # Otherwise (zero evictions on node), never let missing P2P-injected
                # root BlockStored events under-report a warm prefix below ttl_est.
                if eviction_occurred:
                    if ttl_est > confirmed + 192:
                        with self._lock:
                            self._kv_index_evictions_caught += 1
                    return confirmed
                return max(confirmed, ttl_est)
            with self._lock:
                self._kv_index_fallback += 1

        return ttl_est

    def record_completion(
        self,
        conv_hash: str,
        *,
        decode_addr: str | None,
        prefill_addr: str | None,
        input_tokens: int,
        output_tokens: int,
        used_local: bool,
    ) -> None:
        """Record confirmed KV prefix lengths after a turn succeeds."""
        if not conv_hash:
            return
        now = self._clock()
        total_after_turn = max(0, int(input_tokens)) + max(0, int(output_tokens))
        d_ep, d_ev = (
            self.kv_index.node_eviction_state(decode_addr)
            if (self.kv_index is not None and decode_addr and hasattr(self.kv_index, "node_eviction_state"))
            else (0, 0)
        )
        p_ep, p_ev = (
            self.kv_index.node_eviction_state(prefill_addr)
            if (self.kv_index is not None and prefill_addr and hasattr(self.kv_index, "node_eviction_state"))
            else (0, 0)
        )
        with self._lock:
            if decode_addr and total_after_turn > 0:
                prev = self._conv_cache.get((conv_hash, decode_addr), (0, 0.0, 0, 0))[0]
                self._conv_cache[(conv_hash, decode_addr)] = (
                    max(prev, total_after_turn),
                    now,
                    d_ep,
                    d_ev,
                )
            if (not used_local) and prefill_addr and input_tokens > 0:
                prev_p = self._conv_cache.get((conv_hash, prefill_addr), (0, 0.0, 0, 0))[0]
                self._conv_cache[(conv_hash, prefill_addr)] = (
                    max(prev_p, int(input_tokens)),
                    now,
                    p_ep,
                    p_ev,
                )
            if len(self._conv_cache) > 8192:
                cutoff = now - self.cache_ttl_sec
                expired = [k for k, v in self._conv_cache.items() if v[1] < cutoff]
                for k in expired:
                    self._conv_cache.pop(k, None)

    def reserve_prefill(self, prefill_addr: str, effective_tokens: int) -> str:
        """Track in-flight uncached prefill tokens queued/running on prefill_addr."""
        ticket = uuid.uuid4().hex
        toks = max(1, int(effective_tokens))
        now = self._clock()
        with self._lock:
            existing = [
                r for r in self._p_inflight.values() if r.node == prefill_addr
            ]
            if not existing:
                self._p_busy_windows[prefill_addr] = _NodeBusyWindow(start_ts=now)
                is_solo = True
            else:
                # Overlap occurred: neither existing nor incoming requests are solo,
                # so per-request elapsed_ms includes queueing wait and must not be
                # used directly as raw compute rate (prevents queue double-counting).
                for r in existing:
                    r.solo = False
                win = self._p_busy_windows.get(prefill_addr)
                if win is None:
                    self._p_busy_windows[prefill_addr] = _NodeBusyWindow(
                        start_ts=min(r.started_at for r in existing),
                        had_concurrency=True,
                    )
                else:
                    win.had_concurrency = True
                is_solo = False

            self._p_inflight[ticket] = _PrefillReservation(
                node=prefill_addr,
                tokens=toks,
                started_at=now,
                solo=is_solo,
            )
        return ticket

    def release_prefill(
        self, ticket: str | None, *, elapsed_ms: float | None = None
    ) -> None:
        """Release prefill reservation and update unbiased node service rate.

        To avoid double-counting queueing latency as GPU slowdown:
        - Solo requests (zero overlap during lifetime) update rate directly from
          single-request compute time.
        - Concurrent bursts update rate from aggregate completed tokens divided
          by continuous busy-window duration (work-conserving GPU throughput).
        """
        if not ticket:
            return
        now = self._clock()
        with self._lock:
            res = self._p_inflight.pop(ticket, None)
            if res is None:
                return

            rem_on_node = sum(
                1 for r in self._p_inflight.values() if r.node == res.node
            )
            win = self._p_busy_windows.get(res.node)
            if win is not None:
                win.completed_tokens += res.tokens
                win.completed_reqs += 1

            # Case 1: True solo request (no queueing overlap at all).
            if res.solo and rem_on_node == 0:
                if res.tokens >= 256:
                    dur_ms = (
                        float(elapsed_ms)
                        if elapsed_ms is not None
                        else max(1.0, (now - res.started_at) * 1000.0)
                    )
                    compute_s = max(0.002, (dur_ms - self.prefill_overhead_ms) / 1000.0)
                    self._record_rate_sample_locked(res.node, res.tokens / compute_s)
                self._p_busy_windows.pop(res.node, None)
                return

            # Case 2: Concurrent busy stretch drained to idle.
            if rem_on_node == 0:
                if win is not None:
                    dt = now - win.start_ts
                    if win.completed_tokens >= 512 and dt >= 0.04:
                        self._record_rate_sample_locked(
                            res.node, win.completed_tokens / dt
                        )
                    self._p_busy_windows.pop(res.node, None)
                return

            # Case 3: Still continuously busy -> emit sliding busy-window throughput
            # once enough time and tokens have accumulated.
            if win is not None:
                dt = now - win.start_ts
                if dt >= self.busy_window_sec and win.completed_tokens >= 1024:
                    self._record_rate_sample_locked(
                        res.node, win.completed_tokens / dt
                    )
                    win.start_ts = now
                    win.completed_tokens = 0
                    win.completed_reqs = 0
                    win.had_concurrency = True

    def _prefill_rate(self, node_addr: str) -> float:
        with self._lock:
            if self._p_rate_samples.get(node_addr, 0) >= 3:
                return self._p_rate_ewma.get(node_addr, self.default_prefill_rate)
            return self.default_prefill_rate

    def _inflight_prefill_tokens(self, node_addr: str) -> int:
        with self._lock:
            return sum(r.tokens for r in self._p_inflight.values() if r.node == node_addr)

    def estimate_prefill_queue_ms(self, node_addr: str) -> float:
        rate = self._prefill_rate(node_addr)
        q_toks = self._inflight_prefill_tokens(node_addr)
        return (q_toks / rate) * 1000.0

    def estimate_kv_transfer_ms(
        self,
        delta_tx_tokens: int,
        *,
        decode_kv_dtype: str = "fp8",
        prefill_kv_dtype: str = "fp8",
    ) -> float:
        """Estimate PCIe P2P KV transfer latency (plus TBQ overhead if hetero)."""
        tx_toks = max(1, int(delta_tx_tokens))
        d_dt = self._norm_dtype(decode_kv_dtype)
        p_dt = self._norm_dtype(prefill_kv_dtype)
        bpt = self.KV_BYTES_PER_TOKEN[d_dt]
        wire_ms = (tx_toks * bpt) / self.pcie_bw_bytes_per_ms
        tbq_ms = (
            (tx_toks / 1000.0) * self.tbq_ms_per_1k
            if (p_dt == "bf16" and d_dt == "fp8")
            else 0.0
        )
        return self.kv_base_ms + wire_ms + tbq_ms

    def estimate_local_cost_ms(
        self,
        delta_d: int,
        *,
        decode_active_reqs: int = 0,
        decode_tpot_ewma_ms: float | None = None,
        is_short_request: bool = False,
    ) -> tuple[float, float, str]:
        """Estimate T_local = T_prefill,D(L - H_D) + SLO interference penalty."""
        d_toks = max(1, int(delta_d))
        active = max(0, int(decode_active_reqs))
        tpot = float(decode_tpot_ewma_ms) if decode_tpot_ewma_ms is not None else 0.0

        # Effective local prefill rate slows modestly under high decode concurrency.
        eff_rate_d = self.decode_prefill_rate / (1.0 + 0.03 * active)
        t_prefill_d = self.decode_local_overhead_ms + (d_toks / eff_rate_d) * 1000.0

        # Tiny incremental turns (e.g. short chat Turn 1/2/3 with <= 256 new tokens)
        # use a SOFT guard between tiny_tpot_guard_ms and tiny_tpot_hard_ms:
        #   - If P is idle (t_remote ~ 30-100 ms), tiny requests gladly offload to P.
        #   - If P is congested (t_remote ~ 400-1000 ms), tiny requests stay local
        #     instead of queuing 1s on P and violating the 500 ms Short TTFT SLO.
        if d_toks <= self.tiny_local_delta_tokens:
            base_stall = 0.02 * active * (d_toks / (self.decode_prefill_rate / 1000.0))
            if tpot > self.tiny_tpot_hard_ms:
                return float("inf"), float("inf"), "local_blocked_tiny_tpot_hard"
            if tpot > self.tiny_tpot_guard_ms:
                span = max(0.5, self.tiny_tpot_hard_ms - self.tiny_tpot_guard_ms)
                frac = min(1.0, (tpot - self.tiny_tpot_guard_ms) / span)
                soft_pen = 40.0 + (self.tiny_soft_penalty_max_ms - 40.0) * frac
                total_stall = base_stall + soft_pen
                return t_prefill_d + total_stall, total_stall, "local_tiny_soft"
            return t_prefill_d + base_stall, base_stall, "local_tiny_ok"

        # Non-tiny uncached prefills: enforce strict TPOT guard and max chunk cap
        # to prevent breaking 30 ms TPOT SLO on concurrent decode requests.
        # Bottleneck 1 fix: Short requests (e.g., Turn 2 short chats re-bound to D1
        # after 1P_2D->2P_1D switch with delta_d ~ 520-768) relax the local delta cap
        # up to short_local_max_delta_tokens (768) whenever D TPOT < 24ms, avoiding
        # severe HOL blocking in congested/paced remote Prefill queues.
        short_relaxed = False
        if d_toks > self.max_local_delta_tokens:
            if (
                is_short_request
                and d_toks <= self.short_local_max_delta_tokens
                and tpot < self.short_local_tpot_guard_ms
            ):
                short_relaxed = True
            else:
                return float("inf"), float("inf"), "local_blocked_delta_cap"
        if tpot > self.local_tpot_guard_ms:
            return float("inf"), float("inf"), "local_blocked_tpot_guard"

        # Interference cost scales with active decode batch size B_D, compute time,
        # and proximity to the TPOT SLO ceiling.
        base_compute_ms = (d_toks / self.decode_prefill_rate) * 1000.0
        headroom = max(1.0, self.tpot_slo_ms - tpot)
        pressure = 1.0 + (max(0.0, tpot - 15.0) / headroom)
        stall_penalty = self.stall_weight * active * base_compute_ms * pressure
        status_tag = "local_short_relaxed_ok" if short_relaxed else "local_cost_ok"
        return t_prefill_d + stall_penalty, stall_penalty, status_tag

    def decide(
        self,
        *,
        conv_hash: str,
        input_tokens: int,
        decode_addr: str,
        prefill_candidates: list[str],
        preferred_prefill: str | None = None,
        decode_kv_dtype: str = "fp8",
        prefill_kv_dtype: str = "fp8",
        decode_active_reqs: int = 0,
        decode_tpot_ewma_ms: float | None = None,
        allow_local: bool = True,
        prompt_token_ids: Sequence[int] | None = None,
        prefill_penalties: dict[str, float] | None = None,
        ttft_deadline_ms: float | None = None,
        elapsed_ms: float = 0.0,
        deadline_aware: bool = False,
        is_short_request: bool | None = None,
    ) -> PathCostDecision:
        """Compare T_local vs min_p T_remote(p) and pick optimal path + P node."""
        L = max(1, int(input_tokens))
        h_d = self.estimate_cached_prefix(
            conv_hash, decode_addr, L, token_ids=prompt_token_ids
        )
        delta_d = max(1, L - h_d)

        eff_short = (
            bool(is_short_request)
            if is_short_request is not None
            else bool(
                (ttft_deadline_ms is not None and ttft_deadline_ms <= 600.0)
                or L <= self.short_local_max_delta_tokens
            )
        )
        if allow_local:
            t_local, stall_ms, local_status = self.estimate_local_cost_ms(
                delta_d,
                decode_active_reqs=decode_active_reqs,
                decode_tpot_ewma_ms=decode_tpot_ewma_ms,
                is_short_request=eff_short,
            )
        else:
            t_local, stall_ms, local_status = float("inf"), float("inf"), "local_disabled"

        unique_p = list(dict.fromkeys(prefill_candidates))
        if not unique_p:
            return PathCostDecision(
                use_local=True,
                chosen_prefill=None,
                t_local_ms=round(t_local, 2) if t_local != float("inf") else 0.0,
                t_remote_ms=float("inf"),
                h_d=h_d,
                h_p=0,
                delta_d=delta_d,
                delta_p=L,
                t_queue_p_ms=0.0,
                t_kv_ms=0.0,
                stall_penalty_ms=round(stall_ms, 2) if stall_ms != float("inf") else 0.0,
                reason="no_prefill_candidates",
            )

        # Effective KV bytes to transfer over PCIe: P2pNcclConnector only transfers
        # blocks missing on D, so delta_tx = L - H_D.
        t_kv_ms = self.estimate_kv_transfer_ms(
            delta_d,
            decode_kv_dtype=decode_kv_dtype,
            prefill_kv_dtype=prefill_kv_dtype,
        )

        # Cached prefix on preferred P node (used for cache-affinity hysteresis).
        pref_h_p = (
            self.estimate_cached_prefix(
                conv_hash, preferred_prefill, L, token_ids=prompt_token_ids
            )
            if preferred_prefill and preferred_prefill in unique_p
            else 0
        )

        best_p = None
        best_score = float("inf")
        best_remote = float("inf")
        best_hp = 0
        best_dp = L
        best_qp = 0.0

        for p_addr in unique_p:
            h_p = self.estimate_cached_prefix(conv_hash, p_addr, L, token_ids=prompt_token_ids)
            delta_p = max(1, L - h_p)
            rate_p = self._prefill_rate(p_addr)
            q_toks = self._inflight_prefill_tokens(p_addr)
            t_queue_p = (q_toks / rate_p) * 1000.0
            t_prefill_p = self.prefill_overhead_ms + (delta_p / rate_p) * 1000.0
            mig_pen = float(prefill_penalties.get(p_addr, 0.0)) if prefill_penalties else 0.0
            t_remote = t_queue_p + t_prefill_p + t_kv_ms + mig_pen

            # Small hysteresis against duplicating warm prefix caches onto another
            # P node when costs are nearly tied; still reroutes freely when the
            # preferred P node is genuinely backed up or slowed down.
            affinity_pen = (
                self.reroute_hysteresis_ms
                if (preferred_prefill and p_addr != preferred_prefill and pref_h_p > h_p)
                else 0.0
            )
            score = t_remote + affinity_pen

            tie_break = (score, p_addr != preferred_prefill)
            best_key = (best_score, best_p != preferred_prefill)
            if best_p is None or tie_break < best_key:
                best_p = p_addr
                best_score = score
                best_remote = t_remote
                best_hp = h_p
                best_dp = delta_p
                best_qp = t_queue_p

        use_local = t_local <= best_remote
        dl_override = None
        if deadline_aware and ttft_deadline_ms is not None and ttft_deadline_ms > 0.0:
            rem_budget = float(ttft_deadline_ms) - max(0.0, float(elapsed_ms))
            slack_remote = rem_budget - best_remote
            slack_local = (rem_budget - t_local) if t_local != float("inf") else float("-inf")
            d_tpot = float(decode_tpot_ewma_ms) if decode_tpot_ewma_ms is not None else 0.0

            # 1) Urgent short-request Anti-HOL rescue:
            #    In 2P_1D high load, remote P often holds 6K-token RAG prefills (600-2500ms FCFS wait)
            #    plus ~110-200ms NIXL Pull/scheduler handoff. Kicking a <=768-tok short chat follow-up
            #    out of D1 at TPOT 24.5-29.5ms guarantees a 500ms Short TTFT violation.
            #    Keep tiny (<=256 tok) local up to d_tpot<31.0ms and short (<=768 tok) up to d_tpot<29.6ms
            #    whenever remote slack < 200ms or P already has >=120ms queued work.
            _short_tpot_ceil = (
                31.0 if delta_d <= self.tiny_local_delta_tokens else 29.6
            )
            if (not use_local and (ttft_deadline_ms <= 750.0 or eff_short)
                    and delta_d <= self.short_local_max_delta_tokens
                    and (slack_remote < 200.0 or best_qp >= 120.0)
                    and d_tpot < _short_tpot_ceil and allow_local):
                raw_local_ms = self.decode_local_overhead_ms + (
                    delta_d / (self.decode_prefill_rate / (1.0 + 0.03 * max(0, decode_active_reqs)))
                ) * 1000.0
                if (rem_budget - raw_local_ms) > slack_remote + 30.0:
                    use_local = True
                    dl_override = "deadline_short_local_rescue"

            # 2) Node-level TPOT headroom protection for slack-rich long requests:
            #    if a long request (D>=2000ms) still has >=700ms remote Slack while D's TPOT
            #    headroom is thin (<4.5ms), offload to remote P to preserve Decode TPOT SLO.
            elif (use_local and ttft_deadline_ms >= 2000.0 and delta_d > self.tiny_local_delta_tokens
                    and slack_remote >= 700.0 and d_tpot > (self.tpot_slo_ms - 4.5)):
                use_local = False
                dl_override = "deadline_long_tpot_offload"

        if dl_override is not None:
            reason = dl_override
        elif use_local:
            if local_status == "local_tiny_soft":
                reason = "path_cost_local_tiny_soft"
            elif local_status == "local_short_relaxed_ok":
                reason = "path_cost_local_short_relaxed"
            elif delta_d <= self.tiny_local_delta_tokens:
                reason = "path_cost_local_tiny"
            else:
                reason = "path_cost_local_cache"
        else:
            if local_status == "local_tiny_soft":
                reason = "path_cost_remote_tiny_soft_offload"
            elif local_status.startswith("local_blocked"):
                reason = f"path_cost_remote_{local_status}"
            else:
                reason = "path_cost_remote_cheaper"

        return PathCostDecision(
            use_local=use_local,
            chosen_prefill=best_p,
            t_local_ms=round(t_local, 2) if t_local != float("inf") else float("inf"),
            t_remote_ms=round(best_remote, 2),
            h_d=h_d,
            h_p=best_hp,
            delta_d=delta_d,
            delta_p=best_dp,
            t_queue_p_ms=round(best_qp, 2),
            t_kv_ms=round(t_kv_ms, 2),
            stall_penalty_ms=round(stall_ms, 2) if stall_ms != float("inf") else float("inf"),
            reason=reason,
        )

    def snapshot(self) -> dict:
        with self._lock:
            nodes = sorted(set(self._p_rate_ewma.keys()) | {r.node for r in self._p_inflight.values()})
            return {
                "cached_entries": len(self._conv_cache),
                "max_local_delta_tokens": self.max_local_delta_tokens,
                "short_local_max_delta_tokens": self.short_local_max_delta_tokens,
                "short_local_tpot_guard_ms": self.short_local_tpot_guard_ms,
                "tiny_local_delta_tokens": self.tiny_local_delta_tokens,
                "tiny_tpot_guard_ms": self.tiny_tpot_guard_ms,
                "tiny_tpot_hard_ms": self.tiny_tpot_hard_ms,
                "kv_index_enabled": self.kv_index is not None,
                "kv_index_confirmed": self._kv_index_confirmed,
                "kv_index_fallback": self._kv_index_fallback,
                "kv_index_evictions_caught": self._kv_index_evictions_caught,
                "prefill_nodes": {
                    n: {
                        "inflight_tokens": sum(r.tokens for r in self._p_inflight.values() if r.node == n),
                        "inflight_reqs": sum(1 for r in self._p_inflight.values() if r.node == n),
                        "rate_tok_s": round(self._p_rate_ewma.get(n, self.default_prefill_rate), 1),
                        "samples": self._p_rate_samples.get(n, 0),
                    }
                    for n in nodes
                },
            }

