"""Progressive dual-role GPU2 migration state machine (1P_2D <-> 2P_1D).

Keeps control-plane switching non-blocking (~20 ms, zero new Decode to GPU2)
while protecting legacy 1P_2D Decode requests on GPU2 via a work-conserving
Concurrency Cap + Decode Breathing Gap schedule:
  - Limits concurrent Prefills on GPU2 (cap=1 while legacy Decode > 8, cap=2
    when 1..8) so multi-request Prefill bursts cannot starve Decode steps.
  - Inserts a brief inter-prefill Decode breathing gap proportional to legacy
    Decode count (and live TPOT feedback) so legacy Decode advances cleanly
    while GPU2 still delivers ~80-90% of its peak Prefill throughput and
    prevents P0 TTFT backlog buildup.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Callable


@dataclass(frozen=True)
class MigrationGateDecision:
    stage: str
    allow_gpu2: bool
    ratio: float
    max_gpu2_prefill_inflight: int | None
    cost_bias_ms: float
    reason: str
    breathing_gap_ms: float = 0.0


class ProgressiveRoleMigrator:
    """Thread-safe progressive traffic ramp controller for dual-role GPU2."""

    # (min_legacy_decode_exclusive, max_p_inflight, breathing_gap_ms, effective_ratio_label)
    # (min_legacy_decode_exclusive, max_vllm_prefill_cap, breathing_gap_ms, eff_duty_ratio)
    DEFAULT_TIERS: tuple[tuple[int, int, float, float], ...] = (
        (32, 1, 80.0, 0.78),
        (16, 1, 55.0, 0.85),
        (8, 1, 25.0, 0.92),
        (0, 2, 0.0, 0.98),
    )

    def __init__(
        self,
        *,
        tiers: tuple[tuple[int, int, float, float], ...] | None = None,
        tpot_soft_ms: float = 27.5,
        tpot_hard_ms: float = 30.0,
        max_duration_s: float = 12.0,
        reverse_max_duration_s: float = 3.0,
        max_cost_bias_ms: float = 0.0,
        clock: Callable[[], float] | None = None,
    ):
        self.tiers = tiers or self.DEFAULT_TIERS
        self.tpot_soft_ms = float(tpot_soft_ms)
        self.tpot_hard_ms = max(self.tpot_soft_ms + 0.5, float(tpot_hard_ms))
        self.max_duration_s = max(1.0, float(max_duration_s))
        self.reverse_max_duration_s = max(0.5, float(reverse_max_duration_s))
        self.max_cost_bias_ms = max(0.0, float(max_cost_bias_ms))
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()

        self._active = False
        self._direction: str | None = None
        self._gpu2_addr: str | None = None
        self._started_at: float = 0.0
        self._last_gpu2_p_done_at: float = 0.0
        self._peak_legacy_decode: int = 0
        self._peak_legacy_prefill: int = 0
        self._last_legacy_decode: int = 0
        self._last_legacy_prefill: int = 0
        self._last_ratio: float = 1.0
        self._last_cap: int | None = None
        self._last_gap_ms: float = 0.0
        self._last_tpot_ms: float | None = None
        self._admitted_gpu2_p: int = 0
        self._throttled_gpu2_p: int = 0
        self._tpot_braked: int = 0
        self._steered_reverse_d: int = 0
        self._completed: list[dict] = []

    def start(
        self,
        old: str,
        target: str,
        *,
        gpu2_addr: str | None,
        legacy_decode: int = 0,
        legacy_prefill: int = 0,
    ) -> dict:
        now = self._clock()
        with self._lock:
            if self._active:
                self._finish_locked(now, reason="superseded")
            direction = f"{old}->{target}"
            self._gpu2_addr = gpu2_addr
            self._started_at = now
            self._last_gpu2_p_done_at = 0.0
            self._peak_legacy_decode = max(0, int(legacy_decode))
            self._peak_legacy_prefill = max(0, int(legacy_prefill))
            self._last_legacy_decode = self._peak_legacy_decode
            self._last_legacy_prefill = self._peak_legacy_prefill
            self._last_tpot_ms = None
            self._admitted_gpu2_p = 0
            self._throttled_gpu2_p = 0
            self._tpot_braked = 0
            self._steered_reverse_d = 0

            if direction == "1P_2D->2P_1D" and self._peak_legacy_decode > 0 and gpu2_addr:
                self._active = True
                self._direction = direction
                cap, gap_ms, ratio = self._tier_for_legacy_decode(self._peak_legacy_decode)
                self._last_cap = cap
                self._last_gap_ms = gap_ms
                self._last_ratio = ratio
            elif direction == "2P_1D->1P_2D" and self._peak_legacy_prefill > 0 and gpu2_addr:
                self._active = True
                self._direction = direction
                self._last_cap = 0
                self._last_gap_ms = 0.0
                self._last_ratio = 0.0
            else:
                self._active = False
                self._direction = None
                self._last_cap = None
                self._last_gap_ms = 0.0
                self._last_ratio = 1.0
                self._completed.append({
                    "direction": direction,
                    "duration_s": 0.0,
                    "peak_legacy_decode": self._peak_legacy_decode,
                    "peak_legacy_prefill": self._peak_legacy_prefill,
                    "admitted_gpu2_p": 0,
                    "throttled_gpu2_p": 0,
                    "tpot_braked": 0,
                    "steered_reverse_d": 0,
                    "reason": "no_legacy_inflight",
                })
            return self._snapshot_locked(now)

    def _tier_for_legacy_decode(self, rem_decode: int) -> tuple[int | None, float, float]:
        if rem_decode <= 0:
            return None, 0.0, 1.0
        for threshold, cap, gap_ms, ratio in self.tiers:
            if rem_decode > threshold:
                return cap, gap_ms, ratio
        return None, 0.0, 1.0

    def _finish_locked(self, now: float, *, reason: str) -> None:
        self._completed.append({
            "direction": self._direction,
            "duration_s": round(max(0.0, now - self._started_at), 3),
            "peak_legacy_decode": self._peak_legacy_decode,
            "peak_legacy_prefill": self._peak_legacy_prefill,
            "admitted_gpu2_p": self._admitted_gpu2_p,
            "throttled_gpu2_p": self._throttled_gpu2_p,
            "tpot_braked": self._tpot_braked,
            "steered_reverse_d": self._steered_reverse_d,
            "reason": reason,
        })
        if len(self._completed) > 32:
            self._completed = self._completed[-32:]
        self._active = False
        self._direction = None
        self._last_cap = None
        self._last_gap_ms = 0.0
        self._last_ratio = 1.0

    def is_active(self) -> bool:
        with self._lock:
            return self._active

    def gpu2_addr(self) -> str | None:
        with self._lock:
            return self._gpu2_addr

    def stage_name(self) -> str:
        with self._lock:
            if not self._active:
                return "steady"
            if self._direction == "1P_2D->2P_1D":
                return "migrating_1p2d_to_2p1d"
            if self._direction == "2P_1D->1P_2D":
                return "migrating_2p1d_to_1p2d"
            return "steady"

    def evaluate_prefill_gate(
        self,
        *,
        legacy_decode: int,
        gpu2_prefill_inflight: int,
        gpu2_tpot_ms: float | None = None,
        p0_queue_ms: float = 0.0,
    ) -> MigrationGateDecision:
        """Decide whether GPU2 may accept a new Prefill during 1P_2D -> 2P_1D."""
        now = self._clock()
        rem = max(0, int(legacy_decode))
        p_inf = max(0, int(gpu2_prefill_inflight))
        with self._lock:
            if not self._active or self._direction != "1P_2D->2P_1D":
                return MigrationGateDecision("steady", True, 1.0, None, 0.0, "steady", 0.0)

            self._last_legacy_decode = rem
            self._last_tpot_ms = gpu2_tpot_ms
            if rem > self._peak_legacy_decode:
                self._peak_legacy_decode = rem

            elapsed = now - self._started_at
            if rem == 0:
                self._finish_locked(now, reason="legacy_decode_drained")
                return MigrationGateDecision("steady", True, 1.0, None, 0.0, "migration_complete", 0.0)
            if elapsed >= self.max_duration_s:
                self._finish_locked(now, reason="max_duration_reached")
                return MigrationGateDecision("steady", True, 1.0, None, 0.0, "migration_timeout", 0.0)

            cap, gap_ms, ratio = self._tier_for_legacy_decode(rem)
            reason = f"tier_rem_{rem}"

            # Live TPOT feedback widens the Decode breathing gap & tightens cap=1
            # instead of shutting GPU2 down to 0% indefinitely.
            if gpu2_tpot_ms is not None and gpu2_tpot_ms > self.tpot_hard_ms:
                cap = 1
                gap_ms = max(gap_ms, 180.0)
                self._tpot_braked += 1
                reason = "tpot_hard_gap"
            elif gpu2_tpot_ms is not None and gpu2_tpot_ms > self.tpot_soft_ms:
                cap = 1
                gap_ms = max(gap_ms, 110.0)
                self._tpot_braked += 1
                reason = "tpot_soft_gap"

            self._last_cap = cap
            self._last_gap_ms = gap_ms
            self._last_ratio = ratio

            # 1. Strict concurrency cap prevents multi-Prefill starvation of Decode steps.
            if cap is not None and p_inf >= cap:
                self._throttled_gpu2_p += 1
                return MigrationGateDecision(
                    "migrating_1p2d_to_2p1d", False, ratio, cap, float("inf"), f"{reason}_cap", gap_ms
                )

            # 2. Decode breathing gap after a GPU2 Prefill finishes guarantees clean Decode steps.
            if gap_ms > 0.0 and self._last_gpu2_p_done_at > 0.0:
                since_done_ms = (now - self._last_gpu2_p_done_at) * 1000.0
                if since_done_ms < gap_ms:
                    self._throttled_gpu2_p += 1
                    return MigrationGateDecision(
                        "migrating_1p2d_to_2p1d", False, ratio, cap, float("inf"), f"{reason}_gap", gap_ms
                    )

            bias_ms = (1.0 - ratio) * self.max_cost_bias_ms
            return MigrationGateDecision(
                "migrating_1p2d_to_2p1d", True, ratio, cap, round(bias_ms, 2), f"{reason}_admitted", gap_ms
            )


    def get_pacing_policy(
        self,
        *,
        legacy_decode: int,
        gpu2_tpot_ms: float | None = None,
    ) -> tuple[bool, int | None, float, str]:
        """Return (active, max_vllm_prefill_cap, breathing_gap_ms, stage) for proxy-side paced dispatch."""
        now = self._clock()
        rem = max(0, int(legacy_decode))
        with self._lock:
            if not self._active or self._direction != "1P_2D->2P_1D":
                return False, None, 0.0, "steady"
            self._last_legacy_decode = rem
            self._last_tpot_ms = gpu2_tpot_ms
            if rem > self._peak_legacy_decode:
                self._peak_legacy_decode = rem
            elapsed = now - self._started_at
            if rem == 0:
                self._finish_locked(now, reason="legacy_decode_drained")
                return False, None, 0.0, "steady"
            if elapsed >= self.max_duration_s:
                self._finish_locked(now, reason="max_duration_reached")
                return False, None, 0.0, "steady"

            cap, gap_ms, ratio = self._tier_for_legacy_decode(rem)
            if gpu2_tpot_ms is not None and gpu2_tpot_ms > self.tpot_hard_ms:
                cap = 1
                gap_ms = max(gap_ms, 120.0)
                self._tpot_braked += 1
            elif gpu2_tpot_ms is not None and gpu2_tpot_ms > self.tpot_soft_ms:
                cap = 1
                gap_ms = max(gap_ms, 80.0)
                self._tpot_braked += 1
            elif gpu2_tpot_ms is not None and gpu2_tpot_ms <= 19.5:
                # Bottleneck 2 fix: when GPU2 Decode TPOT has >10ms headroom below 30ms SLO,
                # shrink breathing gap and allow cap=2 for <=24 legacy decodes so GPU2 helps
                # drain P0's Prefill backlog immediately without hurting legacy Decode SLO.
                gap_ms = round(gap_ms * 0.4, 1)
                if rem <= 24 and gpu2_tpot_ms <= 18.0:
                    cap = max(cap or 2, 2)
            self._last_cap = cap
            self._last_gap_ms = gap_ms
            self._last_ratio = ratio
            return True, cap, gap_ms, "migrating_1p2d_to_2p1d"

    def remaining_gap_sec(self, gap_ms: float) -> float:
        if gap_ms <= 0.0:
            return 0.0
        now = self._clock()
        with self._lock:
            if self._last_gpu2_p_done_at <= 0.0:
                return 0.0
            rem = (gap_ms / 1000.0) - (now - self._last_gpu2_p_done_at)
            return max(0.0, rem)

    def record_paced_wait(self) -> None:
        with self._lock:
            if self._active and self._direction == "1P_2D->2P_1D":
                self._throttled_gpu2_p += 1

    def consume_gpu2_prefill(self) -> None:
        with self._lock:
            if self._active and self._direction == "1P_2D->2P_1D":
                self._admitted_gpu2_p += 1

    def notify_gpu2_prefill_done(self, prefill_addr: str | None) -> None:
        """Mark completion of a GPU2 Prefill to start the Decode breathing window."""
        if not prefill_addr:
            return
        now = self._clock()
        with self._lock:
            if self._active and self._direction == "1P_2D->2P_1D" and prefill_addr == self._gpu2_addr:
                self._last_gpu2_p_done_at = now

    def evaluate_decode_gate(
        self,
        *,
        legacy_prefill: int,
        gpu1_active_reqs: int = 0,
        gpu1_tpot_ms: float | None = None,
    ) -> MigrationGateDecision:
        """Protect new Decode requests while GPU2 finishes trailing Prefills on 2P_1D -> 1P_2D."""
        now = self._clock()
        rem_p = max(0, int(legacy_prefill))
        with self._lock:
            if not self._active or self._direction != "2P_1D->1P_2D":
                return MigrationGateDecision("steady", True, 1.0, None, 0.0, "steady", 0.0)

            self._last_legacy_prefill = rem_p
            elapsed = now - self._started_at
            if rem_p == 0:
                self._finish_locked(now, reason="legacy_prefill_drained")
                return MigrationGateDecision("steady", True, 1.0, None, 0.0, "reverse_complete", 0.0)
            if elapsed >= self.reverse_max_duration_s:
                self._finish_locked(now, reason="reverse_timeout")
                return MigrationGateDecision("steady", True, 1.0, None, 0.0, "reverse_timeout", 0.0)

            if gpu1_active_reqs >= 96 or (gpu1_tpot_ms is not None and gpu1_tpot_ms > 28.5):
                return MigrationGateDecision(
                    "migrating_2p1d_to_1p2d", True, 1.0, None, 0.0, "reverse_gpu1_overflow", 0.0
                )
            self._steered_reverse_d += 1
            return MigrationGateDecision(
                "migrating_2p1d_to_1p2d", False, 0.0, 0, 0.0, "reverse_steer_to_gpu1", 0.0
            )

    def _snapshot_locked(self, now: float) -> dict:
        return {
            "active": self._active,
            "stage": (
                "migrating_1p2d_to_2p1d"
                if (self._active and self._direction == "1P_2D->2P_1D")
                else (
                    "migrating_2p1d_to_1p2d"
                    if (self._active and self._direction == "2P_1D->1P_2D")
                    else "steady"
                )
            ),
            "direction": self._direction,
            "gpu2_addr": self._gpu2_addr,
            "elapsed_s": round(max(0.0, now - self._started_at), 3) if self._active else 0.0,
            "last_legacy_decode": self._last_legacy_decode,
            "last_legacy_prefill": self._last_legacy_prefill,
            "last_ratio": self._last_ratio,
            "last_max_p_inflight": self._last_cap,
            "last_gap_ms": self._last_gap_ms,
            "last_gpu2_tpot_ms": round(self._last_tpot_ms, 2) if self._last_tpot_ms is not None else None,
            "admitted_gpu2_p": self._admitted_gpu2_p,
            "throttled_gpu2_p": self._throttled_gpu2_p,
            "tpot_braked": self._tpot_braked,
            "steered_reverse_d": self._steered_reverse_d,
            "completed_migrations": list(self._completed),
        }

    def snapshot(self) -> dict:
        now = self._clock()
        with self._lock:
            return self._snapshot_locked(now)
