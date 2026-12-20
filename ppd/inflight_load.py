"""Thread-safe, immediately updated D-side load estimates for 1P2D routing.

The ledger is deliberately independent of vLLM and can be exercised without a
GPU. Its estimates are routing hints, not proof that a KV prefix is resident.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
import uuid


@dataclass(frozen=True)
class Reservation:
    decode: str
    tokens: int
    created_at: float


class InflightLoad:
    def __init__(self, gpu2_weight: float = 1.0,
                 migration_ratio: float = 2.0,
                 migration_gap: float = 4.0,
                 tpot_ewma_alpha: float = 0.25,
                 tpot_min_samples: int = 3,
                 tpot_penalty_threshold: float = 1.08,
                 tpot_max_multiplier: float = 3.0):
        if gpu2_weight < 1 or migration_ratio < 1 or migration_gap < 0:
            raise ValueError("Invalid load routing thresholds")
        self.gpu2_weight = gpu2_weight
        self.migration_ratio = migration_ratio
        self.migration_gap = migration_gap
        self.tpot_ewma_alpha = tpot_ewma_alpha
        self.tpot_min_samples = tpot_min_samples
        self.tpot_penalty_threshold = tpot_penalty_threshold
        self.tpot_max_multiplier = tpot_max_multiplier
        self._lock = threading.Lock()
        self._reservations: dict[str, Reservation] = {}
        self._tpot_ewma: dict[str, float] = {}
        self._tpot_samples: dict[str, int] = {}

    def observe_tpot(self, decode: str, tpot_ms: float) -> None:
        """Record an observed per-token decode latency for a D node."""
        if not decode or tpot_ms <= 0 or tpot_ms > 5000:
            return
        with self._lock:
            prev = self._tpot_ewma.get(decode)
            if prev is None:
                self._tpot_ewma[decode] = tpot_ms
            else:
                alpha = self.tpot_ewma_alpha
                self._tpot_ewma[decode] = alpha * tpot_ms + (1.0 - alpha) * prev
            self._tpot_samples[decode] = self._tpot_samples.get(decode, 0) + 1

    def _dynamic_multiplier(self, decode: str, peers: list[str] | None = None) -> float:
        ready = [
            addr for addr, cnt in self._tpot_samples.items()
            if cnt >= self.tpot_min_samples and (peers is None or addr in peers)
        ]
        if len(ready) < 2 or decode not in ready:
            return 1.0
        min_tpot = min(self._tpot_ewma[addr] for addr in ready)
        if min_tpot <= 0:
            return 1.0
        ratio = self._tpot_ewma[decode] / min_tpot
        if ratio <= self.tpot_penalty_threshold:
            return 1.0
        return min(self.tpot_max_multiplier, ratio)

    def _effective_weight(self, decode: str, peers: list[str] | None = None) -> float:
        base = self.gpu2_weight if decode.rsplit(":", 1)[-1] == "8201" else 1.0
        return base * self._dynamic_multiplier(decode, peers)

    def _score(self, decode: str, peers: list[str] | None = None) -> float:
        active = [entry for entry in self._reservations.values()
                  if entry.decode == decode]
        # Each in-flight generation consumes a scheduler slot and grows KV.
        work = sum(2.0 + entry.tokens / 1024 for entry in active)
        return work * self._effective_weight(decode, peers)

    @staticmethod
    def _norm_kv_dtype(raw: str | None) -> str:
        val = (raw or "bf16").strip().lower()
        return "fp8" if val.startswith("fp8") else "bf16"

    def filter_by_precision(
        self,
        candidates: list[str],
        *,
        node_kv_dtypes: dict[str, str],
        precision: str = "auto",
        owner: str | None = None,
        bf16_soft_max_reqs: int = 8,
        bf16_soft_max_tpot_ms: float = 22.0,
    ) -> tuple[list[str], str]:
        """Filter decode candidates by KV precision tier and BF16 SLO headroom."""
        if not candidates:
            return [], "empty"
        unique = list(dict.fromkeys(candidates))
        bf16_nodes = [
            addr for addr in unique
            if self._norm_kv_dtype(node_kv_dtypes.get(addr)) == "bf16"
        ]
        fp8_nodes = [
            addr for addr in unique
            if self._norm_kv_dtype(node_kv_dtypes.get(addr)) == "fp8"
        ]
        if not bf16_nodes or not fp8_nodes:
            return unique, "homogeneous"

        pref = (precision or "auto").strip().lower()
        if pref in ("high", "bf16", "strict"):
            return bf16_nodes, "precision_high_bf16"
        if pref in ("low", "fp8", "fast"):
            return fp8_nodes, "precision_low_fp8"

        # Auto (SLO-aware elastic precision): preserve multi-turn prefix affinity
        if owner in unique:
            return unique, "precision_auto_affinity"

        with self._lock:
            bf16_healthy = []
            for addr in bf16_nodes:
                active = sum(
                    1 for entry in self._reservations.values()
                    if entry.decode == addr
                )
                tpot_ok = (
                    self._tpot_samples.get(addr, 0) < self.tpot_min_samples
                    or self._tpot_ewma.get(addr, 0.0) <= bf16_soft_max_tpot_ms
                )
                if active < bf16_soft_max_reqs and tpot_ok:
                    bf16_healthy.append(addr)

        if bf16_healthy:
            return bf16_healthy, "precision_auto_bf16"
        return fp8_nodes, "precision_auto_downgrade_fp8"

    def choose_and_reserve(self, candidates: list[str], *, preferred: str,
                           owner: str | None, output_tokens: int,
                           input_tokens: int) -> tuple[str, str, str]:
        """Choose a D and reserve it atomically; return (D, reason, ticket)."""
        if not candidates:
            raise ValueError("No decode candidates")
        unique = list(dict.fromkeys(candidates))
        with self._lock:
            scores = {addr: self._score(addr, unique) for addr in unique}
            best = min(unique, key=lambda addr: (scores[addr], addr != preferred))
            if owner in scores and owner != best:
                owner_score = scores[owner]
                best_score = scores[best]
                if (owner_score < max(1.0, best_score) * self.migration_ratio
                        or owner_score - best_score < self.migration_gap):
                    chosen, reason = owner, "affinity"
                else:
                    chosen, reason = best, "overloaded_owner"
            else:
                chosen = owner if owner in scores else best
                reason = "affinity" if owner in scores else "least_inflight"
            ticket = uuid.uuid4().hex
            self._reservations[ticket] = Reservation(
                chosen, max(1, input_tokens) + max(1, output_tokens), time.monotonic())
            return chosen, reason, ticket

    def choose_short_first_local(
        self, candidates: list[str], *, preferred: str,
        output_tokens: int, input_tokens: int,
        max_active_requests: int = 16,
        max_tpot_ms: float = 37.5,
        max_d_score: float | None = None,
    ) -> tuple[str, bool, str, str]:
        """Choose least-loaded D for a short Turn 1; run locally if D has TPOT and slot headroom."""
        if not candidates:
            raise ValueError("No decode candidates")
        unique = list(dict.fromkeys(candidates))
        with self._lock:
            scores = {addr: self._score(addr, unique) for addr in unique}
            req_counts = {
                addr: sum(1 for entry in self._reservations.values() if entry.decode == addr)
                for addr in unique
            }

            def eligible(addr: str) -> bool:
                if req_counts[addr] >= max_active_requests:
                    return False
                if max_d_score is not None and scores[addr] > max_d_score:
                    return False
                if self._tpot_samples.get(addr, 0) >= self.tpot_min_samples:
                    if self._tpot_ewma.get(addr, 0.0) > max_tpot_ms:
                        return False
                return True

            eligible_addrs = [addr for addr in unique if eligible(addr)]
            if eligible_addrs:
                chosen = min(eligible_addrs, key=lambda addr: (scores[addr], addr != preferred))
                use_local, reason = True, "short_first_local"
            else:
                chosen = min(unique, key=lambda addr: (scores[addr], addr != preferred))
                use_local, reason = False, "short_first_fallback_pd"
            ticket = uuid.uuid4().hex
            self._reservations[ticket] = Reservation(
                chosen, max(1, input_tokens) + max(1, output_tokens), time.monotonic())
            return chosen, use_local, reason, ticket

    def slow_node_penalties(
        self,
        candidates: list[str],
        *,
        slow_ratio_threshold: float = 1.12,
        slow_diff_ms: float = 2.5,
        slope: float = 5.0,
        max_penalty: float = 3.0,
        fast_node_protect_tpot_ms: float = 26.5,
    ) -> dict[str, float]:
        """Compute live TPOT-driven load multipliers for heterogeneous D nodes.

        When all candidate D nodes have similar TPOT, returns 1.0 for every node
        (preserving 50:50 distribution). When one node (e.g., GPU2 under heavy
        external contention) exhibits significantly higher TPOT than the fastest
        peer, returns a smooth multiplier > 1.0 (e.g., ~2.33 -> ~70:30 split,
        capped at max_penalty=3.0 -> ~75:25). If the fastest peer itself nears
        the 30ms TPOT ceiling (>= fast_node_protect_tpot_ms), caps penalty at
        1.25 so the fast node is not overloaded.
        """
        unique = list(dict.fromkeys(candidates))
        penalties = {addr: 1.0 for addr in unique}
        if len(unique) < 2:
            return penalties
        with self._lock:
            ready = [
                addr for addr in unique
                if self._tpot_samples.get(addr, 0) >= self.tpot_min_samples
                and self._tpot_ewma.get(addr, 0.0) > 0.0
            ]
            if len(ready) < 2:
                return penalties
            tpots = {addr: self._tpot_ewma[addr] for addr in ready}

        min_tpot = min(tpots.values())
        if min_tpot <= 0.0:
            return penalties
        cap = 1.25 if min_tpot >= fast_node_protect_tpot_ms else max(1.0, float(max_penalty))
        for addr, tp in tpots.items():
            ratio = tp / min_tpot
            diff = tp - min_tpot
            if ratio > slow_ratio_threshold or diff >= slow_diff_ms:
                excess = max(ratio - 1.0, diff / max(10.0, min_tpot))
                penalties[addr] = round(min(cap, 1.0 + slope * excess), 3)
        return penalties

    def choose_tpot_weighted_decode(
        self,
        candidates: list[str],
        *,
        preferred: str,
        slow_ratio_threshold: float = 1.12,
        slow_diff_ms: float = 2.5,
        slope: float = 5.0,
        max_penalty: float = 3.0,
        fast_node_protect_tpot_ms: float = 26.5,
    ) -> tuple[str, dict[str, float], bool]:
        """Choose a D node for a NEW conversation, de-weighting slow/contended peers.

        Returns (chosen_addr, penalties_map, deweighted_bool). When no peer is
        detected as slow (all penalties == 1.0), returns preferred untouched.
        """
        unique = list(dict.fromkeys(candidates))
        if not unique:
            raise ValueError("No decode candidates")
        penalties = self.slow_node_penalties(
            unique,
            slow_ratio_threshold=slow_ratio_threshold,
            slow_diff_ms=slow_diff_ms,
            slope=slope,
            max_penalty=max_penalty,
            fast_node_protect_tpot_ms=fast_node_protect_tpot_ms,
        )
        if all(v <= 1.0 for v in penalties.values()):
            chosen = preferred if preferred in unique else unique[0]
            return chosen, penalties, False

        with self._lock:
            counts = {
                addr: sum(1 for entry in self._reservations.values() if entry.decode == addr)
                for addr in unique
            }
        # Effective weighted load: (active + 0.5) * penalty
        # Example: pen(D1)=1.0, pen(GPU2)=2.33 -> equilibrium ratio D1:GPU2 ~ 70:30.
        chosen = min(
            unique,
            key=lambda addr: ((counts[addr] + 0.5) * penalties[addr], addr != preferred),
        )
        return chosen, penalties, (chosen != preferred)

    def reserve_fixed(self, decode: str, *, output_tokens: int,
                      input_tokens: int) -> str:
        """Account for a request on a fixed D without changing its route."""
        with self._lock:
            ticket = uuid.uuid4().hex
            self._reservations[ticket] = Reservation(
                decode, max(1, input_tokens) + max(1, output_tokens), time.monotonic())
            return ticket

    def release(self, ticket: str) -> None:
        with self._lock:
            self._reservations.pop(ticket, None)

    def snapshot(self) -> dict[str, dict[str, float | int]]:
        with self._lock:
            addrs = {entry.decode for entry in self._reservations.values()}
            peers = sorted(set(addrs) | set(self._tpot_ewma.keys()))
            return {addr: {"requests": sum(entry.decode == addr for entry in self._reservations.values()),
                           "estimated_tokens": sum(entry.tokens for entry in self._reservations.values()
                                                   if entry.decode == addr),
                           "score": round(self._score(addr, peers), 3),
                           "tpot_ewma_ms": round(self._tpot_ewma[addr], 2) if addr in self._tpot_ewma else None,
                           "effective_weight": round(self._effective_weight(addr, peers), 3)}
                    for addr in sorted(addrs)}

    def tpot_summary(self) -> dict[str, dict[str, float | int]]:
        with self._lock:
            peers = sorted(self._tpot_ewma.keys())
            base = {addr: {"tpot_ewma_ms": round(self._tpot_ewma[addr], 2),
                           "samples": self._tpot_samples.get(addr, 0),
                           "effective_weight": round(self._effective_weight(addr, peers), 3)}
                    for addr in peers}
        penalties = self.slow_node_penalties(peers)
        for addr, info in base.items():
            info["slow_penalty"] = penalties.get(addr, 1.0)
        return base
