"""Pure routing signals and hysteresis for the three GPU adaptive gateway."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import json
import time
from typing import Deque


def estimate_tokens(text: str) -> int:
    return max(1, len(text.encode("utf-8")) // 4)


def request_lengths(payload: dict) -> tuple[int, int, int]:
    """Return estimated total input, newly appended input, and output tokens."""
    output = payload.get("max_completion_tokens", payload.get("max_tokens", 128))
    output = output if isinstance(output, int) and output > 0 else 128
    if isinstance(payload.get("prompt_token_ids"), list):
        total = len(payload["prompt_token_ids"])
        return total, total, output
    if isinstance(payload.get("messages"), list):
        messages = payload["messages"]
        texts = [str(item.get("content", "")) for item in messages if isinstance(item, dict)]
        total = sum(estimate_tokens(text) for text in texts)
        newest = next((estimate_tokens(str(item.get("content", "")))
                       for item in reversed(messages)
                       if isinstance(item, dict) and item.get("role") == "user"), total)
        return total, newest, output
    prompt = payload.get("prompt", "")
    if isinstance(prompt, list):
        prompt = " ".join(map(str, prompt))
    prompt = str(prompt)
    total = estimate_tokens(prompt)
    newest = prompt.rsplit("User:", 1)[-1] if "User:" in prompt else prompt
    newest = newest.split("Assistant:", 1)[0]
    return total, estimate_tokens(newest), output


@dataclass(frozen=True)
class PromptSignature:
    kind: str
    length: int
    digest: str
    completed_at: float


def signature(payload: dict, now: float | None = None) -> PromptSignature | None:
    if isinstance(payload.get("messages"), list):
        prompt = payload["messages"]
        kind = "messages"
        length = len(prompt)
        raw = json.dumps(prompt, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
    elif isinstance(payload.get("prompt"), str):
        prompt = payload["prompt"]
        kind = "prompt"
        length = len(prompt)
        raw = prompt.encode("utf-8")
    else:
        return None
    return PromptSignature(kind, length, hashlib.sha256(raw).hexdigest(),
                           time.monotonic() if now is None else now)


def extends_prefix(previous: PromptSignature, payload: dict,
                   now: float | None = None, ttl_seconds: float = 120) -> bool:
    if (time.monotonic() if now is None else now) - previous.completed_at > ttl_seconds:
        return False
    if previous.kind == "messages" and isinstance(payload.get("messages"), list):
        messages = payload["messages"]
        if len(messages) <= previous.length:
            return False
        raw = json.dumps(messages[:previous.length], ensure_ascii=False,
                         sort_keys=True, separators=(",", ":")).encode("utf-8")
    elif previous.kind == "prompt" and isinstance(payload.get("prompt"), str):
        prompt = payload["prompt"]
        if len(prompt) <= previous.length:
            return False
        raw = prompt[:previous.length].encode("utf-8")
    else:
        return False
    return hashlib.sha256(raw).hexdigest() == previous.digest


@dataclass(frozen=True)
class Sample:
    at: float
    input_tokens: int
    output_tokens: int
    first_turn: bool
    success: bool
    new_input_tokens: int | None = None
    actual_output_tokens: int | None = None


class TopologyPolicy:
    """Switch only after sustained demand; supports legacy share and Roofline I/O-ratio modes."""

    def __init__(self, long_tokens: int = 4096, window_seconds: int = 300,
                 min_requests: int = 24, high_share: float = 0.65,
                 low_share: float = 0.35, cooldown_seconds: int = 600,
                 min_observation_seconds: int = 120,
                 short_decode_waiting_threshold: int = 4,
                 policy_mode: str = "legacy",
                 io_ratio_crit: float = 4.8,
                 io_ratio_up: float = 5.6,
                 io_ratio_down: float = 3.6,
                 min_output_tokens: int = 1024,
                 decode_tpot_high_ms: float = 27.5,
                 arrival_trigger: bool = False,
                 arrival_window_seconds: float = 4.0,
                 prefill_queue_trigger_ms: float = 500.0):
        self.long_tokens = long_tokens
        self.window_seconds = window_seconds
        self.min_requests = min_requests
        self.high_share = high_share
        self.low_share = low_share
        self.cooldown_seconds = cooldown_seconds
        self.min_observation_seconds = min_observation_seconds
        self.short_decode_waiting_threshold = short_decode_waiting_threshold
        self.policy_mode = policy_mode
        self.io_ratio_crit = float(io_ratio_crit)
        self.io_ratio_up = float(io_ratio_up)
        self.io_ratio_down = float(io_ratio_down)
        self.min_output_tokens = int(min_output_tokens)
        self.decode_tpot_high_ms = float(decode_tpot_high_ms)
        self.arrival_trigger = bool(arrival_trigger)
        self.arrival_window_seconds = max(1.0, float(arrival_window_seconds))
        self.prefill_queue_trigger_ms = max(50.0, float(prefill_queue_trigger_ms))
        self.samples: Deque[Sample] = deque()
        self.arrival_samples: Deque[Sample] = deque()
        self.output_fill_ewma: float = 0.90
        self.last_trigger_source: str = "steady"
        self.last_switch_at = 0.0
        self._predrain_active: bool = False

    def record(self, sample: Sample) -> None:
        self.samples.append(sample)
        # Keep online output-fill ratio calibrated so arrival-time output estimates stay accurate.
        if sample.success and sample.actual_output_tokens is not None and sample.output_tokens > 0:
            fill = min(1.0, max(0.05, sample.actual_output_tokens / float(sample.output_tokens)))
            self.output_fill_ewma = 0.85 * self.output_fill_ewma + 0.15 * fill
        self._prune(sample.at)

    def record_arrival(self, sample: Sample) -> None:
        self.arrival_samples.append(sample)
        self._prune_arrivals(sample.at)

    def _prune_arrivals(self, now: float) -> None:
        cutoff = now - self.arrival_window_seconds
        while self.arrival_samples and self.arrival_samples[0].at < cutoff:
            self.arrival_samples.popleft()

    def arrival_summary(self, now: float) -> dict:
        self._prune_arrivals(now)
        n = len(self.arrival_samples)
        if n == 0:
            return {
                "arrival_requests": 0,
                "arrival_obs_s": 0.0,
                "arrival_new_input_tokens": 0,
                "arrival_est_output_tokens": 0,
                "arrival_io_ratio": 0.0,
                "arrival_input_tok_s": 0.0,
            }
        obs = max(0.0, now - self.arrival_samples[0].at)
        new_in = sum(
            s.new_input_tokens if s.new_input_tokens is not None else s.input_tokens
            for s in self.arrival_samples
        )
        est_out = sum(
            max(1.0, s.output_tokens * self.output_fill_ewma)
            for s in self.arrival_samples
        )
        return {
            "arrival_requests": n,
            "arrival_obs_s": round(obs, 2),
            "arrival_new_input_tokens": int(new_in),
            "arrival_est_output_tokens": int(round(est_out)),
            "arrival_io_ratio": round(new_in / max(1.0, est_out), 3),
            "arrival_input_tok_s": round(new_in / max(1.0, obs), 1),
        }

    def _prune(self, now: float) -> None:
        while self.samples and self.samples[0].at < now - self.window_seconds:
            self.samples.popleft()

    def summary(self, now: float) -> dict:
        self._prune(now)
        ok = [s for s in self.samples if s.success]
        first = [s for s in ok if s.first_turn]
        long = [s for s in first if s.input_tokens >= self.long_tokens]
        total_work = sum(s.input_tokens for s in first)
        eff_new_in = sum(
            s.new_input_tokens if s.new_input_tokens is not None else s.input_tokens
            for s in ok
        )
        eff_out = sum(
            s.actual_output_tokens if s.actual_output_tokens is not None else s.output_tokens
            for s in ok
        )
        io_ratio = eff_new_in / max(1, eff_out)
        return {
            "policy_mode": self.policy_mode,
            "first_turns": len(first),
            "long_first_turns": len(long),
            "long_input_token_share": sum(s.input_tokens for s in long) / max(1, total_work),
            "effective_new_input_tokens": eff_new_in,
            "total_output_tokens": eff_out,
            "effective_io_ratio": round(io_ratio, 3),
            "io_ratio_crit": self.io_ratio_crit,
            "io_ratio_up": self.io_ratio_up,
            "io_ratio_down": self.io_ratio_down,
            "failures": sum(not s.success for s in self.samples),
            "requests": len(self.samples),
            "observation_seconds": round(
                (self.samples[-1].at - self.samples[0].at) if self.samples else 0.0, 2
            ),
            **self.arrival_summary(now),
        }

    def should_predrain_gpu2(
        self,
        current: str,
        now: float,
        *,
        decode_tpot_ms: float | None = None,
        prefill_queue_ms: float | None = None,
    ) -> bool:
        """Proactively steer new Decode sessions off GPU2 in 1P_2D when a Prefill wave starts.

        Reduces GPU2 legacy Decode pileup before 1P_2D -> 2P_1D fires, slashing
        progressive migration drain time from ~12s to ~3-5s without hurting Decode TPOT.
        """
        if self.policy_mode != "io_ratio" or not self.arrival_trigger or current != "1P_2D":
            self._predrain_active = False
            return False

        arr = self.arrival_summary(now)
        arr_n = arr["arrival_requests"]
        arr_ratio = arr["arrival_io_ratio"]
        pq = float(prefill_queue_ms) if prefill_queue_ms is not None else 0.0
        tpot = float(decode_tpot_ms) if decode_tpot_ms is not None else 0.0

        if not self._predrain_active:
            d1_healthy = decode_tpot_ms is None or tpot <= 19.5
            early_prefill = (
                arr_n >= 6
                and arr_ratio >= max(2.2, self.io_ratio_down * 0.65)
                and pq >= 500.0
            )
            if d1_healthy and early_prefill:
                self._predrain_active = True
        else:
            if decode_tpot_ms is not None and tpot > 21.5:
                self._predrain_active = False
            elif arr_n < 4 or arr_ratio < self.io_ratio_down * 0.82 or pq < 200.0:
                self._predrain_active = False
        return self._predrain_active

    def desired(
        self,
        current: str,
        now: float,
        decode_waiting: int = 0,
        decode_tpot_ms: float | None = None,
        prefill_queue_ms: float | None = None,
    ) -> str:
        self.last_trigger_source = "steady"
        info = self.summary(now)
        if current == "2P_1D" and info["requests"] >= self.min_requests:
            if info["failures"] / info["requests"] > 0.02:
                self.last_trigger_source = "failure_fallback"
                return "1P_2D"
        if now - self.last_switch_at < self.cooldown_seconds:
            return current

        if self.policy_mode == "io_ratio":
            # Fast-lane arrival-time + P0 queue pressure trigger:
            # Eliminates 15-20s completion-window lag when a Prefill or Decode wave hits.
            if self.arrival_trigger:
                arr_n = info["arrival_requests"]
                arr_obs = info["arrival_obs_s"]
                arr_ratio = info["arrival_io_ratio"]
                arr_min_reqs = max(8, self.min_requests // 2)
                arr_min_obs = min(2.0, float(self.min_observation_seconds))
                # Emergency severe P0 backlog fast-path: react 2-3s earlier when a 6K RAG burst
                # hits 1P_2D before P0 accumulates a multi-second queue.
                p0_severe = (
                    current == "1P_2D"
                    and prefill_queue_ms is not None
                    and prefill_queue_ms >= max(750.0, self.prefill_queue_trigger_ms * 1.5)
                )
                if p0_severe and arr_n >= max(6, self.min_requests // 3) and arr_obs >= min(1.5, float(self.min_observation_seconds)):
                    tpot_ok = decode_tpot_ms is None or decode_tpot_ms <= 27.5
                    if decode_waiting <= 4 and tpot_ok and arr_ratio >= self.io_ratio_crit:
                        self.last_trigger_source = "arrival_p0_queue"
                        return "2P_1D"
                    # Bottleneck 2 fix: during abrupt Decode->RAG phase transitions, recent short
                    # arrivals dilute arr_ratio below io_ratio_crit for 2-3s while P0 already builds
                    # a multi-second backlog (>1.2s). If Decode TPOT has ample headroom (<=20ms),
                    # switch proactively before P0 accumulates a 5-6s queue.
                    p0_urgent = (
                        prefill_queue_ms is not None
                        and prefill_queue_ms >= max(1200.0, self.prefill_queue_trigger_ms * 2.4)
                    )
                    tpot_headroom = decode_tpot_ms is None or decode_tpot_ms <= 20.0
                    if (
                        p0_urgent
                        and decode_waiting <= 4
                        and tpot_headroom
                        and arr_ratio >= max(2.2, self.io_ratio_down * 0.65)
                    ):
                        self.last_trigger_source = "arrival_p0_queue"
                        return "2P_1D"
                if arr_n >= arr_min_reqs and arr_obs >= arr_min_obs:
                    if current == "1P_2D":
                        tpot_ok = decode_tpot_ms is None or decode_tpot_ms <= 27.5
                        p0_queued = (
                            prefill_queue_ms is not None
                            and prefill_queue_ms >= self.prefill_queue_trigger_ms
                        )
                        sustained_high = (
                            arr_ratio >= self.io_ratio_up * 1.25 and arr_obs >= 2.5
                        )
                        if decode_waiting <= 4 and tpot_ok and (
                            (arr_ratio >= self.io_ratio_up and (p0_queued or sustained_high))
                            or (p0_severe and arr_ratio >= self.io_ratio_down)
                        ):
                            self.last_trigger_source = (
                                "arrival_p0_queue" if (p0_queued or p0_severe) else "arrival_io_surge"
                            )
                            return "2P_1D"
                    elif current == "2P_1D":
                        p_drained = (
                            prefill_queue_ms is None
                            or prefill_queue_ms <= 650.0
                        )
                        p_drained_strict = (
                            prefill_queue_ms is None
                            or prefill_queue_ms <= 350.0
                        )
                        if arr_ratio <= self.io_ratio_down and arr_obs >= 2.5 and p_drained:
                            self.last_trigger_source = "arrival_decode_shift"
                            return "1P_2D"
                        comp_prefill_active = (
                            info["requests"] >= self.min_requests
                            and info["effective_io_ratio"] >= self.io_ratio_crit
                        )
                        if (
                            decode_tpot_ms is not None
                            and decode_tpot_ms >= self.decode_tpot_high_ms
                            and arr_ratio < self.io_ratio_crit
                            and not comp_prefill_active
                            and p_drained_strict
                        ):
                            self.last_trigger_source = "arrival_tpot_guard"
                            return "1P_2D"

            if info["observation_seconds"] < self.min_observation_seconds:
                return current
            if info["requests"] < self.min_requests:
                return current
            if info["total_output_tokens"] < self.min_output_tokens:
                return current
            ratio = info["effective_io_ratio"]
            if current == "1P_2D":
                tpot_ok = decode_tpot_ms is None or decode_tpot_ms <= 26.5
                if ratio >= self.io_ratio_up and decode_waiting <= 4 and tpot_ok:
                    self.last_trigger_source = "completion_io_up"
                    return "2P_1D"
            elif current == "2P_1D":
                # Do not let the lagging completion window revert 2P_1D -> 1P_2D
                # while live arrivals or an active Prefill queue show a Prefill surge.
                arr_min_reqs = max(8, self.min_requests // 2)
                arr_prefill_active = (
                    self.arrival_trigger
                    and info["arrival_requests"] >= arr_min_reqs
                    and info["arrival_io_ratio"] >= self.io_ratio_crit
                )
                p_queue_active = (
                    prefill_queue_ms is not None
                    and prefill_queue_ms >= max(1500.0, self.prefill_queue_trigger_ms * 3.0)
                )
                if arr_prefill_active or p_queue_active:
                    return current
                if ratio <= self.io_ratio_down:
                    self.last_trigger_source = "completion_io_down"
                    return "1P_2D"
                if (
                    decode_tpot_ms is not None
                    and decode_tpot_ms >= self.decode_tpot_high_ms
                    and ratio < self.io_ratio_crit
                ):
                    self.last_trigger_source = "completion_tpot_guard"
                    return "1P_2D"
            return current

        if info["observation_seconds"] < self.min_observation_seconds:
            return current

        # Legacy share-based policy
        if info["first_turns"] < self.min_requests:
            return current
        if current == "1P_2D":
            if (info["long_input_token_share"] >= self.high_share
                    and decode_waiting <= 2):
                return "2P_1D"
        elif current == "2P_1D":
            if (info["long_input_token_share"] <= self.low_share
                    and decode_waiting >= self.short_decode_waiting_threshold):
                return "1P_2D"
        return current
