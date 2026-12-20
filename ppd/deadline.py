"""Deadline-aware (EDF / Min-Slack) scheduling helpers for Gateway and Proxy.

Implements TTFT Slack scheduling:
    Slack_i = D_i - T_elapsed,i - T_remaining,i
while respecting vLLM engine boundaries (Proxy/Gateway control admission order,
migration dispatch order, and path selection; TPOT protection is enforced via
node-level TPOT headroom rather than guessing unknown output lengths).
"""

from __future__ import annotations

import asyncio
import heapq
import itertools
import time


def default_ttft_deadline_ms(
    prompt_tokens: int,
    *,
    short_threshold_tokens: int = 512,
    short_slo_ms: float = 500.0,
    long_slo_ms: float = 3000.0,
) -> float:
    return float(short_slo_ms) if int(prompt_tokens) < int(short_threshold_tokens) else float(long_slo_ms)


def compute_slack_ms(
    deadline_ms: float,
    elapsed_ms: float,
    est_remaining_ms: float,
) -> float:
    return float(deadline_ms) - max(0.0, float(elapsed_ms)) - max(0.0, float(est_remaining_ms))


class EDFSlotPool:
    """Async concurrency slot pool supporting FIFO or Earliest-Deadline-First wakeup."""

    def __init__(self, limit: int, *, edf_enabled: bool = False):
        self.limit = max(1, int(limit))
        self.edf_enabled = bool(edf_enabled)
        self._in_use = 0
        self._seq = itertools.count()
        # Heap entries: (priority_key, seq, future)
        self._waiters: list[tuple[float, int, asyncio.Future]] = []
        self.edf_reorders = 0

    async def acquire(self, *, deadline_mono: float | None = None) -> None:
        if self._in_use < self.limit and not self._waiters:
            self._in_use += 1
            return
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        seq = next(self._seq)
        prio = float(deadline_mono) if (self.edf_enabled and deadline_mono is not None) else float(seq)
        if self.edf_enabled and self._waiters and prio < self._waiters[-1][0]:
            self.edf_reorders += 1
        heapq.heappush(self._waiters, (prio, seq, fut))
        try:
            await fut
        except BaseException:
            if not fut.done():
                fut.cancel()
            elif not fut.cancelled():
                # Slot was already handed to us right as we were cancelled -> release it.
                self.release()
            raise

    def release(self) -> None:
        while self._waiters:
            _, _, fut = heapq.heappop(self._waiters)
            if not fut.done():
                fut.set_result(True)
                return
        self._in_use = max(0, self._in_use - 1)


class PacedDispatchQueue:
    """Ordered async waiter queue for GPU2 migration Prefill dispatch (FIFO or EDF)."""

    def __init__(self):
        self._seq = itertools.count()
        self._waiters: list[tuple[float, int, asyncio.Future]] = []
        self.edf_reorders = 0

    def is_head(self, my_entry: tuple[float, int, asyncio.Future]) -> bool:
        self._prune_cancelled()
        return bool(self._waiters) and self._waiters[0][1] == my_entry[1]

    def _prune_cancelled(self) -> None:
        while self._waiters and self._waiters[0][2].cancelled():
            heapq.heappop(self._waiters)

    def enqueue(self, *, priority: float | None = None) -> tuple[float, int, asyncio.Future]:
        loop = asyncio.get_running_loop()
        seq = next(self._seq)
        prio = float(priority) if priority is not None else float(seq)
        if priority is not None and self._waiters and prio < self._waiters[-1][0]:
            self.edf_reorders += 1
        entry = (prio, seq, loop.create_future())
        heapq.heappush(self._waiters, entry)
        return entry

    def pop_head_if(self, my_entry: tuple[float, int, asyncio.Future]) -> None:
        self._prune_cancelled()
        if self._waiters and self._waiters[0][1] == my_entry[1]:
            heapq.heappop(self._waiters)
        else:
            # Remove anywhere in heap if cancelled/timed out
            self._waiters = [e for e in self._waiters if e[1] != my_entry[1]]
            heapq.heapify(self._waiters)

    def wake_head(self) -> None:
        self._prune_cancelled()
        if self._waiters:
            _, _, fut = self._waiters[0]
            if not fut.done():
                fut.set_result(True)

    def wake_all(self) -> None:
        for _, _, fut in self._waiters:
            if not fut.done():
                fut.set_result(True)
