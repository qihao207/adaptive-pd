"""In-process vLLM (0.13 & 0.35+) KV-block event index with ZMQ SUB/replay and safe unknown fallback.

Subscribes to each vLLM node's ZmqEventPublisher (PUB + optional ROUTER replay)
and tracks block-aligned prefix residency using chained token-ID digests.
On any sequence gap, replay failure, or disconnect, lookups return status="unknown"
so the router never acts on stale or fabricated cache hits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import logging
import struct
import threading
import time
from typing import Any, Iterable, Sequence

LOG = logging.getLogger("ppd.kv_index")

try:
    import msgspec
except ImportError:  # pragma: no cover
    msgspec = None

try:
    import zmq
except ImportError:  # pragma: no cover
    zmq = None


ROOT_DIGEST = b"\x00" * 32


def _chain_digest(parent_digest: bytes, block_tokens: Sequence[int]) -> bytes:
    hasher = hashlib.sha256()
    hasher.update(parent_digest)
    hasher.update(struct.pack(f">{len(block_tokens)}I", *(t & 0xFFFFFFFF for t in block_tokens)))
    return hasher.digest()


@dataclass(frozen=True)
class PrefixLookup:
    status: str  # "confirmed" or "unknown"
    matched_tokens: int
    cache_epoch: int
    reason: str = ""


@dataclass
class _NodeState:
    node_id: str
    block_size: int = 16
    healthy: bool = False
    degraded_reason: str = "not_initialized"
    cache_epoch: int = 0
    last_seq: int | None = None
    last_event_ts: float = 0.0
    events_applied: int = 0
    evictions_applied: int = 0
    gaps_detected: int = 0
    replay_failures: int = 0
    # block_hash -> (chain_digest, token_count)
    hash_to_chain: dict[Any, tuple[bytes, int]] = field(default_factory=dict)
    # chain_digest -> block_hash
    chain_to_hash: dict[bytes, Any] = field(default_factory=dict)


class KVBlockIndex:
    """Thread-safe multi-node KV block prefix index for vLLM 0.13 KV events."""

    def __init__(self, default_block_size: int = 16, stale_seconds: float = 60.0):
        self.default_block_size = default_block_size
        self.stale_seconds = stale_seconds
        self._lock = threading.Lock()
        self._nodes: dict[str, _NodeState] = {}
        self._stop_event = threading.Event()
        self._threads: list[threading.Thread] = []

    def register_node(self, node_id: str, *, block_size: int | None = None,
                      mark_healthy: bool = False) -> None:
        with self._lock:
            state = self._nodes.get(node_id)
            if state is None:
                state = _NodeState(
                    node_id=node_id,
                    block_size=block_size or self.default_block_size,
                    healthy=mark_healthy,
                    degraded_reason="" if mark_healthy else "awaiting_events",
                    last_event_ts=time.monotonic() if mark_healthy else 0.0,
                )
                self._nodes[node_id] = state
            elif mark_healthy:
                state.healthy = True
                state.degraded_reason = ""
                state.last_event_ts = time.monotonic()

    def mark_unhealthy(self, node_id: str, reason: str) -> None:
        with self._lock:
            state = self._nodes.setdefault(
                node_id, _NodeState(node_id=node_id, block_size=self.default_block_size))
            state.healthy = False
            state.degraded_reason = reason

    def reset_node(self, node_id: str, *, reason: str = "reset") -> None:
        with self._lock:
            state = self._nodes.setdefault(
                node_id, _NodeState(node_id=node_id, block_size=self.default_block_size))
            state.hash_to_chain.clear()
            state.chain_to_hash.clear()
            state.cache_epoch += 1
            state.last_seq = None
            state.healthy = False
            state.degraded_reason = reason

    def apply_batch(self, node_id: str, seq: int, events: Iterable[Any],
                    *, now: float | None = None) -> bool:
        """Apply a sequenced batch of vLLM KV events. Returns False on sequence gap."""
        ts = time.monotonic() if now is None else now
        with self._lock:
            state = self._nodes.setdefault(
                node_id, _NodeState(node_id=node_id, block_size=self.default_block_size))
            if state.last_seq is not None:
                if seq <= state.last_seq:
                    return True  # Duplicate or out-of-order already applied.
                if seq > state.last_seq + 1:
                    state.gaps_detected += 1
                    state.healthy = False
                    state.degraded_reason = f"seq_gap:{state.last_seq}->{seq}"
                    return False

            for event in events:
                self._apply_event_locked(state, event)
                state.events_applied += 1

            state.last_seq = seq
            state.last_event_ts = ts
            state.healthy = True
            state.degraded_reason = ""
            return True

    def _apply_event_locked(self, state: _NodeState, event: Any) -> None:
        # Support both msgspec/dataclass objects and decoded dict/list payloads.
        ev_type = type(event).__name__
        if isinstance(event, dict):
            ev_type = str(event.get("type", ""))
            getter = event.get
        else:
            getter = lambda k, d=None: getattr(event, k, d)

        if ev_type == "AllBlocksCleared":
            state.evictions_applied += len(state.chain_to_hash)
            state.hash_to_chain.clear()
            state.chain_to_hash.clear()
            state.cache_epoch += 1
            return

        if ev_type == "BlockRemoved":
            for bhash in getter("block_hashes", ()) or ():
                prev = state.hash_to_chain.pop(bhash, None)
                if prev is not None:
                    state.evictions_applied += 1
                    digest, _ = prev
                    if state.chain_to_hash.get(digest) == bhash:
                        state.chain_to_hash.pop(digest, None)
            return

        if ev_type == "BlockStored":
            block_hashes = list(getter("block_hashes", ()) or ())
            token_ids = list(getter("token_ids", ()) or ())
            block_size = int(getter("block_size", state.block_size) or state.block_size)
            state.block_size = block_size
            parent_hash = getter("parent_block_hash", None)

            if parent_hash is None:
                parent_digest = ROOT_DIGEST
                parent_tokens = 0
            elif parent_hash in state.hash_to_chain:
                parent_digest, parent_tokens = state.hash_to_chain[parent_hash]
            else:
                # Missing parent means our prefix chain is incomplete; degrade safely.
                state.healthy = False
                state.degraded_reason = "missing_parent_block"
                return

            if len(token_ids) < len(block_hashes) * block_size:
                return

            cur_digest = parent_digest
            cur_tokens = parent_tokens
            for idx, bhash in enumerate(block_hashes):
                chunk = token_ids[idx * block_size : (idx + 1) * block_size]
                cur_digest = _chain_digest(cur_digest, chunk)
                cur_tokens += block_size
                state.hash_to_chain[bhash] = (cur_digest, cur_tokens)
                state.chain_to_hash[cur_digest] = bhash

    def lookup_prefix(self, node_id: str, token_ids: Sequence[int],
                      *, now: float | None = None) -> PrefixLookup:
        """Return confirmed block-aligned prefix tokens resident on node_id, or status='unknown'."""
        ts = time.monotonic() if now is None else now
        with self._lock:
            state = self._nodes.get(node_id)
            if state is None:
                return PrefixLookup("unknown", 0, 0, "unregistered_node")
            if not state.healthy:
                return PrefixLookup("unknown", 0, state.cache_epoch, state.degraded_reason or "unhealthy")
            if self.stale_seconds > 0 and state.last_event_ts > 0 and (ts - state.last_event_ts) > self.stale_seconds:
                return PrefixLookup("unknown", 0, state.cache_epoch, "stale_events")

            bsize = state.block_size
            num_blocks = len(token_ids) // bsize
            cur_digest = ROOT_DIGEST
            matched_blocks = 0
            for idx in range(num_blocks):
                chunk = token_ids[idx * bsize : (idx + 1) * bsize]
                cur_digest = _chain_digest(cur_digest, chunk)
                if cur_digest in state.chain_to_hash:
                    matched_blocks += 1
                else:
                    break
            return PrefixLookup("confirmed", matched_blocks * bsize, state.cache_epoch, "ok")

    def node_eviction_state(self, node_id: str) -> tuple[int, int]:
        with self._lock:
            s = self._nodes.get(node_id)
            if s is None:
                return (0, 0)
            return (s.cache_epoch, s.evictions_applied)

    def snapshot(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {
                node_id: {
                    "healthy": s.healthy,
                    "degraded_reason": s.degraded_reason,
                    "cache_epoch": s.cache_epoch,
                    "last_seq": s.last_seq,
                    "resident_blocks": len(s.chain_to_hash),
                    "events_applied": s.events_applied,
                    "evictions_applied": s.evictions_applied,
                    "gaps_detected": s.gaps_detected,
                    "replay_failures": s.replay_failures,
                }
                for node_id, s in sorted(self._nodes.items())
            }

    def start_subscriber(self, node_id: str, pub_endpoint: str,
                         replay_endpoint: str | None = None,
                         topic: bytes = b"kv-events") -> None:
        """Start a background ZMQ SUB thread (+ optional ROUTER replay) for a vLLM node."""
        if zmq is None or msgspec is None:
            self.mark_unhealthy(node_id, "missing_zmq_or_msgspec")
            return
        self.register_node(node_id, mark_healthy=False)
        thread = threading.Thread(
            target=self._sub_loop,
            args=(node_id, pub_endpoint, replay_endpoint, topic),
            daemon=True,
            name=f"kv-sub-{node_id}",
        )
        self._threads.append(thread)
        thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        for thread in self._threads:
            thread.join(timeout=2.0)
        self._threads.clear()

    @staticmethod
    def _decode_batch(payload: bytes) -> list[Any]:
        try:
            from vllm.distributed.kv_events import KVEventBatch
            batch = msgspec.msgpack.decode(payload, type=KVEventBatch)
            return list(batch.events)
        except Exception:
            raw = msgspec.msgpack.decode(payload)
            if isinstance(raw, dict) and "events" in raw:
                return list(raw["events"])
            return []

    def _try_replay(self, ctx: Any, node_id: str, replay_endpoint: str,
                    start_seq: int) -> bool:
        dealer = ctx.socket(zmq.DEALER)
        dealer.setsockopt(zmq.RCVTIMEO, 1500)
        dealer.setsockopt(zmq.LINGER, 0)
        end_seq = (-1).to_bytes(8, "big", signed=True)
        try:
            dealer.connect(replay_endpoint)
            # vLLM ZmqEventPublisher ROUTER expects [empty_delim, start_seq_bytes]
            dealer.send_multipart((b"", struct.pack(">Q", start_seq)))
            applied = False
            while not self._stop_event.is_set():
                frames = dealer.recv_multipart()
                if not frames:
                    break
                # Strip leading empty delimiter frame if present (ROUTER->DEALER).
                if frames[0] == b"":
                    frames = frames[1:]
                # vLLM >=0.35 sends (topic, seq_bytes, payload); legacy 0.13 sends (seq_bytes, payload).
                if len(frames) >= 3 and len(frames[1]) == 8:
                    seq_bytes, payload = frames[1], frames[2]
                elif len(frames) >= 2 and len(frames[0]) == 8:
                    seq_bytes, payload = frames[0], frames[1]
                else:
                    break
                if seq_bytes == end_seq or not payload:
                    break
                seq = struct.unpack(">Q", seq_bytes)[0]
                events = self._decode_batch(payload)
                if not self.apply_batch(node_id, seq, events):
                    return False
                applied = True
            return applied
        except Exception as exc:
            LOG.warning("KV replay failed for %s: %s", node_id, exc)
            with self._lock:
                if node_id in self._nodes:
                    self._nodes[node_id].replay_failures += 1
            return False
        finally:
            dealer.close()

    def _sub_loop(self, node_id: str, pub_endpoint: str,
                  replay_endpoint: str | None, topic: bytes) -> None:
        ctx = zmq.Context.instance()
        sub = ctx.socket(zmq.SUB)
        sub.setsockopt(zmq.SUBSCRIBE, topic)
        sub.setsockopt(zmq.RCVTIMEO, 500)
        sub.setsockopt(zmq.LINGER, 0)
        try:
            sub.connect(pub_endpoint)
            while not self._stop_event.is_set():
                try:
                    frames = sub.recv_multipart()
                except zmq.Again:
                    continue
                if len(frames) < 3 or len(frames[1]) != 8:
                    continue
                seq = struct.unpack(">Q", frames[1])[0]
                events = self._decode_batch(frames[2])
                ok = self.apply_batch(node_id, seq, events)
                if not ok and replay_endpoint:
                    with self._lock:
                        last_seq = self._nodes[node_id].last_seq
                    if last_seq is not None:
                        self._try_replay(ctx, node_id, replay_endpoint, last_seq + 1)
        except Exception as exc:
            LOG.warning("KV subscriber stopped for %s: %s", node_id, exc)
            self.mark_unhealthy(node_id, f"subscriber_error:{type(exc).__name__}")
        finally:
            sub.close()

