import unittest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ppd"))

from path_cost import KVCachePathCostRouter


class _FakeClock:
    def __init__(self, t: float = 100.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


class TestKVCachePathCostRouter(unittest.TestCase):
    def test_turn1_cold_short_local_vs_cold_long_remote(self):
        router = KVCachePathCostRouter()
        d_short = router.decide(
            conv_hash="c-short",
            input_tokens=64,
            decode_addr="127.0.0.1:8200",
            prefill_candidates=["127.0.0.1:8100", "127.0.0.1:8101"],
            decode_kv_dtype="fp8",
            prefill_kv_dtype="fp8",
            decode_active_reqs=10,
            decode_tpot_ewma_ms=16.0,
        )
        self.assertTrue(d_short.use_local)
        self.assertEqual(d_short.h_d, 0)
        self.assertEqual(d_short.delta_d, 64)

        d_long = router.decide(
            conv_hash="c-long",
            input_tokens=2500,
            decode_addr="127.0.0.1:8200",
            prefill_candidates=["127.0.0.1:8100", "127.0.0.1:8101"],
            decode_kv_dtype="fp8",
            prefill_kv_dtype="fp8",
            decode_active_reqs=10,
            decode_tpot_ewma_ms=16.0,
        )
        self.assertFalse(d_long.use_local)
        self.assertIn(d_long.chosen_prefill, ("127.0.0.1:8100", "127.0.0.1:8101"))

    def test_multiturn_high_hd_beats_static_length_threshold(self):
        router = KVCachePathCostRouter()
        router.record_completion(
            "c-multi",
            decode_addr="127.0.0.1:8200",
            prefill_addr="127.0.0.1:8100",
            input_tokens=1072,
            output_tokens=128,
            used_local=False,
        )
        d_t3 = router.decide(
            conv_hash="c-multi",
            input_tokens=1280,
            decode_addr="127.0.0.1:8200",
            prefill_candidates=["127.0.0.1:8100", "127.0.0.1:8101"],
            decode_kv_dtype="fp8",
            prefill_kv_dtype="fp8",
            decode_active_reqs=30,
            decode_tpot_ewma_ms=20.0,
        )
        self.assertTrue(d_t3.use_local)
        self.assertEqual(d_t3.h_d, 1200)
        self.assertEqual(d_t3.delta_d, 80)

    def test_fp8_kv_transfer_cost_is_lower_than_bf16(self):
        router = KVCachePathCostRouter(pcie_bw_gb_s=24.0, kv_base_ms=8.0, tbq_ms_per_1k=1.2)
        t_fp8_homo = router.estimate_kv_transfer_ms(4096, decode_kv_dtype="fp8", prefill_kv_dtype="fp8")
        t_fp8_tbq = router.estimate_kv_transfer_ms(4096, decode_kv_dtype="fp8", prefill_kv_dtype="bf16")
        t_bf16 = router.estimate_kv_transfer_ms(4096, decode_kv_dtype="bf16", prefill_kv_dtype="bf16")
        self.assertLess(t_fp8_homo, t_fp8_tbq)
        self.assertLess(t_fp8_tbq, t_bf16)

    def test_tpot_guard_blocks_large_local_delta_under_high_decode_load(self):
        router = KVCachePathCostRouter(local_tpot_guard_ms=24.5, tiny_tpot_guard_ms=26.5)
        router.record_completion(
            "c-long-t2",
            decode_addr="127.0.0.1:8200",
            prefill_addr="127.0.0.1:8100",
            input_tokens=2400,
            output_tokens=128,
            used_local=False,
        )
        tk = router.reserve_prefill("127.0.0.1:8100", 8000)
        try:
            d_heavy = router.decide(
                conv_hash="c-long-t2",
                input_tokens=3728,
                decode_addr="127.0.0.1:8200",
                prefill_candidates=["127.0.0.1:8100"],
                decode_kv_dtype="fp8",
                prefill_kv_dtype="fp8",
                decode_active_reqs=70,
                decode_tpot_ewma_ms=25.5,
            )
            self.assertFalse(d_heavy.use_local)

            d_light = router.decide(
                conv_hash="c-long-t2",
                input_tokens=3728,
                decode_addr="127.0.0.1:8200",
                prefill_candidates=["127.0.0.1:8100"],
                decode_kv_dtype="fp8",
                prefill_kv_dtype="fp8",
                decode_active_reqs=6,
                decode_tpot_ewma_ms=15.0,
            )
            self.assertTrue(d_light.use_local)
            self.assertEqual(d_light.reason, "path_cost_local_cache")
        finally:
            router.release_prefill(tk)

    def test_dual_prefill_reroutes_around_congested_or_slow_p(self):
        router = KVCachePathCostRouter()
        tk = router.reserve_prefill("127.0.0.1:8100", 10_000)
        try:
            d = router.decide(
                conv_hash="c-new-long",
                input_tokens=2400,
                decode_addr="127.0.0.1:8200",
                prefill_candidates=["127.0.0.1:8100", "127.0.0.1:8101"],
                preferred_prefill="127.0.0.1:8100",
                decode_kv_dtype="fp8",
                prefill_kv_dtype="fp8",
                decode_active_reqs=40,
                decode_tpot_ewma_ms=20.0,
            )
            self.assertFalse(d.use_local)
            self.assertEqual(d.chosen_prefill, "127.0.0.1:8101")
        finally:
            router.release_prefill(tk)

        for _ in range(4):
            t1 = router.reserve_prefill("127.0.0.1:8101", 2000)
            router.release_prefill(t1, elapsed_ms=420.0)
            t0 = router.reserve_prefill("127.0.0.1:8100", 2000)
            router.release_prefill(t0, elapsed_ms=110.0)

        d2 = router.decide(
            conv_hash="c-new-long-2",
            input_tokens=2400,
            decode_addr="127.0.0.1:8200",
            prefill_candidates=["127.0.0.1:8100", "127.0.0.1:8101"],
            preferred_prefill="127.0.0.1:8101",
            decode_kv_dtype="fp8",
            prefill_kv_dtype="fp8",
            decode_active_reqs=40,
            decode_tpot_ewma_ms=20.0,
        )
        self.assertEqual(d2.chosen_prefill, "127.0.0.1:8100")

    def test_concurrent_burst_does_not_double_count_queue_as_slowdown(self):
        clk = _FakeClock(100.0)
        router = KVCachePathCostRouter(
            prefill_rate_tok_s=15_600.0, busy_window_sec=0.5, clock=clk
        )
        # 4 overlapping bursts of 4x2400 tokens each, processed at true 16,000 tok/s
        # (each burst takes 0.6s total; 4th request experiences 600ms wall latency!)
        for _ in range(4):
            tks = [router.reserve_prefill("127.0.0.1:8100", 2400) for _ in range(4)]
            for idx, tk in enumerate(tks, 1):
                clk.advance(0.15)
                router.release_prefill(tk, elapsed_ms=idx * 150.0)

        # True service rate must remain ~16,000 tok/s (NOT collapsed to ~4,000 tok/s!)
        rate = router._prefill_rate("127.0.0.1:8100")
        self.assertGreater(rate, 14_500.0)
        self.assertLess(rate, 17_500.0)

        # Now simulate genuinely slowed GPU2 P1 (8,000 tok/s over busy windows)
        for _ in range(4):
            tks = [router.reserve_prefill("127.0.0.1:8101", 2400) for _ in range(4)]
            for idx, tk in enumerate(tks, 1):
                clk.advance(0.30)
                router.release_prefill(tk, elapsed_ms=idx * 300.0)

        rate_p1 = router._prefill_rate("127.0.0.1:8101")
        self.assertGreater(rate_p1, 7_000.0)
        self.assertLess(rate_p1, 9_000.0)

    def test_tiny_short_request_soft_guard_avoids_congested_p(self):
        router = KVCachePathCostRouter(
            tiny_local_delta_tokens=256,
            tiny_tpot_guard_ms=26.5,
            tiny_tpot_hard_ms=29.5,
            tiny_soft_penalty_max_ms=220.0,
        )
        # Warm TPOT (27.6ms): when P0 is IDLE, tiny request gladly offloads to P0
        d_idle_p = router.decide(
            conv_hash="c-tiny-1",
            input_tokens=140,
            decode_addr="127.0.0.1:8200",
            prefill_candidates=["127.0.0.1:8100"],
            decode_kv_dtype="fp8",
            prefill_kv_dtype="fp8",
            decode_active_reqs=50,
            decode_tpot_ewma_ms=27.6,
        )
        self.assertFalse(d_idle_p.use_local)
        self.assertEqual(d_idle_p.reason, "path_cost_remote_tiny_soft_offload")

        # Warm TPOT (27.6ms): when P0 is CONGESTED (~600ms queue), tiny request STAYS LOCAL
        # instead of queueing 600ms and breaking the 500ms Short TTFT SLO!
        tk = router.reserve_prefill("127.0.0.1:8100", 9600)
        try:
            d_busy_p = router.decide(
                conv_hash="c-tiny-2",
                input_tokens=140,
                decode_addr="127.0.0.1:8200",
                prefill_candidates=["127.0.0.1:8100"],
                decode_kv_dtype="fp8",
                prefill_kv_dtype="fp8",
                decode_active_reqs=50,
                decode_tpot_ewma_ms=27.6,
            )
            self.assertTrue(d_busy_p.use_local)
            self.assertEqual(d_busy_p.reason, "path_cost_local_tiny_soft")

            # Emergency hard cliff (29.8ms > 29.5ms) still blocks local prefill
            d_hard = router.decide(
                conv_hash="c-tiny-3",
                input_tokens=140,
                decode_addr="127.0.0.1:8200",
                prefill_candidates=["127.0.0.1:8100"],
                decode_kv_dtype="fp8",
                prefill_kv_dtype="fp8",
                decode_active_reqs=50,
                decode_tpot_ewma_ms=29.8,
            )
            self.assertFalse(d_hard.use_local)
            self.assertEqual(d_hard.reason, "path_cost_remote_local_blocked_tiny_tpot_hard")
        finally:
            router.release_prefill(tk)

    def test_prefix_affinity_hysteresis_avoids_ping_pong(self):
        router = KVCachePathCostRouter(
            prefill_rate_tok_s=15_600.0,
            reroute_hysteresis_ms=25.0,
        )
        router.record_completion(
            "c-aff",
            decode_addr="127.0.0.1:8200",
            prefill_addr="127.0.0.1:8100",
            input_tokens=2400,
            output_tokens=128,
            used_local=False,
        )
        # Turn 2 adds 1200 tokens (L=3728): P0 has H_P=2400 (delta=1328), P1 has H_P=0 (delta=3728).
        # Even if P0 has a small 2500-token queue (160ms vs 154ms advantage), hysteresis keeps it on P0!
        tk_small = router.reserve_prefill("127.0.0.1:8100", 2500)
        try:
            d_stay = router.decide(
                conv_hash="c-aff",
                input_tokens=3728,
                decode_addr="127.0.0.1:8200",
                prefill_candidates=["127.0.0.1:8100", "127.0.0.1:8101"],
                preferred_prefill="127.0.0.1:8100",
                decode_kv_dtype="fp8",
                prefill_kv_dtype="fp8",
                decode_active_reqs=40,
                decode_tpot_ewma_ms=25.5,
            )
            self.assertEqual(d_stay.chosen_prefill, "127.0.0.1:8100")
        finally:
            router.release_prefill(tk_small)

        # If P0 has a huge 8000-token queue (~512ms), it still reroutes cleanly to P1.
        tk_big = router.reserve_prefill("127.0.0.1:8100", 8000)
        try:
            d_move = router.decide(
                conv_hash="c-aff",
                input_tokens=3728,
                decode_addr="127.0.0.1:8200",
                prefill_candidates=["127.0.0.1:8100", "127.0.0.1:8101"],
                preferred_prefill="127.0.0.1:8100",
                decode_kv_dtype="fp8",
                prefill_kv_dtype="fp8",
                decode_active_reqs=40,
                decode_tpot_ewma_ms=25.5,
            )
            self.assertEqual(d_move.chosen_prefill, "127.0.0.1:8101")
        finally:
            router.release_prefill(tk_big)

    def test_kv_block_index_detects_eviction_and_falls_back_when_unknown(self):
        from kv_index import KVBlockIndex

        idx = KVBlockIndex(default_block_size=16, stale_seconds=60.0)
        router = KVCachePathCostRouter(kv_index=idx)

        toks = list(range(1, 513))  # 512 tokens = 32 blocks of 16
        # Record TTL session cache on D0 = 192 tokens
        router.record_completion(
            "c-evict",
            decode_addr="127.0.0.1:8200",
            prefill_addr="127.0.0.1:8100",
            input_tokens=320,
            output_tokens=64,
            used_local=False,
        )
        # Before KV index is healthy ('unknown'), router safely falls back to TTL (192)
        h_fallback = router.estimate_cached_prefix(
            "c-evict", "127.0.0.1:8200", 512, token_ids=toks
        )
        self.assertEqual(h_fallback, 384)

        # Now vLLM emits BlockStored for first 12 blocks (192 tokens)
        idx.apply_batch(
            "127.0.0.1:8200",
            seq=1,
            events=[{
                "type": "BlockStored",
                "block_hashes": list(range(100, 124)),
                "parent_block_hash": None,
                "token_ids": toks[:384],
                "block_size": 16,
            }],
        )
        h_confirmed = router.estimate_cached_prefix(
            "c-evict", "127.0.0.1:8200", 512, token_ids=toks
        )
        self.assertEqual(h_confirmed, 384)

        # Now LRU evicts blocks 4..11 (hashes 104..111) -> only 64 tokens truly remain!
        idx.apply_batch(
            "127.0.0.1:8200",
            seq=2,
            events=[{"type": "BlockRemoved", "block_hashes": list(range(104, 124))}],
        )
        h_after_evict = router.estimate_cached_prefix(
            "c-evict", "127.0.0.1:8200", 512, token_ids=toks
        )
        self.assertEqual(h_after_evict, 64)
        snap = router.snapshot()
        self.assertGreaterEqual(snap["kv_index_evictions_caught"], 1)
        self.assertEqual(idx.snapshot()["127.0.0.1:8200"]["evictions_applied"], 20)


if __name__ == "__main__":
    unittest.main()

