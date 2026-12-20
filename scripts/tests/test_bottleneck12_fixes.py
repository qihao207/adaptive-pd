import unittest

from ppd.inflight_load import InflightLoad
from ppd.path_cost import KVCachePathCostRouter


class TestBottleneck1ShortLocalRelaxation(unittest.TestCase):
    def test_2p1d_short_turn2_cold_miss_runs_locally_when_d1_healthy(self):
        """Short Turn 2 re-bound to D1 after 1P_2D->2P_1D switch (delta_d=620 > 256)
        must run locally on healthy D1 (TPOT=16.5ms < 24ms) instead of queuing on P."""
        router = KVCachePathCostRouter(
            max_local_delta_tokens=256,
            short_local_max_delta_tokens=768,
            short_local_tpot_guard_ms=24.0,
        )
        # Simulate P0 busy with a long prefill (~250ms queue)
        router.reserve_prefill("127.0.0.1:8100", 4000)

        dec = router.decide(
            conv_hash="short-conv-t2",
            input_tokens=620,
            decode_addr="127.0.0.1:8200",
            prefill_candidates=["127.0.0.1:8100"],
            decode_active_reqs=4,
            decode_tpot_ewma_ms=16.5,
            ttft_deadline_ms=500.0,
            is_short_request=True,
        )
        self.assertTrue(dec.use_local)
        self.assertEqual(dec.reason, "path_cost_local_short_relaxed")
        self.assertLess(dec.t_local_ms, 100.0)

    def test_short_relaxation_respects_24ms_tpot_guard(self):
        """If D1 TPOT >= 24.0ms, short relaxation must NOT run 620 tokens locally."""
        router = KVCachePathCostRouter(
            max_local_delta_tokens=256,
            short_local_max_delta_tokens=768,
            short_local_tpot_guard_ms=24.0,
        )
        router.reserve_prefill("127.0.0.1:8100", 4000)

        dec = router.decide(
            conv_hash="short-conv-hot-d1",
            input_tokens=620,
            decode_addr="127.0.0.1:8200",
            prefill_candidates=["127.0.0.1:8100"],
            decode_active_reqs=12,
            decode_tpot_ewma_ms=24.5,
            ttft_deadline_ms=500.0,
            deadline_aware=False,
            is_short_request=True,
        )
        self.assertFalse(dec.use_local)
        self.assertEqual(dec.reason, "path_cost_remote_local_blocked_delta_cap")

    def test_long_request_never_relaxed_above_cap(self):
        """Long requests (>768 tokens) must remain blocked by delta_cap in 2P_1D."""
        router = KVCachePathCostRouter(
            max_local_delta_tokens=256,
            short_local_max_delta_tokens=768,
            short_local_tpot_guard_ms=24.0,
        )
        router.reserve_prefill("127.0.0.1:8100", 6000)

        dec = router.decide(
            conv_hash="long-doc-1",
            input_tokens=2400,
            decode_addr="127.0.0.1:8200",
            prefill_candidates=["127.0.0.1:8100"],
            decode_active_reqs=2,
            decode_tpot_ewma_ms=15.0,
            ttft_deadline_ms=3000.0,
            is_short_request=False,
        )
        self.assertFalse(dec.use_local)
        self.assertEqual(dec.reason, "path_cost_remote_local_blocked_delta_cap")

    def test_deadline_rescue_handles_delta_between_512_and_768(self):
        """Even when D1 TPOT is 25.5ms (>24ms guard, <29ms hard), deadline_aware
        rescues a 680-token short Turn 2 if remote slack < 120ms."""
        router = KVCachePathCostRouter(
            max_local_delta_tokens=256,
            short_local_max_delta_tokens=768,
            short_local_tpot_guard_ms=24.0,
        )
        # Queue P0 heavily (~500ms queue) so remote slack < 0
        router.reserve_prefill("127.0.0.1:8100", 8000)

        dec = router.decide(
            conv_hash="short-conv-dl",
            input_tokens=680,
            decode_addr="127.0.0.1:8200",
            prefill_candidates=["127.0.0.1:8100"],
            decode_active_reqs=8,
            decode_tpot_ewma_ms=25.5,
            ttft_deadline_ms=500.0,
            deadline_aware=True,
            is_short_request=True,
        )
        self.assertTrue(dec.use_local)
        self.assertEqual(dec.reason, "deadline_short_local_rescue")


class TestBottleneck2SlowDecodeDeweighting(unittest.TestCase):
    def test_balanced_when_both_nodes_healthy(self):
        """When D1 and GPU2 have similar TPOT, penalties stay 1.0 and preferred is preserved."""
        load = InflightLoad(tpot_min_samples=3)
        d1, g2 = "127.0.0.1:8200", "127.0.0.1:8201"
        for _ in range(5):
            load.observe_tpot(d1, 16.0)
            load.observe_tpot(g2, 16.8)

        pens = load.slow_node_penalties([d1, g2])
        self.assertEqual(pens[d1], 1.0)
        self.assertEqual(pens[g2], 1.0)

        chosen, _, deweighted = load.choose_tpot_weighted_decode([d1, g2], preferred=g2)
        self.assertEqual(chosen, g2)
        self.assertFalse(deweighted)

    def test_deweights_contended_gpu2_to_approx_70_30(self):
        """When GPU2 TPOT is significantly slower (20.5ms vs D1 16.0ms),
        new Decode admissions shift smoothly to ~70:30 in favor of D1."""
        load = InflightLoad(tpot_min_samples=3)
        d1, g2 = "127.0.0.1:8200", "127.0.0.1:8201"
        for _ in range(6):
            load.observe_tpot(d1, 16.0)
            load.observe_tpot(g2, 20.5)

        pens = load.slow_node_penalties([d1, g2])
        self.assertEqual(pens[d1], 1.0)
        self.assertGreater(pens[g2], 2.0)
        self.assertLessEqual(pens[g2], 3.0)

        # Simulate 40 concurrent new conversations with alternating 50:50 hash preferences
        counts = {d1: 0, g2: 0}
        tickets = []
        for i in range(40):
            pref = d1 if i % 2 == 0 else g2
            chosen, _, _ = load.choose_tpot_weighted_decode([d1, g2], preferred=pref)
            counts[chosen] += 1
            tickets.append(load.reserve_fixed(chosen, input_tokens=128, output_tokens=256))
        for t in tickets:
            load.release(t)

        d1_share = counts[d1] / 40.0
        self.assertGreaterEqual(d1_share, 0.65)
        self.assertLessEqual(d1_share, 0.78)

    def test_fast_node_protection_cap_when_d1_near_slo(self):
        """When D1 itself nears 30ms (>=26.5ms), slow-node penalty is capped at 1.25."""
        load = InflightLoad(tpot_min_samples=3)
        d1, g2 = "127.0.0.1:8200", "127.0.0.1:8201"
        for _ in range(5):
            load.observe_tpot(d1, 27.0)
            load.observe_tpot(g2, 34.0)

        pens = load.slow_node_penalties([d1, g2])
        self.assertEqual(pens[d1], 1.0)
        self.assertLessEqual(pens[g2], 1.25)

    def test_cold_start_does_not_deweight_prematurely(self):
        """With fewer than tpot_min_samples observations, penalties remain 1.0."""
        load = InflightLoad(tpot_min_samples=3)
        d1, g2 = "127.0.0.1:8200", "127.0.0.1:8201"
        load.observe_tpot(d1, 15.0)
        load.observe_tpot(g2, 29.0)
        pens = load.slow_node_penalties([d1, g2])
        self.assertEqual(pens, {d1: 1.0, g2: 1.0})


if __name__ == "__main__":
    unittest.main()

