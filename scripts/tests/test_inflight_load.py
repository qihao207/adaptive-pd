"""GPU-free checks for atomic 1P2D load reservations and affinity gates."""

import unittest

from ppd.inflight_load import InflightLoad


D1 = "127.0.0.1:8200"
D2 = "127.0.0.1:8201"


class InflightLoadTest(unittest.TestCase):
    def test_burst_sees_reservations_immediately(self):
        ledger = InflightLoad()
        first, reason, ticket1 = ledger.choose_and_reserve(
            [D1, D2], preferred=D1, owner=None,
            input_tokens=1024, output_tokens=128)
        second, _, ticket2 = ledger.choose_and_reserve(
            [D1, D2], preferred=D1, owner=None,
            input_tokens=1024, output_tokens=128)
        self.assertEqual((first, reason, second), (D1, "least_inflight", D2))
        ledger.release(ticket1)
        ledger.release(ticket2)
        self.assertEqual(ledger.snapshot(), {})

    def test_affinity_stays_until_both_thresholds_exceeded(self):
        ledger = InflightLoad(migration_ratio=2.0, migration_gap=4.0)
        filler = []
        for _ in range(2):
            _, _, ticket = ledger.choose_and_reserve(
                [D1], preferred=D1, owner=None,
                input_tokens=1024, output_tokens=1024)
            filler.append(ticket)
        chosen, reason, ticket = ledger.choose_and_reserve(
            [D1, D2], preferred=D1, owner=D1,
            input_tokens=100, output_tokens=128)
        self.assertEqual((chosen, reason), (D2, "overloaded_owner"))
        ledger.release(ticket)
        for item in filler:
            ledger.release(item)

    def test_small_gap_keeps_owner_and_release_is_idempotent(self):
        ledger = InflightLoad()
        _, _, ticket1 = ledger.choose_and_reserve(
            [D1], preferred=D1, owner=None,
            input_tokens=100, output_tokens=128)
        chosen, reason, ticket2 = ledger.choose_and_reserve(
            [D1, D2], preferred=D1, owner=D1,
            input_tokens=100, output_tokens=128)
        self.assertEqual((chosen, reason), (D1, "affinity"))
        ledger.release(ticket1)
        ledger.release(ticket1)
        ledger.release(ticket2)
        self.assertEqual(ledger.snapshot(), {})

    def test_gpu2_penalty_applies_to_inflight_work(self):
        ledger = InflightLoad(gpu2_weight=2.0)
        tickets = []
        for addr in (D1, D2):
            _, _, ticket = ledger.choose_and_reserve(
                [addr], preferred=addr, owner=None,
                input_tokens=1024, output_tokens=1024)
            tickets.append(ticket)
        self.assertEqual(ledger.snapshot()[D2]["score"],
                         ledger.snapshot()[D1]["score"] * 2)
        chosen, _, ticket = ledger.choose_and_reserve(
            [D1, D2], preferred=D2, owner=None,
            input_tokens=100, output_tokens=128)
        self.assertEqual(chosen, D1)
        for item in (*tickets, ticket):
            ledger.release(item)


    def test_reserve_fixed_accounts_short_requests_for_long_routing(self):
        ledger = InflightLoad()
        short_t1 = ledger.reserve_fixed(D1, input_tokens=200, output_tokens=128)
        short_t2 = ledger.reserve_fixed(D1, input_tokens=200, output_tokens=128)
        chosen, reason, long_t = ledger.choose_and_reserve(
            [D1, D2], preferred=D1, owner=None,
            input_tokens=2048, output_tokens=128)
        self.assertEqual((chosen, reason), (D2, "least_inflight"))
        for item in (short_t1, short_t2, long_t):
            ledger.release(item)
        self.assertEqual(ledger.snapshot(), {})


    def test_dynamic_tpot_ewma_penalizes_slower_node(self):
        ledger = InflightLoad()
        for _ in range(4):
            ledger.observe_tpot(D1, 16.0)
            ledger.observe_tpot(D2, 24.0)
        t1 = ledger.reserve_fixed(D1, input_tokens=1024, output_tokens=128)
        t2 = ledger.reserve_fixed(D2, input_tokens=1024, output_tokens=128)
        chosen, reason, t3 = ledger.choose_and_reserve(
            [D1, D2], preferred=D2, owner=None,
            input_tokens=2048, output_tokens=128)
        self.assertEqual((chosen, reason), (D1, "least_inflight"))
        summary = ledger.tpot_summary()
        self.assertGreater(summary[D2]["effective_weight"], 1.4)
        for item in (t1, t2, t3):
            ledger.release(item)

    def test_short_first_local_respects_headroom_ceiling(self):
        ledger = InflightLoad()
        chosen, use_local, reason, t1 = ledger.choose_short_first_local(
            [D1, D2], preferred=D1, input_tokens=64, output_tokens=128, max_d_score=5.0)
        self.assertEqual((chosen, use_local, reason), (D1, True, "short_first_local"))
        fillers = [ledger.reserve_fixed(D1, input_tokens=2048, output_tokens=128),
                   ledger.reserve_fixed(D1, input_tokens=2048, output_tokens=128),
                   ledger.reserve_fixed(D2, input_tokens=2048, output_tokens=128),
                   ledger.reserve_fixed(D2, input_tokens=2048, output_tokens=128)]
        _, use_local2, reason2, t2 = ledger.choose_short_first_local(
            [D1, D2], preferred=D1, input_tokens=64, output_tokens=128, max_d_score=5.0)
        self.assertEqual((use_local2, reason2), (False, "short_first_fallback_pd"))
        for item in (t1, t2, *fillers):
            ledger.release(item)


    def test_short_first_local_uses_tpot_headroom_and_req_cap(self):
        ledger = InflightLoad()
        for _ in range(4):
            ledger.observe_tpot(D1, 18.0)
            ledger.observe_tpot(D2, 42.0)
        # Even with 4 long requests on D1, healthy TPOT (18ms <= 37.5ms) allows local offload.
        long_tickets = [ledger.reserve_fixed(D1, input_tokens=4096, output_tokens=128) for _ in range(4)]
        chosen, use_local, reason, t1 = ledger.choose_short_first_local(
            [D1, D2], preferred=D2, input_tokens=64, output_tokens=128,
            max_active_requests=16, max_tpot_ms=37.5)
        self.assertEqual((chosen, use_local, reason), (D1, True, "short_first_local"))
        # If D1 also exceeds TPOT ceiling, fall back to P->D.
        for _ in range(10):
            ledger.observe_tpot(D1, 45.0)
        _, use_local2, reason2, t2 = ledger.choose_short_first_local(
            [D1, D2], preferred=D1, input_tokens=64, output_tokens=128,
            max_active_requests=16, max_tpot_ms=37.5)
        self.assertEqual((use_local2, reason2), (False, "short_first_fallback_pd"))
        for item in (*long_tickets, t1, t2):
            ledger.release(item)


    def test_filter_by_precision_high_low_and_elastic_downgrade(self):
        router = InflightLoad(tpot_min_samples=2)
        cands = ["127.0.0.1:8200", "127.0.0.1:8201"]
        dtypes = {"127.0.0.1:8200": "bf16", "127.0.0.1:8201": "fp8"}

        # 1. Explicit high precision always locks to BF16
        f, reason = router.filter_by_precision(cands, node_kv_dtypes=dtypes, precision="high")
        self.assertEqual(f, ["127.0.0.1:8200"])
        self.assertEqual(reason, "precision_high_bf16")

        # 2. Explicit low precision routes to FP8
        f, reason = router.filter_by_precision(cands, node_kv_dtypes=dtypes, precision="low")
        self.assertEqual(f, ["127.0.0.1:8201"])
        self.assertEqual(reason, "precision_low_fp8")

        # 3. Auto with healthy BF16 stays on BF16 (zero accuracy loss)
        f, reason = router.filter_by_precision(
            cands, node_kv_dtypes=dtypes, precision="auto",
            bf16_soft_max_reqs=2, bf16_soft_max_tpot_ms=22.0,
        )
        self.assertEqual(f, ["127.0.0.1:8200"])
        self.assertEqual(reason, "precision_auto_bf16")

        # 4. Auto downgrades to FP8 when BF16 hits soft request cap
        t1 = router.reserve_fixed("127.0.0.1:8200", input_tokens=512, output_tokens=128)
        t2 = router.reserve_fixed("127.0.0.1:8200", input_tokens=512, output_tokens=128)
        f, reason = router.filter_by_precision(
            cands, node_kv_dtypes=dtypes, precision="auto",
            bf16_soft_max_reqs=2, bf16_soft_max_tpot_ms=22.0,
        )
        self.assertEqual(f, ["127.0.0.1:8201"])
        self.assertEqual(reason, "precision_auto_downgrade_fp8")

        # 5. Even under BF16 pressure, explicit high precision STILL locks to BF16
        f, reason = router.filter_by_precision(
            cands, node_kv_dtypes=dtypes, precision="high",
            bf16_soft_max_reqs=2, bf16_soft_max_tpot_ms=22.0,
        )
        self.assertEqual(f, ["127.0.0.1:8200"])
        self.assertEqual(reason, "precision_high_bf16")

        # 6. Turn 2+ with owner preserves prefix affinity
        f, reason = router.filter_by_precision(
            cands, node_kv_dtypes=dtypes, precision="auto",
            owner="127.0.0.1:8200", bf16_soft_max_reqs=2,
        )
        self.assertEqual(f, cands)
        self.assertEqual(reason, "precision_auto_affinity")

        router.release(t1)
        router.release(t2)

        # 7. Auto downgrades to FP8 when BF16 TPOT exceeds threshold
        router.observe_tpot("127.0.0.1:8200", 25.0)
        router.observe_tpot("127.0.0.1:8200", 26.0)
        f, reason = router.filter_by_precision(
            cands, node_kv_dtypes=dtypes, precision="auto",
            bf16_soft_max_reqs=8, bf16_soft_max_tpot_ms=22.0,
        )
        self.assertEqual(f, ["127.0.0.1:8201"])
        self.assertEqual(reason, "precision_auto_downgrade_fp8")

if __name__ == "__main__":
    unittest.main()
