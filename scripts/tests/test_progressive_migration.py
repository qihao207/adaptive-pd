import unittest

from ppd.migration import ProgressiveRoleMigrator
from ppd.path_cost import KVCachePathCostRouter


class ProgressiveMigrationTests(unittest.TestCase):
    def test_cap_and_breathing_gap_ramp_and_completion(self):
        now = [100.0]
        mig = ProgressiveRoleMigrator(clock=lambda: now[0])
        snap = mig.start("1P_2D", "2P_1D", gpu2_addr="127.0.0.1:8201", legacy_decode=24)
        self.assertTrue(snap["active"])
        self.assertEqual(snap["stage"], "migrating_1p2d_to_2p1d")
        self.assertEqual(snap["last_max_p_inflight"], 1)

        # Idle GPU2 admits first Prefill immediately (work-conserving).
        d1 = mig.evaluate_prefill_gate(legacy_decode=24, gpu2_prefill_inflight=0, gpu2_tpot_ms=22.0)
        self.assertTrue(d1.allow_gpu2)
        mig.consume_gpu2_prefill()

        # Concurrent 2nd Prefill is blocked while cap=1.
        d2 = mig.evaluate_prefill_gate(legacy_decode=24, gpu2_prefill_inflight=1, gpu2_tpot_ms=22.0)
        self.assertFalse(d2.allow_gpu2)
        self.assertIn("cap", d2.reason)

        # Prefill finishes -> starts 80ms breathing gap for legacy Decode steps.
        now[0] += 0.25
        mig.notify_gpu2_prefill_done("127.0.0.1:8201")
        now[0] += 0.03  # 30ms < 80ms
        d3 = mig.evaluate_prefill_gate(legacy_decode=20, gpu2_prefill_inflight=0, gpu2_tpot_ms=22.0)
        self.assertFalse(d3.allow_gpu2)
        self.assertIn("gap", d3.reason)

        # After 90ms (> 80ms), GPU2 admits next Prefill cleanly.
        now[0] += 0.06  # total 90ms
        d4 = mig.evaluate_prefill_gate(legacy_decode=20, gpu2_prefill_inflight=0, gpu2_tpot_ms=22.0)
        self.assertTrue(d4.allow_gpu2)
        mig.consume_gpu2_prefill()

        # Below 8 legacy Decode reqs -> cap ramps to 2 and gap drops to 0.
        d5 = mig.evaluate_prefill_gate(legacy_decode=5, gpu2_prefill_inflight=1, gpu2_tpot_ms=22.0)
        self.assertTrue(d5.allow_gpu2)
        self.assertEqual(d5.max_gpu2_prefill_inflight, 2)

        # Drained -> automatic completion.
        now[0] += 2.0
        d_done = mig.evaluate_prefill_gate(legacy_decode=0, gpu2_prefill_inflight=0, gpu2_tpot_ms=20.0)
        self.assertTrue(d_done.allow_gpu2)
        self.assertEqual(d_done.stage, "steady")
        self.assertFalse(mig.is_active())
        self.assertEqual(mig.snapshot()["completed_migrations"][-1]["reason"], "legacy_decode_drained")

    def test_tpot_feedback_widens_gap_and_tightens_cap(self):
        now = [10.0]
        mig = ProgressiveRoleMigrator(tpot_soft_ms=27.5, tpot_hard_ms=30.0, clock=lambda: now[0])
        mig.start("1P_2D", "2P_1D", gpu2_addr="127.0.0.1:8201", legacy_decode=5)
        mig.notify_gpu2_prefill_done("127.0.0.1:8201")

        # Hard TPOT brake (>30ms) forces cap=1 and 180ms Decode breathing gap.
        now[0] += 0.10  # 100ms < 180ms
        dec_hard = mig.evaluate_prefill_gate(legacy_decode=5, gpu2_prefill_inflight=0, gpu2_tpot_ms=30.5)
        self.assertFalse(dec_hard.allow_gpu2)
        self.assertEqual(dec_hard.max_gpu2_prefill_inflight, 1)
        self.assertGreaterEqual(dec_hard.breathing_gap_ms, 180.0)

        # Once 200ms passes, GPU2 still resumes work-conserving single Prefill.
        now[0] += 0.10
        dec_res = mig.evaluate_prefill_gate(legacy_decode=5, gpu2_prefill_inflight=0, gpu2_tpot_ms=30.5)
        self.assertTrue(dec_res.allow_gpu2)

    def test_max_duration_timeout(self):
        now = [0.0]
        mig = ProgressiveRoleMigrator(max_duration_s=10.0, clock=lambda: now[0])
        mig.start("1P_2D", "2P_1D", gpu2_addr="127.0.0.1:8201", legacy_decode=5)
        now[0] = 10.5
        dec = mig.evaluate_prefill_gate(legacy_decode=2, gpu2_prefill_inflight=0, gpu2_tpot_ms=22.0)
        self.assertTrue(dec.allow_gpu2)
        self.assertFalse(mig.is_active())

    def test_reverse_migration_steers_decode_until_prefill_drains(self):
        now = [50.0]
        mig = ProgressiveRoleMigrator(reverse_max_duration_s=3.0, clock=lambda: now[0])
        mig.start("2P_1D", "1P_2D", gpu2_addr="127.0.0.1:8201", legacy_prefill=2)
        d1 = mig.evaluate_decode_gate(legacy_prefill=2, gpu1_active_reqs=30, gpu1_tpot_ms=21.0)
        self.assertFalse(d1.allow_gpu2)
        d2 = mig.evaluate_decode_gate(legacy_prefill=1, gpu1_active_reqs=100, gpu1_tpot_ms=24.0)
        self.assertTrue(d2.allow_gpu2)
        d3 = mig.evaluate_decode_gate(legacy_prefill=0, gpu1_active_reqs=20, gpu1_tpot_ms=20.0)
        self.assertTrue(d3.allow_gpu2)
        self.assertFalse(mig.is_active())

    def test_path_cost_prefill_penalties_steer_to_p0_unless_congested(self):
        router = KVCachePathCostRouter()
        dec1 = router.decide(
            conv_hash="c1",
            input_tokens=2048,
            decode_addr="127.0.0.1:8200",
            prefill_candidates=["127.0.0.1:8100", "127.0.0.1:8201"],
            preferred_prefill="127.0.0.1:8201",
            allow_local=False,
            prefill_penalties={"127.0.0.1:8201": 90.0},
        )
        self.assertEqual(dec1.chosen_prefill, "127.0.0.1:8100")

        t1 = router.reserve_prefill("127.0.0.1:8100", 6000)
        dec2 = router.decide(
            conv_hash="c2",
            input_tokens=2048,
            decode_addr="127.0.0.1:8200",
            prefill_candidates=["127.0.0.1:8100", "127.0.0.1:8201"],
            preferred_prefill="127.0.0.1:8100",
            allow_local=False,
            prefill_penalties={"127.0.0.1:8201": 90.0},
        )
        router.release_prefill(t1)
        self.assertEqual(dec2.chosen_prefill, "127.0.0.1:8201")


    def test_healthy_tpot_accelerates_migration_pacing(self):
        now = [100.0]
        mig = ProgressiveRoleMigrator(clock=lambda: now[0])
        mig.start("1P_2D", "2P_1D", gpu2_addr="127.0.0.1:8201", legacy_decode=20)
        act, cap, gap, _ = mig.get_pacing_policy(legacy_decode=20, gpu2_tpot_ms=15.0)
        self.assertTrue(act)
        self.assertEqual(cap, 2)
        self.assertLess(gap, 30.0)
        # Warm TPOT (22ms) retains conservative cap=1 and full 55ms gap
        act2, cap2, gap2, _ = mig.get_pacing_policy(legacy_decode=20, gpu2_tpot_ms=22.0)
        self.assertTrue(act2)
        self.assertEqual(cap2, 1)
        self.assertEqual(gap2, 55.0)


if __name__ == "__main__":
    unittest.main()
