import unittest

from ppd.adaptive_policy import Sample, TopologyPolicy


class ArrivalTriggerTests(unittest.TestCase):
    def test_early_prefill_surge_triggers_within_3s_with_p0_queue(self):
        pol = TopologyPolicy(
            policy_mode="io_ratio",
            window_seconds=10,
            min_requests=16,
            min_observation_seconds=4,
            cooldown_seconds=10,
            io_ratio_up=5.6,
            io_ratio_down=3.6,
            arrival_trigger=True,
            arrival_window_seconds=4.0,
            prefill_queue_trigger_ms=500.0,
        )
        # Old Phase 1 short/decode completions still dominate completion window!
        for i in range(40):
            pol.record(Sample(at=100.0 + i * 0.2, input_tokens=180, output_tokens=384,
                              first_turn=True, success=True, new_input_tokens=180, actual_output_tokens=384))

        # Phase 2 long Prefill arrivals start at t=108.0..110.5 (2.5s only, none completed yet!).
        for i in range(10):
            pol.record_arrival(Sample(at=108.0 + i * 0.25, input_tokens=3000, output_tokens=128,
                                      first_turn=True, success=True, new_input_tokens=3000))

        # Without P0 queue and <2.5s obs, does not over-trigger prematurely at 109.5s.
        self.assertEqual(pol.desired("1P_2D", 109.5, decode_waiting=0, decode_tpot_ms=20.0, prefill_queue_ms=100.0), "1P_2D")

        # At t=110.5s with P0 queue=650ms (>=500ms) -> triggers 2P_1D immediately!
        dec = pol.desired("1P_2D", 110.5, decode_waiting=0, decode_tpot_ms=22.0, prefill_queue_ms=650.0)
        self.assertEqual(dec, "2P_1D")
        self.assertEqual(pol.last_trigger_source, "arrival_p0_queue")

    def test_early_decode_shift_triggers_return_to_1p2d_when_p_drained(self):
        pol = TopologyPolicy(
            policy_mode="io_ratio",
            window_seconds=10,
            min_requests=16,
            min_observation_seconds=4,
            cooldown_seconds=10,
            io_ratio_up=5.6,
            io_ratio_down=3.6,
            arrival_trigger=True,
            arrival_window_seconds=4.0,
        )
        # Old Phase 2 long completions still in completion window!
        for i in range(25):
            pol.record(Sample(at=200.0 + i * 0.2, input_tokens=3000, output_tokens=128,
                              first_turn=True, success=True, new_input_tokens=3000, actual_output_tokens=128))
        # Phase 3 short/decode arrivals over 2.8s.
        for i in range(12):
            pol.record_arrival(Sample(at=205.0 + i * 0.25, input_tokens=150, output_tokens=384,
                                      first_turn=True, success=True, new_input_tokens=150))

        # While P queue still high (800ms), holds 2P_1D to finish draining.
        self.assertEqual(pol.desired("2P_1D", 208.0, decode_waiting=0, decode_tpot_ms=20.0, prefill_queue_ms=800.0), "2P_1D")
        # Once P queue drains (120ms <= 300ms), immediately returns to 1P_2D!
        dec = pol.desired("2P_1D", 208.0, decode_waiting=0, decode_tpot_ms=20.0, prefill_queue_ms=120.0)
        self.assertEqual(dec, "1P_2D")
        self.assertEqual(pol.last_trigger_source, "arrival_decode_shift")

    def test_cooldown_prevents_flapping(self):
        pol = TopologyPolicy(
            policy_mode="io_ratio",
            cooldown_seconds=10,
            arrival_trigger=True,
        )
        pol.last_switch_at = 300.0
        for i in range(12):
            pol.record_arrival(Sample(at=301.0 + i * 0.2, input_tokens=3000, output_tokens=128,
                                      first_turn=True, success=True, new_input_tokens=3000))
        self.assertEqual(pol.desired("1P_2D", 305.0, decode_waiting=0, decode_tpot_ms=20.0, prefill_queue_ms=900.0), "1P_2D")


    def test_urgent_p0_backlog_triggers_when_arr_ratio_diluted(self):
        pol = TopologyPolicy(
            policy_mode="io_ratio",
            window_seconds=10,
            min_requests=16,
            min_observation_seconds=4,
            cooldown_seconds=10,
            io_ratio_up=5.6,
            io_ratio_down=3.6,
            arrival_trigger=True,
            arrival_window_seconds=4.0,
            prefill_queue_trigger_ms=500.0,
        )
        # Diluted 4s arrival window (mix of trailing short chat + new 6K RAG -> arr_io ~2.6)
        for i in range(10):
            pol.record_arrival(Sample(at=100.0 + i * 0.1, input_tokens=150, output_tokens=300,
                                      first_turn=True, success=True, new_input_tokens=150))
        for i in range(3):
            pol.record_arrival(Sample(at=101.2 + i * 0.3, input_tokens=3000, output_tokens=128,
                                      first_turn=True, success=True, new_input_tokens=3000))
        # Healthy Decode TPOT (12ms) + P0 queue 1600ms -> triggers 2P_1D immediately
        dec = pol.desired("1P_2D", 102.0, decode_waiting=0, decode_tpot_ms=12.0, prefill_queue_ms=1600.0)
        self.assertEqual(dec, "2P_1D")
        self.assertEqual(pol.last_trigger_source, "arrival_p0_queue")
        # If Decode TPOT is hot (25ms), do NOT trigger on diluted arr_ratio
        dec_hot = pol.desired("1P_2D", 102.0, decode_waiting=0, decode_tpot_ms=25.0, prefill_queue_ms=1600.0)
        self.assertEqual(dec_hot, "1P_2D")


if __name__ == "__main__":
    unittest.main()
