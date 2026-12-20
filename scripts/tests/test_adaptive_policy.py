"""Tests for prefix safety and slow topology decisions; no GPU is needed."""

import unittest

from ppd.adaptive_policy import (Sample, TopologyPolicy, extends_prefix,
                                 request_lengths, signature)


class AdaptivePolicyTest(unittest.TestCase):
    def test_chat_prefix_requires_exact_previous_messages(self):
        old = {"messages": [{"role": "user", "content": "paper text"}], "max_tokens": 8}
        prior = signature(old, now=100)
        followup = {"messages": [old["messages"][0],
                                 {"role": "assistant", "content": "answer"},
                                 {"role": "user", "content": "second question"}]}
        altered = {"messages": [{"role": "user", "content": "another paper"},
                                *followup["messages"][1:]]}
        self.assertTrue(extends_prefix(prior, followup, now=101))
        self.assertFalse(extends_prefix(prior, altered, now=101))
        self.assertFalse(extends_prefix(prior, followup, now=221))

    def test_completion_prefix_requires_exact_bytes(self):
        prior = signature({"prompt": "User: Hello\nAssistant:"}, now=100)
        self.assertTrue(extends_prefix(prior, {"prompt": "User: Hello\nAssistant: Hi\nUser: More"}, now=101))
        self.assertFalse(extends_prefix(prior, {"prompt": "User: Hella\nAssistant: Hi\nUser: More"}, now=101))

    def test_request_lengths_use_newest_user_message(self):
        payload = {"messages": [{"role": "user", "content": "a" * 16000},
                                {"role": "assistant", "content": "answer"},
                                {"role": "user", "content": "b" * 40}],
                   "max_tokens": 128}
        total, appended, output = request_lengths(payload)
        self.assertGreaterEqual(total, 4000)
        self.assertEqual(appended, 10)
        self.assertEqual(output, 128)

    def test_switch_requires_sustained_long_demand_and_decode_headroom(self):
        policy = TopologyPolicy(min_requests=4, cooldown_seconds=600,
                                min_observation_seconds=120)
        for at in range(4):
            policy.record(Sample(at=1000 + 40 * at, input_tokens=5000,
                                 output_tokens=128, first_turn=True, success=True))
        self.assertEqual(policy.desired("1P_2D", now=1121, decode_waiting=3), "1P_2D")
        self.assertEqual(policy.desired("1P_2D", now=1121, decode_waiting=0), "2P_1D")
        policy.last_switch_at = 1121
        self.assertEqual(policy.desired("2P_1D", now=1200), "2P_1D")

    def test_failure_reverts_and_short_demand_returns_to_two_decoders(self):
        policy = TopologyPolicy(min_requests=4, cooldown_seconds=0,
                                min_observation_seconds=0)
        for at in range(4):
            policy.record(Sample(at=1000 + at, input_tokens=100,
                                 output_tokens=128, first_turn=True, success=True))
        self.assertEqual(policy.desired("2P_1D", now=1005, decode_waiting=0), "2P_1D")
        self.assertEqual(policy.desired("2P_1D", now=1005, decode_waiting=4), "1P_2D")
        failed = TopologyPolicy(min_requests=4, cooldown_seconds=600,
                                min_observation_seconds=0)
        for at in range(4):
            failed.record(Sample(at=1000 + at, input_tokens=5000,
                                 output_tokens=128, first_turn=True,
                                 success=at != 3))
        self.assertEqual(failed.desired("2P_1D", now=1005), "1P_2D")
        failed.last_switch_at = 1004
        self.assertEqual(failed.desired("2P_1D", now=1005), "1P_2D")

    def test_io_ratio_policy_switches_bidirectionally_with_hysteresis(self):
        policy = TopologyPolicy(
            policy_mode="io_ratio",
            window_seconds=30,
            min_requests=10,
            min_observation_seconds=5,
            cooldown_seconds=10,
            io_ratio_crit=4.8,
            io_ratio_up=5.6,
            io_ratio_down=3.6,
            min_output_tokens=512,
        )
        # Phase 1: Prefill-heavy RAG (new_in=1800, out=128 -> R=14.1 > 5.6; note input<4096!)
        for i in range(12):
            policy.record(Sample(
                at=100.0 + i * 0.6,
                input_tokens=2400,
                output_tokens=128,
                first_turn=(i % 3 == 0),
                success=True,
                new_input_tokens=1800,
                actual_output_tokens=128,
            ))
        self.assertEqual(policy.desired("1P_2D", 107.0, decode_waiting=0, decode_tpot_ms=19.0), "2P_1D")
        policy.last_switch_at = 107.0
        policy.samples.clear()

        # Deadband check (R=4.5 between 3.6 and 5.6) -> stays in 2P_1D even after cooldown
        for i in range(12):
            policy.record(Sample(
                at=120.0 + i * 0.6,
                input_tokens=576,
                output_tokens=128,
                first_turn=True,
                success=True,
                new_input_tokens=576,
                actual_output_tokens=128,
            ))
        self.assertEqual(policy.desired("2P_1D", 127.0, decode_waiting=0, decode_tpot_ms=22.0), "2P_1D")

        # Phase 2: Decode-heavy CoT / short chat (new_in=256, out=256 -> R=1.0 <= 3.6, waiting=0!)
        policy.samples.clear()
        for i in range(12):
            policy.record(Sample(
                at=140.0 + i * 0.6,
                input_tokens=256,
                output_tokens=256,
                first_turn=True,
                success=True,
                new_input_tokens=256,
                actual_output_tokens=256,
            ))
        self.assertEqual(policy.desired("2P_1D", 147.0, decode_waiting=0, decode_tpot_ms=24.0), "1P_2D")


if __name__ == "__main__":
    unittest.main()
