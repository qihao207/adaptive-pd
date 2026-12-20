"""Fast routing checks; no model or GPU is needed."""
import unittest
import time
import hashlib

from ppd import comprehensive_proxy as proxy


class HybridRoutingTest(unittest.TestCase):
    def setUp(self):
        self.old_config = proxy.CONFIG_NAME
        self.old_short = proxy.HYBRID_SHORT_THRESHOLD
        self.old_append = proxy.HYBRID_LOCAL_APPEND_THRESHOLD
        self.old_promote = proxy.HYBRID_PROMOTE_THRESHOLD
        self.old_balance = proxy.C_DECODE_BALANCE
        self.old_next = proxy.C_DECODE_NEXT
        self.old_weight = proxy.C_DECODE_GPU1_WEIGHT
        self.old_first_local = proxy.C_FIRST_LOCAL_THRESHOLD
        proxy.CONFIG_NAME = "1R_1P_1D"
        proxy.HYBRID_SHORT_THRESHOLD = 512
        proxy.HYBRID_LOCAL_APPEND_THRESHOLD = 512
        proxy.HYBRID_PROMOTE_THRESHOLD = 1024
        proxy.prefill_instances.clear()
        proxy.decode_instances.clear()
        proxy.ppd_decode_instances.clear()
        proxy.replica_instances.clear()
        proxy.prefill_instances["localhost:8100"] = ("localhost:14579", 9999999999)
        proxy.decode_instances["localhost:8200"] = ("localhost:14580", 9999999999)
        proxy.replica_instances["localhost:8300"] = 9999999999

    def tearDown(self):
        proxy.CONFIG_NAME = self.old_config
        proxy.HYBRID_SHORT_THRESHOLD = self.old_short
        proxy.HYBRID_LOCAL_APPEND_THRESHOLD = self.old_append
        proxy.HYBRID_PROMOTE_THRESHOLD = self.old_promote
        proxy.C_DECODE_BALANCE = self.old_balance
        proxy.C_DECODE_NEXT = self.old_next
        proxy.C_DECODE_GPU1_WEIGHT = self.old_weight
        proxy.C_FIRST_LOCAL_THRESHOLD = self.old_first_local
        proxy.prefill_instances.clear()
        proxy.decode_instances.clear()
        proxy.ppd_decode_instances.clear()
        proxy.replica_instances.clear()

    def test_short_and_long_first_turn(self):
        short = proxy.select_servers("short", 1, {}, input_tokens=127)
        long = proxy.select_servers("long", 1, {}, input_tokens=1024)
        self.assertEqual(short[3], "replica")
        self.assertEqual(short[2], "localhost:8300")
        self.assertEqual(long[3], "pd")
        self.assertEqual(long[:2], ("localhost:8100", "localhost:8200"))

    def test_affinity_and_local_append(self):
        replica = {"replica": "localhost:8300"}
        disagg = {"prefill": "localhost:8100", "decode": "localhost:8200"}
        self.assertEqual(proxy.select_servers("short", 2, replica, input_tokens=16)[3], "replica")
        self.assertEqual(proxy.select_servers("long", 2, disagg, input_tokens=16)[3], "ppd_dynamic")
        self.assertEqual(proxy.select_servers("long", 2, disagg, input_tokens=1024)[3], "pd")

    def test_long_append_promotes_replica_session(self):
        replica = {"replica": "localhost:8300"}
        selected = proxy.select_servers("short", 2, replica, input_tokens=2048)
        self.assertEqual(selected[3], "pd")
        proxy.conversation_state["short"] = (1, time.time(), replica)
        _, assigned = proxy.update_conversation("short", {"prefill": selected[0], "decode": selected[1]})
        self.assertNotIn("replica", assigned)
        self.assertEqual(proxy.select_servers("short", 3, assigned, input_tokens=16)[3], "ppd_dynamic")
        proxy.conversation_state.clear()

    def test_unmarked_first_turn_uses_full_prompt(self):
        self.assertEqual(proxy.estimate_first_turn_tokens({"prompt": "x" * 4096}), 1024)

    def test_append_formats_and_utf8(self):
        for text in ("User: " + "x" * 4096 + "\nAssistant:",
                     "Question: " + "x" * 4096 + "\nAnswer:",
                     "<|user|>" + "x" * 4096 + "<|assistant|>"):
            self.assertGreaterEqual(proxy.estimate_hybrid_append_tokens({"prompt": text}), 1024)
        self.assertGreater(proxy.estimate_hybrid_append_tokens({"messages": [
            {"role": "user", "content": "中文" * 700}]}), 1024)

    def test_c_round_robin_keeps_decode_affinity(self):
        proxy.CONFIG_NAME = "1P_2D"
        proxy.C_DECODE_BALANCE = "round_robin"
        proxy.C_DECODE_NEXT = 0
        proxy.replica_instances.clear()
        proxy.decode_instances["localhost:8201"] = ("localhost:14581", 9999999999)
        placements = [proxy.select_servers(str(i), 1, {})[1] for i in range(10)]
        self.assertEqual(placements.count("localhost:8200"), 5)
        self.assertEqual(placements.count("localhost:8201"), 5)
        self.assertEqual(proxy.select_servers("0", 2, {
            "prefill": "localhost:8100", "decode": placements[0]})[1], placements[0])

    def test_c_weighted_favors_gpu1(self):
        proxy.CONFIG_NAME = "1P_2D"
        proxy.C_DECODE_BALANCE = "weighted"
        proxy.C_DECODE_GPU1_WEIGHT = 2
        proxy.replica_instances.clear()
        proxy.decode_instances["localhost:8201"] = ("localhost:14581", 9999999999)
        placements = [proxy.select_servers(hashlib.md5(str(i).encode()).hexdigest(), 1, {})[1]
                      for i in range(300)]
        self.assertGreater(placements.count("localhost:8200"), 170)
        self.assertLess(placements.count("localhost:8200"), 230)

    def test_stage_trace_detects_real_token(self):
        self.assertFalse(proxy.chunk_has_token('data: {"choices":[{"text":""}]}'))
        self.assertTrue(proxy.chunk_has_token('data: {"choices":[{"text":"hello"}]}'))
        self.assertFalse(proxy.chunk_has_token('data: [DONE]'))

    def test_c_short_first_turn_can_skip_p(self):
        proxy.C_FIRST_LOCAL_THRESHOLD = 128
        self.assertTrue(proxy.should_first_turn_run_on_d("1P_2D", 1, 127))
        self.assertFalse(proxy.should_first_turn_run_on_d("1P_2D", 1, 128))
        self.assertFalse(proxy.should_first_turn_run_on_d("1P_2D", 2, 16))


if __name__ == "__main__":
    unittest.main()
