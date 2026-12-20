import asyncio
import unittest

from ppd.deadline import EDFSlotPool, PacedDispatchQueue, compute_slack_ms, default_ttft_deadline_ms
from ppd.path_cost import KVCachePathCostRouter


class DeadlineSchedTests(unittest.TestCase):
    def test_default_deadlines_and_slack(self):
        self.assertEqual(default_ttft_deadline_ms(180), 500.0)
        self.assertEqual(default_ttft_deadline_ms(2048), 3000.0)
        self.assertAlmostEqual(compute_slack_ms(500.0, 50.0, 320.0), 130.0)

    def test_edf_slot_pool_prioritizes_earlier_deadline(self):
        async def run():
            pool = EDFSlotPool(1, edf_enabled=True)
            await pool.acquire(deadline_mono=10.0)
            order = []

            async def waiter(name, dl):
                await pool.acquire(deadline_mono=dl)
                order.append(name)
                pool.release()

            t_long = asyncio.create_task(waiter("long", 103.0))
            await asyncio.sleep(0.01)
            t_short = asyncio.create_task(waiter("short", 100.5))
            await asyncio.sleep(0.01)
            pool.release()
            await asyncio.gather(t_long, t_short)
            return order, pool.edf_reorders

        order, reorders = asyncio.run(run())
        self.assertEqual(order, ["short", "long"])
        self.assertGreaterEqual(reorders, 1)

    def test_paced_dispatch_queue_fifo_and_edf(self):
        async def run():
            q_fifo = PacedDispatchQueue()
            e1 = q_fifo.enqueue()
            e2 = q_fifo.enqueue()
            self.assertTrue(q_fifo.is_head(e1))
            self.assertFalse(q_fifo.is_head(e2))
            q_fifo.pop_head_if(e1)
            self.assertTrue(q_fifo.is_head(e2))

            q_edf = PacedDispatchQueue()
            el = q_edf.enqueue(priority=300.0)
            es = q_edf.enqueue(priority=50.0)
            self.assertTrue(q_edf.is_head(es))
            self.assertGreaterEqual(q_edf.edf_reorders, 1)
            q_edf.pop_head_if(es)
            self.assertTrue(q_edf.is_head(el))

        asyncio.run(run())

    def test_path_cost_deadline_short_rescue_and_long_offload(self):
        router = KVCachePathCostRouter()
        # Congest P0 with 8000 tokens (~512ms queue -> remote slack < 0 for 500ms short req).
        tk = router.reserve_prefill("127.0.0.1:8100", 8000)

        # Short request (300 tokens, D=500ms) with D TPOT=27.5ms (above local_tpot_guard=24.5ms):
        # Without deadline_aware -> blocked from local because delta_d=300 > tiny_local_delta_tokens=256.
        d_off = router.decide(
            conv_hash="short_c1",
            input_tokens=300,
            decode_addr="127.0.0.1:8200",
            prefill_candidates=["127.0.0.1:8100"],
            decode_active_reqs=30,
            decode_tpot_ewma_ms=27.5,
            deadline_aware=False,
        )
        self.assertFalse(d_off.use_local)

        # With deadline_aware -> rescued locally because remote would violate 500ms Short TTFT!
        d_on = router.decide(
            conv_hash="short_c1",
            input_tokens=300,
            decode_addr="127.0.0.1:8200",
            prefill_candidates=["127.0.0.1:8100"],
            decode_active_reqs=30,
            decode_tpot_ewma_ms=27.5,
            ttft_deadline_ms=500.0,
            elapsed_ms=20.0,
            deadline_aware=True,
        )
        self.assertTrue(d_on.use_local)
        self.assertEqual(d_on.reason, "deadline_short_local_rescue")
        router.release_prefill(tk)

        # Slack-rich long request (D=3000ms) when D TPOT=26.0ms (headroom < 4.5ms) and P0 idle:
        # Should offload to P0 to protect Decode TPOT!
        d_long = router.decide(
            conv_hash="long_c1",
            input_tokens=400,
            decode_addr="127.0.0.1:8200",
            prefill_candidates=["127.0.0.1:8100"],
            decode_active_reqs=40,
            decode_tpot_ewma_ms=26.0,
            ttft_deadline_ms=3000.0,
            elapsed_ms=10.0,
            deadline_aware=True,
        )
        self.assertFalse(d_long.use_local)


if __name__ == "__main__":
    unittest.main()
