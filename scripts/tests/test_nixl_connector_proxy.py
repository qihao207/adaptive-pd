"""CPU-only unit tests for vLLM V1 NixlConnector dual-backend proxy integration
and vLLM 0.35.0 KVEventBatch msgpack wire compatibility."""

import asyncio
import json
import os
import unittest
from unittest.mock import patch

import ppd.comprehensive_proxy as proxy
from ppd.kv_index import KVBlockIndex


class TestNixlPayloadHelpers(unittest.TestCase):
    def test_build_nixl_prefill_payload_does_not_mutate_input(self):
        orig = {
            "model": "llama-3.1-8b",
            "prompt": "Hello world",
            "max_tokens": 256,
            "max_completion_tokens": 256,
            "min_tokens": 16,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        p_req = proxy.build_nixl_prefill_payload(orig)

        # Original request must remain untouched
        self.assertEqual(orig["max_tokens"], 256)
        self.assertTrue(orig["stream"])
        self.assertIn("stream_options", orig)
        self.assertIn("min_tokens", orig)

        # Prefill request matches vLLM V1 NixlConnector pull-mode schema
        self.assertEqual(p_req["max_tokens"], 1)
        self.assertEqual(p_req["max_completion_tokens"], 1)
        self.assertFalse(p_req["stream"])
        self.assertNotIn("stream_options", p_req)
        self.assertNotIn("min_tokens", p_req)
        kvp = p_req["kv_transfer_params"]
        self.assertTrue(kvp["do_remote_decode"])
        self.assertFalse(kvp["do_remote_prefill"])
        self.assertIsNone(kvp["remote_block_ids"])
        self.assertIsNone(kvp["remote_engine_id"])

    def test_attach_nixl_decode_payload_forwards_vllm35_kv_params(self):
        client_data = {
            "model": "llama-3.1-8b",
            "prompt": "Long document...",
            "max_tokens": 128,
            "stream": True,
        }
        prefill_resp = {
            "id": "cmpl-123",
            "choices": [{"text": "A"}],
            "kv_transfer_params": {
                "do_remote_prefill": True,
                "do_remote_decode": False,
                "remote_block_ids": [[10, 11, 12]],
                "remote_engine_id": "engine-p0",
                "remote_request_id": "nixl_abc",
                "remote_host": "127.0.0.1",
                "remote_port": 5600,
                "remote_num_tokens": 2048,
                "transfer_mode": "pull",
            },
        }
        d_req, ok = proxy.attach_nixl_decode_payload(
            client_data, json.dumps(prefill_resp).encode("utf-8")
        )
        self.assertTrue(ok)
        self.assertNotIn("kv_transfer_params", client_data)
        self.assertEqual(d_req["kv_transfer_params"]["remote_engine_id"], "engine-p0")
        self.assertEqual(d_req["kv_transfer_params"]["remote_port"], 5600)
        self.assertTrue(d_req["kv_transfer_params"]["do_remote_prefill"])
        self.assertEqual(d_req["max_tokens"], 128)

    def test_attach_nixl_decode_payload_graceful_fallback_on_missing_or_bad_json(self):
        client_data = {"model": "m", "prompt": "hi", "max_tokens": 32}
        d1, ok1 = proxy.attach_nixl_decode_payload(client_data, b'{"choices": []}')
        self.assertFalse(ok1)
        self.assertNotIn("kv_transfer_params", d1)

        d2, ok2 = proxy.attach_nixl_decode_payload(client_data, b"not-json")
        self.assertFalse(ok2)
        self.assertNotIn("kv_transfer_params", d2)


class TestNixlStaticRegistrationAndFlow(unittest.TestCase):
    def test_static_registration_and_soft_switch_in_nixl_mode(self):
        old_mode = proxy.KV_CONNECTOR_MODE
        old_cfg = proxy.CONFIG_NAME
        old_dual = os.environ.get("PPD_DUAL_ROLE_GPU2")
        old_p = dict(proxy.prefill_instances)
        old_d = dict(proxy.decode_instances)
        try:
            proxy.KV_CONNECTOR_MODE = "nixl"
            proxy.CONFIG_NAME = "1P_2D"
            os.environ["PPD_DUAL_ROLE_GPU2"] = "1"
            proxy.prefill_instances.clear()
            proxy.decode_instances.clear()

            proxy.register_static_nixl_endpoints()
            self.assertIn("127.0.0.1:8100", proxy.prefill_instances)
            self.assertIn("127.0.0.1:8201", proxy.prefill_instances)
            self.assertIn("127.0.0.1:8200", proxy.decode_instances)
            self.assertIn("127.0.0.1:8201", proxy.decode_instances)

            # Verify active ports respect 1P_2D vs 2P_1D topology
            p_1p2d, d_1p2d = proxy._active_ports("1P_2D")
            self.assertEqual(p_1p2d, {8100})
            self.assertEqual(d_1p2d, {8200, 8201})

            p_2p1d, d_2p1d = proxy._active_ports("2P_1D")
            self.assertEqual(p_2p1d, {8100, 8201})
            self.assertEqual(d_2p1d, {8200})
        finally:
            proxy.KV_CONNECTOR_MODE = old_mode
            proxy.CONFIG_NAME = old_cfg
            if old_dual is None:
                os.environ.pop("PPD_DUAL_ROLE_GPU2", None)
            else:
                os.environ["PPD_DUAL_ROLE_GPU2"] = old_dual
            proxy.prefill_instances.clear()
            proxy.prefill_instances.update(old_p)
            proxy.decode_instances.clear()
            proxy.decode_instances.update(old_d)

    def test_end_to_end_nixl_pd_two_hop_forwarding(self):
        """Simulate a full PD request through Quart app in NIXL mode and verify
        prefill kv_transfer_params are forwarded verbatim to decode."""
        old_mode = proxy.KV_CONNECTOR_MODE
        old_cfg = proxy.CONFIG_NAME
        old_dual = os.environ.get("PPD_DUAL_ROLE_GPU2")
        old_pc = proxy.PATH_COST_ROUTER_ENABLED
        old_keys = os.environ.get("PPD_API_KEYS")
        old_p = dict(proxy.prefill_instances)
        old_d = dict(proxy.decode_instances)
        calls = []

        async def fake_forward(url, payload, req_id):
            calls.append((url, json.loads(json.dumps(payload)), req_id))
            if ":8100" in url:
                body = json.dumps({
                    "id": "p-1",
                    "choices": [{"text": "X"}],
                    "kv_transfer_params": {
                        "do_remote_prefill": True,
                        "do_remote_decode": False,
                        "remote_block_ids": [[1, 2, 3]],
                        "remote_engine_id": "p0-eng",
                        "remote_host": "127.0.0.1",
                        "remote_port": 5600,
                    },
                }).encode("utf-8")
                yield body
            else:
                body = json.dumps({
                    "id": "d-1",
                    "choices": [{"text": "final answer"}],
                    "usage": {"prompt_tokens": 2048, "completion_tokens": 16},
                }).encode("utf-8")
                yield body

        async def run_case():
            client = proxy.app.test_client()
            long_prompt = "token " * 1200  # forces PD offload (> local delta cap)
            resp = await client.post(
                "/v1/completions",
                json={"model": "m", "prompt": long_prompt, "max_tokens": 16, "stream": False},
                headers={"X-Conversation-Id": "nixl-e2e-conv"},
            )
            self.assertEqual(resp.status_code, 200)
            data = await resp.get_json()
            self.assertEqual(data["choices"][0]["text"], "final answer")

        try:
            proxy.KV_CONNECTOR_MODE = "nixl"
            proxy.CONFIG_NAME = "1P_2D"
            os.environ["PPD_DUAL_ROLE_GPU2"] = "1"
            os.environ.pop("PPD_API_KEYS", None)
            proxy.PATH_COST_ROUTER_ENABLED = True
            proxy.prefill_instances.clear()
            proxy.decode_instances.clear()
            proxy.register_static_nixl_endpoints()

            with patch.object(proxy, "forward_request", side_effect=fake_forward):
                asyncio.run(run_case())

            self.assertEqual(len(calls), 2)
            p_url, p_payload, p_rid = calls[0]
            d_url, d_payload, d_rid = calls[1]
            self.assertIn(":8100", p_url)
            self.assertTrue(p_rid.startswith("nixl_"))
            self.assertEqual(p_rid, d_rid)
            self.assertTrue(p_payload["kv_transfer_params"]["do_remote_decode"])
            self.assertEqual(p_payload["max_tokens"], 1)

            self.assertTrue(":8200" in d_url or ":8201" in d_url)
            self.assertTrue(d_payload["kv_transfer_params"]["do_remote_prefill"])
            self.assertEqual(d_payload["kv_transfer_params"]["remote_engine_id"], "p0-eng")
            self.assertEqual(d_payload["kv_transfer_params"]["remote_block_ids"], [[1, 2, 3]])
            self.assertEqual(d_payload["max_tokens"], 16)
        finally:
            proxy.KV_CONNECTOR_MODE = old_mode
            proxy.CONFIG_NAME = old_cfg
            if old_dual is None:
                os.environ.pop("PPD_DUAL_ROLE_GPU2", None)
            else:
                os.environ["PPD_DUAL_ROLE_GPU2"] = old_dual
            if old_keys is None:
                os.environ.pop("PPD_API_KEYS", None)
            else:
                os.environ["PPD_API_KEYS"] = old_keys
            proxy.PATH_COST_ROUTER_ENABLED = old_pc
            proxy.prefill_instances.clear()
            proxy.prefill_instances.update(old_p)
            proxy.decode_instances.clear()
            proxy.decode_instances.update(old_d)


class TestVllm35KVEventWireCompatibility(unittest.TestCase):
    def test_vllm_kv_event_batch_msgpack_roundtrip(self):
        try:
            import msgspec
            from vllm.distributed.kv_events import (
                AllBlocksCleared,
                BlockRemoved,
                BlockStored,
                KVEventBatch,
            )
        except ImportError:
            self.skipTest("vllm.distributed.kv_events / msgspec not installed in this env")

        idx = KVBlockIndex(stale_seconds=60.0)
        idx.register_node("127.0.0.1:8200")

        enc = msgspec.msgpack.Encoder()
        # Construct BlockStored defensively across vLLM 0.13 and 0.35 signatures
        import inspect
        bs_fields = set(inspect.signature(BlockStored).parameters)
        bs_kwargs = {
            "block_hashes": [101, 102],
            "parent_block_hash": None,
            "token_ids": list(range(1, 33)),
            "block_size": 16,
            "lora_id": None,
        }
        if "medium" in bs_fields:
            bs_kwargs["medium"] = "GPU"
        if "lora_name" in bs_fields:
            bs_kwargs["lora_name"] = None

        br_fields = set(inspect.signature(BlockRemoved).parameters)
        br_kwargs = {"block_hashes": [102]}
        if "medium" in br_fields:
            br_kwargs["medium"] = "GPU"

        b1 = KVEventBatch(ts=1.0, events=[BlockStored(**bs_kwargs)])
        raw1 = enc.encode(b1)
        ok1 = idx.apply_batch("127.0.0.1:8200", 1, KVBlockIndex._decode_batch(raw1))
        self.assertTrue(ok1)
        res1 = idx.lookup_prefix("127.0.0.1:8200", list(range(1, 40)))
        self.assertEqual(res1.status, "confirmed")
        self.assertEqual(res1.matched_tokens, 32)

        b2 = KVEventBatch(ts=2.0, events=[BlockRemoved(**br_kwargs)])
        ok2 = idx.apply_batch("127.0.0.1:8200", 2, KVBlockIndex._decode_batch(enc.encode(b2)))
        self.assertTrue(ok2)
        res2 = idx.lookup_prefix("127.0.0.1:8200", list(range(1, 40)))
        self.assertEqual(res2.status, "confirmed")
        self.assertEqual(res2.matched_tokens, 16)

        b3 = KVEventBatch(ts=3.0, events=[AllBlocksCleared()])
        ok3 = idx.apply_batch("127.0.0.1:8200", 3, KVBlockIndex._decode_batch(enc.encode(b3)))
        self.assertTrue(ok3)
        res3 = idx.lookup_prefix("127.0.0.1:8200", list(range(1, 40)))
        self.assertEqual(res3.matched_tokens, 0)


    def test_zmq_pub_and_router_replay_gap_recovery(self):
        """Real ZmqEventPublisher PUB + ROUTER replay recovery across vLLM 0.13/0.35."""
        try:
            import time
            import inspect
            import zmq
            from vllm.distributed.kv_events import (
                BlockStored,
                KVEventBatch,
                ZmqEventPublisher,
            )
        except Exception as exc:
            self.skipTest(f"ZmqEventPublisher unavailable: {exc}")

        from ppd.kv_index import KVBlockIndex

        bs_fields = set(inspect.signature(BlockStored).parameters)

        def make_bs(hashes, parent, tokens):
            kw = {
                "block_hashes": hashes,
                "parent_block_hash": parent,
                "token_ids": tokens,
                "block_size": 16,
                "lora_id": None,
            }
            if "medium" in bs_fields:
                kw["medium"] = "GPU"
            if "lora_name" in bs_fields:
                kw["lora_name"] = None
            return BlockStored(**kw)

        pub = ZmqEventPublisher(
            data_parallel_rank=0,
            endpoint="tcp://*:16557",
            replay_endpoint="tcp://*:16558",
            topic="kv-events",
        )
        idx = KVBlockIndex(stale_seconds=60.0)
        try:
            # Publish seq=0, seq=1, seq=2 into publisher buffer before subscriber reads seq=0/2
            b0 = KVEventBatch(ts=1.0, events=[make_bs([10], None, list(range(1, 17)))])
            b1 = KVEventBatch(ts=2.0, events=[make_bs([11], 10, list(range(17, 33)))])
            b2 = KVEventBatch(ts=3.0, events=[make_bs([12], 11, list(range(33, 49)))])
            pub.publish(b0)
            pub.publish(b1)
            pub.publish(b2)
            time.sleep(0.25)

            # Apply seq=0 directly, simulate missing seq=1 by calling seq=2 -> gap -> replay
            idx.register_node("127.0.0.1:8100", mark_healthy=False)
            self.assertTrue(idx.apply_batch("127.0.0.1:8100", 0, b0.events))
            self.assertFalse(idx.apply_batch("127.0.0.1:8100", 2, b2.events))
            snap_gap = idx.snapshot()["127.0.0.1:8100"]
            self.assertFalse(snap_gap["healthy"])
            self.assertEqual(snap_gap["gaps_detected"], 1)

            ctx = zmq.Context.instance()
            recovered = idx._try_replay(ctx, "127.0.0.1:8100", "tcp://127.0.0.1:16558", 1)
            self.assertTrue(recovered)
            snap_ok = idx.snapshot()["127.0.0.1:8100"]
            self.assertTrue(snap_ok["healthy"])
            self.assertEqual(snap_ok["last_seq"], 2)
            self.assertEqual(snap_ok["replay_failures"], 0)
            res = idx.lookup_prefix("127.0.0.1:8100", list(range(1, 49)))
            self.assertEqual(res.status, "confirmed")
            self.assertEqual(res.matched_tokens, 48)
        finally:
            idx.stop()
            pub.shutdown()


    def test_completion_tpot_guard_vetoed_during_active_prefill_surge(self):
        """Lagging completion_tpot_guard must not bounce 2P_1D -> 1P_2D mid-Prefill surge."""
        from ppd.adaptive_policy import Sample, TopologyPolicy

        pol = TopologyPolicy(
            policy_mode="io_ratio",
            window_seconds=10.0,
            min_requests=8,
            min_observation_seconds=2.0,
            cooldown_seconds=5.0,
            io_ratio_crit=4.8,
            io_ratio_up=5.6,
            io_ratio_down=3.6,
            min_output_tokens=256,
            arrival_trigger=True,
            arrival_window_seconds=4.0,
            prefill_queue_trigger_ms=500.0,
        )
        for i in range(10):
            pol.record(Sample(at=10.0 + i * 0.2, input_tokens=300, output_tokens=300, first_turn=True, success=True))
        for i in range(10):
            pol.record_arrival(Sample(at=18.0 + i * 0.2, input_tokens=6000, output_tokens=128, first_turn=True, success=True))
        decision = pol.desired(
            "2P_1D", now=20.0, decode_waiting=0,
            decode_tpot_ms=43.6, prefill_queue_ms=13000.0,
        )
        self.assertEqual(decision, "2P_1D")
        self.assertEqual(pol.last_trigger_source, "steady")

        pol2 = TopologyPolicy(
            policy_mode="io_ratio",
            window_seconds=10.0,
            min_requests=8,
            min_observation_seconds=2.0,
            cooldown_seconds=5.0,
            io_ratio_crit=4.8,
            io_ratio_up=5.6,
            io_ratio_down=3.6,
            min_output_tokens=256,
            arrival_trigger=True,
            arrival_window_seconds=4.0,
            prefill_queue_trigger_ms=500.0,
        )
        for i in range(10):
            pol2.record(Sample(at=10.0 + i * 0.2, input_tokens=1200, output_tokens=300, first_turn=True, success=True))
            pol2.record_arrival(Sample(at=18.0 + i * 0.2, input_tokens=1200, output_tokens=300, first_turn=True, success=True))
        decision2 = pol2.desired(
            "2P_1D", now=20.0, decode_waiting=0,
            decode_tpot_ms=35.0, prefill_queue_ms=100.0,
        )
        self.assertEqual(decision2, "1P_2D")


    def test_arrival_tpot_guard_vetoed_during_prefill_phase(self):
        """Transient TPOT spike with arr_ratio in deadband (e.g. 4.56) during Prefill phase must not bounce."""
        from ppd.adaptive_policy import Sample, TopologyPolicy

        pol = TopologyPolicy(
            policy_mode="io_ratio",
            window_seconds=10.0,
            min_requests=8,
            min_observation_seconds=2.0,
            cooldown_seconds=5.0,
            io_ratio_crit=4.8,
            io_ratio_up=5.6,
            io_ratio_down=3.6,
            min_output_tokens=256,
            arrival_trigger=True,
            arrival_window_seconds=4.0,
            prefill_queue_trigger_ms=500.0,
        )
        # Sustained Prefill completions (io_ratio = 9.45 >= 4.8)
        for i in range(10):
            pol.record(Sample(at=10.0 + i * 0.2, input_tokens=1890, output_tokens=200, first_turn=True, success=True))
        # Short arrival slice dips transiently into deadband (arr_ratio = 4.55 < 4.8, >= 3.6)
        for i in range(10):
            pol.record_arrival(Sample(at=17.5 + i * 0.25, input_tokens=910, output_tokens=200, first_turn=True, success=True))
        decision = pol.desired(
            "2P_1D", now=20.0, decode_waiting=0,
            decode_tpot_ms=40.93, prefill_queue_ms=0.0,
        )
        self.assertEqual(decision, "2P_1D")
        self.assertEqual(pol.last_trigger_source, "steady")

        # Also verify p_drained <= 350ms blocks premature arrival_decode_shift when P0 has 570ms queued
        pol_q = TopologyPolicy(
            policy_mode="io_ratio",
            window_seconds=10.0,
            min_requests=8,
            min_observation_seconds=2.0,
            cooldown_seconds=5.0,
            io_ratio_crit=4.8,
            io_ratio_up=5.6,
            io_ratio_down=3.6,
            min_output_tokens=256,
            arrival_trigger=True,
            arrival_window_seconds=4.0,
            prefill_queue_trigger_ms=500.0,
        )
        for i in range(10):
            pol_q.record(Sample(at=10.0 + i * 0.2, input_tokens=1890, output_tokens=200, first_turn=True, success=True))
        for i in range(10):
            pol_q.record_arrival(Sample(at=17.0 + i * 0.3, input_tokens=400, output_tokens=200, first_turn=True, success=True))
        self.assertEqual(
            pol_q.desired("2P_1D", now=20.0, decode_waiting=0, decode_tpot_ms=16.4, prefill_queue_ms=800.0),
            "2P_1D",
        )
        self.assertEqual(
            pol_q.desired("2P_1D", now=20.0, decode_waiting=0, decode_tpot_ms=16.4, prefill_queue_ms=200.0),
            "1P_2D",
        )
        self.assertEqual(pol_q.last_trigger_source, "arrival_decode_shift")

    def test_opt1_nixl_short_anti_hol_and_opt2_gpu2_predrain(self):
        """Verify Opt 1 (short follow-up anti-HOL local rescue under NIXL) & Opt 2 (GPU2 pre-drain)."""
        from ppd.adaptive_policy import Sample, TopologyPolicy
        from ppd.path_cost import KVCachePathCostRouter

        # Opt 1: NIXL-calibrated PathCostRouter rescues a 362-token short follow-up at D1 TPOT=28.8ms
        # when P0 has a 6K RAG queued, instead of throwing it into a 600ms+ FCFS Prefill queue.
        router = KVCachePathCostRouter(kv_base_ms=95.0, pcie_bw_gb_s=11.8)
        tk = router.reserve_prefill("127.0.0.1:8100", 6048)
        dec = router.decide(
            conv_hash="short_followup_t3",
            input_tokens=362,
            decode_addr="127.0.0.1:8200",
            prefill_candidates=["127.0.0.1:8100"],
            decode_active_reqs=70,
            decode_tpot_ewma_ms=28.8,
            ttft_deadline_ms=500.0,
            elapsed_ms=5.0,
            deadline_aware=True,
            is_short_request=True,
        )
        self.assertTrue(dec.use_local)
        self.assertEqual(dec.reason, "deadline_short_local_rescue")

        # Tiny <=256 tok Turn-1 chat also rescued up to d_tpot=30.2ms when P0 is congested
        dec_tiny = router.decide(
            conv_hash="tiny_t1",
            input_tokens=80,
            decode_addr="127.0.0.1:8200",
            prefill_candidates=["127.0.0.1:8100"],
            decode_active_reqs=75,
            decode_tpot_ewma_ms=30.2,
            ttft_deadline_ms=500.0,
            elapsed_ms=5.0,
            deadline_aware=True,
            is_short_request=True,
        )
        self.assertTrue(dec_tiny.use_local)
        self.assertEqual(dec_tiny.reason, "deadline_short_local_rescue")
        router.release_prefill(tk)

        # Opt 2: should_predrain_gpu2 turns ON early in 1P_2D when P0 queue >=220ms or arr_io >= 3.6
        pol = TopologyPolicy(
            policy_mode="io_ratio",
            window_seconds=10.0,
            min_requests=16,
            min_observation_seconds=4.0,
            cooldown_seconds=10.0,
            io_ratio_crit=4.8,
            io_ratio_up=5.6,
            io_ratio_down=3.6,
            min_output_tokens=256,
            arrival_trigger=True,
            arrival_window_seconds=4.0,
            prefill_queue_trigger_ms=500.0,
        )
        # Steady decode phase (arr_io ~ 1.0, pq = 0): pre-drain stays OFF
        for i in range(6):
            pol.record_arrival(Sample(at=10.0 + i * 0.3, input_tokens=300, output_tokens=384, first_turn=True, success=True))
        self.assertFalse(pol.should_predrain_gpu2("1P_2D", now=12.0, decode_tpot_ms=14.0, prefill_queue_ms=0.0))
        # Background RAG during steady Decode (arr_io ~ 0.87, pq=2500ms): pre-drain MUST stay OFF!
        self.assertFalse(pol.should_predrain_gpu2("1P_2D", now=12.2, decode_tpot_ms=15.0, prefill_queue_ms=2500.0))
        # Early RAG wave shift (arr_io ~ 4.0 >= 3.6, pq=600ms, D1 healthy <=19.5ms): pre-drain turns ON!
        pol.arrival_samples.clear()
        for i in range(6):
            pol.record_arrival(Sample(at=12.0 + i * 0.2, input_tokens=1400, output_tokens=384, first_turn=True, success=True))
        self.assertTrue(pol.should_predrain_gpu2("1P_2D", now=13.2, decode_tpot_ms=15.0, prefill_queue_ms=600.0))
        # Hysteresis holds ON while arr_io stays >= 2.95, pq >= 200 and D1 <= 21.5ms
        self.assertTrue(pol.should_predrain_gpu2("1P_2D", now=13.4, decode_tpot_ms=20.5, prefill_queue_ms=250.0))
        # Releases immediately if D1 TPOT warms above 21.5ms
        self.assertFalse(pol.should_predrain_gpu2("1P_2D", now=13.6, decode_tpot_ms=22.0, prefill_queue_ms=250.0))
        # Fast p0_severe triggers at 750ms with 6 arrivals over 1.6s
        pol.arrival_samples.clear()
        for i in range(6):
            pol.record_arrival(Sample(at=20.0 + i * 0.32, input_tokens=2000, output_tokens=384, first_turn=True, success=True))
        self.assertEqual(
            pol.desired("1P_2D", now=21.7, decode_waiting=0, decode_tpot_ms=16.0, prefill_queue_ms=800.0),
            "2P_1D",
        )

if __name__ == "__main__":
    unittest.main()

