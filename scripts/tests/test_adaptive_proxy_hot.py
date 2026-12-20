"""GPU-free checks for the proxy's in-place topology commit."""

import os
import unittest
from unittest.mock import patch

from ppd import comprehensive_proxy as proxy


class AdaptiveProxyHotTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.original_config = proxy.CONFIG_NAME
        self.original_prefill = proxy.prefill_instances.copy()
        self.original_decode = proxy.decode_instances.copy()
        self.original_conversations = proxy.conversation_state.copy()
        proxy.CONFIG_NAME = "1P_2D"
        proxy.prefill_instances.clear()
        proxy.decode_instances.clear()
        proxy.conversation_state.clear()
        proxy.prefill_instances["127.0.0.1:8100"] = ("127.0.0.1:14579", 9999999999)
        proxy.decode_instances["127.0.0.1:8200"] = ("127.0.0.1:14580", 9999999999)
        proxy.decode_instances["127.0.0.1:8201"] = ("127.0.0.1:14581", 9999999999)
        proxy.conversation_state["old"] = (1, 1.0, {"decode": "127.0.0.1:8201"})
        self.auth = patch.dict(os.environ, {"PPD_API_KEYS": "client",
                                         "PPD_ADMIN_API_KEY": "admin",
                                         "PPD_ADAPTIVE_GATEWAY": "1"})
        self.auth.start()
        self.client = proxy.app.test_client()

    async def asyncTearDown(self):
        self.auth.stop()
        proxy.CONFIG_NAME = self.original_config
        proxy.prefill_instances.clear()
        proxy.prefill_instances.update(self.original_prefill)
        proxy.decode_instances.clear()
        proxy.decode_instances.update(self.original_decode)
        proxy.conversation_state.clear()
        proxy.conversation_state.update(self.original_conversations)

    async def test_commit_retains_common_instances_and_removes_old_gpu2(self):
        proxy.prefill_instances["127.0.0.1:8101"] = ("127.0.0.1:14581", 9999999999)
        response = await self.client.post(
            "/adaptive/config", json={"old": "1P_2D", "target": "2P_1D"},
            headers={"Authorization": "Bearer admin"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(proxy.CONFIG_NAME, "2P_1D")
        self.assertEqual(set(proxy.prefill_instances),
                         {"127.0.0.1:8100", "127.0.0.1:8101"})
        self.assertEqual(set(proxy.decode_instances), {"127.0.0.1:8200"})
        self.assertFalse(proxy.conversation_state)

    async def test_waits_for_new_role_and_requires_admin(self):
        body = {"old": "1P_2D", "target": "2P_1D"}
        client = await self.client.post("/adaptive/config", json=body,
                                        headers={"Authorization": "Bearer client"})
        self.assertEqual(client.status_code, 403)
        missing = await self.client.post("/adaptive/config", json=body,
                                         headers={"Authorization": "Bearer admin"})
        self.assertEqual(missing.status_code, 409)
        self.assertEqual(proxy.CONFIG_NAME, "1P_2D")

    async def test_dual_role_changes_routing_without_removing_registration(self):
        with patch.dict(os.environ, {"PPD_DUAL_ROLE_GPU2": "1"}):
            proxy.prefill_instances["127.0.0.1:8201"] = ("127.0.0.1:14581", 9999999999)
            response = await self.client.post(
                "/adaptive/config", json={"old": "1P_2D", "target": "2P_1D"},
                headers={"Authorization": "Bearer admin"})
            self.assertEqual(response.status_code, 200)
            self.assertIn("127.0.0.1:8201", proxy.decode_instances)
            self.assertIn("127.0.0.1:8201", proxy.prefill_instances)
            self.assertEqual(proxy._active_ports("2P_1D"), ({8100, 8201}, {8200}))
            reverse = await self.client.post(
                "/adaptive/config", json={"old": "2P_1D", "target": "1P_2D"},
                headers={"Authorization": "Bearer admin"})
            self.assertEqual(reverse.status_code, 200)
            self.assertEqual(proxy.CONFIG_NAME, "1P_2D")
            self.assertIn("127.0.0.1:8201", proxy.prefill_instances)
            self.assertIn("127.0.0.1:8201", proxy.decode_instances)

    async def test_soft_switch_bumps_config_epoch_and_gateway_is_nonblocking(self):
        import types
        from unittest.mock import AsyncMock
        from ppd import adaptive_gateway as gw_mod

        with patch.dict(os.environ, {"PPD_DUAL_ROLE_GPU2": "1"}):
            proxy.prefill_instances["127.0.0.1:8201"] = ("127.0.0.1:14581", 9999999999)
            epoch_before = proxy._CONFIG_EPOCH
            resp = await self.client.post(
                "/adaptive/config", json={"old": "1P_2D", "target": "2P_1D"},
                headers={"Authorization": "Bearer admin"})
            self.assertEqual(resp.status_code, 200)
            data = await resp.get_json()
            self.assertEqual(data["config_epoch"], epoch_before + 1)
            self.assertEqual(proxy._CONFIG_EPOCH, epoch_before + 1)

            # Verify Gateway soft switch never closes gate even when active > 0
            args = types.SimpleNamespace(
                host="127.0.0.1", port=10000, backend="http://127.0.0.1:10001",
                tokenizer_path=None, enable_switching=True, hot_switch=False,
                dual_role=True, soft_switch=True, long_tokens=4096,
                window_seconds=10, min_requests=12, min_observation_seconds=4,
                short_decode_waiting_threshold=4, cooldown_seconds=15,
                poll_seconds=2, drain_seconds=120, switch_wait_seconds=180,
                max_backend_requests=256, policy_mode="io_ratio",
                io_ratio_crit=4.8, io_ratio_up=5.6, io_ratio_down=3.6,
                min_output_tokens=1024,
            )
            with patch("pathlib.Path.read_text", return_value="test-only-admin"):
                gw = gw_mod.Gateway(args)
            gw.topology = "1P_2D"
            gw.active = 42
            gw.signatures["keep-me"] = gw_mod.PromptSignature("prompt", 10, "abc", 1.0)
            gate_ever_cleared = False

            async def _fake_dual(old, target):
                nonlocal gate_ever_cleared
                if not gw.gate.is_set():
                    gate_ever_cleared = True

            gw._dual_switch = _fake_dual
            gw._read_topology = AsyncMock(return_value="2P_1D")
            await gw._switch("2P_1D")

            self.assertFalse(gate_ever_cleared)
            self.assertTrue(gw.gate.is_set())
            self.assertFalse(gw.draining)
            self.assertEqual(gw.topology, "2P_1D")
            self.assertIn("keep-me", gw.signatures)
            self.assertEqual(len(gw.switch_history), 1)
            self.assertEqual(gw.switch_history[0]["mode"], "soft_nonblocking")
            self.assertEqual(gw.switch_history[0]["drain_s"], 0.0)
            self.assertEqual(gw.switch_history[0]["inflight_at_switch"], 42)


if __name__ == "__main__":
    unittest.main()
