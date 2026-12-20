"""GPU-free unit tests for single-process unified gateway+proxy mode."""

import asyncio
import json
import os
import unittest
from unittest.mock import patch

from ppd import comprehensive_proxy as proxy
from ppd.embedded_gateway import EmbeddedAdaptiveGateway, extract_tokens_and_lengths


class _FakeBatchEncoding(dict):
    def __init__(self, ids):
        super().__init__(input_ids=ids, attention_mask=[1] * len(ids))
        self.input_ids = ids


class _CountingTokenizer:
    def __init__(self):
        self.encode_calls = 0
        self.chat_calls = 0

    def encode(self, text, add_special_tokens=True):
        self.encode_calls += 1
        return list(range(max(1, len(text.split()))))

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
        self.chat_calls += 1
        words = sum(len(str(m.get("content", "")).split()) for m in messages)
        return _FakeBatchEncoding(list(range(max(1, words))))


class UnifiedGatewayTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.orig_config = proxy.CONFIG_NAME
        self.orig_prefill = proxy.prefill_instances.copy()
        self.orig_decode = proxy.decode_instances.copy()
        self.orig_convs = proxy.conversation_state.copy()
        self.orig_gw = proxy.EMBEDDED_GATEWAY
        self.orig_tok = proxy._PROXY_TOKENIZER
        self.orig_tok_tried = proxy._PROXY_TOKENIZER_INIT_TRIED
        self.orig_kv_idx = proxy.KV_BLOCK_INDEX

        proxy.CONFIG_NAME = "1P_2D"
        proxy.prefill_instances.clear()
        proxy.decode_instances.clear()
        proxy.conversation_state.clear()
        proxy.prefill_instances["127.0.0.1:8100"] = ("127.0.0.1:14579", 9999999999)
        proxy.prefill_instances["127.0.0.1:8201"] = ("127.0.0.1:14581", 9999999999)
        proxy.decode_instances["127.0.0.1:8200"] = ("127.0.0.1:14580", 9999999999)
        proxy.decode_instances["127.0.0.1:8201"] = ("127.0.0.1:14581", 9999999999)

        self.tok = _CountingTokenizer()
        proxy._PROXY_TOKENIZER = self.tok
        proxy._PROXY_TOKENIZER_INIT_TRIED = True

        self.gw = EmbeddedAdaptiveGateway(
            get_status_cb=proxy._build_status_dict,
            apply_config_cb=proxy._commit_adaptive_config_inplace,
            apply_predrain_cb=proxy._set_predrain_inplace,
            get_http_session_cb=proxy._get_http_session,
            enable_switching=True,
            dual_role=True,
            soft_switch=True,
            progressive_migration=True,
            deadline_sched=True,
            arrival_trigger=True,
        )
        self.gw.topology = "1P_2D"
        proxy.EMBEDDED_GATEWAY = self.gw

        self.env = patch.dict(
            os.environ,
            {
                "PPD_API_KEYS": "client-k",
                "PPD_ADMIN_API_KEY": "admin-k",
                "PPD_ADAPTIVE_GATEWAY": "1",
                "PPD_DUAL_ROLE_GPU2": "1",
            },
        )
        self.env.start()
        self.client = proxy.app.test_client()

    async def asyncTearDown(self):
        self.env.stop()
        proxy.CONFIG_NAME = self.orig_config
        proxy.prefill_instances.clear()
        proxy.prefill_instances.update(self.orig_prefill)
        proxy.decode_instances.clear()
        proxy.decode_instances.update(self.orig_decode)
        proxy.conversation_state.clear()
        proxy.conversation_state.update(self.orig_convs)
        proxy.EMBEDDED_GATEWAY = self.orig_gw
        proxy._PROXY_TOKENIZER = self.orig_tok
        proxy._PROXY_TOKENIZER_INIT_TRIED = self.orig_tok_tried
        proxy.KV_BLOCK_INDEX = self.orig_kv_idx

    def test_single_pass_tokenization_and_batch_encoding(self):
        tok = _CountingTokenizer()
        ids, total, new, out = extract_tokens_and_lengths(
            {"messages": [{"role": "user", "content": "hello world test"}], "max_tokens": 32},
            tok,
            need_token_ids=True,
        )
        self.assertEqual(ids, [0, 1, 2])
        self.assertEqual(total, 3)
        self.assertEqual(new, 3)
        self.assertEqual(out, 32)
        self.assertEqual(tok.chat_calls, 1)
        self.assertEqual(tok.encode_calls, 1)

        tok2 = _CountingTokenizer()
        ids2, total2, new2, _ = extract_tokens_and_lengths(
            {"prompt": "one two three four", "max_tokens": 16},
            tok2,
            need_token_ids=True,
        )
        self.assertEqual(ids2, [0, 1, 2, 3])
        self.assertEqual(total2, 4)
        self.assertEqual(new2, 4)
        self.assertEqual(tok2.encode_calls, 1)  # Zero duplicate encode when newest == prompt

    async def test_streaming_one_hop_usage_prefix_and_no_leak(self):
        async def fake_open_stream(url, data, request_id):
            async def _gen():
                yield b'data: {"choices":[{"text":"hi"}]}\n\n'
                yield b'data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":8}}}\n\n'
                yield b"data: [DONE]\n\n"
            return _gen()

        async def fake_prefill(url, data, request_id):
            yield b'{"kv_transfer_params":{}}'

        with patch.object(proxy, "open_backend_stream", side_effect=fake_open_stream), \
             patch.object(proxy, "forward_request", side_effect=fake_prefill):
            r1 = await self.client.post(
                "/v1/completions",
                json={"model": "m", "prompt": "alpha beta gamma", "max_tokens": 16, "stream": True},
                headers={"Authorization": "Bearer client-k", "X-Conversation-Id": "conv-1"},
            )
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r1.headers.get("X-PPD-Topology"), "1P_2D")
            body1 = await r1.get_data()
            self.assertIn(b"data: [DONE]", body1)

            self.assertEqual(self.gw.active, 0)
            self.assertEqual(self.gw.cache_observed_requests, 1)
            self.assertEqual(self.gw.cached_tokens_total, 8)
            self.assertEqual(len(self.gw.signatures), 1)
            self.assertEqual(self.tok.encode_calls, 1)

            # Turn 2 extends prefix -> prefix_likely should increment
            r2 = await self.client.post(
                "/v1/completions",
                json={"model": "m", "prompt": "alpha beta gamma delta", "max_tokens": 16, "stream": True},
                headers={"Authorization": "Bearer client-k", "X-Conversation-Id": "conv-1"},
            )
            self.assertEqual(r2.status_code, 200)
            await r2.get_data()
            self.assertEqual(self.gw.active, 0)
            self.assertEqual(self.gw.prefix_likely_requests, 1)

    async def test_backend_502_releases_slots_and_tracks_error(self):
        import aiohttp

        async def fail_stream(url, data, request_id):
            raise aiohttp.ClientConnectionError("boom")

        async def fail_prefill(url, data, request_id):
            raise aiohttp.ClientConnectionError("boom")
            yield b""

        with patch.object(proxy, "open_backend_stream", side_effect=fail_stream), \
             patch.object(proxy, "forward_request", side_effect=fail_prefill), \
             patch.object(proxy, "BACKEND_MAX_RETRIES", 0):
            r = await self.client.post(
                "/v1/completions",
                json={"model": "m", "prompt": "fail me", "max_tokens": 8, "stream": True},
                headers={"Authorization": "Bearer client-k"},
            )
            self.assertEqual(r.status_code, 502)
            self.assertEqual(self.gw.active, 0)
            self.assertEqual(self.gw.gateway_502, 1)

    async def test_inprocess_adaptive_switch_and_admin_endpoints(self):
        # Client key rejected on admin endpoints
        r_forbid = await self.client.get(
            "/adaptive/status", headers={"Authorization": "Bearer client-k"}
        )
        self.assertEqual(r_forbid.status_code, 403)

        r_st = await self.client.get(
            "/adaptive/status", headers={"Authorization": "Bearer admin-k"}
        )
        self.assertEqual(r_st.status_code, 200)
        st = await r_st.get_json()
        self.assertTrue(st["unified_single_process"])
        self.assertEqual(st["topology"], "1P_2D")

        # Sub-millisecond in-process soft switch 1P_2D -> 2P_1D
        r_sw = await self.client.post(
            "/adaptive/switch",
            json={"topology": "2P_1D"},
            headers={"Authorization": "Bearer admin-k"},
        )
        self.assertEqual(r_sw.status_code, 200)
        self.assertEqual(proxy.CONFIG_NAME, "2P_1D")
        self.assertEqual(self.gw.topology, "2P_1D")
        self.assertEqual(len(self.gw.switch_history), 1)
        self.assertEqual(self.gw.switch_history[0]["mode"], "progressive_soft")
        self.assertLess(self.gw.switch_history[0]["total_ms"], 50.0)


if __name__ == "__main__":
    unittest.main()
