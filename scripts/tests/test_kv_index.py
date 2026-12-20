"""GPU-free unit tests for ppd/kv_index.py (prefix matching, eviction, gaps, unknown fallback)."""

from dataclasses import dataclass
import unittest

from ppd.kv_index import KVBlockIndex


@dataclass
class BlockStored:
    block_hashes: list
    parent_block_hash: object
    token_ids: list
    block_size: int = 4
    lora_id: object = None
    medium: str = "GPU"


@dataclass
class BlockRemoved:
    block_hashes: list
    medium: str = "GPU"


@dataclass
class AllBlocksCleared:
    pass


class KVBlockIndexTest(unittest.TestCase):
    def test_block_aligned_prefix_match_and_early_token_divergence(self):
        idx = KVBlockIndex(default_block_size=4)
        idx.apply_batch("D1", 0, [
            BlockStored(block_hashes=["b1", "b2"], parent_block_hash=None,
                        token_ids=[1, 2, 3, 4, 5, 6, 7, 8], block_size=4),
        ])
        # Exact match on 2 blocks + 2 trailing tokens -> 8 confirmed tokens
        res = idx.lookup_prefix("D1", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        self.assertEqual((res.status, res.matched_tokens), ("confirmed", 8))

        # Early token changed in block 1 -> 0 matched tokens (strict prefix)
        res_div = idx.lookup_prefix("D1", [1, 99, 3, 4, 5, 6, 7, 8])
        self.assertEqual((res_div.status, res_div.matched_tokens), ("confirmed", 0))

        # Block 2 changed -> only block 1 (4 tokens) matches
        res_b2 = idx.lookup_prefix("D1", [1, 2, 3, 4, 5, 99, 7, 8])
        self.assertEqual((res_b2.status, res_b2.matched_tokens), ("confirmed", 4))

    def test_eviction_and_all_blocks_cleared_bump_epoch(self):
        idx = KVBlockIndex(default_block_size=4)
        idx.apply_batch("D1", 0, [
            BlockStored(block_hashes=["b1", "b2"], parent_block_hash=None,
                        token_ids=[10, 11, 12, 13, 14, 15, 16, 17], block_size=4),
        ])
        idx.apply_batch("D1", 1, [BlockRemoved(block_hashes=["b2"])])
        res = idx.lookup_prefix("D1", [10, 11, 12, 13, 14, 15, 16, 17])
        self.assertEqual((res.status, res.matched_tokens), ("confirmed", 4))

        idx.apply_batch("D1", 2, [AllBlocksCleared()])
        res2 = idx.lookup_prefix("D1", [10, 11, 12, 13])
        self.assertEqual((res2.status, res2.matched_tokens, res2.cache_epoch), ("confirmed", 0, 1))

    def test_sequence_gap_returns_unknown_never_fake_hit(self):
        idx = KVBlockIndex(default_block_size=4)
        self.assertTrue(idx.apply_batch("D1", 0, [
            BlockStored(block_hashes=["b1"], parent_block_hash=None,
                        token_ids=[1, 2, 3, 4], block_size=4),
        ]))
        # Gap: seq jumps from 0 to 2 (missed seq 1)
        self.assertFalse(idx.apply_batch("D1", 2, [
            BlockStored(block_hashes=["b2"], parent_block_hash="b1",
                        token_ids=[5, 6, 7, 8], block_size=4),
        ]))
        res = idx.lookup_prefix("D1", [1, 2, 3, 4])
        self.assertEqual(res.status, "unknown")
        self.assertEqual(res.matched_tokens, 0)
        self.assertEqual(idx.snapshot()["D1"]["gaps_detected"], 1)

    def test_stale_events_return_unknown(self):
        idx = KVBlockIndex(default_block_size=4, stale_seconds=10.0)
        idx.apply_batch("D1", 0, [
            BlockStored(block_hashes=["b1"], parent_block_hash=None,
                        token_ids=[1, 2, 3, 4], block_size=4),
        ], now=100.0)
        self.assertEqual(idx.lookup_prefix("D1", [1, 2, 3, 4], now=105.0).status, "confirmed")
        self.assertEqual(idx.lookup_prefix("D1", [1, 2, 3, 4], now=115.0).status, "unknown")


if __name__ == "__main__":
    unittest.main()

