#!/usr/bin/env python3
"""Enable whole-block-row NIXL KV transfer for homogeneous TP=1/PP=1 GQA under BLHNC/BLNHC.

In vLLM 0.35.0 NixlConnector (base_worker.py), block-outermost layouts (BLHNC/BLNHC)
already lay out all layers of a KV block contiguously in a single shared allocation
(e.g., 32 layers x 36 KiB = 1.125 MiB/block for Llama-3.1-8B NVFP4 KV), but whole-row
region registration is gated on `is_mla_region` (TODO in upstream for TP>1 GQA).
For homogeneous TP=1, PP=1 GQA, enabling whole-row registration via
`PPD_NIXL_PACKED_ROW_XFER=1` merges all 32 per-layer regions into 1 contiguous
1.125 MiB region per block, reducing fragmented P2P cuMemcpyDtoDAsync calls by 32x.
"""

from pathlib import Path
import shutil
import sys

import vllm


MARKER = "PPD_NIXL_PACKED_ROW_XFER"


def main() -> None:
    target = (
        Path(vllm.__file__).parent
        / "distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py"
    )
    if not target.exists():
        raise SystemExit(f"Target not found: {target}")

    bak = target.with_suffix(".py.orig_before_ppd_packed_row")
    if not bak.exists():
        shutil.copy2(target, bak)
        print(f"Backed up original to {bak}")

    src = target.read_text(encoding="utf-8")
    if MARKER in src:
        print(f"Patch already installed in {target}")
        return

    old = """                # Block-outermost MLA: one block row holds every layer's page.
                packed_mla = (
                    self._has_packed_cache
                    and not self._has_mamba
                    and replicated_shared_storage
                    and storage_is_block_major
                    and is_mla_region
                )"""
    new = """                # Block-outermost MLA (or homogeneous TP=1/PP=1 GQA when opted in):
                # one block row holds every layer's page contiguously in shared storage.
                packed_gqa_homog = (
                    os.environ.get("PPD_NIXL_PACKED_ROW_XFER", "0") == "1"
                    and self._has_packed_cache
                    and not self._has_mamba
                    and self.world_size == 1
                    and self.pp_size == 1
                    and storage_is_block_major
                    and not is_host_resident
                    and page_contiguous
                )
                packed_mla = (
                    self._has_packed_cache
                    and not self._has_mamba
                    and replicated_shared_storage
                    and storage_is_block_major
                    and is_mla_region
                ) or packed_gqa_homog"""

    cnt = src.count(old)
    if cnt != 1:
        raise SystemExit(f"Expected 1 occurrence of packed_mla block, found {cnt}")

    src = src.replace(old, new, 1)

    # Ensure merged region records the whole-row block_len/stride when packed_gqa_homog deduplicates
    old_dedup = """                    if is_mla_region:
                        self.block_len_per_layer[region_index] = block_len
                        self.block_stride_per_layer[region_index] = block_stride
                        self.region_num_blocks[region_index] = num_blocks"""
    new_dedup = """                    if is_mla_region or packed_gqa_homog:
                        self.block_len_per_layer[region_index] = block_len
                        self.block_stride_per_layer[region_index] = block_stride
                        self.region_num_blocks[region_index] = num_blocks"""
    cnt2 = src.count(old_dedup)
    if cnt2 != 1:
        raise SystemExit(f"Expected 1 occurrence of dedup block, found {cnt2}")
    src = src.replace(old_dedup, new_dedup, 1)

    target.write_text(src, encoding="utf-8")
    print(f"Successfully installed {MARKER} patch in {target}")


if __name__ == "__main__":
    main()
