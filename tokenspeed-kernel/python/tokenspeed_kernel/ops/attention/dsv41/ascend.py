# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Ascend 950 FlatKV index kernels."""

import torch
from tokenspeed_kernel.platform import CapabilityRequirement, current_platform
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

if current_platform().is_npu and "950" in current_platform().device_name:
    from tokenspeed_kernel_npu.ops.dsv41_attention import selected_attention
    from tokenspeed_kernel_npu.ops.dsv41_index import index_topk, rope_weights

    def _index_available():
        try:
            from deep_gemm import (
                fp8_fp4_paged_mqa_logits,
                fp8_fp4_paged_sparse_mqa_logits,
                get_paged_mqa_logits_metadata,
                get_paged_sparse_mqa_logits_metadata,
            )
            from deep_select import get_stride_requirement, topk
        except (ImportError, OSError):
            return False
        return all(
            map(
                callable,
                (
                    fp8_fp4_paged_mqa_logits,
                    fp8_fp4_paged_sparse_mqa_logits,
                    get_paged_mqa_logits_metadata,
                    get_paged_sparse_mqa_logits_metadata,
                    get_stride_requirement,
                    topk,
                ),
            )
        )

    cap = CapabilityRequirement(vendors=frozenset({"ascend"}))
    signature = format_signatures("x", "dense", {torch.bfloat16})
    register_kernel(
        "attention",
        "dsv41_selected_attention",
        name="ascend_dsv41_selected_attention",
        solution="flashmla",
        capability=cap,
        signatures=signature,
        priority=Priority.SPECIALIZED,
    )(selected_attention)
    register_kernel(
        "attention",
        "dsv41_index_topk",
        name="ascend_dsv41_index_topk",
        solution="deep_gemm",
        capability=cap,
        availability=_index_available,
        signatures=signature,
        priority=Priority.SPECIALIZED,
        traits={
            "index_heads": frozenset({32}),
            "index_shards": frozenset({1, 2, 4, 8, 16, 32}),
            "index_k_format": frozenset({"mxfp4"}),
            "native_indexer": frozenset({False}),
        },
    )(index_topk)
    register_kernel(
        "attention",
        "dsv41_index_query_rope_weights",
        name="ascend_dsv41_index_query_rope_weights",
        solution="torch_npu",
        capability=cap,
        signatures=signature,
        priority=Priority.SPECIALIZED,
    )(rope_weights)

    from tokenspeed_kernel.ops.attention.dsv41 import triton as codecs

    # The Ascend Triton backend compiles the shared page-planar byte codecs.
    for impl, dtypes in (
        (codecs.cache_scatter, {torch.bfloat16, torch.float32}),
        (codecs.cache_pack, {torch.bfloat16, torch.float32}),
        (codecs.cache_gather, {torch.uint8}),
        (codecs.cache_unpack, {torch.uint8}),
    ):
        register_kernel(
            "attention",
            f"dsv41_{impl.__name__}",
            name=f"ascend_dsv41_{impl.__name__}",
            solution="triton",
            capability=cap,
            signatures=format_signatures("x", "dense", dtypes),
            priority=Priority.PORTABLE,
        )(impl)
