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

"""Ascend MoE kernel registrations."""

import math

import torch
from tokenspeed_kernel.platform import CapabilityRequirement, current_platform
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.selection import NoKernelFoundError
from tokenspeed_kernel.signature import format_signatures

if current_platform().is_npu:
    from tokenspeed_kernel_npu.ops.moe import (
        ascend_bf16_precomputed_moe_apply as _moe_apply,
    )
    from tokenspeed_kernel_npu.ops.moe import (
        ascend_bf16_process_moe_weights as _process_weights,
    )
    from tokenspeed_kernel_npu.ops.moe import (
        ascend_int8_precomputed_moe_apply as _int8_moe_apply,
    )
    from tokenspeed_kernel_npu.ops.moe import (
        ascend_int8_process_moe_weights as _int8_process_weights,
    )
    from tokenspeed_kernel_npu.ops.moe import (
        ascend_softmax_bias_topk as _softmax_bias_topk,
    )

    _CAPABILITY = CapabilityRequirement(vendors=frozenset({"ascend"}))

    def _mega_gate_available():
        if "950" not in current_platform().device_name:
            return False
        try:
            from deep_gemm import bf16_mega_gate, get_npu_arch
        except (ImportError, OSError):
            return False
        return callable(bf16_mega_gate) and callable(get_npu_arch)

    @register_kernel(
        "moe",
        "router_topk",
        name="ascend_mega_gate",
        solution="deep_gemm",
        capability=_CAPABILITY,
        availability=_mega_gate_available,
        signatures=format_signatures(
            ("hidden_states", "gate_weight"), "dense", {torch.bfloat16}
        ),
        traits={
            "hidden_alignment": frozenset({128}),
            "experts": frozenset(range(4, 513, 4)),
            "top_k": frozenset(range(1, 33)),
            "routing_kind": frozenset({"plain", "bias"}),
            "score_function": frozenset({"sqrt_softplus"}),
        },
        priority=Priority.SPECIALIZED,
    )
    def ascend_mega_gate(
        hidden_states,
        gate_weight,
        top_k,
        renormalize,
        correction_bias,
        hash_indices_table,
        input_ids,
        routed_scaling_factor,
    ):
        from deep_gemm import bf16_mega_gate

        # DeepGEMM normalizes the unbiased weights inside the kernel.
        if (
            not renormalize
            or hidden_states.shape[0] > 2**20
            or hidden_states.shape[1] != gate_weight.shape[1]
            or hidden_states.device != gate_weight.device
            or not hidden_states.is_contiguous()
            or not gate_weight.is_contiguous()
            or hash_indices_table is not None
            or input_ids is not None
            or not math.isfinite(routed_scaling_factor)
            or (
                correction_bias is not None
                and (
                    correction_bias.dtype != torch.float32
                    or not correction_bias.is_contiguous()
                    or correction_bias.device != hidden_states.device
                )
            )
        ):
            raise NoKernelFoundError("Inputs do not support Ascend Mega Gate")
        # Return logical experts. TokenSpeed owns physical expert placement.
        ids, weights = bf16_mega_gate(
            hidden_states,
            gate_weight,
            num_topk=top_k,
            use_shared_as_routed=False,
            num_shared_experts=0,
            routed_scaling_factor=routed_scaling_factor,
            ep_rank=0,
            bias=correction_bias,
        )
        return weights, ids

    @register_kernel(
        "moe",
        "softmax_bias_topk",
        name="ascend_softmax_bias_topk",
        solution="torch_npu",
        capability=_CAPABILITY,
        signatures=format_signatures(
            "router_logits", "dense", {torch.float16, torch.bfloat16, torch.float32}
        ),
        priority=Priority.SPECIALIZED,
        features={"ascend", "latency"},
    )
    def softmax_bias_topk(**kwargs):
        return _softmax_bias_topk(**kwargs)

    @register_kernel(
        "moe",
        "apply",
        name="ascend_bf16_precomputed_moe_apply",
        solution="torch_npu",
        capability=_CAPABILITY,
        signatures=format_signatures("x", "dense", {torch.bfloat16}),
        traits={
            "weight_dtype": frozenset({"unquant"}),
            "activation": frozenset({"silu", "swiglu"}),
            "routing_mode": frozenset({"precomputed_topk"}),
            "supports_deferred_finalize": frozenset({False}),
            "supports_ep": frozenset({True}),
            "supports_all_to_all_ep": frozenset({False}),
            "ispp_alignment": frozenset({32}),
            "internal_activation_dtype": frozenset({"input"}),
            "supports_bias": frozenset({False}),
        },
        priority=Priority.SPECIALIZED,
        features={"ascend", "cuda_graph"},
        weight_preprocessor=_process_weights,
    )
    def moe_apply(**kwargs):
        return _moe_apply(**kwargs)

    @register_kernel(
        "moe",
        "apply",
        name="ascend_int8_precomputed_moe_apply",
        solution="torch_npu",
        capability=_CAPABILITY,
        signatures=format_signatures("x", "dense", {torch.bfloat16}),
        traits={
            "weight_dtype": frozenset({"int8"}),
            "activation": frozenset({"silu", "swiglu"}),
            "routing_mode": frozenset({"precomputed_topk"}),
            "supports_deferred_finalize": frozenset({False}),
            "supports_ep": frozenset({True}),
            "supports_all_to_all_ep": frozenset({False}),
            "ispp_alignment": frozenset({32}),
            "internal_activation_dtype": frozenset({"int8"}),
            "supports_bias": frozenset({False}),
        },
        priority=Priority.SPECIALIZED,
        features={"ascend", "npu_graph", "w8a8", "nz"},
        weight_preprocessor=_int8_process_weights,
    )
    def int8_moe_apply(**kwargs):
        return _int8_moe_apply(**kwargs)


__all__ = ["moe_apply", "softmax_bias_topk"]
