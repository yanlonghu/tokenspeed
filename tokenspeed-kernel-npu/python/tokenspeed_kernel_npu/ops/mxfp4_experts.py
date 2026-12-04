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

"""DeepGEMM-Ascend block-scaled routed experts with checkpoint-native weights."""

import torch
import torch.nn.functional as F

from ._mx import mx_groups


def route_layout(ids, expert_lo, experts, alignment):
    """Return DeepGEMM padded group ends, per-route slots and a static row capacity."""
    local = ids.long().flatten() - expert_lo
    valid = (local >= 0) & (local < experts)
    ordered, perm = local.masked_fill(~valid, experts).sort()
    bounds = torch.searchsorted(ordered, torch.arange(experts + 1, device=ids.device))
    counts = bounds.diff()
    rounded = ((counts + alignment - 1) // alignment) * alignment
    starts = rounded.cumsum(0) - rounded
    layout = (starts + counts).int()
    offsets = starts - bounds[:-1]
    slots = (
        torch.arange(ids.numel(), device=ids.device)
        + offsets[ordered.clamp_max(experts - 1)]
    )
    # A static upper bound avoids synchronizing device counts during capture.
    capacity = (
        (ids.numel() + min(ids.numel(), experts) * (alignment - 1)) // alignment
    ) * alignment
    slots = slots.masked_fill(ordered == experts, capacity)
    return layout, torch.empty_like(slots).scatter_(0, perm, slots), capacity


def _expand(x, ids, expert_start, experts):
    import deep_gemm

    alignment = deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout()
    layout, slots, capacity = route_layout(ids, expert_start, experts, alignment)
    # Nonlocal routes share a scratch row outside the native GEMM's extent.
    expanded = x.new_zeros((capacity + 1, x.size(1)))
    expanded.index_copy_(0, slots, x.repeat_interleave(ids.size(1), dim=0))
    return expanded[:-1], layout, slots


def _restore(y, slots):
    return y[slots.clamp_max(y.size(0) - 1)].masked_fill(
        (slots == y.size(0))[:, None], 0
    )


def check_weights(plan, w):
    hidden = w.hidden_size
    intermediate = w.w13_weight.shape[1] // 2
    for value, scale, n, k in (
        (w.w13_weight, w.w13_weight_scale, 2 * intermediate, hidden),
        (w.w2_weight, w.w2_weight_scale, hidden, intermediate),
    ):
        if (
            k % 64
            or value.shape != (w.num_local_experts, n, k // 2)
            or scale.shape != (w.num_local_experts, n, k // 32)
            or value.dtype != torch.uint8
            or scale.dtype != torch.uint8
            or not value.is_contiguous()
            or not scale.is_contiguous()
        ):
            raise ValueError(
                "Expected contiguous MXFP4 weights and group-32 UE8M0 scales with K divisible by 64"
            )


def _project(x, weight, scales, layout):
    normalized, sf = mx_groups(x, 448, 1e-4)
    return _grouped(
        normalized.to(torch.float8_e4m3fn), sf, weight.view(torch.int8), scales, layout
    )


def _grouped(data, sf, weight, scales, layout):
    import deep_gemm

    out = torch.empty(
        (data.size(0), weight.size(1)), device=data.device, dtype=torch.bfloat16
    )
    deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
        (data, sf.contiguous().view(torch.int16)),
        (weight, scales.view(torch.int16)),
        out,
        layout,
        recipe=(1, 1, 32),
        use_psum_layout=True,
    )
    return out


def apply(
    plan,
    x,
    w,
    router_logits,
    topk_weights=None,
    topk_ids=None,
    num_tokens_global=None,
    max_num_tokens_per_gpu=None,
    do_finalize=True,
    enable_pdl=False,
):
    if not do_finalize or topk_ids is None or topk_weights is None:
        raise ValueError("Ascend MXFP4 requires finalized, precomputed routes")
    if (
        x.ndim != 2
        or x.size(1) != w.hidden_size
        or x.dtype != torch.bfloat16
        or topk_ids.ndim != 2
        or topk_ids.size(0) != x.size(0)
        or topk_ids.size(1) == 0
        or topk_ids.dtype not in (torch.int32, torch.int64)
        or topk_weights.shape != topk_ids.shape
        or topk_ids.device != x.device
        or topk_weights.device != x.device
    ):
        raise ValueError("Invalid Ascend MXFP4 activations or routes")
    if not x.size(0):
        return torch.empty_like(x)
    expanded, layout, slots = _expand(
        x, topk_ids, w.ep_rank * w.num_local_experts, w.num_local_experts
    )
    gate, up = (
        _project(expanded, w.w13_weight, w.w13_weight_scale, layout)
        .float()
        .chunk(2, -1)
    )
    limit = getattr(getattr(w, "swiglu_arg", None), "limit", None)
    if limit is not None:
        gate = gate.clamp_max(limit)
        up = up.clamp(-limit, limit)
    gamma = _route_weights(topk_weights, slots, expanded.size(0))
    hidden = (F.silu(gate) * up) * gamma[:, None]
    y = _project(hidden, w.w2_weight, w.w2_weight_scale, layout)
    routed = _restore(y, slots).view(*topk_ids.shape, x.size(1))
    return routed.sum(1, dtype=torch.float32).to(x.dtype)


def _route_weights(weights, slots, capacity):
    gamma = weights.new_zeros(capacity + 1)
    gamma.index_copy_(0, slots, weights.flatten())
    return gamma[:-1]


def mxfp8_routes(
    x,
    w13,
    s13,
    a13,
    d13,
    w2,
    s2,
    a2,
    d2,
    weights,
    ids,
    *,
    formats,
    experts,
    expert_start,
    gate_cap,
    up_cap,
    zero_remote_routes,
    fold_slots,
    fold_into,
    quantize,
    activate
):
    if fold_into is not None and not isinstance(fold_into, torch.Tensor):
        raise ValueError("Ascend routes support tensor fold destinations only")
    intermediate = w2.size(2)
    for weight, scale, n, k in (
        (w13, s13, 2 * intermediate, x.size(1)),
        (w2, s2, x.size(1), intermediate),
    ):
        if (
            weight.shape != (w13.size(0), n, k)
            or weight.dtype != torch.float8_e4m3fn
            or scale.shape != (w13.size(0), n, k // 32)
            or scale.dtype != torch.uint8
            or k % 64
            or not weight.is_contiguous()
            or not scale.is_contiguous()
            or weight.device != x.device
            or scale.device != x.device
        ):
            raise ValueError("Expected contiguous MXFP8 experts and raw UE8M0 scales")
    if x.size(0):
        expanded, layout, slots = _expand(x, ids, expert_start, w13.size(0))
        values, sf, _ = quantize(expanded, "mxfp8")
        gate_up = _grouped(values, sf, w13, s13, layout)
        gamma = _route_weights(weights, slots, expanded.size(0))
        hidden = activate(gate_up, gamma, gate_cap, up_cap)
        values, sf, _ = quantize(hidden, "mxfp8")
        rows = _restore(_grouped(values, sf, w2, s2, layout), slots).view(
            *ids.shape, x.size(1)
        )
    else:
        rows = x.new_empty((*ids.shape, x.size(1)))
    if not fold_slots:
        return rows
    folded = torch.zeros_like(x, dtype=torch.float32)
    for slot in range(ids.size(1)):
        folded.add_(rows[:, slot])
    result = folded.bfloat16() if fold_into is None else fold_into.copy_(folded)
    return result.unsqueeze(1)
