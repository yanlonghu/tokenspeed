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

"""Exercise the 950 index selection and expert layout contracts."""

import sys
from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel_npu.ops import dsv41_index as index
from tokenspeed_kernel_npu.ops import mxfp4_experts as experts


def test_query_encoding_and_rope():
    q = (
        torch.tensor([0.25, 0.75, -1.25, 1.75, 2.5, -3.5, 5, 6])
        .repeat(16)
        .reshape(1, 1, 128)
        .bfloat16()
    )
    data, scales = index.pack_query(q)
    assert data.view(torch.uint8).flatten().tolist() == [32, 74, 228, 118] * 16
    assert scales.view(torch.uint8).flatten().tolist() == [127] * 4
    before = q.clone()
    index.rope_weights(
        q,
        torch.ones(1, 1),
        torch.tensor([-1]),
        torch.cat((torch.zeros(1, 32), torch.ones(1, 32)), 1),
        1,
    )
    torch.testing.assert_close(q[..., 64::2], -before[..., 65::2])
    torch.testing.assert_close(q[..., 65::2], before[..., 64::2])


@pytest.mark.parametrize("native", [False, True])
def test_paged_selection(monkeypatch, native):
    device = "cpu"
    if native:
        if (
            not hasattr(torch, "npu")
            or not torch.npu.is_available()
            or "950" not in torch.npu.get_device_name()
        ):
            pytest.skip("requires Ascend 950")
        device = "npu"
    else:
        # A scalar paged scorer using the first packed key code as its score.
        def dense(q, cache, w, lens, pt, meta, width, req, layout):
            return (
                cache.reshape(3, -1)[:, :4096]
                .reshape(3, 64, 64)[pt.long(), :, 0]
                .flatten(1)
                .float()
            )

        def sparse(q, cache, w, meta, count, size):
            pt, blocks = meta
            scores = dense(q, cache, w, None, pt, None, 0, None, False)
            rows = (blocks.long().unsqueeze(-1) * 8 + torch.arange(8)).flatten(1)
            return scores.gather(1, rows)

        monkeypatch.setitem(
            sys.modules,
            "deep_gemm",
            SimpleNamespace(
                get_paged_mqa_logits_metadata=lambda *args: None,
                fp8_fp4_paged_mqa_logits=dense,
                get_paged_sparse_mqa_logits_metadata=lambda lens, pt, req, page, blocks, *args: (
                    pt,
                    blocks,
                ),
                fp8_fp4_paged_sparse_mqa_logits=sparse,
            ),
        )
        monkeypatch.setitem(
            sys.modules,
            "deep_select",
            SimpleNamespace(
                get_stride_requirement=lambda: (32, 32),
                topk=lambda scores, k, **kwargs: (None, scores.topk(k).indices.int()),
            ),
        )
    # Three page views with a gap between pages. Only row 3 has a nonzero key.
    storage = torch.zeros(3, 64 * 68 + 128, device=device, dtype=torch.uint8)
    cache = storage[:, : 64 * 68].view(3, 64, 68)
    cache.flatten(1)[:, 4096:] = 127
    cache.flatten(1)[2, 3 * 64] = 7
    q = torch.ones(2, 32, 128, device=device, dtype=torch.bfloat16)
    w = torch.ones_like(q[:, :, 0])
    pt = torch.tensor([[2, -1, 1], [5, 0, 1]], device=device)
    lens = torch.tensor([130, 0], device=device)
    args = (q, w, cache, pt, lens)
    scorer = index.index_topk
    if native:
        from tokenspeed_kernel.ops.attention.dsv41 import (
            cache_gather,
            cache_pack,
            cache_scatter,
            cache_unpack,
            index_topk,
        )

        key = torch.zeros((2, 128), dtype=torch.bfloat16, device=device)
        key[:, 0] = 6
        cache_scatter(
            key, cache, torch.tensor([2 * 64 + 3, -1], device=device), "index"
        )
        assert cache.flatten(1)[2, 3 * 64].item() == 7
        read = cache_gather(
            cache, torch.tensor([2 * 64 + 3, -1], device=device), "index", None
        )
        torch.testing.assert_close(read[0], key[0], rtol=0, atol=0)
        assert read[1].count_nonzero().item() == 0
        packed_key = cache_pack(key, "index", None)
        torch.testing.assert_close(
            cache_unpack(packed_key, "index", None), key, rtol=0, atol=0
        )
        scorer = index_topk
    # Even with more output slots than candidate blocks, holes stay invalid.
    _, _, short_blocks, short_counts = scorer(
        *args, None, 1, 32, 8, 2, 256, None, None, None
    )
    assert short_counts.tolist() == [9, 0]
    assert short_blocks[0].tolist() == list(range(8)) + [16] + [-1] * 23
    assert short_blocks[1].tolist() == [-1] * 32
    rows, n, blocks, b = scorer(*args, None, 1, 2, 8, 2, 256, None, None, None)
    assert rows.tolist() == [[3], [-1]] and n.tolist() == [1, 0]
    assert blocks.tolist() == [[0, 16], [-1, -1]] and b.tolist() == [2, 0]
    cb = torch.tensor([[16, 16, 8, -1, 999], [-1] * 5], device=device)
    rows, n, _, _ = scorer(*args, cb, 4, 0, 8, 1, 256, None, None, None)
    assert rows.tolist() == [[128, 129, -1, -1], [-1] * 4] and n.tolist() == [2, 0]


@pytest.mark.parametrize("native", [False, True])
def test_expert_projection_and_ep(monkeypatch, native):
    device = "cpu"
    if native:
        if (
            not hasattr(torch, "npu")
            or not torch.npu.is_available()
            or "950" not in torch.npu.get_device_name()
        ):
            pytest.skip("requires Ascend 950")
        device = "npu"
    else:

        def grouped(a, b, out, layout, **kwargs):
            # Both constant checkpoint matrices use code 2 (1.0), scale 2**-6.
            data, sf = a
            decoded = data.float() * torch.exp2(
                sf.view(torch.uint8).float() - 127
            ).repeat_interleave(32, -1)
            start = 0
            out.zero_()
            for end in layout.tolist():
                out[start:end] = decoded[start:end].sum(1, keepdim=True) / 64
                start = ((end + 15) // 16) * 16

        monkeypatch.setitem(
            sys.modules,
            "deep_gemm",
            SimpleNamespace(
                get_theoretical_mk_alignment_for_contiguous_layout=lambda: 16,
                m_grouped_fp8_fp4_gemm_nt_contiguous=grouped,
            ),
        )

    def tensor(shape, value):
        return torch.full(shape, value, device=device, dtype=torch.uint8)

    hidden = 256
    w = SimpleNamespace(
        w13_weight=tensor((2, 512, 128), 34),
        w13_weight_scale=tensor((2, 512, 8), 119),
        w2_weight=tensor((2, 256, 128), 34),
        w2_weight_scale=tensor((2, 256, 8), 119),
        hidden_size=hidden,
        num_local_experts=2,
        ep_rank=1,
        swiglu_arg=SimpleNamespace(limit=2),
    )
    if not native:
        w.w13_weight_scale.fill_(121)
        w.w2_weight_scale.fill_(121)
    experts.check_weights({}, w)
    x = torch.ones(3, hidden, device=device, dtype=torch.bfloat16)
    ids = torch.tensor([[1, 3], [3, 2], [-1, 8]], device=device)
    weights = torch.tensor([[0.5, 0.5], [0.75, 0.25], [1.0, 1.0]], device=device)
    if native:
        from tokenspeed_kernel.ops.moe import moe_apply, moe_plan, moe_process_weights

        plan = moe_plan(
            "mxfp4",
            activation="swiglu",
            routing_mode="precomputed_topk",
            ep_size=2,
            hidden=256,
            ispp=256,
            swiglu_form="standard",
            activation_clamped=True,
            expert_id_repeats=False,
            num_experts=4,
            top_k=2,
            internal_activation_dtype="fp8",
            fast_math=True,
            combine_order="rank",
            features=frozenset(),
        )
        assert plan["apply_kernel_name"] == "ascend_mxfp8_mxfp4_precomputed_moe_apply"
        moe_process_weights(plan, w)
        y = moe_apply(plan, x, w, None, weights, ids)
    else:
        y = experts.apply({}, x, w, None, weights, ids)
    # For native the projections average 256 columns, so x=1 -> SiLU(1).
    # Group-32 scaling by powers of two preserves E4M3 rounding here.
    projection = 1 if native else 4
    clipped = torch.tensor(min(projection, 2), dtype=torch.float32)
    act = torch.nn.functional.silu(clipped) * clipped
    weighted = (act * weights.cpu()).to(torch.float8_e4m3fn).float()
    expected = (
        weighted.masked_fill((ids.cpu() < 2) | (ids.cpu() >= 4), 0) * projection
    ).sum(1)
    torch.testing.assert_close(
        y.float(),
        x.float() * expected.to(device)[:, None],
        rtol=0,
        atol=0,
    )


def test_route_layout_holes_and_empty_experts():
    ids = torch.tensor([[5, -1, 3], [5, 999, 6], [8, 5, 5]])
    ends, slots, capacity = experts.route_layout(ids, 3, 5, 16)
    assert ends.tolist() == [1, 16, 20, 33, 48]
    live = (ids >= 3) & (ids < 8)
    assert torch.all(slots.reshape_as(ids)[~live] == capacity)
    for expert in (3, 5, 6):
        places = slots.reshape_as(ids)[ids == expert].sort().values
        assert places.tolist() == list(
            range(ends[expert - 3] - places.numel(), ends[expert - 3])
        )


def test_native_mxfp8_routes_match_model_oracle():
    if (
        not hasattr(torch, "npu")
        or not torch.npu.is_available()
        or "950" not in torch.npu.get_device_name()
    ):
        pytest.skip("requires Ascend 950")
    from tokenspeed_kernel.ops.moe.block_scaled import (
        block_scaled_moe_routes,
        block_scaled_moe_routes_plan,
        torch_block_scaled_moe_routes,
    )

    device = torch.device("npu")
    shape = (2, 256, 256)
    generator = torch.Generator().manual_seed(1234)

    def values(shape):
        return (
            torch.randn(shape, generator=generator).to(torch.float8_e4m3fn).to(device)
        )

    def scale(shape):
        return torch.randint(
            122, 126, shape, dtype=torch.uint8, generator=generator
        ).to(device)

    x = torch.randn(3, 256, generator=generator).bfloat16().to(device)
    ids = torch.tensor([[0, 2], [2, 1], [-1, 3]], dtype=torch.int32, device=device)
    gamma = torch.tensor([[0.4, 0.6], [0.8, 0.2], [0, 1]], device=device)
    args = (
        x,
        values((2, 512, 256)),
        scale((2, 512, 8)),
        None,
        None,
        values(shape),
        scale((2, 256, 8)),
        None,
        None,
        gamma,
        ids,
    )
    fmt = ("mxfp8", "mxfp8")
    plan = block_scaled_moe_routes_plan(
        formats=fmt, hidden=256, intermediate=256, device=device, solution=None
    )
    kwargs = dict(
        experts=4,
        expert_start=1,
        gate_cap=2.0,
        up_cap=3.0,
        zero_remote_routes=False,
        fold_slots=True,
        fold_into=None,
    )
    # Run the independent FP32 reference on the CPU.
    cpu = tuple(arg.cpu() if isinstance(arg, torch.Tensor) else arg for arg in args)
    expected = torch_block_scaled_moe_routes(*cpu, formats=fmt, **kwargs)
    result = block_scaled_moe_routes(plan, *args, **kwargs)
    torch.testing.assert_close(result.cpu(), expected, atol=0.005, rtol=0.02)


def test_mxfp8_routes_fold_into_existing_buffer(monkeypatch):
    # With identity projections the inner route product is visible in W2's
    # input. Exercise remote slots, EP offset and both result layouts.
    monkeypatch.setitem(
        sys.modules,
        "deep_gemm",
        SimpleNamespace(get_theoretical_mk_alignment_for_contiguous_layout=lambda: 16),
    )

    def grouped(data, sf, weight, scales, layout):
        if weight.size(1) == 128:
            return data.repeat_interleave(2, -1)
        return data

    monkeypatch.setattr(experts, "_grouped", grouped)

    def quantize(x, fmt):
        assert fmt == "mxfp8"
        return x, None, None

    def activate(x, gamma, gate_cap, up_cap):
        return (x[:, ::2] * gamma[:, None]).bfloat16()

    w13 = torch.zeros(2, 128, 64).to(torch.float8_e4m3fn)
    w2 = torch.zeros(2, 64, 64).to(torch.float8_e4m3fn)
    x = torch.ones(2, 64, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 2], [1, 2]])
    gamma = torch.tensor([[0.25, 0.75], [0.5, 0.125]])
    args = (
        x,
        w13,
        torch.ones(2, 128, 2, dtype=torch.uint8),
        None,
        None,
        w2,
        torch.ones(2, 64, 2, dtype=torch.uint8),
        None,
        None,
        gamma,
        ids,
    )
    kwargs = dict(
        formats=("mxfp8", "mxfp8"),
        experts=4,
        expert_start=1,
        gate_cap=0,
        up_cap=0,
        quantize=quantize,
        activate=activate,
        zero_remote_routes=False,
    )
    rows = experts.mxfp8_routes(*args, fold_slots=False, fold_into=None, **kwargs)
    torch.testing.assert_close(
        rows[:, :, 0], torch.tensor([[0.0, 0.75], [0.5, 0.125]]).bfloat16()
    )
    dest = torch.empty_like(x)
    folded = experts.mxfp8_routes(*args, fold_slots=True, fold_into=dest, **kwargs)
    assert folded.data_ptr() == dest.data_ptr()
    torch.testing.assert_close(folded[:, 0], rows.sum(1))
