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

"""Check the 950DT page layout and Full/Reindex-to-attention contracts."""

import sys
from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel_npu.ops.dsv41_attention import (
    _selected_cache,
    selected_attention,
)


@pytest.mark.parametrize("payload,scales", [(512, 16), (256, 32)])
def test_selected_records(payload, scales):
    width = payload + scales
    backing = torch.randint(256, (3, 64 * width + 17), dtype=torch.uint8)
    field = backing[:, 7 : 7 + 64 * width].view(3, 64, width)
    selection = torch.tensor([[130, -1, 130, 2**32 + 17], [65, 192, 0, 4]])
    cache, ids = _selected_cache(
        field, selection, torch.tensor([4, 2]), payload, scales, 128
    )
    assert ids[:, 0, :4].tolist() == [[0, -1, 2, -1], [128, -1, -1, -1]]
    assert (ids[:, :, 4:] == -1).all()
    for dest, slot in [(0, 130), (2, 130), (128, 65)]:
        page, row = divmod(slot, 64)
        page_bytes = backing[page, 7:]
        expected = torch.cat(
            (
                page_bytes[row * payload : (row + 1) * payload],
                page_bytes[
                    64 * payload + row * scales : 64 * payload + (row + 1) * scales
                ],
            )
        )
        torch.testing.assert_close(cache.reshape(-1, width)[dest], expected)


def test_prefill_tiles_and_lse(monkeypatch):
    # Exercise the complete Python adapter on CPU using the vendor tensor ABI.
    # The 950-only tests below replace this stand-in with the native operator.
    seen = []

    def sparse(query, kv, ids, sm_scale, attn_sink):
        assert query.shape[1:] == (64, 512) and ids.shape[1:] == (1, 128)
        assert ids.dtype == torch.int32 and kv.is_contiguous()
        seen.append(query.size(0))
        slots = ids[:, 0].long()
        keys = kv[:, 0][slots.clamp_min(0)].float()
        scores = torch.einsum("thd,tkd->thk", query.float(), keys) * sm_scale
        scores.masked_fill_(slots[:, None, :] < 0, -torch.inf)
        lse = scores.logsumexp(-1)
        result = torch.einsum("thk,tkd->thd", scores.softmax(-1), keys)
        return result.bfloat16(), None, lse.masked_fill(lse.isneginf(), torch.inf)

    monkeypatch.setitem(
        sys.modules,
        "flash_mla",
        SimpleNamespace(BACKEND="npu", flash_mla_sparse_fwd=sparse),
    )
    q = torch.ones(3, 1, 512, dtype=torch.bfloat16)
    kv = torch.zeros(2, 1, 512, dtype=q.dtype)
    kv[0, 0, 0], kv[1, 0, 1] = 1, 2
    ids = torch.tensor([[1, 0, 1], [2**32, -1, -1], [0, -1, -1]])
    lse = torch.empty(3, 1)
    out = torch.empty_like(q)
    result = selected_attention(
        q, None, None, None, None, None, None, None, 1.0, out, 2, None, kv, ids, lse=lse
    )
    denom = torch.tensor([2.0, 1.0, 2.0]).logsumexp(0)
    expected = torch.zeros_like(q)
    expected[0, 0, 0] = (1 - denom).exp()
    expected[0, 0, 1] = 4 * (2 - denom).exp()
    expected[2, 0, 0] = 1
    assert result is out and seen == [2, 1]
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(lse[:, 0], torch.tensor([denom, -torch.inf, 1]))


@pytest.mark.parametrize("workspace", [False, True])
@pytest.mark.parametrize("sink", [False, True])
def test_950_candidate_attention(workspace, sink):
    if (
        not hasattr(torch, "npu")
        or not torch.npu.is_available()
        or "950" not in torch.npu.get_device_name()
    ):
        pytest.skip("requires Ascend 950")
    from tokenspeed_kernel.ops.attention import dsv41

    def tensor(value):
        return torch.tensor(value, device="npu")

    q = torch.zeros(2, 2, 512, dtype=torch.bfloat16, device="npu")
    q[..., 0] = 1
    index = torch.zeros(2, 64, 68, device="npu", dtype=torch.uint8)
    index.flatten(1)[:, 4096:] = 127
    iq = torch.ones(2, 32, 128, device="npu", dtype=q.dtype)
    table = tensor([[1], [1]])
    rows, counts, _, _ = dsv41.index_topk(
        iq,
        iq[:, :, 0].contiguous(),
        index,
        table,
        tensor([1, 0]),
        tensor([[0], [-1]]),
        1,
        0,
        8,
        1,
        256,
        None,
        None,
        None,
    )
    physical = dsv41.global_slots(rows, tensor([1, -1]), tensor([0, 1]), table, 2, 2)
    assert physical.tolist() == [[64], [-1]]
    kv = torch.zeros(2, 512, device="npu", dtype=q.dtype)
    kv[0, 0] = 1
    kv[1, 1] = 6  # Exactly representable with a unit E4M3 group scale.
    swa = torch.zeros(1, 64, 528, device="npu", dtype=torch.uint8)
    history = torch.zeros(2, 64, 288, device="npu", dtype=torch.uint8)
    dsv41.cache_scatter(kv[:1], swa, tensor([3]), "swa")
    dsv41.cache_scatter(kv[1:], history, tensor([64]), "global")
    if workspace:
        ids = dsv41.prefill_indices(
            tensor([[0], [-1]]), rows, physical, slice(0, 2), tensor([1, 1])
        )
        paged = (swa, None, None, None, None, None)
        compact = (kv[:, None], ids)
    else:
        paged = (swa, tensor([[3], [0]]), tensor([1, 0]), history, physical, counts)
        compact = (None, None)
    logits = torch.tensor([1.0, 0.0] + ([0.0] if sink else []))
    expected = torch.zeros_like(q, device="cpu")
    expected[0, :, :2] = (logits.softmax(0)[:2] * torch.tensor([1.0, 6.0])).to(q.dtype)
    lse = None if sink else torch.empty(q.shape[:2], device="npu", dtype=torch.float32)
    out = torch.empty_like(q)
    result = dsv41.selected_attention(
        q,
        *paged,
        torch.zeros(2, device="npu") if sink else None,
        1.0,
        out,
        1,
        None,
        *compact,
        lse=lse
    )
    assert result is out
    torch.testing.assert_close(result.cpu(), expected, atol=0.004, rtol=0.004)
    if lse is not None:
        torch.testing.assert_close(
            lse[0].cpu(), logits.logsumexp(0).expand(2), atol=0.005, rtol=0.005
        )
        assert lse[1].isneginf().all()
