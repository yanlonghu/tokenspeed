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

"""Ascend 950 paged MXFP4 MQA and DeepSelect for the V4.1 index field."""

import torch
import torch.nn.functional as F

from ._mx import mx_groups


def pack_query(q):
    y, scales = mx_groups(q, 6, 6 * 2.0**-126)
    a = y.abs()
    code = (
        (a > 0.25).int()
        + (a >= 0.75)
        + (a > 1.25)
        + (a >= 1.75)
        + (a > 2.5)
        + (a >= 3.5)
        + (a > 5)
        + (torch.signbit(y).int() << 3)
    )
    packed = (code[..., ::2] | (code[..., 1::2] << 4)).to(torch.int8)
    return packed.contiguous().unsqueeze(1), scales.contiguous().view(
        torch.int16
    ).unsqueeze(1)


def rope_weights(q, weights, positions, cache, scale):
    cos, sin = cache[positions.long().clamp_min(0)].unsqueeze(1).chunk(2, -1)
    tail = q[..., 64:].float()
    even, odd = tail[..., ::2], tail[..., 1::2]
    q[..., 64:].copy_(
        torch.stack((even * cos - odd * sin, odd * cos + even * sin), -1).flatten(-2)
    )
    return q, (weights.float() * scale).bfloat16().contiguous()


def sparse_geometry(candidates, table, lengths, pages):
    # Give each candidate its own logical page. The schedule then receives a
    # strictly increasing, fully populated block list even with holes/padding.
    blocks = (
        F.pad(candidates.long(), (0, -candidates.size(1) % 8), value=-1).sort(1).values
    )
    page = table.gather(1, (blocks // 8).clamp(0, table.size(1) - 1))
    valid = (
        (blocks >= 0)
        & (blocks < (lengths[:, None].long() + 7) // 8)
        & (page >= 0)
        & (page < pages)
    )
    valid[:, 1:] &= blocks[:, 1:] != blocks[:, :-1]
    lane = torch.arange(blocks.size(1), device=blocks.device, dtype=torch.int32)
    schedule_blocks = (8 * lane + blocks.remainder(8)).int().contiguous()
    rows = (
        blocks.clamp(0, table.size(1) * 8 - 1).unsqueeze(-1) * 8
        + torch.arange(8, device=blocks.device)
    ).flatten(1)
    keep = valid.repeat_interleave(8, 1) & (rows < lengths[:, None])
    return page.clamp(0, pages - 1).int().contiguous(), schedule_blocks, rows, keep


def select_ids(scores, rows, k):
    import deep_select

    width = scores.size(1)
    align = deep_select.get_stride_requirement()[0] // scores.element_size()
    stride = ((width + align - 1) // align) * align
    if scores.stride(1) != 1 or scores.stride(0) % align:
        scores = F.pad(scores.contiguous(), (0, stride - width), value=-torch.inf)[
            :, :width
        ]
    _, picks = deep_select.topk(
        scores,
        min(k, width),
        sorted_index=True,
        indices_type=torch.int32,
        idx_oob_fill_value=-1,
        return_value=False,
    )
    picks = picks.long()
    valid = (picks >= 0) & (picks < width)
    picks = picks.clamp(0, width - 1)
    valid &= scores.gather(1, picks) != -torch.inf
    ids = rows.expand(scores.size(0), -1).gather(1, picks)
    sentinel = torch.iinfo(torch.int32).max
    ids = ids.masked_fill(~valid, sentinel).sort(1).values
    ids = ids.masked_fill(ids == sentinel, -1).int()
    if width < k:
        ids = F.pad(ids, (0, k - width), value=-1)
    return ids, valid.sum(1, dtype=torch.int32)


def index_topk(
    q,
    weights,
    cache,
    table,
    lengths,
    candidates,
    topk,
    candidate_topk,
    candidate_block_size,
    query_chunk_size,
    score_chunk_size,
    process_group,
    out,
    index_metadata,
):
    import deep_gemm

    tokens = q.size(0)
    shards = (
        torch.distributed.get_world_size(process_group)
        if process_group is not None
        else 1
    )
    if (
        candidate_block_size != 8
        or not 1 <= topk <= 512
        or not 0 <= candidate_topk <= 2048
        or query_chunk_size <= 0
        or score_chunk_size <= 0
        or score_chunk_size % 8
        or q.shape != (tokens, 32 // shards, 128)
        or 32 % shards
        or weights.shape != q.shape[:2]
        or cache.shape[1:] != (64, 68)
        or cache.dtype != torch.uint8
        or cache.stride()[1:] != (68, 1)
        or cache.stride(0) < 4352
        or cache.stride(0) % 4
        or table.ndim != 2
        or table.size(0) != tokens
        or lengths.shape != (tokens,)
        or (
            candidates is not None
            and (
                candidates.ndim != 2
                or candidates.size(0) != tokens
                or candidates.size(1) > 2048
                or candidate_topk
            )
        )
    ):
        raise ValueError("Unsupported Ascend V4.1 index geometry")
    integers = [table, lengths] + ([] if candidates is None else [candidates])
    if (
        any(t.dtype not in (torch.int32, torch.int64) for t in integers)
        or q.dtype != torch.bfloat16
        or weights.dtype not in (torch.bfloat16, torch.float32)
        or any(t.device != q.device for t in [weights, cache, *integers])
    ):
        raise ValueError("Invalid index tensor device or dtype")
    shapes = [(tokens, topk), (tokens,), (tokens, candidate_topk), (tokens,)]
    if out is None:
        out = tuple(torch.empty(s, device=q.device, dtype=torch.int32) for s in shapes)
    if len(out) != 4 or any(
        t.shape != s
        or t.device != q.device
        or t.dtype != torch.int32
        or not t.is_contiguous()
        for t, s in zip(out, shapes)
    ):
        raise ValueError("Invalid index output buffers")
    for t, value in zip(out, (-1, 0, -1, 0)):
        t.fill_(value)
    width = table.size(1) * 64
    if (
        not tokens
        or not width
        or not cache.size(0)
        or (candidates is not None and not candidates.size(1))
    ):
        return out
    if width >= (1 << 31) or (candidates is None and width >= (1 << 21)):
        raise ValueError("Index width exceeds Ascend kernel capacity")
    score_width = width if candidates is None else ((candidates.size(1) + 7) // 8) * 64
    chunk = min(query_chunk_size, max(1, (8 << 20) // score_width))
    for start in range(0, tokens, chunk):
        tile = slice(start, min(tokens, start + chunk))
        values = q[tile]
        w = weights[tile].bfloat16().contiguous()
        if shards > 1:
            local = torch.cat((values, w.unsqueeze(-1)), -1).contiguous()
            gathered = [torch.empty_like(local) for _ in range(shards)]
            torch.distributed.all_gather(gathered, local, group=process_group)
            joined = torch.cat(gathered, 1)
            values, w = joined[..., :-1], joined[..., -1].contiguous()
        packed = pack_query(values)
        lens = lengths[tile].clamp(0, width).int().contiguous()
        req = torch.arange(lens.numel(), device=q.device, dtype=torch.int32)
        pt = table[tile]
        if candidates is None:
            safe = pt.clamp(0, cache.size(0) - 1).int().contiguous()
            meta = deep_gemm.get_paged_mqa_logits_metadata(lens[:, None], 32, req)
            scores = deep_gemm.fp8_fp4_paged_mqa_logits(
                packed,
                cache.unsqueeze(2),
                w,
                lens[:, None],
                safe,
                meta,
                width,
                req,
                False,
            )
            rows = torch.arange(width, device=q.device)[None, :]
            keep = ((pt >= 0) & (pt < cache.size(0))).repeat_interleave(64, 1) & (
                rows < lens[:, None]
            )
        else:
            safe, blocks, rows, keep = sparse_geometry(
                candidates[tile], pt, lens, cache.size(0)
            )
            meta = deep_gemm.get_paged_sparse_mqa_logits_metadata(
                torch.full_like(lens, blocks.size(1) * 64),
                safe,
                req,
                64,
                blocks,
                packed[0].dtype,
                8,
            )
            scores = deep_gemm.fp8_fp4_paged_sparse_mqa_logits(
                packed, cache.unsqueeze(2), w, meta, blocks.size(1), 8
            )
        scores = scores.masked_fill(~keep, -torch.inf)
        out[0][tile], out[1][tile] = select_ids(scores, rows, topk)
        if candidate_topk:
            maxima = scores.unflatten(1, (-1, 8)).amax(-1).float()
            block_ids = rows[:, ::8] // 8
            latest = (lens[:, None] - 1) // 8
            maxima.masked_fill_(
                (block_ids == latest) & (maxima > -torch.inf), torch.inf
            )
            out[2][tile], out[3][tile] = select_ids(maxima, block_ids, candidate_topk)
    return out
