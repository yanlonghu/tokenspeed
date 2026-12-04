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

"""DeepSeek V4.1 selected attention using the Ascend build of FlashMLA."""

import torch
import torch.nn.functional as F


def _indices(ids, capacity, lengths, min_width):
    """Mask before narrowing to int32 so wide invalid slots never alias a row."""
    if ids.ndim != 2 or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected integer [queries, selected rows]")
    valid = (ids >= 0) & (ids < capacity)
    if lengths is not None:
        if lengths.shape != ids.shape[:1] or lengths.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError("Expected integer prefix lengths per query")
        valid &= torch.arange(ids.size(1), device=ids.device) < lengths[:, None]
    width = max(min_width, (ids.size(1) + 63) // 64 * 64)
    return F.pad(ids.masked_fill(~valid, -1).int(), (0, width - ids.size(1)), value=-1)


def _selected_cache(cache, slots, lengths, payload, scales, min_width):
    # TokenSpeed pages store two planes. Ascend FlashMLA reads inline scales
    # after each row. Gather only selected byte records into temporary pages.
    width = payload + scales
    if (
        cache.dtype != torch.uint8
        or cache.shape[1:] != (64, width)
        or cache.stride()[1:] != (width, 1)
        or cache.stride(0) < 64 * width
    ):
        raise ValueError(f"Expected page-planar uint8 [pages,64,{width}]")
    ids = _indices(slots, cache.size(0) * 64, lengths, min_width)
    if cache.size(0):
        safe = ids.clamp_min(0).long()
        page, row = safe // 64, safe % 64

        def plane(size, offset):
            return cache.as_strided(
                (cache.size(0), 64, size),
                (cache.stride(0), size, 1),
                cache.storage_offset() + offset,
            )[page, row]

        records = torch.cat((plane(payload, 0), plane(scales, 64 * payload)), dim=-1)
    else:
        records = cache.new_zeros((*ids.shape, width))
    local = torch.arange(ids.numel(), device=ids.device, dtype=torch.int32).view_as(ids)
    return records.view(-1, 64, 1, width), local.masked_fill_(ids < 0, -1).unsqueeze(1)


def selected_attention(
    q,
    swa_cache,
    swa_slots,
    swa_lens,
    global_cache,
    global_slots,
    global_lens,
    attn_sink,
    softmax_scale,
    out,
    query_chunk_size,
    schedule,
    prefill_kv,
    prefill_indices,
    *,
    lse=None,
):
    """Attend jointly to the selected SWA/history rows with the dsv41 operator ABI."""
    import flash_mla

    if flash_mla.BACKEND != "npu":
        raise RuntimeError(
            "Install the Ascend build of DeepSeek FlashMLA for 950DT attention"
        )
    if (
        q.ndim != 3
        or q.shape[-1] != 512
        or q.dtype != torch.bfloat16
        or not 1 <= q.size(1) <= 128
        or query_chunk_size < 1
    ):
        raise ValueError("Expected BF16 [queries,1..128,512] and a positive tile size")
    prefill = prefill_kv is not None
    if prefill != (prefill_indices is not None):
        raise ValueError("Prefill requires both workspace and workspace indices")
    slots = (swa_slots, swa_lens, global_slots, global_lens)
    if prefill:
        if (
            any(t is not None for t in slots)
            or prefill_kv.shape[1:] != (1, 512)
            or prefill_kv.dtype != q.dtype
        ):
            raise ValueError("Expected a compact BF16 [rows,1,512] prefill workspace")
    elif (
        swa_cache is None
        or swa_slots is None
        or swa_lens is None
        or (global_cache is None) != (global_slots is None)
        or (global_cache is None) != (global_lens is None)
    ):
        raise ValueError("Paged KV requires matching cache, slots and lengths")
    if any(
        t is not None and t.device != q.device
        for t in (
            *slots,
            swa_cache,
            global_cache,
            prefill_kv,
            prefill_indices,
            attn_sink,
            out,
            lse,
        )
    ):
        raise ValueError("Selected attention tensors must share a device")
    if any(t is not None and t.size(0) != q.size(0) for t in (*slots, prefill_indices)):
        raise ValueError("Expected one selection per query")
    if out is None:
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
    if out.shape != q.shape or out.dtype != q.dtype or not out.is_contiguous():
        raise ValueError("Expected contiguous BF16 query-shaped output")
    heads = q.size(1)
    padded = 64 if heads <= 64 else 128
    if attn_sink is not None:
        if (
            attn_sink.shape not in ((heads,), (padded,))
            or attn_sink.dtype != torch.float32
        ):
            raise ValueError("Invalid per-head attention sink")
        attn_sink = F.pad(attn_sink[:heads], (0, padded - heads)).contiguous()
    if prefill and prefill_kv.size(0) == 0:
        if lse is not None:
            lse.fill_(-torch.inf)
        return out.zero_()
    if prefill:
        prefill_kv = prefill_kv.contiguous()
    # Bound both head padding and the selected KV scratch in eager prefill/decode.
    tile = min(query_chunk_size, 128)
    for begin in range(0, q.size(0), tile):
        span = slice(begin, begin + tile)
        query = F.pad(q[span], (0, 0, 0, padded - heads)).contiguous()
        if prefill:
            ids = _indices(prefill_indices[span], prefill_kv.size(0), None, 128)
            result, _, native_lse = flash_mla.flash_mla_sparse_fwd(
                query,
                prefill_kv,
                ids.unsqueeze(1),
                sm_scale=softmax_scale,
                attn_sink=attn_sink,
            )
        else:
            cache, ids = _selected_cache(
                swa_cache, swa_slots[span], swa_lens[span], 512, 16, 128
            )
            extra, extra_ids = (
                (None, None)
                if global_cache is None
                else _selected_cache(
                    global_cache, global_slots[span], global_lens[span], 256, 32, 64
                )
            )
            # Ascend's no-split decode needs only tile-local metadata. Shapes of
            # the last tile can differ from the caller's batch-wide schedule.
            meta = (
                schedule
                if schedule is not None and q.size(0) <= tile
                else flash_mla.get_mla_metadata()[0]
            )
            result, native_lse = flash_mla.flash_mla_with_kvcache(
                q=query.unsqueeze(1),
                k_cache=cache,
                block_table=None,
                cache_seqlens=None,
                head_dim_v=512,
                tile_scheduler_metadata=meta,
                num_splits=None,
                softmax_scale=softmax_scale,
                is_fp8_kvcache=True,
                indices=ids,
                attn_sink=attn_sink,
                extra_k_cache=extra,
                extra_indices_in_kvcache=extra_ids,
            )
            result, native_lse = result.squeeze(1), native_lse.squeeze(-1)
        # FlashMLA reports +inf LSE for empty selections. Distributed merges
        # require -inf and a zero-valued partial for those queries.
        empty = native_lse[:, :heads].isposinf()
        out[span].copy_(result[:, :heads].masked_fill(empty.unsqueeze(-1), 0))
        if lse is not None:
            lse[span].copy_(native_lse[:, :heads].masked_fill(empty, -torch.inf))
    return out
