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

"""BF16 shifted Mega-mHC boundary for Ascend 950."""

from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def _provider():
    try:
        import deep_gemm
    except (ImportError, OSError):
        return None
    if all(
        callable(getattr(deep_gemm, name, None))
        for name in ("get_npu_arch", "get_num_sms", "mega_mhc")
    ):
        return deep_gemm
    return None


def supports_shifted_mhc(
    x, residual, pre, post, comb, weight, scale, base, sinkhorn_iters, norm_weight
):
    if x.device.type != "npu" or x.ndim != 2 or sinkhorn_iters < 1:
        return False
    rows, hidden = x.shape
    if not (0 < rows < 2**31 and hidden > 0 and hidden % 1024 == 0):
        return False
    tensors = (
        (x, (rows, hidden), torch.bfloat16),
        (residual, (rows, 4, hidden), torch.bfloat16),
        (pre, (rows, 4), torch.float32),
        (post, (rows, 4), torch.float32),
        (comb, (rows, 4, 4), torch.float32),
        (weight, (24, 4 * hidden), torch.float32),
        (scale, (3,), torch.float32),
        (base, (24,), torch.float32),
        (norm_weight, (hidden,), torch.bfloat16),
    )
    if any(
        t.shape != shape
        or t.dtype != dtype
        or t.device != x.device
        or not t.is_contiguous()
        for t, shape, dtype in tensors
    ):
        return False
    provider = _provider()
    # Check the current DeepGEMM core budget; EP overlap can change it.
    return (
        provider is not None
        and provider.get_npu_arch() == 3510
        and provider.get_num_sms() == 32
    )


def shifted_post_pre_norm(
    x,
    residual,
    pre,
    post,
    comb,
    weight,
    scale,
    base,
    rms_eps,
    hc_eps,
    sinkhorn_iters,
    norm_weight,
    norm_eps,
):
    from deep_gemm import mega_mhc

    new_residual, normalized = torch.empty_like(residual), torch.empty_like(x)
    next_pre, next_post, next_comb = (torch.empty_like(t) for t in (pre, post, comb))
    mega_mhc(
        x=x,
        residual=residual,
        shifted_prev_mix=pre.unsqueeze(-1),
        post_mix=post.unsqueeze(-1),
        comb_res_mix=comb,
        fn=weight,
        mix_scales=scale,
        mix_bases=base,
        hc_mult=4,
        hc_norm_eps=rms_eps,
        hc_pre_eps=hc_eps,
        hc_post_scale=2.0,
        sinkhorn_eps=hc_eps,
        num_sinkhorn_iters=sinkhorn_iters,
        rmsnorm_weight=norm_weight,
        rmsnorm_eps=norm_eps,
        rmsnorm_scale=1.0,
        new_residual=new_residual,
        new_prev_mix=next_pre.unsqueeze(-1),
        new_post_mix=next_post.unsqueeze(-1),
        new_comb_res_mix=next_comb,
        y_bf16=normalized,
    )
    return new_residual, normalized, next_pre, next_post, next_comb
