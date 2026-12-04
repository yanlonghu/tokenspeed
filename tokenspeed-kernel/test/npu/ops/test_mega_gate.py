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

"""Compare the Ascend fused router with independent FP32 routing."""

import pytest
import torch
from tokenspeed_kernel.ops.moe import moe_topk
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.selection import NoKernelFoundError

pytestmark = pytest.mark.skipif(
    not current_platform().is_npu or "950" not in current_platform().device_name,
    reason="requires Ascend 950",
)


def _route(x, weight, bias, renormalize):
    return moe_topk(
        None,
        6,
        "sqrt_softplus",
        "topk",
        renormalize,
        1.5,
        correction_bias=bias,
        hidden_states=x,
        gate_weight=weight,
        solution="deep_gemm",
    )


@pytest.mark.parametrize("biased", [False, True])
@pytest.mark.parametrize("rows", [0, 1, 8])
def test_mega_gate(rows, biased):
    pytest.importorskip("deep_gemm")
    # Exactly representable projections keep all expert rankings distinct.
    x = torch.zeros(rows, 5120, dtype=torch.bfloat16)
    x[:, 0] = 1
    weight = torch.zeros(256, 5120, dtype=torch.bfloat16)
    weight[:, 0] = torch.arange(256) / 32
    bias = -torch.arange(256).float() / 8 if biased else None
    scores = torch.nn.functional.softplus(x.float() @ weight.float().T).sqrt()
    expected_ids = (scores if bias is None else scores + bias).topk(6).indices
    selected = scores.gather(1, expected_ids)
    expected = selected / selected.sum(1, keepdim=True) * 1.5

    weights, ids = _route(
        x.npu(), weight.npu(), None if bias is None else bias.npu(), True
    )
    ids, order = ids.cpu().long().sort(1)
    expected_ids, expected_order = expected_ids.sort(1)
    torch.testing.assert_close(ids, expected_ids)
    torch.testing.assert_close(
        weights.cpu().gather(1, order),
        expected.gather(1, expected_order),
        atol=1e-5,
        rtol=1e-5,
    )


def test_mega_gate_rejects_unnormalized_weights():
    pytest.importorskip("deep_gemm")
    x = torch.zeros(1, 5120, dtype=torch.bfloat16, device="npu")
    weight = torch.zeros(256, 5120, dtype=torch.bfloat16, device="npu")
    with pytest.raises(NoKernelFoundError):
        _route(x, weight, None, False)
