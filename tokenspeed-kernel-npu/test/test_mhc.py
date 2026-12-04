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

"""Ascend V4.1 shifted mHC eligibility and numerical parity."""

import pytest
import torch
from tokenspeed_kernel_npu.ops.mhc import supports_shifted_mhc
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode


def _inputs(rows, hidden, device):
    def rand(*shape, dtype=torch.float32):
        return torch.randn(shape, dtype=dtype, device=device)

    x = rand(rows, hidden, dtype=torch.bfloat16)
    return (
        x,
        rand(rows, 4, hidden, dtype=torch.bfloat16),
        rand(rows, 4).sigmoid(),
        rand(rows, 4).sigmoid() * 2,
        rand(rows, 4, 4).softmax(-1),
        rand(24, 4 * hidden) * 0.01,
        rand(3),
        rand(24),
        rand(hidden, dtype=torch.bfloat16),
    )


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_other_devices_decline_ascend_mhc(device):
    tensors = _inputs(1, 5120, "meta")
    mode = FakeTensorMode()
    tensors = [FakeTensor(mode, tensor, torch.device(device)) for tensor in tensors]
    assert not supports_shifted_mhc(*tensors[:-1], 3, tensors[-1])


@pytest.mark.parametrize("rows", [1, 97])
def test_model_boundary_and_graph_replay(rows):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name():
        pytest.skip("requires Ascend 950")
    pytest.importorskip("deep_gemm")
    from tokenspeed_kernel.numerics.torch.residual import (
        torch_mhc_apply_pre,
        torch_mhc_mixes,
        torch_mhc_post,
    )
    from tokenspeed_kernel.ops.residual import try_mhc_shifted_post_pre_norm

    torch.manual_seed(41)
    x, residual, pre, post, comb, weight, scale, base, norm = _inputs(rows, 5120, "npu")

    def run():
        return try_mhc_shifted_post_pre_norm(
            x,
            residual,
            pre,
            post,
            comb,
            weight,
            scale,
            base,
            1e-5,
            1e-6,
            20,
            norm,
            1e-5,
        )

    def check(result):
        assert result is not None
        r = torch_mhc_post(x.cpu(), residual.cpu(), post.cpu(), comb.cpu())
        y = torch_mhc_apply_pre(r, pre.cpu(), norm_weight=norm.cpu(), norm_eps=1e-5)
        mixes = torch_mhc_mixes(
            r, weight.cpu(), scale.cpu(), base.cpu(), 1e-5, 1e-6, 20
        )
        for actual, expected in zip(result, (r, y, *mixes), strict=True):
            torch.testing.assert_close(actual.cpu(), expected, atol=0.02, rtol=0.01)

    check(run())
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = run()
    x.neg_()
    pre.mul_(0.5)
    graph.replay()
    check(outputs)
