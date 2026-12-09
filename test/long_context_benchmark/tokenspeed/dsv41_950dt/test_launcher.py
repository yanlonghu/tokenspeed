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

import os
import shlex
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "nodes,rank,world,tp,dp",
    [("1", "0", "8", "8", "1"), ("8", "7", "64", "1", "64")],
)
def test_decode_launch_geometry(nodes, rank, world, tp, dp):
    script = Path(__file__).with_name("run.sh")
    env = dict(
        os.environ,
        MODEL_PATH="/model",
        DECODE_NODES=nodes,
        NODE_RANK=rank,
        MASTER_ADDR="node0",
        ASCEND_RT_VISIBLE_DEVICES="0,1,2,3,4,5,6,7",
    )
    commands = subprocess.check_output(
        ["bash", str(script), "decode", "--dry-run"], env=env, text=True
    ).splitlines()
    serve = shlex.split(commands[0])
    for flag, expected in (
        ("--nnodes", nodes),
        ("--world-size", world),
        ("--node-rank", rank),
        ("--attn-tp-size", tp),
        ("--data-parallel-size", dp),
        ("--expert-parallel-size", world),
    ):
        assert serve[serve.index(flag) + 1] == expected
    assert len(commands) == (2 if rank == "0" else 1)
