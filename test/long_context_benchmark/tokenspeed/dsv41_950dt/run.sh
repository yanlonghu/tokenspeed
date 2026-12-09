#!/usr/bin/env bash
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

# One launcher per node; only node zero runs the HTTP workload.
set -euo pipefail
fail() { echo "$*" >&2; exit 2; }
mode=${1:-}
[[ $mode == prefill || $mode == decode ]] || fail "Usage: run.sh prefill|decode [--dry-run]"
[[ $# -le 2 && ( $# -eq 1 || $2 == --dry-run ) ]] || fail "Expected --dry-run or no second argument"
dry=${2:-}
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${MODEL_PATH:?Set MODEL_PATH to the local DeepSeek-V4.1-Flash checkpoint directory}"
port=${PORT:-8000}
# An eight-card decode smoke run uses the same TP/EP layout as local prefill.
nodes=1
if [[ $mode == decode ]]; then
    nodes=${DECODE_NODES:-8}
    [[ $nodes == 1 || $nodes == 8 ]] || fail "Set DECODE_NODES to 1 (smoke) or 8 (64-card run)"
fi
if [[ $nodes == 1 ]]; then
    world=8; tp=8; dp=1; rank=${NODE_RANK:-0}; master=${MASTER_ADDR:-127.0.0.1}
else
    world=64; tp=1; dp=64
    rank=${NODE_RANK:?Set NODE_RANK to 0..7}; master=${MASTER_ADDR:?Set MASTER_ADDR to the reachable node-zero address}
fi
[[ $rank =~ ^[0-7]$ ]] && (( rank < nodes )) || fail "Invalid NODE_RANK for $mode"
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
[[ $ASCEND_RT_VISIBLE_DEVICES =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*)){7}$ ]] || fail "Expected eight local NPU IDs"
IFS=, read -ra devices <<< "$ASCEND_RT_VISIBLE_DEVICES"
[[ -z $(printf '%s\n' "${devices[@]}" | sort | uniq -d) ]] || fail "Duplicate NPU IDs"
export TORCH_DEVICE_BACKEND_AUTOLOAD=1
serve=(python3 -m tokenspeed.cli serve --model "$MODEL_PATH" --served-model-name dsv41-950dt
       --device npu --dtype bfloat16 --attention-backend deepseek_v41 --sampling-backend greedy
       --trust-remote-code --language-model-only --disable-prefill-graph --enforce-eager --disable-pdl
       --disable-kvstore --disable-prefix-caching --disable-autotune
       --engram-host-table --engram-host-table-alloc mmap
       --world-size "$world" --nnodes "$nodes" --node-rank "$rank" --nprocs-per-node 8
       --dist-init-addr "$master:${MASTER_PORT:-29500}" --attn-tp-size "$tp" --dense-tp-size "$tp"
       --data-parallel-size "$dp" --moe-tp-size 1 --expert-parallel-size "$world"
       --max-model-len "${MAX_MODEL_LEN:-135168}" --max-num-seqs "${MAX_NUM_SEQS:-256}"
       --chunked-prefill-size "${CHUNKED_PREFILL_SIZE:-4096}" --host 0.0.0.0 --port "$port")
bench=(python3 "$here/workload.py" "$mode" "http://127.0.0.1:$port"
       --prefill-lengths ${PREFILL_LENGTHS:-2048 4096 8192 16384 32768}
       --decode-context "${DECODE_CONTEXT:-131072}" --decode-tokens "${DECODE_TOKENS:-128}"
       --concurrencies ${CONCURRENCIES:-8 16 32 64 128 256})
printf '%q ' "${serve[@]}"; echo
if (( rank == 0 )); then printf '%q ' "${bench[@]}"; echo; fi
[[ $dry == --dry-run ]] && exit 0
[[ -r "$MODEL_PATH/config.json" ]] || fail "Cannot read $MODEL_PATH/config.json on this node"
python3 - <<'PY'
import torch, torch_npu, deep_gemm, deep_select, flash_mla
if torch.npu.device_count()!=8 or not all("950" in torch.npu.get_device_name(i) for i in range(8)):
    raise SystemExit("Expected eight visible Ascend 950 NPUs")
if flash_mla.BACKEND!="npu":
    raise SystemExit("Install the Ascend build of FlashMLA")
PY
root=${RESULTS_DIR:-"$PWD/results-950dt"}
mkdir -p "$root"
logdir=$(mktemp -d "$root/$mode-node$rank-XXXXXXXX")
echo "Logs and results: $logdir"
if (( rank != 0 )); then
    exec "${serve[@]}" > >(tee "$logdir/server.log") 2>&1
fi
if curl -fsS --max-time 2 "http://127.0.0.1:$port/readiness" >/dev/null 2>&1; then
    fail "Another ready server is already listening on port $port"
fi
"${serve[@]}" >"$logdir/server.log" 2>&1 &
pid=$!
cleanup() { kill -TERM "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; }
trap cleanup EXIT
trap 'exit 130' INT TERM
deadline=$((SECONDS+${STARTUP_TIMEOUT:-3600}))
until curl -fsS --max-time 3 "http://127.0.0.1:$port/readiness" >/dev/null 2>&1; do
    if ! kill -0 "$pid" 2>/dev/null || (( SECONDS >= deadline )); then
        tail -50 "$logdir/server.log" >&2; fail "TokenSpeed failed to become ready"
    fi
    sleep 3
done
"${bench[@]}" | tee "$logdir/results.jsonl"
