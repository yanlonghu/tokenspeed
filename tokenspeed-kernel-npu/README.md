# TokenSpeed-Kernel-NPU

TokenSpeed-Kernel-NPU contains the Ascend-specific implementations used by
TokenSpeed. Applications import operators from `tokenspeed-kernel`, which owns
registration and dispatch to this package.

Implementations include paged MHA, dense and sparse MLA, DSA, normalization,
RoPE, activation and GEMM operations, MoE, W4A4, sampling, and context-parallel
cache transport. See the [operator sources](python/tokenspeed_kernel_npu/ops).
Some paths require additional `flash_ops`/OPP operators; having an implementation
in this package does not mean every model or configuration is covered by CI.

## Development environment

The ARM64/Python 3.12 model-CI path uses a prepared Ascend runner environment.
The published [NPU runner image](https://hub.docker.com/r/lightseekorg/tokenspeed-runner-npu)
provides this stack:

| Component | Version |
| --- | --- |
| CANN | 9.2.0 |
| PyTorch / TorchNPU | 2.13.0+cpu / 2.13.0 |
| Triton / Triton-Ascend | 3.6.0 / 3.6.0 |
| Transformers | 5.12.0 |
| Apache TVM FFI | 0.1.13.post3 |
| protobuf | 6.33.5 |
| pytest | >=8.3.2,<9 |

Use a compatible Ascend host driver and expose the allocated NPU devices to the
environment. PyTorch's `+cpu` build is intentional: TorchNPU supplies the NPU
backend. For an existing prepared environment, run from the repository root:

```bash
# Source the matching CANN environment if your container has not done so.
source "${ASCEND_HOME_PATH:?Set ASCEND_HOME_PATH to your CANN installation}/set_env.sh"
bash test/ci_system/install_deps_npu.sh
export PYTHONPATH="$PWD/python:$PWD/tokenspeed-kernel/python:$PWD/tokenspeed-kernel-npu/python:$PWD/tokenspeed-scheduler/python${PYTHONPATH:+:$PYTHONPATH}"
python3 -m tokenspeed.cli serve --help
```

[The model installer](../test/ci_system/install_deps_npu.sh) preserves the image's
accelerator packages, protobuf and pytest, installs runtime dependencies from
`python/pyproject.toml`, and builds the native engine from the same checkout.
It selects CPU torchvision to match CPU torch and checks `PreTrainedModel`
imports before serving. A CUDA-linked torchvision wheel can otherwise fail
with `operator torchvision::nms does not exist` on this stack.
The runtime and kernel modules are loaded through `PYTHONPATH`; the installer
does not install the runtime or NPU kernel package in editable mode. It assumes
the compatible image packages are already present and does not install CANN or
the host driver. Keep the image's pytest 8 requirement for Triton-Ascend instead
of replacing it with the runtime project's development-test pin.

The standalone [package metadata](pyproject.toml) still pins Triton-Ascend
3.2.1 for the older stack. Do not run an unconstrained package install over the
model-CI environment above; use the source paths instead.

For the optional Ascend Memory Saver package, PTA requirements and startup
instructions, see the [serving guide](../docs/serving/ascend-memory-saver.md).

## Operator behavior and optional dependencies

Per-head Q/K normalization uses native RMSNorm. RoPE supports K-only updates
and casts only the cache rows selected by the current positions. Block-draft
MHA dispatch exposes a `block_draft` trait so providers can register noncausal
block implementations. Decode and schedule calls require an explicit
`block_draft` value: `False` for ordinary decode and `True` for draft blocks.

LongCat OE host-table registration and packed lookup use the `custom` Torch
namespace supplied by the unified `flash_ops` `.run` installation. Source that
installation's environment script before starting the engine. Missing current
operators fail during model preparation; retired namespace aliases are not used.

The BF16 local-expert chain keeps FP32 router coefficients through
FinalizeRouting. Expert GEMM inputs, weights and outputs remain BF16; routing
coefficients are not rounded to BF16 before the weighted sum.

The runtime's unclamped `SiluAndMul` uses the fused NPU SwiGLU operator through
`tokenspeed-kernel`, including shared-expert FFNs. Clamped activations keep
the native FP32 calculation; FP8 output is unsupported on NPU.

RMSNorm accepts FP32 checkpoint scales with BF16 activations. It promotes mixed
inputs for the CANN operation and returns the activation dtype, preserving the
caller's output buffer and residual storage.

The Ascend plugin prepares a `W4A4GroupedPlan` for Prefill. Fused Decode and
Prefill share the weights for NN checkpoints. For an NT checkpoint the loader
keeps Decode's NZ layout and also packs the output channels into INT4 words
for Prefill GMM.
Prefill encodes official GMM scales once and executes Cube FlatQuant before
official InitRouting, GMM13, SwiGLU, Cube FlatQuant, GMM2, and FinalizeRouting.
The caller supplies token-major expert IDs, route weights, and its local
expert interval. InitRouting copies packed INT4 bytes and FP32 scales with
one permutation; group-aware consumers skip unused capacity rows. No token
padding is added. Both NZ orientations are supported. This is an explicit
composed implementation, not
a fallback when the fused decode kernel rejects a shape. Official GMM's BF16
epilogue has different intermediate rounding from fused vector dequantization.

Ascend BF16 DSA Prefill uses `mlp_lightning_indexer` (FP32 score weights)
and `sparse_mla_attention_prefill`. Build both OPP operators alongside the
existing Decode operators. Prefill keeps token-local queries and all heads;
there is no query/output AllToAll or TopK/LSE exchange. Persistent KV remains
owner-sharded.

Index-K RMS normalization uses the checkpoint's `rms_norm_eps` in both the
composed path and the fused Decode prologue.

The CANN 9.0/A2 CP runtime uses an isolated official HCCL process group.
The packaged `custom::npu_dsa_cp_metadata.out` operator prepares compact page
tables, cumulative lengths, causal scans and current-page aliases once per batch.
Triton kernels gather cache rows and commit current rows without changing bits;
see [DSA/MLA Prefill transport](#dsamla-prefill-transport) for ownership and sizing.

Ascend dense MLA Prefill reuses this ABI with only the 576-wide KV plane;
it allocates no Index-K plane and retains the original head-sharded weights.
Historical KV gathers can start in preceding KDA layers. After the local
QKV-A projection and norms, current KV is gathered, followed by the normalized
Q latent gather over TP and QB projection for this rank's heads.
The receive table aliases aligned current pages and stitches boundary pages
in the fused current-row store. Each rank expands all visible KV with its own
KV-B weight, calls the existing dense MLA attention once per request, and
projects its local-head output with the original O shard. CommManager retains
the output ReduceScatter. No additional LSE merge or complete-weight copy is
needed. Causal attention with a cached prefix uses bottom-right alignment;
CPU scheduler lengths are passed directly, without a device length readback.

MLA decode partial packing reuses its compiled kernel across changing batch
sizes and preserves empty-shard masks during Graph replay.

## Tests and model serving

Run tests inside an allocated NPU environment with the CANN environment and
source paths configured as above. The full operator directory includes paths
that need additional custom operators, so install their matching `flash_ops`/OPP
packages before running the complete suite:

```bash
python3 -m pytest -q tokenspeed-kernel-npu/test
```

The automated [operator CI](../docs/npu-operator-ci.md) currently selects
`scatter` and `virtual_slots_to_local` through its
[manifest](../test/ci/npu/manifest.json). It runs accuracy before performance;
performance is recorded without a latency threshold. It is not the full pytest
suite above.

The separate [model workflow](../.github/workflows/ascend-npu-model-tests.yml)
runs [Qwen3-0.6B GSM8K](../test/ci/eval/qwen3-0.6b-evalscope-gsm8k-npu.yaml):
one NPU, BF16, eager prefill and decode, greedy sampling, and a pre-staged local
checkpoint. It evaluates 100 examples with thinking disabled, four concurrent
requests and a 1,024-token generation limit, with an accuracy floor of 0.60.
See the [Qwen3 Ascend recipe](../docs/recipes/models.md#qwen3-06b-on-ascend-npu)
for the matching launch and request commands. This task does not establish
coverage for ACL Graphs, multi-NPU serving or the optional custom-operator paths.

## Implementation notes

### DSA/MLA Prefill transport

The transport borrows an isolated HCCL group for cache owners and allocates one
persistent Torch tensor. Startup checks its bytes against the cache recipe's
reservation. All layers of one backend reuse it; history length changes only
views, with no allocation on the forward path. PyTorch owns allocation and page
policy, and the workspace appears in its memory statistics.
Synchronous HCCL submissions order their internal stream before subsequent work
on the executor stream. The transport adds no user-managed communication stream,
per-layer synchronization or permanent stream identity restriction.

History includes only referenced pages, deduplicated by owner. One gather kernel
copies cache rows into separate KV576 and optional Indexer-K128 send planes.
HCCL receives each plane directly at its final attention address, so there is
no whole-history packet to unpack. For degree one, the gather kernel writes the
attention planes directly. Cold Prefill skips history work.
The kernel checks each 32-row tile for contiguous source slots and copies a
matching run as one span. Arbitrary slot order keeps scalar row addresses;
page order and tail lengths do not change the copied values.

Current DSA projections pack Indexer-K128 and KV576 into 704 BF16 values per row;
MLA carries only KV576. One uneven collective carries actual rows, then one
kernel writes the padded current attention region, compact partial pages and
persistent owner caches. Complete current pages alias their attention region.
The byte copies use integer views to preserve arbitrary BF16 bit patterns.
Cache inputs accept contiguous `[rows,width]` and `[rows,1,width]`.
Packing and current writes also use 32-row tiles. Direct rows that share one
contiguous ownership block reuse the unpacked values for a bulk cache write.
Partial pages and irregular slots retain per-row writes, including valid rows
in a tile that crosses the cache extent. Both planes stay in the same kernel.

For history capacity H, current capacity C, group degree D > 1 and null rows N,
let A = ceil(C / (128 D)) * 128 D and S = max(H, ceil(C / D)). The allocation is
`2 * width * (N + H + A + S + C)` bytes. S covers an entire batch's pages on one
owner; page placement need not balance one batch. Degree one only needs C send
rows and no receive space. The cache recipe page-rounds
`chunk_prefill_kv_size`, or the model context length if omitted, to obtain H.
The scheduler enforces this summed KV-page bound, including cached prefixes.
There is no change to Decode history distribution.

Each attention layer gathers history at entry, then gathers current rows and
commits them to the cache. Execution-stream order protects the shared Torch
buffers across successive layers. The executor synchronizes before workspace
handoff or teardown. The process-group manager owns the communicator.

Run `test/test_mla_cp_transport.py` with `torchrun` and an explicit `TEST_OUTPUT`
directory. It checks shared history, empty/uneven owners, both planes, natural
singleton-head shapes, partial pages and repeated layer reuse. CPU buffer tests
use real Torch storage and substitute unavailable kernels and collectives; they do
not establish hardware correctness or full-model serving capacity.

Prepared fused Decode retains the current `npu_dcp_merge_topk` and
`npu_dsa_merge_lse_direct` communication operators. Errors propagate without
retrying through another implementation.

Variable-length MLA converts FIA's empty-KV LSE sentinel to the partial-state
identity before returning it through the registry: the request's query rows
have zero output and natural-log LSE `-inf`. Cumulative Q/KV endpoints determine
those rows, including mixed batches and history loops where only one request
has keys. Nonempty rows keep their original output and LSE. Repeated prefix
merges therefore preserve a zero-history request's current causal result.

### Sampling dispatcher

The Ascend sampler calls `torch.ops.custom` for filtering, categorical sampling,
greedy/speculative verification and scratch allocation. Install the matching
`flash_ops` package; the adapter uses its registered operators directly.
Scratch tensors remain caller-owned across NPU Graph replay. Caller-supplied
coins and the existing sampling arithmetic are preserved.

## DeepSeek V4.1 on Ascend 950DT

V4.1 uses the common decoder layer, checkpoint loader, FlatKV cache groups
and scheduler. At an attention or FFN boundary the previous sublayer returns
its output and mixing coefficients. After any pending collective, the consumer
can fuse the residual update, input RMSNorm and next coefficients. It consumes
the **previous** pre-mix for the input and returns the **next** pre-mix to
the model. Engram interventions and row narrowing remain owned by the model.

The BF16 boundary and the expert router can use the optional
[DeepGEMM-Ascend build used by DeepInfer](https://github.com/deepseek-ai/DeepGEMM-Ascend/tree/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7).
Build it with its matching CANN and TorchNPU environment. The shifted mHC
kernel requires the dav-3510 architecture and 32 available AI cores. The
model probes the BF16 kernel during post-load warmup. An ineligible boundary
uses the existing model operations. FP8 projection fusion needs a consumer
for Ascend's packed int16 scales.

### FlatKV sparse index

Install the [DeepSelect revision used by DeepInfer](https://github.com/deepseek-ai/DeepSelect/tree/e90f113014a2b8ad49082ecc4829c4511b1e9c13) alongside DeepGEMM-Ascend.
The V4.1 indexer reads the owner's page-planar MXFP4 field directly (64 rows,
68 bytes per row). Pack, scatter, gather and unpack use the shared page-planar
codec through Ascend Triton. Full selection uses paged MQA logits. Reindex normalizes
candidate IDs into an increasing per-query schedule and scores eight rows per
candidate. Missing pages, duplicate blocks and rows beyond the causal length
are excluded. DeepSelect picks logical row IDs and candidate blocks. The
latest causal block is pinned when it contains a valid score. A tile covers
32 index heads, including heads gathered across a TP group. Full selection
supports fewer than 2^21 logical rows per query.

### Block-scaled experts

The V4.1 MXFP4 loader supplies packed E2M1 weights and raw group-32 UE8M0
scales to both native grouped GEMMs. On 950DT, BF16 inputs use MXFP8
activations. Routed SwiGLU applies the checkpoint clamp and route weight
before quantization for the down projection. Local experts use contiguous EP
ownership; the caller owns communication between ranks. Hidden and per-rank
intermediate widths must be multiples of 64. The separate
`block_scaled_routes` entry supports MXFP8 for both projections, with its
interleaved, tanh-capped SwiGLU and optional tensor fold destination.

Run the operator checks in the TokenSpeed environment on a 950DT worker:

```sh
python -m pytest -q tokenspeed-kernel-npu/test/test_dsv41_950.py \
  tokenspeed-kernel-npu/test/test_mhc.py tokenspeed-kernel/test/npu/ops/test_mega_gate.py
```

The hardware cases exercise paged Full/Reindex selection and both expert
formats. End-to-end accuracy, graph replay and multi-rank throughput still
require the model checkpoint and a 950DT deployment.

### 950DT selected attention and serving benchmarks

DeepSelect's logical history rows pass through the request page table and
causal mask. Prefill combines their workspace indices with the sliding-window
indices for one BF16 sparse FlashMLA call. Decode gathers the selected SWA
(MXFP8) and history (FP4) records, interleaves each token's payload and scales,
and remaps the two sets of slots for joint FlashMLA softmax. This eager path
copies selected bytes per tile. Host Engram lookup transfers the requested
rows from CPU memory. Both costs are included in serving measurements.

On each node use the same checkout, checkpoint, compatible CANN/TorchNPU
environment and Ascend builds of DeepGEMM, DeepSelect and FlashMLA. For
FlashMLA use the [revision pinned by DeepInfer](https://github.com/deepseek-ai/FlashMLA/tree/bfba1fdfafc28fd9eb9b8e91319033976339940c).
Build it inside the worker environment from the initialized DeepInfer submodule:

```bash
(cd "$DEEPINFER_DIR/vendor/FlashMLA" && FLASH_MLA_BUILD_TARGET_PLATFORM=ASCEND python3 -m pip install --no-build-isolation --no-deps .)
python3 -m pytest -q tokenspeed-kernel-npu/test/test_dsv41_attention.py tokenspeed-kernel-npu/test/test_dsv41_950.py
```

From the TokenSpeed repository root, launch one command per node:

```bash
export MODEL_PATH=/models/DeepSeek-V4.1-Flash-1017
run=test/long_context_benchmark/tokenspeed/dsv41_950dt/run.sh
# Single 8-NPU node, attention TP8, EP8.
"$run" prefill
# On each of eight nodes, set this node's unique rank (0 through 7).
NODE_RANK=0 MASTER_ADDR=10.0.0.10 "$run" decode
```

Decode uses eight local NPUs per node, attention TP1, DP64 and EP64. Use a
reachable node-zero address and allow inter-node HCCL and TokenSpeed traffic.
Append `--dry-run` to inspect the commands without loading weights. The leader
waits for readiness, warms up the service and writes `results.jsonl` under
`RESULTS_DIR` (default `./results-950dt`). Each node writes a server log.
Allow sufficient host memory and local mmap space for the Engram tables.

Prefill measures one uncached prompt at each length (2K to 32K) with one
output token. Decode submits concurrent independent 128K prompts with 128
output tokens at concurrency 8 through 256. Adjust `PREFILL_LENGTHS`,
`DECODE_CONTEXT`, `DECODE_TOKENS` and `CONCURRENCIES` for a smaller run.
For a single-node decode smoke test, use
`DECODE_NODES=1 DECODE_CONTEXT=2048 DECODE_TOKENS=32 CONCURRENCIES=1` with the
decode launcher. It uses attention TP8 and EP8. The default eight-node
decode launch uses attention TP1, DP64 and EP64. Compare performance within
the same layout. On 950, index selection requests at most as many scored
columns as exist in the window. Extra output slots are filled with -1 after
selection, preserving the fixed-width KV lookup interface.

Mean TTFT and TPOT use the first and last nonempty streamed text chunks.
Input/output token rates use total HTTP workload wall time, including prefill
on the decode deployment. These eager serving measurements cover the full
request and have different timing boundaries from DeepInfer's phase microbenchmarks.
