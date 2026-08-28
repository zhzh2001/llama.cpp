# Kepler (K80 / sm_37) on this fork

Notes for the `cuda/kepler-mmvq` branch: what it changes, what it measures, and why.
Private fork, not submitted upstream.

- Hardware: Tesla K80, two GK210 dies, 2496 cores each, driver 470.256.02
- Toolkit: CUDA 11.4, gcc 9.4, `CMAKE_CUDA_ARCHITECTURES=37-real`
- Baseline: upstream `50f068fff`; branch is that commit plus one patch

## Summary

Upstream llama.cpp compiles for sm_37 and runs, but aborts as soon as flash attention
is off, and aborts partway through the backend test suite. Four changes fix that and
make token generation about 1.3x faster.

| | |
|---|---|
| Token generation, fully GPU-resident | **1.28 - 1.30x** |
| Quantized mat-vec kernel, 11 formats | **1.20 - 1.36x**, median 1.28x |
| Backend ops passing | 13249, zero failures |
| Greedy output vs upstream | byte-identical |
| Prompt processing | unchanged (does not use MMVQ) |

## What the patch changes

Two files, +60 -19. Every change is gated on
`GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_PASCAL`, so Pascal and newer,
and every AMD path, are untouched.

Three fixes are compatibility, without which the GPU cannot run large parts of
llama.cpp at all:

1. **Tensor-core GEMM algorithm.** cuBLAS rejects `CUBLAS_GEMM_DEFAULT_TENSOR_OP`
   with `CUBLAS_STATUS_ARCH_MISMATCH` on pre-Volta hardware. This is what kills
   `llama-bench -fa 0` on upstream master, in the first prompt batch.
2. **Batched Ex GEMM.** `cublasGemmBatchedEx` and `cublasGemmStridedBatchedEx`
   both return `ARCH_MISMATCH` on sm_37 regardless of data type, including pure
   F32. They route to `cublasSgemmBatched` / `cublasSgemmStridedBatched`.
3. **No F16 or BF16 GEMM.** Compute type is forced to F32 before dispatch.
   Without this, `MUL_MAT(bf16)` and `MUL_MAT_ID(f16)` abort, which is what
   stopped the backend test suite from finishing.

One change is performance:

4. **One output row per warp instead of one row per block.** For `ncols_dst == 1`,
   MMVQ splits a single output row across all four warps of a block and reduces
   through shared memory. Pre-Pascal GPUs emulate `__dp4a`, so they do better
   computing four rows per block, which reuses every loaded activation value four
   times. llama.cpp already has this mode - `small_k` - but it only triggers when
   K is small, so real LLM shapes never reach it.

```c
// ggml/src/ggml-cuda/mmvq.cu, in should_use_small_k
// pre-Pascal GPUs emulate __dp4a, so more rows per block to reuse each loaded y value pays off
if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_PASCAL) {
    use = nwarps > 1;
}
```

Sweeping warps-per-block over 2 / 4 / 8 confirmed llama.cpp's existing default of 4
is already optimal here, so only the rows-per-block choice needed changing.

## Machine setup

Both settings below are worth real performance and neither survives a reboot.

```sh
sudo nvidia-smi -pm 1
sudo nvidia-smi -ac 2505,875    # default is 562 MHz, costs ~19%
sudo nvidia-smi -e 0            # disable ECC, then reset both dies
sudo nvidia-smi --gpu-reset -i 0
sudo nvidia-smi --gpu-reset -i 1
```

The application clock lock silently reverted to 562 MHz once during testing, so
check it before trusting any measurement.

### What disabling ECC actually buys

| | ECC on | ECC off |
|---|---:|---:|
| Streaming read bandwidth | 173.7 GB/s | **213.9 GB/s** |
| cuBLAS SGEMM 4096 | 3.39 TFLOP/s | 3.38 TFLOP/s |
| VRAM per die | 11441 MiB | **12206 MiB** |
| q4_K mat-vec, patched | 470 us | 456 us |
| Qwen3.5-4B tg, one die | 20.47 tok/s | 20.64 tok/s |

Turning ECC off raises the memory ceiling by 23% but buys only about 3% on the
quantized mat-vec and about 1% end to end. That is the clearest evidence that
these kernels are **instruction-bound, not bandwidth-bound**. The real wins are
the extra 765 MiB per die and noticeably less thermal throttling - with ECC on
the card sagged to 730-780 MHz under sustained load, with ECC off it held 875.

The extra memory changes which placements fit:

| Config | ECC on | ECC off |
|---|---|---|
| Qwen3.8-27B, one die, pp512 | ngl 40 | ngl 42 |
| gemma-4-26B-A4B, one die | ngl 20 at `-ub 128` | ngl 20 at default `-ub 512` |

That last one matters: Gemma no longer needs `-ub 128` on a single die, which
takes its prompt processing from 54 to 110 tok/s.

## Method

The card thermally throttles, so measuring one build fully and then the other
biases the comparison. Every A/B below runs **both builds back to back within each
configuration, twice through**, and reports the best pass for each build. When this
was first measured sequentially the bias understated the gain (4B read 1.27x
sequential, 1.31x interleaved), and in one config it reversed the result entirely.

All models are unsloth UD-Q4_K_XL quants. `llama-bench -r 2`, ECC off, clocks locked.

## Model throughput

| Model | Placement | pp512 up | pp512 patched | tg up | tg patched | gain |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.5-4B | one die, all 32 layers | 221.99 | 221.89 | 15.90 | **20.64** | 1.30x |
| Qwen3.5-4B | two dies, all 32 layers | 216.29 | 215.08 | 16.82 | **21.66** | 1.29x |
| Qwen3.8-27B | one die, 42 of 64 layers | 34.45 | 34.42 | 2.89 | 3.08 | 1.07x |
| Qwen3.8-27B | two dies, all 64 layers | 34.18 | 34.12 | 3.57 | **4.57** | 1.28x |
| gemma-4-26B-A4B | one die, 20 of 30 layers | 109.56 | 109.79 | 13.88 | 14.23 | 1.03x |
| gemma-4-26B-A4B | two dies, all 30 layers | 130.58 | 130.24 | 17.74 | **22.97** | 1.29x |

Prompt processing is the control: it does not go through MMVQ and does not move.

The two weak rows are partial offloads, where roughly half of each token's work
happens on the CPU and this change does nothing. The gain is proportional to how
much of the token is quantized mat-vec on the GPU.

## What the second die buys

CPU baseline is 24 host threads; GPU columns are the patched build.

| Model | CPU only | One die | Two dies |
|---|---:|---:|---:|
| Qwen3.5-4B | 8.64 | 20.64 | 21.66 |
| Qwen3.8-27B | 1.91 | 3.08 | **4.57** |
| gemma-4-26B-A4B | 6.78 | 14.23 | **22.97** |

Both large models cross from partial offload to fully resident, which is the whole
point of the second die: 24412 MiB total holds a 16.34 GiB 27B with room for the
KV cache.

Notes:

- The two dies sit behind the same on-board PCIe switch and have working peer access.
- Layer split runs the dies sequentially, so prompt processing does not scale with
  GPU count - 34 tok/s on the 27B either way.
- `-sm row` is not available on either build. The CUDA backend dropped split buffers
  upstream in `74976e1ae`; `-sm layer` is all there is.
- With ECC off the 4B is marginally faster on two dies. With ECC on it was
  *slower* on two dies and erratic. If you care, measure it for your own model
  rather than assuming.

## Kernel, format by format

One quantized mat-vec, `m=4096 n=1 k=14336` - the shape that dominates single-stream
decoding. Measured with `test-backend-ops perf`, single die.

| Format | Bytes read | Upstream | Patched | Gain | Upstream GB/s | Patched GB/s |
|---|---:|---:|---:|---:|---:|---:|
| q4_0 | 33.03 MB | 436.69 | 321.88 | 1.36x | 75.6 | 102.6 |
| q4_1 | 36.70 MB | 433.35 | 329.78 | 1.31x | 84.7 | 111.3 |
| q5_0 | 40.37 MB | 674.78 | 529.52 | 1.27x | 59.8 | 76.2 |
| q5_1 | 44.04 MB | 681.41 | 512.97 | 1.33x | 64.6 | 85.9 |
| q8_0 | 62.39 MB | 587.42 | 459.00 | 1.28x | 106.2 | 135.9 |
| q2_K | 19.27 MB | 637.40 | 506.94 | 1.26x | 30.2 | 38.0 |
| q3_K | 25.23 MB | 880.37 | 734.32 | 1.20x | 28.7 | 34.4 |
| q4_K | 33.03 MB | 602.21 | 456.03 | 1.32x | 54.8 | 72.4 |
| q5_K | 40.37 MB | 656.30 | 523.12 | 1.26x | 61.5 | 77.2 |
| q6_K | 48.17 MB | 801.36 | 625.73 | 1.28x | 60.1 | 77.0 |
| iq4_xs | 31.20 MB | 499.63 | 379.23 | 1.32x | 62.4 | 82.3 |

Every format improves, none regresses. `q2_K` and `q3_K` are in llama.cpp's existing
exclusion list for this mode on pre-Volta hardware and improve here anyway.

Against the 213.9 GB/s the card actually sustains, even the patched q4_K only reaches
34%. There is a lot of headroom left; it is not in the arithmetic (see below).

## Roofline

Measured on this board, ECC off, clocks locked at 875 MHz:

| | Theoretical | Measured | |
|---|---:|---:|---:|
| FP32 | 4.37 TFLOP/s | 3.38 TFLOP/s | 77% |
| Memory read | 240.5 GB/s | 213.9 GB/s | 89% |

Against those measured ceilings:

- Prompt processing, 4B: 1.87 TFLOP/s = 55% of achievable SGEMM
- q4_K mat-vec, upstream: 54.8 GB/s = 26% of achievable read
- q4_K mat-vec, patched: 72.4 GB/s = 34% of achievable read

## The idea that did not work

The starting hypothesis was that Kepler is slow at quantized decoding because it has
no `__dp4a` and must emulate the byte-wise integer dot product, so reviving
`dequantize_mul_mat_vec` - the float path deleted upstream in `c3ea58aca` - would let
the fast FP32 pipeline do the work instead.

That was wrong. A microbenchmark of three ways to turn packed 4-bit weights into
arithmetic, same data, same access pattern, one 36.70 MB weight pass:

| Path | ECC on | ECC off |
|---|---:|---:|
| read only (memory floor) | 217.9 us | 177.6 us |
| integer, `__dp4a` emulated | 228.7 us | 195.2 us |
| int-to-float + fma (dmmv) | 1594.0 us | 1594.4 us |
| mantissa bit-trick + fma | 1819.8 us | 1816.9 us |

The emulated integer path costs about 5-10% over a kernel that only reads memory.
It was never the bottleneck. Both float paths are roughly eight times slower, and
notably **they do not move at all when ECC is disabled** - they are compute-bound,
while the integer path tracks the memory floor. The mantissa bit-trick, which
avoids the int-to-float conversion entirely, is the slowest of all.

DMMV was fully implemented against current master, correct, and slower than what it
replaced on every format: 929 us against 602 for q4_K, 1885 against 437 for q4_0.
Raising occupancy from one warp per block to eight moved it by 3%. It is not in the
branch.

The useful part was the number the microbenchmark *did* reach. A plain warp-per-row
kernel hit 160 GB/s while real MMVQ managed 76 on the same format, so the gap was
never in the arithmetic - it was in the block shape. That is the change that shipped.

## Why sm_37 works and sm_30 does not

Late Kepler - K20, K40, K80 - runs upstream llama.cpp today. Early Kepler, such as
the NVS 510, does not, and the reason is almost entirely the toolkit.

Building upstream master for `sm_30` with CUDA 10.2 fails in three stages:

1. CMake refuses outright: ggml-cuda requires the CUDA17 dialect and nvcc 10.2 tops
   out at C++14.
2. Forcing C++14: all 141 files fail on a missing `cuda_bf16.h`.
3. Adding a parse-only BF16 stub: 3207 errors across 108 files, zero objects built.

Every one of those errors is a C++17 construct:

| Count | Error | Cause |
|---:|---|---|
| 1123 | identifier "tensor" / "stream" / "key" / "graph" / "event" is undefined | structured bindings |
| 594 | type name is not allowed | structured bindings |
| 565 | expected an identifier | structured bindings |
| 303 | namespace "std" has no member "is_same_v" | variable templates |
| 242 | expected an expression | parse cascade |
| 140 | parameter pack "Ts" was referenced but not expanded | fold expressions |
| 132 | expected a ")" / string literal / address of label / label "std" | parse cascade |
| 42 | identifier "__builtin_assume" is undefined | absent in CUDA 10.2 |
| 15 | a nonstatic data member cannot be declared as inline | inline static members |
| 10 | static assertion failed, "Unsupported type for block reduce sum" | `if constexpr` not discarding |
| 1 | cooperative_groups/reduce.h: No such file or directory | CUDA 11 header |

Filter for anything that is *not* a C++17 or missing-header problem and nothing is
left. Not one error is about the sm_30 GPU. The chain is: CUDA 11.0 dropped `sm_30`
(`nvcc --list-gpu-arch` starts at `compute_35`), so sm_30 pins you to CUDA 10.2,
whose nvcc cannot parse modern ggml-cuda.

### The hardware gap, measured

Each row established by compiling a probe for both architectures with the same
CUDA 10.2 toolchain.

| Capability | sm_30 | sm_37 | Consequence |
|---|---|---|---|
| `__ldg` read-only cache | no | yes | 508 `__restrict__` loads lose the read-only path |
| `__funnelshift_l` | no | yes | slower bit extraction when unpacking |
| Registers per thread | 63 | 255 | MMVQ spills 388-1132 B/thread on sm_30, zero on sm_37 |
| Shared memory per SM | 48 KB | 112 KB | less room for staging tiles |
| `__shfl_xor_sync` | yes | yes | warp reductions work on both |
| `__dp4a` | no | no | shared limitation, emulated on both, and cheap |
| Native half2 arithmetic | no | no | shared, needs sm_53 |
| `atomicAdd(double*)` | no | no | shared, needs sm_60 |
| cuBLAS F16/BF16 GEMM | no | no | shared, worked around by fixes 1-3 |

The register cliff is what shows up in wall-clock time. An sm_30 binary does run on
a K80 - sm_30 cubins are forward-compatible within Kepler - but costs 1.4 to 1.66x
in generation throughput against an sm_37 build of the same source.

Keep the sm_30 branch for hardware nothing newer can target. Do not run a K80 on it.

## Validation

| Check | Result |
|---|---|
| Full `test-backend-ops test` | 13249 pass, 0 fail, 0 CUDA errors |
| `MUL_MAT` | 1195 pass, 0 fail (includes bf16 cases that abort on upstream) |
| `MUL_MAT_ID` | 871 pass, 0 fail (includes f16 cases that abort on upstream) |
| Greedy decode vs upstream | byte-identical, temp 0, seed 42, 96 tokens |
| `-fa 0` on upstream `50f068fff` | aborts, `CUBLAS_STATUS_ARCH_MISMATCH` at ggml-cuda.cu:1605 |
| `-fa 0` on this branch | runs, 221 tok/s |
| Rebase onto upstream master | clean, 106 commits forward, re-verified after |
| Compiles for sm_35 (K20/K40) | yes - mmvq, mmq, fattn, convert, softmax, ggml-cuda |

Only sm_37 was measured. The gate says pre-Pascal, which also covers Maxwell and
P100. They share the missing-`__dp4a` mechanism and should behave the same way, but
that is inference, not measurement.
