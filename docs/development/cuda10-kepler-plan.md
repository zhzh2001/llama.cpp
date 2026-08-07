# Early Kepler CUDA 10.2 backport plan

## Scope

Create a private compatibility branch from llama.cpp commit `15586e2d7165570fb3aa7c26e0d442e289ef69de` for the NVS 510 (`sm_30`, 2 GB).
Prioritize correct text inference and partial layer offload over speed or complete CUDA backend coverage.
The first milestone excludes Fermi, Tesla, multimodal encoders, Flash Attention, BF16 execution, FP4 execution, CUDA graphs, VMM, NCCL, peer copies, all-reduce, and tensor-core kernels.

## Reproduce the first build

Run this from `/workspace/llama.cpp` inside the CUDA 10.2 container:

```sh
/opt/cmake/bin/cmake -S . -B build-kepler-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-8 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-8 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-8 \
  -DGGML_NATIVE=OFF -DGGML_CUDA=ON -DGGML_CUDA_LEGACY=ON \
  -DGGML_CUDA_NCCL=OFF -DGGML_CUDA_FA=OFF -DGGML_CUDA_GRAPHS=OFF \
  -DGGML_CUDA_NO_VMM=ON -DGGML_CUDA_NO_PEER_COPY=ON \
  -DGGML_BUILD_TESTS=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF

/opt/cmake/bin/cmake --build build-kepler-cuda --target llama-completion -j2
```

## Implemented compatibility profile

- `GGML_CUDA_LEGACY=ON` requires CUDA 10.2 and accepts only `CMAKE_CUDA_ARCHITECTURES=30` or `30-real`.
- The verified toolchain is CUDA 10.2.89, GCC/G++ 8.4, CMake 3.27.9, and CUDA C++14.
- The profile forces Flash Attention, Flash Attention quant variants, CUDA graphs, VMM, NCCL, peer copies, and MMQ off.
- CUDA sources for Flash Attention, MMQ, and all-reduce are omitted and replaced with explicit unsupported stubs.
- CUDA 10.2 gets parse-only BF16 type declarations, while backend dispatch keeps BF16, MXFP4, and NVFP4 graph execution on CPU.
- Kepler matrix multiplication uses ordinary cuBLAS algorithms and `cublasSgemmBatched` where `cublasGemmBatchedEx` reports `CUBLAS_STATUS_ARCH_MISMATCH`.
- Retained C++17 constructs that CUDA 10.2 rejects were converted to C++14 overloads, specialization, recursion, and iterator loops.
- The non-cooperative softmax path is used because CUDA 10.2 lacks `cooperative_groups/reduce.h`.
- GCC versions before 9 link `stdc++fs` through `ggml-base`.
- No llama public API, GGUF schema, or model graph was changed.

## Validation completed

| Model or check | Placement | Result |
|---|---|---|
| CUDA device enumeration | NVS 510, 2000 MiB | Pass |
| Qwen3.5-0.8B UD-Q4_K_XL | 25/25 layers on CUDA | Pass |
| LFM2.5-350M Q4_K_M | 17/17 layers on CUDA | Pass |
| Gemma 4 E2B QAT UD-Q4_K_XL | 1/36 layers on CUDA | Load and short decode pass |
| Deterministic Qwen3.5 CPU/CUDA comparison | Seed 42, temperature 0 | Identical generated text |
| Backend ops: SSM_CONV, GATED_DELTA_NET, ROPE, SOFT_MAX | CUDA0 versus CPU | 721/721 pass |
| MUL_MAT with Q4_0, Q4_K, and Q6_K weights | CUDA0 versus CPU | 100/100 pass |

Qwen3.5 allocated 522.44 MiB on CUDA and 198.93 MiB on host.
LFM2.5 allocated 216.41 MiB on CUDA and 52.50 MiB on host.
Gemma 4 E2B allocated 216.01 MiB on CUDA and 2483.89 MiB on host.
The LFM2.5 test file is pinned to model revision `bb7ee58b243e4cede04187e323e760b04f8a0091`.
With the initial Qwen3.5 settings, CPU measured 78.11 prompt tokens/s and 31.52 generation tokens/s, while CUDA measured 7.62 prompt tokens/s and 4.20 generation tokens/s.

## Remaining issues

- The retained CUDA sources still use `if constexpr` in template paths, which CUDA 10.2 accepts as an extension but reports as build warnings.
- Focused operator tests pass, but F32, F16 storage, Q5_K, Q8_0, `GET_ROWS`, `CPY`, normalization, arithmetic, concat, and quantization coverage is still incomplete.
- A fixed-sample perplexity comparison and a 64-token deterministic decode comparison have not run yet.
- BF16, MXFP4, and NVFP4 CPU fallback behavior has not been tested with an offloaded model and may add substantial host/device transfers.
- Gemma 4 E2B emitted end-of-text immediately in the raw-prompt smoke test, so output quality and correct chat formatting are not established.
- Qwen3.6-27B partial offload has not run yet because the local quant is about 17 GB.
- A current CUDA 12 build and HIP build have not been run against the compatibility refactors, so non-legacy regression coverage is incomplete.
- Quantized weights currently use an FP32 conversion plus cuBLAS path on `sm_30`, which is correct for tested models but much slower than the host CPU.

## Next steps

1. Extend `test-backend-ops` coverage to F32, F16 storage, Q5_K, and Q8_0 with focused checks for `MUL_MAT`, `GET_ROWS`, `CPY`, arithmetic, RMS norm, concat, and quantization.
2. Run deterministic 64-token CPU/CUDA comparisons and require no NaNs, CUDA errors, or token divergence for the certified model set.
3. Run a fixed text perplexity comparison and target a relative CPU/CUDA difference no greater than `1e-3`.
4. Validate Gemma 4 E2B with its chat template, then test Qwen3.5-2B and Qwen3.6-27B with measured partial offload.
5. Replace the remaining required `if constexpr` extensions in the retained legacy source slice and make the CUDA 10.2 build warning set reviewable.
6. Run a current CUDA build to check that the shared C++14 refactors preserve modern backend behavior.
7. Record `llama-bench` JSON for CPU-only and CUDA prompt and generation workloads over five repetitions, then compare achieved throughput with the NVS 510 FP32 and memory-bandwidth limits.
8. Investigate a Kepler-safe quantized matrix-vector path only after correctness is established; DP4A MMQ and tensor-core kernels remain unavailable on `sm_30`.
9. Evaluate Fermi and Tesla only after the Kepler milestone; they require older toolchains and different warp collectives.

## Maintenance rules

- Keep the private branch pinned to named upstream commits.
- Reapply compatibility changes by subsystem when refreshing the snapshot.
- Record the commit, toolchain, enabled operators, unsupported types, model results, and benchmark formulas here.
- Do not submit this experimental branch upstream without a separate human-owned design discussion and complete regression coverage.
