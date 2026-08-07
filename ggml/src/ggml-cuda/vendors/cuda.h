#pragma once

#include <cuda_runtime.h>
#include <cuda.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>

#if CUDART_VERSION >= 11000
#include <cuda_bf16.h>
#define GGML_CUDA_BF16_AVAILABLE
#endif // CUDART_VERSION >= 11000

#if CUDART_VERSION < 11000 && defined(GGML_CUDA_LEGACY)
// CUDA 10.2 has no BF16 runtime types.
// These declarations only parse unused templates. Legacy dispatch rejects BF16.
#include <stdint.h>

struct __align__(2) nv_bfloat16 {
    uint16_t data;

    __host__ __device__ nv_bfloat16() {}
    __host__ __device__ nv_bfloat16(const float value) {
        union { float f; uint32_t u; } bits = { value };
        data = (uint16_t) (bits.u >> 16);
    }
    __host__ __device__ operator float() const {
        union { float f; uint32_t u; } bits;
        bits.u = uint32_t(data) << 16;
        return bits.f;
    }
};

struct __align__(4) nv_bfloat162 {
    nv_bfloat16 x;
    nv_bfloat16 y;
};

static __host__ __device__ inline nv_bfloat16 __float2bfloat16(const float value) {
    return nv_bfloat16(value);
}

static __host__ __device__ inline float __bfloat162float(const nv_bfloat16 value) {
    return (float) value;
}

static __host__ __device__ inline nv_bfloat16 __low2bfloat16(const nv_bfloat162 value) {
    return value.x;
}

static __host__ __device__ inline nv_bfloat16 __high2bfloat16(const nv_bfloat162 value) {
    return value.y;
}

static __host__ __device__ inline float2 __bfloat1622float2(const nv_bfloat162 value) {
    return make_float2((float) value.x, (float) value.y);
}

static __host__ __device__ inline nv_bfloat162 __float22bfloat162_rn(const float2 value) {
    nv_bfloat162 result = { nv_bfloat16(value.x), nv_bfloat16(value.y) };
    return result;
}
#endif // CUDART_VERSION < 11000 && defined(GGML_CUDA_LEGACY)

#ifdef GGML_USE_NCCL
#include <nccl.h>
#endif // GGML_USE_NCCL

#if CUDART_VERSION >= 11080
#include <cuda_fp8.h>
#define FP8_AVAILABLE
#endif // CUDART_VERSION >= 11080

#if CUDART_VERSION >= 12080
#include <cuda_fp4.h>
#endif // CUDART_VERSION >= 12080

#if CUDART_VERSION < 11020
#define CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED
#define CUBLAS_TF32_TENSOR_OP_MATH CUBLAS_TENSOR_OP_MATH
#define CUBLAS_COMPUTE_16F CUDA_R_16F
#define CUBLAS_COMPUTE_32F CUDA_R_32F
#define cublasComputeType_t cudaDataType_t
#endif // CUDART_VERSION < 11020
