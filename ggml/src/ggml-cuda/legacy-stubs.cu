#include "allreduce.cuh"
#include "fattn.cuh"
#include "mmq.cuh"

ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(const int *, size_t) {
    return nullptr;
}

void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline *) {
}

bool ggml_cuda_ar_allreduce(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **) {
    return false;
}

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context &, ggml_tensor *) {
    GGML_ABORT("flash attention is disabled in the CUDA legacy profile");
}

bool ggml_cuda_flash_attn_ext_supported(int, const ggml_tensor *) {
    return false;
}

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int, const ggml_tensor *) {
    return 0;
}

void ggml_cuda_mul_mat_q(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
    GGML_ABORT("MMQ is disabled in the CUDA legacy profile");
}

bool ggml_cuda_should_use_mmq(enum ggml_type, int, int64_t, int64_t) {
    return false;
}
