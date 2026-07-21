#include "ggml-vc4.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <ctime>
#include <stdint.h>
#include <vector>
#include <algorithm>
#include <interface/vcsm/user-vcsm.h>
#include <sys/mman.h>
#include <unistd.h>

extern "C" {
#include "qpu_mem.h"
#include "qpu_exec.h"
#include "qpu_mailbox.h"
}

struct vc4_cma_chunk {
    unsigned int handle;
    unsigned int vc_handle;
    unsigned int bus_addr;
    void * cpu_ptr;
    uint32_t size;
};

// VC4 Weight Cache for Zero-Copy / Streaming Hybrid
struct vc4_weight_cache {
    bool is_cma;
    std::vector<vc4_cma_chunk> cma_chunks;
    int rows_per_chunk;
    int num_chunks_per_matrix;
    uint32_t chunk_quants_size;

    bool is_gpu;
    struct qpu_buffer gpu_buf;
    void * cpu_ptr;
};

static void vc4_weight_cache_free(vc4_weight_cache * cache, int mb) {
    if (cache->is_cma) {
        for (auto & chunk : cache->cma_chunks) {
            if (chunk.cpu_ptr) {
                vcsm_unlock_hdl(chunk.handle);
            }
            if (chunk.handle) {
                vcsm_free(chunk.handle);
            }
        }
    } else if (cache->is_gpu) {
        if (cache->gpu_buf.arm_addr) {
            qpu_mem_free(mb, &cache->gpu_buf);
        }
    } else {
        if (cache->cpu_ptr) {
            free(cache->cpu_ptr);
        }
    }
    delete cache;
}

// VC4 Context
struct ggml_backend_vc4_context {
    int mb;
    struct qpu_execution_context exec_ctx;
    struct qpu_buffer b_code_q4_0;
    struct qpu_buffer b_code_q8_0;
    struct qpu_buffer b_scratch;
    std::vector<vc4_weight_cache *> caches;
};


static uint64_t get_time_us() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000 + ts.tv_nsec / 1000;
}

static uint64_t total_memcpy_us = 0;
static uint64_t total_act_copy_us = 0;
static uint64_t total_out_copy_us = 0;
static uint64_t total_qpu_us = 0;
static uint64_t total_graph_us = 0;
static uint64_t total_mulmat_calls = 0;
static uint64_t total_dispatch_count = 0;
static int vc4_debug = 0;

// Device interface functions
static const char * ggml_backend_vc4_device_get_name(ggml_backend_dev_t dev) {
    return "VC4";
}

static const char * ggml_backend_vc4_device_get_description(ggml_backend_dev_t dev) {
    return "Broadcom VideoCore IV QPU";
}

static void ggml_backend_vc4_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    *free = 64 * 1024 * 1024;  // Mock 64MB for now
    *total = 64 * 1024 * 1024;
}

static enum ggml_backend_dev_type ggml_backend_vc4_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_vc4_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name = ggml_backend_vc4_device_get_name(dev);
    props->description = ggml_backend_vc4_device_get_description(dev);
    props->type = ggml_backend_vc4_device_get_type(dev);
    ggml_backend_vc4_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async             = */ false,
        /* .host_buffer       = */ false,
        /* .buffer_from_host_ptr = */ false,
        /* .events            = */ false,
    };
}

static bool ggml_backend_vc4_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    if (op->op == GGML_OP_NONE || op->op == GGML_OP_RESHAPE || op->op == GGML_OP_VIEW || op->op == GGML_OP_PERMUTE || op->op == GGML_OP_TRANSPOSE) {
        return true;
    }
    if (op->op == GGML_OP_MUL_MAT) {
        if (op->src[0]->type == GGML_TYPE_Q4_0 || op->src[0]->type == GGML_TYPE_Q8_0) {
            return true;
        }
    }
    return false;
}

static bool ggml_backend_vc4_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return true; // We use CPU buffer type for strategy A
}

static bool ggml_backend_vc4_device_offload_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    return ggml_backend_vc4_device_supports_op(dev, op);
}

// Backend (stream) interface functions
static const char * ggml_backend_vc4_get_name(ggml_backend_t backend) {
    return "VC4";
}

static ggml_guid_t ggml_backend_vc4_guid() {
    static ggml_guid guid = { 0x42, 0x43, 0x4d, 0x32, 0x38, 0x33, 0x35, 0x56, 0x43, 0x34, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 };
    return &guid;
}

static void ggml_backend_vc4_free(ggml_backend_t backend) {
    if (backend->context) {
        ggml_backend_vc4_context * ctx = (ggml_backend_vc4_context *)backend->context;
        for (vc4_weight_cache * cache : ctx->caches) {
            vc4_weight_cache_free(cache, ctx->mb);
        }
        if (ctx->b_scratch.arm_addr) qpu_mem_free(ctx->mb, &ctx->b_scratch);
        if (ctx->b_code_q4_0.arm_addr) qpu_mem_free(ctx->mb, &ctx->b_code_q4_0);
        if (ctx->b_code_q8_0.arm_addr) qpu_mem_free(ctx->mb, &ctx->b_code_q8_0);
        qpu_exec_cleanup(&ctx->exec_ctx);
        qpu_enable(ctx->mb, 0);
        mbox_close(ctx->mb);
        vcsm_exit();
        delete ctx;
    }
    delete backend;
}

static enum ggml_status ggml_backend_vc4_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    ggml_backend_vc4_context * ctx = (ggml_backend_vc4_context *)backend->context;
    
    uint64_t graph_start = get_time_us();
    uint64_t memcpy_us = 0, act_copy_us = 0, out_copy_us = 0, qpu_us = 0;
    int dispatch_count = 0;
    int mulmat_count = 0;
    
    // Pre-allocate weight caches in size-descending order for graph node weights
    std::vector<struct ggml_tensor *> uncached_weights;
    for (int i = 0; i < ggml_graph_n_nodes(cgraph); i++) {
        struct ggml_tensor * node = ggml_graph_node(cgraph, i);
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src && (src->type == GGML_TYPE_Q4_0 || src->type == GGML_TYPE_Q8_0)) {
                if (src->extra == NULL) {
                    bool found = false;
                    for (auto * w : uncached_weights) {
                        if (w == src) { found = true; break; }
                    }
                    if (!found) uncached_weights.push_back(src);
                }
            }
        }
    }
    
    if (!uncached_weights.empty()) {
        std::sort(uncached_weights.begin(), uncached_weights.end(), [](const struct ggml_tensor * a, const struct ggml_tensor * b) {
            bool a_q8 = a->type == GGML_TYPE_Q8_0;
            int64_t a_M_padded = (a->ne[1] + 15) & ~15;
            int64_t a_num_blocks = a->ne[0] / 32;
            uint64_t a_cache_size = a_M_padded * a_num_blocks * (a_q8 ? 32 : 16) + a_M_padded * a_num_blocks * 2;
            uint64_t a_total = (uint64_t)a->ne[2] * a->ne[3] * a_cache_size;

            bool b_q8 = b->type == GGML_TYPE_Q8_0;
            int64_t b_M_padded = (b->ne[1] + 15) & ~15;
            int64_t b_num_blocks = b->ne[0] / 32;
            uint64_t b_cache_size = b_M_padded * b_num_blocks * (b_q8 ? 32 : 16) + b_M_padded * b_num_blocks * 2;
            uint64_t b_total = (uint64_t)b->ne[2] * b->ne[3] * b_cache_size;

            return a_total > b_total; // Largest first!
        });
        
        for (struct ggml_tensor * weight : uncached_weights) {
            bool is_q8 = weight->type == GGML_TYPE_Q8_0;
            int M = weight->ne[1];
            int K = weight->ne[0];
            int num_blocks = K / 32;
            int M_padded = (M + 15) & ~15;
            uint32_t quants_per_block = is_q8 ? 32 : 16;
            uint32_t quants_size = M_padded * num_blocks * quants_per_block;
            uint32_t scales_size = M_padded * num_blocks * 2;
            uint32_t layer_cache_size = quants_size + scales_size;
            uint32_t total_cache_size = weight->ne[2] * weight->ne[3] * layer_cache_size;
            
            // Slice matrix rows into chunks so no single CMA allocation exceeds 8 MB
            int bytes_per_row = num_blocks * quants_per_block + num_blocks * 2;
            int rows_per_chunk = (8 * 1024 * 1024) / bytes_per_row;
            rows_per_chunk = (rows_per_chunk / 192) * 192; // align to dispatch size (192 rows)
            if (rows_per_chunk > M_padded || rows_per_chunk == 0) rows_per_chunk = M_padded;
            
            int num_chunks_per_matrix = (M_padded + rows_per_chunk - 1) / rows_per_chunk;
            uint32_t chunk_quants_size = rows_per_chunk * num_blocks * quants_per_block;
            
            vc4_weight_cache * cache = new vc4_weight_cache;
            memset(cache, 0, sizeof(*cache));
            cache->rows_per_chunk = rows_per_chunk;
            cache->num_chunks_per_matrix = num_chunks_per_matrix;
            cache->chunk_quants_size = chunk_quants_size;
            
            bool all_cma_success = true;
            std::vector<vc4_cma_chunk> cma_chunks;
            
            for (int w3 = 0; w3 < weight->ne[3]; w3++) {
                for (int w2 = 0; w2 < weight->ne[2]; w2++) {
                    for (int ch = 0; ch < num_chunks_per_matrix; ch++) {
                        int ch_r_count = std::min(rows_per_chunk, M_padded - ch * rows_per_chunk);
                        uint32_t chunk_bytes = ch_r_count * bytes_per_row;
                        
                        vc4_cma_chunk chunk = {0};
                        chunk.size = chunk_bytes;
                        chunk.handle = vcsm_malloc_cache(chunk_bytes, VCSM_CACHE_TYPE_HOST, "vc4_w_cma");
                        if (chunk.handle) {
                            chunk.cpu_ptr = vcsm_lock(chunk.handle);
                            if (chunk.cpu_ptr) {
                                chunk.vc_handle = vcsm_vc_hdl_from_hdl(chunk.handle);
                                chunk.bus_addr = vcsm_vc_addr_from_hdl(chunk.handle);
                                cma_chunks.push_back(chunk);
                            } else {
                                vcsm_free(chunk.handle);
                                all_cma_success = false;
                                break;
                            }
                        } else {
                            all_cma_success = false;
                            break;
                        }
                    }
                    if (!all_cma_success) break;
                }
                if (!all_cma_success) break;
            }
            
            if (all_cma_success) {
                cache->is_cma = true;
                cache->cma_chunks = cma_chunks;
                if (vc4_debug) {
                    fprintf(stderr, "VC4: Pre-alloc CMA weight success total_size=%u in %zu chunks (shape=[%lld,%lld])\n",
                            total_cache_size, cma_chunks.size(), (long long)weight->ne[0], (long long)weight->ne[1]);
                }
            } else {
                for (auto & chunk : cma_chunks) {
                    if (chunk.cpu_ptr) vcsm_unlock_hdl(chunk.handle);
                    if (chunk.handle) vcsm_free(chunk.handle);
                }
                struct qpu_buffer gpu_buf = qpu_mem_alloc(ctx->mb, total_cache_size);
                if (gpu_buf.arm_addr != NULL) {
                    cache->is_gpu = true;
                    cache->gpu_buf = gpu_buf;
                } else {
                    cache->is_gpu = false;
                    cache->cpu_ptr = malloc(total_cache_size);
                }
            }
            
            for (int w3 = 0; w3 < weight->ne[3]; w3++) {
                for (int w2 = 0; w2 < weight->ne[2]; w2++) {
                    const uint8_t * src_weight_base = (const uint8_t *)weight->data + w2 * weight->nb[2] + w3 * weight->nb[3];
                    for (int r = 0; r < M; r++) {
                        int ch = r / rows_per_chunk;
                        int r_in_ch = r % rows_per_chunk;
                        int ch_idx = (w3 * weight->ne[2] + w2) * num_chunks_per_matrix + ch;
                        
                        int ch_r_count = std::min(rows_per_chunk, M_padded - ch * rows_per_chunk);
                        uint32_t ch_quants_bytes = ch_r_count * num_blocks * quants_per_block;
                        
                        uint8_t * chunk_base = cache->is_cma ? (uint8_t *)cache->cma_chunks[ch_idx].cpu_ptr :
                                              (cache->is_gpu ? (uint8_t *)cache->gpu_buf.arm_addr + ((w3 * weight->ne[2] + w2) * layer_cache_size + ch * rows_per_chunk * bytes_per_row) :
                                                               (uint8_t *)cache->cpu_ptr + ((w3 * weight->ne[2] + w2) * layer_cache_size + ch * rows_per_chunk * bytes_per_row));
                        
                        uint8_t * cached_quants = chunk_base;
                        uint16_t * cached_scales = (uint16_t *)(chunk_base + (cache->is_cma ? ch_quants_bytes : quants_size));
                        
                        for (int b = 0; b < num_blocks; b++) {
                            const uint8_t * block_ptr = src_weight_base + r * weight->nb[1] + b * weight->nb[0];
                            int dst_idx = r_in_ch * num_blocks + b;
                            cached_scales[dst_idx] = *(const uint16_t *)block_ptr;
                            const uint8_t * qs = block_ptr + 2;
                            if (is_q8) {
                                uint8_t * dst_qs = &cached_quants[dst_idx * 32];
                                for (int i = 0; i < 32; i++) dst_qs[i] = (uint8_t)((int8_t)qs[i] + 128);
                            } else {
                                uint8_t * dst_qs = &cached_quants[dst_idx * 16];
                                for (int i = 0; i < 8; i++) {
                                    dst_qs[i] = (qs[i*2] & 0xF) | ((qs[i*2+1] & 0xF) << 4);
                                    dst_qs[i+8] = ((qs[i*2] >> 4) & 0xF) | (qs[i*2+1] & 0xF0);
                                }
                            }
                        }
                    }
                }
            }
            if (cache->is_cma) {
                for (auto & chunk : cache->cma_chunks) {
                    vcsm_unlock_ptr(chunk.cpu_ptr);
                    chunk.cpu_ptr = vcsm_lock(chunk.handle);
                }
            }
            weight->extra = cache;
            ctx->caches.push_back(cache);
            if (weight->data) {
                uintptr_t addr = (uintptr_t)weight->data;
                long page_sz = sysconf(_SC_PAGESIZE);
                uintptr_t p_start = (addr + page_sz - 1) & ~(page_sz - 1);
                uintptr_t p_end   = (addr + ggml_nbytes(weight)) & ~(page_sz - 1);
                if (p_end > p_start) {
                    madvise((void *)p_start, p_end - p_start, MADV_DONTNEED);
                }
            }
        }
    }
    
    for (int i = 0; i < ggml_graph_n_nodes(cgraph); i++) {
        struct ggml_tensor * node = ggml_graph_node(cgraph, i);
        
        if (node->op == GGML_OP_MUL_MAT && (node->src[0]->type == GGML_TYPE_Q4_0 || node->src[0]->type == GGML_TYPE_Q8_0)) {
            struct ggml_tensor * weight = node->src[0];
            struct ggml_tensor * act = node->src[1];
            struct ggml_tensor * out = node;
            
            if (!weight->data || !act->data || !out->data) {
                fprintf(stderr, "VC4: NULL data at node %d\n", i);
                return GGML_STATUS_FAILED;
            }
            
            bool is_q8 = weight->type == GGML_TYPE_Q8_0;
            int M = weight->ne[1];
            int K = weight->ne[0];
            int num_blocks = K / 32;
            int N = act->ne[1]; // batch size 1
            int ne2 = act->ne[2];
            int ne3 = act->ne[3];
            
            int r2 = act->ne[2] / weight->ne[2];
            int r3 = act->ne[3] / weight->ne[3];
            
            int M_padded = (M + 15) & ~15;
            
            uint32_t quants_per_block = is_q8 ? 32 : 16;
            uint32_t quants_size = M_padded * num_blocks * quants_per_block;
            uint32_t scales_size = M_padded * num_blocks * 2;
            uint32_t act_size = K * sizeof(float);
            uint32_t out_size = M_padded * sizeof(float);
            
            uint32_t offset = 0;
            
            unsigned bus_act = ctx->b_scratch.bus_addr + offset;
            float * arm_act = (float *)((uint8_t *)ctx->b_scratch.arm_addr + offset);
            offset = (offset + act_size + 3) & ~3;
            
            unsigned bus_out = ctx->b_scratch.bus_addr + offset;
            float * arm_out = (float *)((uint8_t *)ctx->b_scratch.arm_addr + offset);
            offset = (offset + out_size + 3) & ~3;
            
            unsigned bus_unif = ctx->b_scratch.bus_addr + offset;
            unsigned * arm_unif = (unsigned *)((uint8_t *)ctx->b_scratch.arm_addr + offset);
            offset = (offset + 12 * 5 * 4 + 3) & ~3;
            
            GGML_ASSERT(offset <= 4 * 1024 * 1024 && "VC4 scratch buffer overflow");
            
            uint32_t base_scratch_offset = offset;

            
            int rows_per_qpu = 16;
            int qpus = 12;
            int rows_per_dispatch = qpus * rows_per_qpu;
            
            int last_i02 = -1;
            int last_i03 = -1;
            
            unsigned cur_bus_quants = 0;
            unsigned cur_bus_scales = 0;

            mulmat_count++;
            qpu_exec_reset_stats();

            // Loop over batch
            for (int i3 = 0; i3 < ne3; i3++) {
                vc4_weight_cache * cache = (vc4_weight_cache *)weight->extra;
                uint32_t layer_cache_size = quants_size + scales_size;
                
                for (int i2 = 0; i2 < ne2; i2++) {
                    int i02 = i2 / r2;
                    int i03 = i3 / r3;
                    
                    if (i02 != last_i02 || i03 != last_i03) {
                    cache = (vc4_weight_cache *)weight->extra;
                    }
                    
                    uint32_t layer_cache_size = quants_size + scales_size;
                    
                    if (cache->is_cma) {
                        uint32_t offset_in_cache = (i03 * weight->ne[2] + i02) * layer_cache_size;
                        cur_bus_quants = cache->cma_bus_addr + offset_in_cache;
                        cur_bus_scales = cache->cma_bus_addr + offset_in_cache + quants_size;
                    } else if (cache->is_gpu) {
                        uint32_t offset_in_cache = (i03 * weight->ne[2] + i02) * layer_cache_size;
                        cur_bus_quants = cache->gpu_buf.bus_addr + offset_in_cache;
                        cur_bus_scales = cache->gpu_buf.bus_addr + offset_in_cache + quants_size;
                    } else {
                        // Strategy A: weights are streamed per dispatch chunk below
                    }
                    
                    last_i02 = i02;
                    last_i03 = i03;

 
                    for (int i1 = 0; i1 < N; i1++) {
                        // Copy activation for this batch
                        const char * src_act_base = (const char *)act->data + i1 * act->nb[1] + i2 * act->nb[2] + i3 * act->nb[3];
                        uint64_t ac_start = get_time_us();
                        if (ggml_is_contiguous(act)) {
                            memcpy(arm_act, src_act_base, K * sizeof(float));
                        } else {
                            for (int k = 0; k < K; k++) {
                                arm_act[k] = *(const float *)(src_act_base + k * act->nb[0]);
                            }
                        }
                        act_copy_us += get_time_us() - ac_start;
                        
                        // Dispatch to QPU
                        uint64_t qpu_start = get_time_us();
                        for (int r_base = 0; r_base < M; r_base += rows_per_dispatch) {
                            int rows_left = M_padded - r_base;
                            int active_qpus = (rows_left + rows_per_qpu - 1) / rows_per_qpu;
                            if (active_qpus > qpus) active_qpus = qpus;
                            int dispatch_rows = active_qpus * rows_per_qpu;
                            
                            unsigned this_bus_quants = 0;
                            unsigned this_bus_scales = 0;
                            
                            if (cache->is_cma) {
                                int ch = r_base / cache->rows_per_chunk;
                                int r_in_ch = r_base % cache->rows_per_chunk;
                                int ch_idx = (i03 * weight->ne[2] + i02) * cache->num_chunks_per_matrix + ch;
                                int ch_r_count = std::min(cache->rows_per_chunk, M_padded - ch * cache->rows_per_chunk);
                                uint32_t ch_quants_bytes = ch_r_count * num_blocks * quants_per_block;
                                
                                unsigned chunk_bus_quants = cache->cma_chunks[ch_idx].bus_addr;
                                unsigned chunk_bus_scales = chunk_bus_quants + ch_quants_bytes;
                                
                                this_bus_quants = chunk_bus_quants - (r_base - r_in_ch) * num_blocks * quants_per_block;
                                this_bus_scales = chunk_bus_scales - (r_base - r_in_ch) * num_blocks * 2;
                            } else if (cache->is_gpu) {
                                uint32_t offset_in_cache = (i03 * weight->ne[2] + i02) * layer_cache_size;
                                this_bus_quants = cache->gpu_buf.bus_addr + offset_in_cache;
                                this_bus_scales = cache->gpu_buf.bus_addr + offset_in_cache + quants_size;
                            } else {
                                unsigned fallback_offset = base_scratch_offset;
                                
                                unsigned bus_quants = ctx->b_scratch.bus_addr + fallback_offset;
                                uint8_t * arm_quants = (uint8_t *)ctx->b_scratch.arm_addr + fallback_offset;
                                uint32_t chunk_quants_size = dispatch_rows * num_blocks * quants_per_block;
                                fallback_offset = (fallback_offset + chunk_quants_size + 3) & ~3;
                                
                                unsigned bus_scales = ctx->b_scratch.bus_addr + fallback_offset;
                                uint16_t * arm_scales = (uint16_t *)((uint8_t *)ctx->b_scratch.arm_addr + fallback_offset);
                                uint32_t chunk_scales_size = dispatch_rows * num_blocks * 2;
                                fallback_offset = (fallback_offset + chunk_scales_size + 3) & ~3;
                                
                                GGML_ASSERT(fallback_offset <= 4 * 1024 * 1024 && "VC4 scratch buffer overflow in Strategy A dispatch chunk");
                                
                                uint8_t * current_cache = (uint8_t *)cache->cpu_ptr + (i03 * weight->ne[2] + i02) * layer_cache_size;
                                uint8_t * src_quants = current_cache + r_base * num_blocks * quants_per_block;
                                uint8_t * src_scales = current_cache + quants_size + r_base * num_blocks * 2;
                                
                                uint64_t mc_start = get_time_us();
                                memcpy(arm_quants, src_quants, chunk_quants_size);
                                memcpy(arm_scales, src_scales, chunk_scales_size);
                                memcpy_us += get_time_us() - mc_start;
                                
                                this_bus_quants = bus_quants - r_base * num_blocks * quants_per_block;
                                this_bus_scales = bus_scales - r_base * num_blocks * 2;
                            }
                            
                            for (int q = 0; q < active_qpus; q++) {
                                int row = r_base + q * rows_per_qpu;
                                arm_unif[q*5 + 0] = this_bus_quants + row * num_blocks * quants_per_block;
                                arm_unif[q*5 + 1] = this_bus_scales + row * num_blocks * 2;
                                arm_unif[q*5 + 2] = bus_act;
                                arm_unif[q*5 + 3] = bus_out + row * 4;
                                arm_unif[q*5 + 4] = num_blocks;
                            }
                            
                            struct qpu_buffer b_code = is_q8 ? ctx->b_code_q8_0 : ctx->b_code_q4_0;
                            int ret = qpu_execute(&ctx->exec_ctx, b_code.bus_addr, bus_unif, active_qpus, 5 * sizeof(unsigned));
                            dispatch_count++;
                            if (ret < 0) {
                                fprintf(stderr, "VC4: QPU execute failed (ret=%d) at node %d, M=%d K=%d, r_base=%d\n",
                                        ret, i, M, K, r_base);
                                return GGML_STATUS_FAILED;
                            }
                        }
                        qpu_us += get_time_us() - qpu_start;
                        
                        // Copy output back for this batch
                        char * dst_out_base = (char *)out->data + i1 * out->nb[1] + i2 * out->nb[2] + i3 * out->nb[3];
                        uint64_t oc_start = get_time_us();
                        for (int m = 0; m < M; m++) {
                            *(float *)(dst_out_base + m * out->nb[0]) = arm_out[m];
                        }
                        out_copy_us += get_time_us() - oc_start;
                    }
                }
            }
            
            if (vc4_debug) {
                uint64_t qpu_dispatch_us, qpu_dispatches, qpu_timeouts;
                qpu_exec_get_stats(&qpu_dispatch_us, &qpu_dispatches, &qpu_timeouts);
                fprintf(stderr, "VC4 MUL_MAT[%d]: M=%d K=%d N=%d | memcpy=%.1fms act=%.1fms qpu=%.1fms(out %.1fms in %llu dispatches) out=%.1fms | timeouts=%llu\n",
                        i, M, K, N,
                        (double)memcpy_us/1000, (double)act_copy_us/1000,
                        (double)qpu_us/1000, (double)qpu_dispatch_us/1000,
                        (unsigned long long)qpu_dispatches,
                        (double)out_copy_us/1000,
                        (unsigned long long)qpu_timeouts);
            }
        } else if (node->op == GGML_OP_GET_ROWS) {
            struct ggml_tensor * weight = node->src[0];
            struct ggml_tensor * inp = node->src[1];
            struct ggml_tensor * out = node;
            
            vc4_weight_cache * cache = (vc4_weight_cache *)weight->extra;
            const uint8_t * src_base = cache && cache->is_cma && cache->cma_cpu_ptr ? (const uint8_t *)cache->cma_cpu_ptr : (const uint8_t *)weight->data;
            
            int64_t K = weight->ne[0];
            int64_t N = ggml_nelements(inp);
            size_t row_size = ggml_row_size(weight->type, K);
            
            const int32_t * ids = (const int32_t *)inp->data;
            uint8_t * dst = (uint8_t *)out->data;
            
            for (int64_t r = 0; r < N; r++) {
                int32_t id = ids[r];
                memcpy(dst + r * row_size, src_base + id * row_size, row_size);
            }
            if (vc4_debug) {
                fprintf(stderr, "VC4 GET_ROWS: weight shape=[%lld,%lld] N=%lld\n",
                        (long long)weight->ne[0], (long long)weight->ne[1], (long long)N);
            }
        } else if (node->op != GGML_OP_NONE && node->op != GGML_OP_RESHAPE && 
                   node->op != GGML_OP_VIEW && node->op != GGML_OP_PERMUTE && 
                   node->op != GGML_OP_TRANSPOSE && node->op != GGML_OP_ADD) {
            // Unhandled non-trivial op - this should not happen if supports_op is correct
            fprintf(stderr, "VC4: WARNING - unhandled op %d at node %d\n", node->op, i);
        }
    }
    
    total_memcpy_us += memcpy_us;
    total_act_copy_us += act_copy_us;
    total_out_copy_us += out_copy_us;
    total_qpu_us += qpu_us;
    total_graph_us += get_time_us() - graph_start;
    total_mulmat_calls += mulmat_count;
    total_dispatch_count += dispatch_count;
    
    return GGML_STATUS_SUCCESS;
}

static ggml_backend_t ggml_backend_vc4_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    if (getenv("VC4_DEBUG")) vc4_debug = atoi(getenv("VC4_DEBUG"));
    
    ggml_backend_vc4_context * ctx = new ggml_backend_vc4_context;
    ctx->mb = mbox_open();
    if (ctx->mb < 0) {
        delete ctx;
        return NULL;
    }
    qpu_enable(ctx->mb, 1);
    qpu_exec_init(&ctx->exec_ctx);

    if (vcsm_init() != 0) {
        fprintf(stderr, "VC4: Warning - Failed to initialize VCSM. Zero-copy will be disabled.\n");
    } else {
        if (vc4_debug) {
            fprintf(stderr, "VC4: VCSM initialized successfully.\n");
        }
    }


    FILE *f = fopen("/home/paleshell/libqpu_compute/qpu_asm/matvec_q4_0.bin", "rb");
    if (f) {
        fseek(f, 0, SEEK_END);
        unsigned code_size = ftell(f);
        fseek(f, 0, SEEK_SET);
        ctx->b_code_q4_0 = qpu_mem_alloc(ctx->mb, code_size + 1024);
        fread(ctx->b_code_q4_0.arm_addr, 1, code_size, f);
        fclose(f);
    } else {
        printf("VC4: Failed to load Q4_0 kernel binary!\n");
        qpu_exec_cleanup(&ctx->exec_ctx);
        qpu_enable(ctx->mb, 0);
        mbox_close(ctx->mb);
        delete ctx;
        return NULL;
    }

    FILE *f8 = fopen("/home/paleshell/libqpu_compute/qpu_asm/matvec_q8_0.bin", "rb");
    if (f8) {
        fseek(f8, 0, SEEK_END);
        unsigned code_size = ftell(f8);
        fseek(f8, 0, SEEK_SET);
        ctx->b_code_q8_0 = qpu_mem_alloc(ctx->mb, code_size + 1024);
        fread(ctx->b_code_q8_0.arm_addr, 1, code_size, f8);
        fclose(f8);
    } else {
        printf("VC4: Failed to load Q8_0 kernel binary!\n");
        if (ctx->b_code_q4_0.arm_addr) qpu_mem_free(ctx->mb, &ctx->b_code_q4_0);
        qpu_exec_cleanup(&ctx->exec_ctx);
        qpu_enable(ctx->mb, 0);
        mbox_close(ctx->mb);
        delete ctx;
        return NULL;
    }

    ctx->b_scratch = qpu_mem_alloc(ctx->mb, 4 * 1024 * 1024); // 4MB streaming buffer
    if (!ctx->b_scratch.arm_addr) {
        fprintf(stderr, "VC4: Failed to allocate scratch buffer!\n");
        if (ctx->b_code_q4_0.arm_addr) qpu_mem_free(ctx->mb, &ctx->b_code_q4_0);
        if (ctx->b_code_q8_0.arm_addr) qpu_mem_free(ctx->mb, &ctx->b_code_q8_0);
        qpu_exec_cleanup(&ctx->exec_ctx);
        qpu_enable(ctx->mb, 0);
        mbox_close(ctx->mb);
        delete ctx;
        return NULL;
    }

    ggml_backend_t backend = new ggml_backend {
        /* .guid      = */ ggml_backend_vc4_guid(),
        /* .iface     = */ {
            /* .get_name            = */ ggml_backend_vc4_get_name,
            /* .free                = */ ggml_backend_vc4_free,
            /* .set_tensor_async    = */ NULL,
            /* .get_tensor_async    = */ NULL,
            /* .set_tensor_2d_async = */ NULL,
            /* .get_tensor_2d_async = */ NULL,
            /* .cpy_tensor_async    = */ NULL,
            /* .synchronize         = */ NULL,
            /* .graph_plan_create   = */ NULL,
            /* .graph_plan_free     = */ NULL,
            /* .graph_plan_update   = */ NULL,
            /* .graph_plan_compute  = */ NULL,
            /* .graph_compute       = */ ggml_backend_vc4_graph_compute,
            /* .event_record        = */ NULL,
            /* .event_wait          = */ NULL,
            /* .graph_optimize      = */ NULL,
        },
        /* .device    = */ dev,
        /* .context   = */ ctx,
    };
    return backend;
}

static ggml_backend_buffer_type_t ggml_backend_vc4_device_get_buffer_type(ggml_backend_dev_t dev) {
    return ggml_backend_cpu_buffer_type(); // Strategy A
}

static struct ggml_backend_device_i ggml_backend_vc4_device_i = {
    /* .get_name             = */ ggml_backend_vc4_device_get_name,
    /* .get_description      = */ ggml_backend_vc4_device_get_description,
    /* .get_memory           = */ ggml_backend_vc4_device_get_memory,
    /* .get_type             = */ ggml_backend_vc4_device_get_type,
    /* .get_props            = */ ggml_backend_vc4_device_get_props,
    /* .init_backend         = */ ggml_backend_vc4_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_vc4_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ NULL,
    /* .supports_op          = */ ggml_backend_vc4_device_supports_op,
    /* .supports_buft        = */ ggml_backend_vc4_device_supports_buft,
    /* .offload_op           = */ ggml_backend_vc4_device_offload_op,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

extern struct ggml_backend_reg ggml_backend_vc4_reg;

static struct ggml_backend_device ggml_backend_vc4_device = {
    /* .iface   = */ ggml_backend_vc4_device_i,
    /* .reg     = */ &ggml_backend_vc4_reg,
    /* .context = */ NULL,
};

// Register functions
static const char * ggml_backend_vc4_reg_get_name(ggml_backend_reg_t reg) {
    return "VC4";
}

static size_t ggml_backend_vc4_reg_get_device_count(ggml_backend_reg_t reg) {
    return 1;
}

static ggml_backend_dev_t ggml_backend_vc4_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    return &ggml_backend_vc4_device;
}

static void * ggml_backend_vc4_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    return NULL;
}

static struct ggml_backend_reg_i ggml_backend_vc4_reg_i = {
    /* .get_name         = */ ggml_backend_vc4_reg_get_name,
    /* .get_device_count = */ ggml_backend_vc4_reg_get_device_count,
    /* .get_device       = */ ggml_backend_vc4_reg_get_device,
    /* .get_proc_address = */ ggml_backend_vc4_reg_get_proc_address,
};

struct ggml_backend_reg ggml_backend_vc4_reg = {
    /* .api_version = */ GGML_BACKEND_API_VERSION,
    /* .iface       = */ ggml_backend_vc4_reg_i,
    /* .context     = */ NULL,
};

GGML_BACKEND_DL_IMPL(ggml_backend_vc4_reg_init)

ggml_backend_reg_t ggml_backend_vc4_reg_init(void) {
    return &ggml_backend_vc4_reg;
}

GGML_API ggml_backend_t ggml_backend_vc4_init(void) {
    return ggml_backend_vc4_device_init_backend(&ggml_backend_vc4_device, NULL);
}

GGML_API bool ggml_backend_is_vc4(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_vc4_guid());
}

GGML_API ggml_backend_buffer_type_t ggml_backend_vc4_buffer_type(void) {
    return ggml_backend_vc4_device_get_buffer_type(&ggml_backend_vc4_device);
}
