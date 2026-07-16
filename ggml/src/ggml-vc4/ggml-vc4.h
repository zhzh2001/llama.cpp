#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

// Initialize the VC4 backend
GGML_API ggml_backend_t ggml_backend_vc4_init(void);

// Check if the VC4 backend is available
GGML_API bool ggml_backend_is_vc4(ggml_backend_t backend);

// Get the VC4 buffer type
GGML_API ggml_backend_buffer_type_t ggml_backend_vc4_buffer_type(void);

// Register backend
GGML_API ggml_backend_reg_t ggml_backend_vc4_reg_init(void);

#ifdef  __cplusplus
}
#endif
