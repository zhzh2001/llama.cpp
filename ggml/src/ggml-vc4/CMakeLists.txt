ggml_add_backend_library(ggml-vc4
    ggml-vc4.cpp
    ${CMAKE_SOURCE_DIR}/../libqpu_compute/qpu_mem.c
    ${CMAKE_SOURCE_DIR}/../libqpu_compute/qpu_exec.c
    ${CMAKE_SOURCE_DIR}/../libqpu_compute/qpu_mailbox.c
    ${CMAKE_SOURCE_DIR}/../libqpu_compute/gpu_fft_base.c
)

target_include_directories(ggml-vc4 PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    ${CMAKE_SOURCE_DIR}/../libqpu_compute
)

target_link_libraries(ggml-vc4 PRIVATE ggml-base vcsm)
