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

set(VC4_QPU_ASM_DIR "${CMAKE_SOURCE_DIR}/../libqpu_compute/qpu_asm")
add_custom_target(vc4-qpu-kernels ALL
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:ggml-vc4>/qpu_asm"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${VC4_QPU_ASM_DIR}/matvec_q4_0.bin"
        "${VC4_QPU_ASM_DIR}/matvec_q8_0.bin"
        "$<TARGET_FILE_DIR:ggml-vc4>/qpu_asm"
    COMMENT "Copying VC4 QPU kernels next to runtime binaries"
)
add_dependencies(ggml-vc4 vc4-qpu-kernels)
