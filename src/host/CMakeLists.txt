# SPDX-License-Identifier: Apache-2.0

# Standalone HIP-free Zen-2 AVX2+FMA+F16C host MoE library.
# Baseline TUs compile with zero ISA flags so cpu_features() throws std::runtime_error
# instead of raising SIGILL; only explicit kernel TUs receive -mavx2 -mfma -mf16c -ffp-contract=off.
add_library(amiom_host_moe STATIC
    cpu_features.cpp
    decode.cpp
    decode.hpp
    gguf_host_form.cpp
    gguf_host_form.hpp
    host_form.cpp
    mxfp4_avx2.cpp
    mxfp4_avx2.hpp
    quant_i.cpp
    quant_i.hpp
    quant_k.cpp
    quant_k.hpp
    quant_legacy.cpp
    quant_legacy.hpp
    quant_registry.cpp
    quant_ud.cpp
    quant_ud.hpp
    sweep.cpp
    sweep.hpp
    thread_pool.cpp
    ggml/ggml-common.h
    ggml/ggml-shim.h
    ggml/iq_extra_vec_dot.c
    ggml/iq_extra_vec_dot.h
    ggml/iq_vec_dot.c
    ggml/iq_vec_dot.h
    ggml/k_vec_dot.c
    ggml/k_vec_dot.h
    ggml/legacy_vec_dot.c
    ggml/legacy_vec_dot.h
    ggml/q8k_tiled_avx2.cpp
    ggml/q8k_tiled_avx2.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/host/cpu_features.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/host/host_form.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/host/quant_registry.hpp
    ${PROJECT_SOURCE_DIR}/include/amiom/host/thread_pool.hpp
)

target_include_directories(amiom_host_moe
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(amiom_host_moe
    PUBLIC
        amiom_loader
        amiom_reader
    PRIVATE
        Threads::Threads
)

# Strict Zen-2 ISA flag set: never -mavx512*, -mavxvnni, or -march=native.
set(amiom_host_isa -mavx2 -mfma -mf16c -ffp-contract=off)
set(amiom_host_isa_sources
    ${CMAKE_CURRENT_SOURCE_DIR}/decode.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mxfp4_avx2.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ggml/iq_extra_vec_dot.c
    ${CMAKE_CURRENT_SOURCE_DIR}/ggml/iq_vec_dot.c
    ${CMAKE_CURRENT_SOURCE_DIR}/ggml/k_vec_dot.c
    ${CMAKE_CURRENT_SOURCE_DIR}/ggml/legacy_vec_dot.c
    ${CMAKE_CURRENT_SOURCE_DIR}/ggml/q8k_tiled_avx2.cpp
)

set_source_files_properties(${amiom_host_isa_sources}
    TARGET_DIRECTORY amiom_host_moe
    PROPERTIES COMPILE_OPTIONS "${amiom_host_isa}"
)

set_property(GLOBAL PROPERTY amiom_host_isa_sources "${amiom_host_isa_sources}")
