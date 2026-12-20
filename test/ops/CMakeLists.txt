# SPDX-License-Identifier: Apache-2.0

add_executable(test_op_add test_add.cpp)
target_include_directories(test_op_add PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_op_add PRIVATE libamiom amiom_test_main)

amiom_add_test(NAME host_op_add COMMAND test_op_add --test-suite=host LABEL host)
amiom_add_test(NAME device_op_add COMMAND test_op_add --test-suite=device LABEL device GPUS 1)

add_executable(test_op_argmax test_argmax.cpp)
target_include_directories(test_op_argmax PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_op_argmax PRIVATE libamiom amiom_test_main)

amiom_add_test(NAME host_op_argmax COMMAND test_op_argmax --test-suite=host LABEL host)
amiom_add_test(NAME device_op_argmax COMMAND test_op_argmax --test-suite=device LABEL device GPUS 1)

add_executable(test_op_matmul test_matmul.cpp)
target_include_directories(test_op_matmul PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_op_matmul PRIVATE libamiom amiom_test_main)

amiom_add_test(NAME host_op_matmul COMMAND test_op_matmul --test-suite=host LABEL host)
amiom_add_test(NAME device_op_matmul COMMAND test_op_matmul --test-suite=device LABEL device GPUS 1)

add_executable(test_op_mhc test_mhc.cpp)
target_include_directories(test_op_mhc PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_op_mhc PRIVATE libamiom amiom_test_main)

amiom_add_test(NAME host_op_mhc COMMAND test_op_mhc --test-suite=host LABEL host)
amiom_add_test(NAME device_op_mhc COMMAND test_op_mhc --test-suite=device LABEL device GPUS 1)
amiom_add_test(NAME device_op_mhc_golden COMMAND test_op_mhc --test-suite=device_golden LABEL device GPUS 1 NEEDS AMIOM_DATA_DIR)

add_executable(test_op_rounding test_rounding.cpp)
target_include_directories(test_op_rounding PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_op_rounding PRIVATE libamiom amiom_test_main)

amiom_add_test(NAME host_op_rounding COMMAND test_op_rounding --test-suite=host LABEL host)
amiom_add_test(NAME device_op_rounding COMMAND test_op_rounding --test-suite=device LABEL device GPUS 1)
amiom_add_test(
    NAME device_op_rounding_golden
    COMMAND test_op_rounding --test-suite=device_golden
    LABEL device
    GPUS 1
    NEEDS AMIOM_DATA_DIR
)

add_executable(test_op_linear test_linear.cpp)
target_include_directories(test_op_linear PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_op_linear PRIVATE libamiom amiom_test_main)

amiom_add_test(NAME host_op_linear COMMAND test_op_linear --test-suite=host LABEL host)
amiom_add_test(NAME device_op_linear COMMAND test_op_linear --test-suite=device LABEL device GPUS 1)
amiom_add_test(
    NAME device_op_linear_golden
    COMMAND test_op_linear --test-suite=golden
    LABEL device
    GPUS 1
    NEEDS AMIOM_DATA_DIR
)

add_executable(test_op_row_write test_row_write.cpp)
target_include_directories(test_op_row_write PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_op_row_write PRIVATE libamiom amiom_test_main)

amiom_add_test(NAME host_op_row_write COMMAND test_op_row_write --test-suite=host LABEL host)
amiom_add_test(NAME device_op_row_write COMMAND test_op_row_write --test-suite=device LABEL device GPUS 1)

add_executable(test_op_silu_glu test_silu_glu.cpp)
target_include_directories(test_op_silu_glu PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_op_silu_glu PRIVATE libamiom amiom_test_main)

amiom_add_test(NAME host_op_silu_glu COMMAND test_op_silu_glu --test-suite=host LABEL host)
amiom_add_test(NAME device_op_silu_glu COMMAND test_op_silu_glu --test-suite=device LABEL device GPUS 1)

add_executable(test_op_compressor_pool test_compressor_pool.cpp)
target_include_directories(test_op_compressor_pool PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_op_compressor_pool PRIVATE libamiom amiom_test_main)

amiom_add_test(NAME host_op_compressor_pool COMMAND test_op_compressor_pool --test-suite=host LABEL host)
amiom_add_test(NAME device_op_compressor_pool COMMAND test_op_compressor_pool --test-suite=device LABEL device GPUS 1)

add_executable(test_op_rope test_rope.cpp)
target_include_directories(test_op_rope PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_op_rope PRIVATE libamiom amiom_test_main)

amiom_add_test(NAME host_op_rope COMMAND test_op_rope --test-suite=host LABEL host)
amiom_add_test(NAME device_op_rope COMMAND test_op_rope --test-suite=device LABEL device GPUS 1)

add_executable(test_op_router_act test_router_act.cpp)
target_include_directories(test_op_router_act PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_op_router_act PRIVATE libamiom amiom_test_main)

amiom_add_test(NAME host_op_router_act COMMAND test_op_router_act --test-suite=host LABEL host)
amiom_add_test(NAME device_op_router_act COMMAND test_op_router_act --test-suite=device LABEL device GPUS 1)

add_executable(test_op_stream_mean test_stream_mean.cpp)
target_include_directories(test_op_stream_mean PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_op_stream_mean PRIVATE libamiom amiom_test_main)

amiom_add_test(NAME host_op_stream_mean COMMAND test_op_stream_mean --test-suite=host LABEL host)
amiom_add_test(NAME device_op_stream_mean COMMAND test_op_stream_mean --test-suite=device LABEL device GPUS 1)

add_executable(test_op_engram_add test_engram_add.cpp)
target_include_directories(test_op_engram_add PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_op_engram_add PRIVATE libamiom amiom_test_main)

amiom_add_test(NAME host_op_engram_add COMMAND test_op_engram_add --test-suite=host LABEL host)
amiom_add_test(NAME device_op_engram_add COMMAND test_op_engram_add --test-suite=device LABEL device GPUS 1)

add_executable(test_op_rmsnorm test_rmsnorm.cpp)
target_include_directories(test_op_rmsnorm PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_op_rmsnorm PRIVATE libamiom amiom_test_main)

amiom_add_test(NAME host_op_rmsnorm COMMAND test_op_rmsnorm --test-suite=host LABEL host)
amiom_add_test(NAME device_op_rmsnorm COMMAND test_op_rmsnorm --test-suite=device LABEL device GPUS 1)

add_executable(test_op_index_candidates test_index_candidates.cpp)
target_include_directories(test_op_index_candidates PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_op_index_candidates PRIVATE libamiom amiom_test_main)

amiom_add_test(NAME host_op_index_candidates COMMAND test_op_index_candidates --test-suite=host LABEL host)
amiom_add_test(NAME device_op_index_candidates COMMAND test_op_index_candidates --test-suite=device LABEL device GPUS 1)

add_executable(test_op_topk test_topk.cpp)
target_include_directories(test_op_topk PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_op_topk PRIVATE libamiom amiom_test_main)

amiom_add_test(NAME host_op_topk COMMAND test_op_topk --test-suite=host LABEL host)
amiom_add_test(NAME device_op_topk COMMAND test_op_topk --test-suite=device LABEL device GPUS 1)

add_executable(test_op_indexer_score test_indexer_score.cpp)
target_include_directories(test_op_indexer_score PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_op_indexer_score PRIVATE libamiom amiom_test_main)

amiom_add_test(NAME host_op_indexer_score COMMAND test_op_indexer_score --test-suite=host LABEL host)
amiom_add_test(NAME device_op_indexer_score COMMAND test_op_indexer_score --test-suite=device LABEL device GPUS 1)

add_executable(test_op_moe_mxfp4 test_moe_mxfp4.cpp)
target_include_directories(test_op_moe_mxfp4 PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_op_moe_mxfp4 PRIVATE libamiom amiom_test_main)

amiom_add_test(NAME host_op_moe_mxfp4 COMMAND test_op_moe_mxfp4 --test-suite=host LABEL host)
amiom_add_test(NAME device_op_moe_mxfp4 COMMAND test_op_moe_mxfp4 --test-suite=device LABEL device GPUS 1)
amiom_add_test(
    NAME device_op_moe_mxfp4_golden
    COMMAND test_op_moe_mxfp4 --test-suite=device_golden
    LABEL device
    GPUS 1
    NEEDS AMIOM_DATA_DIR
)

add_executable(test_op_p2p_ar test_p2p_ar.cpp)
target_include_directories(test_op_p2p_ar PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_op_p2p_ar PRIVATE libamiom amiom_test_main)

amiom_add_test(NAME host_op_p2p_ar COMMAND test_op_p2p_ar --test-suite=host LABEL host)
amiom_add_test(NAME device_op_p2p_ar_1gpu COMMAND test_op_p2p_ar --test-suite=device_1gpu LABEL device GPUS 1)
amiom_add_test(NAME device_op_p2p_ar_2gpu COMMAND test_op_p2p_ar --test-suite=device_2gpu LABEL device GPUS 2)
amiom_add_test(NAME device_op_p2p_ar_4gpu COMMAND test_op_p2p_ar --test-suite=device_4gpu LABEL device GPUS 4)

add_executable(test_op_sparse_attn test_sparse_attn.cpp)
target_include_directories(test_op_sparse_attn PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_op_sparse_attn PRIVATE libamiom amiom_test_main)

amiom_add_test(NAME host_op_sparse_attn COMMAND test_op_sparse_attn --test-suite=host LABEL host)
amiom_add_test(NAME device_op_sparse_attn COMMAND test_op_sparse_attn --test-suite=device LABEL device GPUS 1)
amiom_add_test(
    NAME device_op_sparse_attn_golden
    COMMAND test_op_sparse_attn --test-suite=device_golden
    LABEL device
    GPUS 1
    NEEDS AMIOM_DATA_DIR
)

add_executable(test_op_moe_ggml_quants test_moe_ggml_quants.cpp)
target_include_directories(test_op_moe_ggml_quants PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_op_moe_ggml_quants PRIVATE libamiom amiom_test_main)

amiom_add_test(NAME host_op_moe_ggml_quants COMMAND test_op_moe_ggml_quants --test-suite=host LABEL host)
amiom_add_test(NAME device_op_moe_ggml_quants COMMAND test_op_moe_ggml_quants --test-suite=device LABEL device GPUS 1)
