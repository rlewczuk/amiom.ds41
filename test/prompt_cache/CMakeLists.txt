# SPDX-License-Identifier: Apache-2.0

# amiom_prompt_cache's tests: host only; only suite ssd writes files, under TMPDIR.
add_executable(test_prompt_cache
        support.hpp
        test_commit.cpp
        test_counters.cpp
        test_entries.cpp
        test_evict.cpp
        test_key.cpp
        test_lookup.cpp
        test_lower.cpp
        test_pool.cpp
        test_properties.cpp
        test_retention.cpp
        test_speed.cpp
        ssd_support.hpp
        test_ssd.cpp
        test_ssd_behind.cpp
        test_ssd_limits.cpp
        test_sweep.cpp
        test_threads.cpp
)

target_link_libraries(test_prompt_cache
    PRIVATE
        amiom_test_main
        amiom_prompt_cache
)
# xxhash.h, for test_ssd.cpp's independent header checksum.
target_include_directories(test_prompt_cache SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/xxhash)

amiom_add_test(NAME host_prompt_cache COMMAND test_prompt_cache --test-suite-exclude=properties,ssd LABEL host)
amiom_add_test(NAME host_prompt_cache_properties COMMAND test_prompt_cache --test-suite=properties LABEL host)
amiom_add_test(NAME host_prompt_cache_ssd COMMAND test_prompt_cache --test-suite=ssd LABEL host)

# A fetch against a cancel with the interleaving forced: its own executable, since it replaces
# aligned_alloc. About 0.6 s of fixed sleeps, a few KiB written under TMPDIR.
add_executable(test_prompt_cache_race ssd_support.hpp test_ssd_race.cpp)
target_link_libraries(test_prompt_cache_race PRIVATE amiom_test_main amiom_prompt_cache)
amiom_add_test(NAME host_prompt_cache_ssd_race COMMAND test_prompt_cache_race LABEL host)

# 1x TP-dedup Cache Block and compact Restore Point codec (pure-host; links amiom_deepseek_host
# only to cross-check kv_format = 2 layout against Format1Policy).
add_executable(test_tp_dedup_blocks test_tp_dedup_blocks.cpp)
target_include_directories(test_tp_dedup_blocks PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_tp_dedup_blocks PRIVATE amiom_test_main amiom_prompt_cache amiom_deepseek_host)
amiom_add_test(NAME host_tp_dedup_blocks COMMAND test_tp_dedup_blocks LABEL host)

# Offload-aware GDSF reclamation, 8 MiB bounded async SSD spillover, and restart persistence
# (strictly pure-host: links only amiom_test_main and amiom_prompt_cache).
add_executable(test_gdsf_ssd_spill ssd_support.hpp support.hpp test_gdsf_ssd_spill.cpp)
target_include_directories(test_gdsf_ssd_spill PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_gdsf_ssd_spill PRIVATE amiom_test_main amiom_prompt_cache)
amiom_add_test(NAME host_gdsf_and_ssd_spill COMMAND test_gdsf_ssd_spill LABEL host)
