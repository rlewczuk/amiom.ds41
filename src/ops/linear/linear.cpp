// SPDX-License-Identifier: Apache-2.0

#include "amiom/ops/linear.hpp"

#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

#include "amiom/error.hpp"
#include "ops/linear/linear_detail.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::ops {

namespace {

[[nodiscard]] bool is_dense_linear_dtype(DataType dt) noexcept {
    return dt == DataType::F32 || dt == DataType::BF16 || dt == DataType::F16;
}

[[nodiscard]] bool is_grouped_linear_dtype(DataType dt) noexcept { return dt == DataType::F32 || dt == DataType::BF16; }

[[nodiscard]] bool is_fp8_out_dtype(DataType dt) noexcept { return dt == DataType::BF16 || dt == DataType::F32; }

[[nodiscard]] std::size_t ceil_div(std::size_t num, std::size_t den) noexcept {
    return (num == 0u) ? 0u : ((num - 1u) / den + 1u);
}

[[nodiscard]] std::uint32_t to_grid_dim_x(std::size_t blocks) {
    constexpr std::size_t kMaxGridX = static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max());
    if (blocks > kMaxGridX) {
        throw std::invalid_argument(
            "amiom::ops::linear: grid_x " + std::to_string(blocks) + " exceeds HIP launch limit");
    }
    return static_cast<std::uint32_t>(blocks);
}

[[nodiscard]] std::uint32_t to_grid_dim_yz(std::size_t blocks) {
    constexpr std::size_t kMaxGridYz = 65535u;
    if (blocks > kMaxGridYz) {
        throw std::invalid_argument(
            "amiom::ops::linear: grid_y/z " + std::to_string(blocks) + " exceeds HIP launch limit (65535)");
    }
    return static_cast<std::uint32_t>(blocks);
}

[[nodiscard]] bool ranges_overlap(const detail::LinearTensorMeta& lhs, const detail::LinearTensorMeta& rhs) noexcept {
    if (lhs.buffer == nullptr || lhs.buffer != rhs.buffer) {
        return false;
    }
    if (lhs.byte_size == 0u || rhs.byte_size == 0u) {
        return false;
    }
    if (lhs.byte_offset < rhs.byte_offset) {
        return lhs.byte_size > rhs.byte_offset - lhs.byte_offset;
    }
    return rhs.byte_size > lhs.byte_offset - rhs.byte_offset;
}

void validate_tensor_basic(
    const detail::LinearTensorMeta& meta, const char* op_name, const char* arg_name, std::size_t expected_rank) {
    if (!meta.has_buffer || meta.shape == nullptr || meta.device == nullptr) {
        throw std::invalid_argument(std::string(op_name) + ": " + arg_name + " must be an initialized tensor");
    }
    if (meta.layout != StorageLayout::RowMajor) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + arg_name + " must have RowMajor layout, got " +
            std::string(layout_name(meta.layout)));
    }
    if (meta.shape->rank() != expected_rank) {
        throw std::invalid_argument(
            std::string(op_name) + ": " + arg_name + " must be rank-" + std::to_string(expected_rank) + ", got shape " +
            meta.shape->to_string());
    }
}

void validate_workspace_meta(
    const detail::LinearTensorMeta& ws,
    const detail::LinearTensorMeta& a,
    const detail::LinearTensorMeta& w,
    const detail::LinearTensorMeta* out,
    const char* op_name) {
    validate_tensor_basic(ws, op_name, "workspace", 1u);
    if (ws.dtype != DataType::U8) {
        throw std::invalid_argument(
            std::string(op_name) + ": workspace must have dtype U8, got " + std::string(dtype_name(ws.dtype)));
    }
    if (ws.device != a.device) {
        throw std::invalid_argument(std::string(op_name) + ": workspace must reside on the same device as inputs");
    }
    if (ranges_overlap(ws, a)) {
        throw std::invalid_argument(std::string(op_name) + ": workspace must not alias a");
    }
    if (ranges_overlap(ws, w)) {
        throw std::invalid_argument(std::string(op_name) + ": workspace must not alias w");
    }
    if (out != nullptr && ranges_overlap(ws, *out)) {
        throw std::invalid_argument(std::string(op_name) + ": workspace must not alias out");
    }
}

[[nodiscard]] detail::LinearTensorMeta extract_meta(const Tensor& tensor) noexcept {
    const auto& buf = tensor.buffer();
    const bool has_buf = static_cast<bool>(buf);
    return detail::LinearTensorMeta{
        .has_buffer = has_buf,
        .buffer = buf.get(),
        .byte_offset = tensor.byte_offset(),
        .byte_size = tensor.byte_size(),
        .shape = &tensor.shape(),
        .dtype = tensor.dtype(),
        .layout = tensor.layout(),
        .device = has_buf ? static_cast<const void*>(&tensor.device()) : nullptr,
    };
}

class ScopedRelaxedCaptureMode {
public:
    explicit ScopedRelaxedCaptureMode(bool active) noexcept {
        if (!active) {
            return;
        }
        hipStreamCaptureMode mode = hipStreamCaptureModeRelaxed;
        if (hipThreadExchangeStreamCaptureMode(&mode) == hipSuccess) {
            prev_mode_ = mode;
            exchanged_ = true;
        }
    }

    ~ScopedRelaxedCaptureMode() noexcept {
        if (exchanged_) {
            hipStreamCaptureMode mode = prev_mode_;
            (void)hipThreadExchangeStreamCaptureMode(&mode);
        }
    }

    ScopedRelaxedCaptureMode(const ScopedRelaxedCaptureMode&) = delete;
    ScopedRelaxedCaptureMode& operator=(const ScopedRelaxedCaptureMode&) = delete;

private:
    hipStreamCaptureMode prev_mode_ = hipStreamCaptureModeGlobal;
    bool exchanged_ = false;
};

[[nodiscard]] hipDataType to_hip_data_type(DataType dt) {
    switch (dt) {
        case DataType::F32: return HIP_R_32F;
        case DataType::BF16: return HIP_R_16BF;
        case DataType::F16: return HIP_R_16F;
        default: throw std::invalid_argument("amiom::ops::linear: unsupported hipBLASLt dtype");
    }
}

[[nodiscard]] std::string format_capture_gemm_context(
    std::string_view reason,
    int hipblas_status,
    hipError_t last_err,
    bool post_invalidated,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    std::size_t batch,
    DataType dtype,
    std::size_t workspace_bytes) {
    const char* err_name = hipGetErrorName(last_err);
    std::string msg = "amiom::ops::detail::execute_dense_gemm: ";
    msg += reason;
    msg += " (hipblasStatus=";
    msg += std::to_string(hipblas_status);
    msg += ", last_hip_err=";
    msg += (err_name != nullptr) ? err_name : "unknown";
    msg += "(";
    msg += std::to_string(static_cast<int>(last_err));
    msg += "), post_invalidated=";
    msg += post_invalidated ? "true" : "false";
    msg += ", m=";
    msg += std::to_string(m);
    msg += ", n=";
    msg += std::to_string(n);
    msg += ", k=";
    msg += std::to_string(k);
    msg += ", batch=";
    msg += std::to_string(batch);
    msg += ", dtype=";
    msg += dtype_name(dtype);
    msg += ", workspace_bytes=";
    msg += std::to_string(workspace_bytes);
    msg += ")";
    return msg;
}

struct HipBlasLtPlanKey {
    int device_ordinal = 0;
    std::uintptr_t handle = 0;
    std::size_t m = 0;
    std::size_t n = 0;
    std::size_t k = 0;
    std::size_t batch = 1;
    std::size_t lda = 0;
    std::size_t stride_a = 0;
    std::size_t ldb = 0;
    std::size_t stride_b = 0;
    std::size_t ldc = 0;
    std::size_t stride_c = 0;
    bool trans_b = false;
    DataType dtype = DataType::F32;
    std::size_t workspace_bytes = 0;

    [[nodiscard]] bool operator==(const HipBlasLtPlanKey&) const = default;
};

struct HipBlasLtPlanKeyHash {
    [[nodiscard]] std::size_t operator()(const HipBlasLtPlanKey& key) const noexcept {
        std::size_t h = 0x9e3779b97f4a7c15ULL;
        auto mix = [&h](std::size_t v) noexcept { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
        mix(static_cast<std::size_t>(key.device_ordinal));
        mix(static_cast<std::size_t>(key.handle));
        mix(key.m);
        mix(key.n);
        mix(key.k);
        mix(key.batch);
        mix(key.lda);
        mix(key.stride_a);
        mix(key.ldb);
        mix(key.stride_b);
        mix(key.ldc);
        mix(key.stride_c);
        mix(key.trans_b ? 1u : 0u);
        mix(static_cast<std::size_t>(key.dtype));
        mix(key.workspace_bytes);
        return h;
    }
};

struct CachedHipBlasLtPlan {
    hipblasLtMatmulDesc_t matmul_desc = nullptr;
    hipblasLtMatrixLayout_t layout_a = nullptr;
    hipblasLtMatrixLayout_t layout_b = nullptr;
    hipblasLtMatrixLayout_t layout_c = nullptr;
    hipblasLtMatmulHeuristicResult_t heuristic{};
    bool has_algo = false;

    CachedHipBlasLtPlan() = default;
    ~CachedHipBlasLtPlan() noexcept {
        if (layout_c != nullptr) {
            (void)hipblasLtMatrixLayoutDestroy(layout_c);
        }
        if (layout_b != nullptr) {
            (void)hipblasLtMatrixLayoutDestroy(layout_b);
        }
        if (layout_a != nullptr) {
            (void)hipblasLtMatrixLayoutDestroy(layout_a);
        }
        if (matmul_desc != nullptr) {
            (void)hipblasLtMatmulDescDestroy(matmul_desc);
        }
    }

    CachedHipBlasLtPlan(const CachedHipBlasLtPlan&) = delete;
    CachedHipBlasLtPlan& operator=(const CachedHipBlasLtPlan&) = delete;
};

struct HipBlasLtTuneContext {
    const void* a = nullptr;
    const void* b = nullptr;
    void* out = nullptr;
    void* workspace = nullptr;
    std::size_t workspace_bytes = 0;
    hipStream_t stream = nullptr;
    bool allow_tune = false;
};

class HipBlasLtPlanCache {
public:
    static constexpr std::size_t kMaxEntries = 256u;

    [[nodiscard]] std::shared_ptr<const CachedHipBlasLtPlan> get_or_create(
        hipblasLtHandle_t handle, const HipBlasLtPlanKey& key, const HipBlasLtTuneContext& tune) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (const auto it = map_.find(key); it != map_.end()) {
                lru_.splice(lru_.begin(), lru_, it->second);
                return it->second->second;
            }
        }

        // Serialize heuristic lookup and GPU auto-tuning across threads without blocking
        // fast-path cache hits on mutex_. Lock order is strictly tune_mutex_ -> mutex_.
        std::lock_guard<std::mutex> tune_lock(tune_mutex_);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (const auto it = map_.find(key); it != map_.end()) {
                lru_.splice(lru_.begin(), lru_, it->second);
                return it->second->second;
            }
        }

        auto plan = build_plan(handle, key, tune);

        std::lock_guard<std::mutex> lock(mutex_);
        if (const auto it = map_.find(key); it != map_.end()) {
            lru_.splice(lru_.begin(), lru_, it->second);
            return it->second->second;
        }
        lru_.emplace_front(key, plan);
        map_.emplace(key, lru_.begin());
        while (lru_.size() > kMaxEntries) {
            const auto& victim = lru_.back().first;
            map_.erase(victim);
            lru_.pop_back();
        }
        return plan;
    }

private:
    static std::shared_ptr<const CachedHipBlasLtPlan> build_plan(
        hipblasLtHandle_t handle, const HipBlasLtPlanKey& key, const HipBlasLtTuneContext& tune) {
        auto plan = std::make_shared<CachedHipBlasLtPlan>();
        if (key.batch > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
            return plan;
        }

        const hipDataType hip_dt = to_hip_data_type(key.dtype);
        if (hipblasLtMatmulDescCreate(&plan->matmul_desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS) {
            return plan;
        }

        const hipblasOperation_t op_a = key.trans_b ? HIPBLAS_OP_T : HIPBLAS_OP_N;
        const hipblasOperation_t op_b = HIPBLAS_OP_N;
        if (hipblasLtMatmulDescSetAttribute(plan->matmul_desc, HIPBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)) !=
                HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(plan->matmul_desc, HIPBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)) !=
                HIPBLAS_STATUS_SUCCESS) {
            return plan;
        }

        // Column-major mapping for row-major C[M, N]:
        //   trans_b == true  (C = A @ W^T): C_col[N, M] = opT(W_col[K, N]) @ A_col[K, M]
        //   trans_b == false (C = A @ B):   C_col[N, M] = B_col[N, K]      @ A_col[K, M]
        const std::uint64_t a_rows = static_cast<std::uint64_t>(key.trans_b ? key.k : key.n);
        const std::uint64_t a_cols = static_cast<std::uint64_t>(key.trans_b ? key.n : key.k);
        const std::int64_t a_ld = static_cast<std::int64_t>(key.ldb);
        const std::uint64_t b_rows = static_cast<std::uint64_t>(key.k);
        const std::uint64_t b_cols = static_cast<std::uint64_t>(key.m);
        const std::int64_t b_ld = static_cast<std::int64_t>(key.lda);
        const std::uint64_t c_rows = static_cast<std::uint64_t>(key.n);
        const std::uint64_t c_cols = static_cast<std::uint64_t>(key.m);
        const std::int64_t c_ld = static_cast<std::int64_t>(key.ldc);

        if (hipblasLtMatrixLayoutCreate(&plan->layout_a, hip_dt, a_rows, a_cols, a_ld) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&plan->layout_b, hip_dt, b_rows, b_cols, b_ld) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&plan->layout_c, hip_dt, c_rows, c_cols, c_ld) != HIPBLAS_STATUS_SUCCESS) {
            return plan;
        }

        if (key.batch > 1u) {
            const auto batch_i32 = static_cast<std::int32_t>(key.batch);
            const auto stride_a_i64 = static_cast<std::int64_t>(key.stride_b);
            const auto stride_b_i64 = static_cast<std::int64_t>(key.stride_a);
            const auto stride_c_i64 = static_cast<std::int64_t>(key.stride_c);
            auto set_batch = [&](hipblasLtMatrixLayout_t layout, std::int64_t stride) {
                return hipblasLtMatrixLayoutSetAttribute(
                           layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_i32, sizeof(batch_i32)) ==
                           HIPBLAS_STATUS_SUCCESS &&
                       hipblasLtMatrixLayoutSetAttribute(
                           layout, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)) ==
                           HIPBLAS_STATUS_SUCCESS;
            };
            if (!set_batch(plan->layout_a, stride_a_i64) || !set_batch(plan->layout_b, stride_b_i64) ||
                !set_batch(plan->layout_c, stride_c_i64)) {
                return plan;
            }
        }

        hipblasLtMatmulPreference_t pref = nullptr;
        if (hipblasLtMatmulPreferenceCreate(&pref) != HIPBLAS_STATUS_SUCCESS) {
            return plan;
        }
        struct PrefGuard {
            hipblasLtMatmulPreference_t p;
            ~PrefGuard() noexcept {
                if (p != nullptr) {
                    (void)hipblasLtMatmulPreferenceDestroy(p);
                }
            }
        } pref_guard{pref};

        const std::uint64_t max_ws = static_cast<std::uint64_t>(key.workspace_bytes);
        if (hipblasLtMatmulPreferenceSetAttribute(
                pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)) != HIPBLAS_STATUS_SUCCESS) {
            return plan;
        }

        constexpr int kMaxHeuristics = 16;
        hipblasLtMatmulHeuristicResult_t results[kMaxHeuristics]{};
        int returned = 0;
        const hipblasStatus_t st = hipblasLtMatmulAlgoGetHeuristic(
            handle,
            plan->matmul_desc,
            plan->layout_a,
            plan->layout_b,
            plan->layout_c,
            plan->layout_c,
            pref,
            kMaxHeuristics,
            results,
            &returned);
        if (st != HIPBLAS_STATUS_SUCCESS || returned <= 0) {
            return plan;
        }
        int valid_indices[kMaxHeuristics]{};
        int valid_count = 0;
        for (int i = 0; i < returned; ++i) {
            if (results[i].state == HIPBLAS_STATUS_SUCCESS && results[i].workspaceSize <= key.workspace_bytes) {
                valid_indices[valid_count++] = i;
            }
        }
        if (valid_count == 0) {
            return plan;
        }
        plan->heuristic = results[valid_indices[0]];
        plan->has_algo = true;

        // ROCm 10.2's top hipBLASLt heuristic on gfx1201 can pick an oversized tile
        // (e.g. 256x256 on M=512, leaving CUs idle) while a 2x faster algorithm sits
        // further down the heuristic list. For large prefill GEMMs outside graph
        // capture, run a one-shot micro-benchmark across the top candidates and cache
        // the winner.
        const bool should_tune = tune.allow_tune && valid_count > 1 && key.batch == 1u && key.m >= 256u &&
                                 key.n >= 1024u && key.k >= 1024u &&
                                 (key.dtype == DataType::BF16 || key.dtype == DataType::F16) && tune.a != nullptr &&
                                 tune.b != nullptr && tune.out != nullptr;
        if (should_tune) {
            hipEvent_t ev_start = nullptr;
            hipEvent_t ev_stop = nullptr;
            if (hipEventCreate(&ev_start) == hipSuccess && hipEventCreate(&ev_stop) == hipSuccess) {
                struct EventGuard {
                    hipEvent_t a;
                    hipEvent_t b;
                    ~EventGuard() noexcept {
                        if (b != nullptr) {
                            (void)hipEventDestroy(b);
                        }
                        if (a != nullptr) {
                            (void)hipEventDestroy(a);
                        }
                    }
                } ev_guard{ev_start, ev_stop};

                const float alpha = 1.0f;
                const float beta = 0.0f;
                float best_ms = std::numeric_limits<float>::infinity();
                constexpr int kMaxCandidates = 12;
                const int limit = (valid_count < kMaxCandidates) ? valid_count : kMaxCandidates;
                for (int c = 0; c < limit; ++c) {
                    const auto& cand = results[valid_indices[c]];
                    if (hipblasLtMatmul(
                            handle,
                            plan->matmul_desc,
                            &alpha,
                            tune.b,
                            plan->layout_a,
                            tune.a,
                            plan->layout_b,
                            &beta,
                            tune.out,
                            plan->layout_c,
                            tune.out,
                            plan->layout_c,
                            &cand.algo,
                            tune.workspace,
                            tune.workspace_bytes,
                            tune.stream) != HIPBLAS_STATUS_SUCCESS) {
                        (void)hipGetLastError();
                        continue;
                    }
                    if (hipEventRecord(ev_start, tune.stream) != hipSuccess) {
                        continue;
                    }
                    bool ok = true;
                    for (int rep = 0; rep < 2; ++rep) {
                        if (hipblasLtMatmul(
                                handle,
                                plan->matmul_desc,
                                &alpha,
                                tune.b,
                                plan->layout_a,
                                tune.a,
                                plan->layout_b,
                                &beta,
                                tune.out,
                                plan->layout_c,
                                tune.out,
                                plan->layout_c,
                                &cand.algo,
                                tune.workspace,
                                tune.workspace_bytes,
                                tune.stream) != HIPBLAS_STATUS_SUCCESS) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok || hipEventRecord(ev_stop, tune.stream) != hipSuccess ||
                        hipEventSynchronize(ev_stop) != hipSuccess) {
                        (void)hipGetLastError();
                        continue;
                    }
                    float elapsed_ms = 0.0f;
                    if (hipEventElapsedTime(&elapsed_ms, ev_start, ev_stop) == hipSuccess && elapsed_ms > 0.0f &&
                        elapsed_ms < best_ms) {
                        best_ms = elapsed_ms;
                        plan->heuristic = cand;
                    }
                }
            } else {
                if (ev_stop != nullptr) {
                    (void)hipEventDestroy(ev_stop);
                }
                if (ev_start != nullptr) {
                    (void)hipEventDestroy(ev_start);
                }
            }
        }
        return plan;
    }

    using Entry = std::pair<HipBlasLtPlanKey, std::shared_ptr<const CachedHipBlasLtPlan>>;
    std::mutex mutex_;
    std::mutex tune_mutex_;
    std::list<Entry> lru_;
    std::unordered_map<HipBlasLtPlanKey, std::list<Entry>::iterator, HipBlasLtPlanKeyHash> map_;
};

HipBlasLtPlanCache& hipblaslt_plan_cache() {
    static HipBlasLtPlanCache cache;
    return cache;
}

}  // namespace

std::size_t linear_workspace_bytes(std::size_t m, std::size_t n, std::size_t k, DataType dtype) {
    if (dtype == DataType::F8_E4M3) {
        return 0u;
    }
    if (!is_dense_linear_dtype(dtype)) {
        throw std::invalid_argument(
            "amiom::ops::linear_workspace_bytes: unsupported dtype " + std::string(dtype_name(dtype)) +
            " (expected F32, BF16, F16, or F8_E4M3)");
    }
    if (m <= detail::kLinearSkinnyMThreshold || n == 0u || k == 0u) {
        return 0u;
    }
    return detail::kLinearHipBlasLtWorkspaceBytes;
}

namespace detail {

LinearBackendKind select_dense_backend(std::size_t m, std::size_t n, std::size_t k, std::size_t batch) noexcept {
    if (m == 0u || n == 0u || batch == 0u) {
        return LinearBackendKind::Empty;
    }
    if (k == 0u) {
        return LinearBackendKind::ZeroOut;
    }
    if (m <= kLinearSkinnyMThreshold) {
        return LinearBackendKind::SkinnyGemv;
    }
    return LinearBackendKind::HipBlasLt;
}

LinearBackendKind select_fp8_backend(std::size_t m, std::size_t n, std::size_t k) noexcept {
    if (m == 0u || n == 0u) {
        return LinearBackendKind::Empty;
    }
    if (k == 0u) {
        return LinearBackendKind::ZeroOut;
    }
    if (m <= kLinearSkinnyMThreshold) {
        return LinearBackendKind::SkinnyGemv;
    }
    return LinearBackendKind::Fp8Wmma;
}

LinearLaunchConfig compute_skinny_nt_launch_config(std::size_t m, std::size_t n, std::size_t batch) {
    if (m == 0u || n == 0u || batch == 0u) {
        return LinearLaunchConfig{0u, 0u, 0u, 0u};
    }
    return LinearLaunchConfig{
        .grid_x = to_grid_dim_x(ceil_div(n, kLinearGemvNtWavesPerBlock)),
        .grid_y = 1u,
        .grid_z = to_grid_dim_yz(batch),
        .block_x = kLinearGemvNtWavesPerBlock * kLinearWaveSize,
    };
}

LinearLaunchConfig compute_skinny_nn_launch_config(std::size_t m, std::size_t n) {
    if (m == 0u || n == 0u) {
        return LinearLaunchConfig{0u, 0u, 0u, 0u};
    }
    return LinearLaunchConfig{
        .grid_x = to_grid_dim_x(ceil_div(n, kLinearGemvNnBlockThreads)),
        .grid_y = 1u,
        .grid_z = 1u,
        .block_x = kLinearGemvNnBlockThreads,
    };
}

LinearLaunchConfig compute_fp8_wmma_launch_config(std::size_t m, std::size_t n) {
    if (m == 0u || n == 0u) {
        return LinearLaunchConfig{0u, 0u, 0u, 0u};
    }
    return LinearLaunchConfig{
        .grid_x = to_grid_dim_x(ceil_div(n, kLinearFp8WmmaBn)),
        .grid_y = to_grid_dim_yz(ceil_div(m, kLinearFp8WmmaBm)),
        .grid_z = 1u,
        .block_x = kLinearFp8WmmaThreads,
    };
}

void validate_linear_inputs(
    const LinearTensorMeta& a,
    const LinearTensorMeta& w,
    const LinearTensorMeta* out,
    const LinearTensorMeta* workspace,
    const void* stream_device) {
    constexpr const char* kOp = "amiom::ops::linear";
    validate_tensor_basic(a, kOp, "a", 2u);
    validate_tensor_basic(w, kOp, "w", 2u);
    if (out != nullptr) {
        validate_tensor_basic(*out, kOp, "out", 2u);
    }

    if (!is_dense_linear_dtype(a.dtype)) {
        throw std::invalid_argument(
            std::string(kOp) + ": unsupported dtype " + std::string(dtype_name(a.dtype)) +
            " (expected F32, BF16, or F16)");
    }
    if (w.dtype != a.dtype) {
        throw std::invalid_argument(
            std::string(kOp) + ": dtype mismatch between a (" + std::string(dtype_name(a.dtype)) + ") and w (" +
            std::string(dtype_name(w.dtype)) + ")");
    }
    if (a.device != w.device) {
        throw std::invalid_argument(std::string(kOp) + ": a and w must reside on the same device");
    }

    const std::size_t m = (*a.shape)[0];
    const std::size_t k_a = (*a.shape)[1];
    const std::size_t n = (*w.shape)[0];
    const std::size_t k_w = (*w.shape)[1];
    if (k_a != k_w) {
        throw std::invalid_argument(
            std::string(kOp) + ": inner dimension mismatch between a " + a.shape->to_string() + " and w " +
            w.shape->to_string());
    }

    if (out != nullptr) {
        if (out->dtype != a.dtype) {
            throw std::invalid_argument(
                std::string(kOp) + ": dtype mismatch between inputs (" + std::string(dtype_name(a.dtype)) +
                ") and out (" + std::string(dtype_name(out->dtype)) + ")");
        }
        if (out->device != a.device) {
            throw std::invalid_argument(std::string(kOp) + ": out must reside on the same device as inputs");
        }
        const Shape expected_out{m, n};
        if (*out->shape != expected_out) {
            throw std::invalid_argument(
                std::string(kOp) + ": shape mismatch for out " + out->shape->to_string() + " (expected " +
                expected_out.to_string() + ")");
        }
        if (ranges_overlap(*out, a)) {
            throw std::invalid_argument(std::string(kOp) + ": out must not alias a");
        }
        if (ranges_overlap(*out, w)) {
            throw std::invalid_argument(std::string(kOp) + ": out must not alias w");
        }
    }

    if (workspace != nullptr) {
        validate_workspace_meta(*workspace, a, w, out, kOp);
    }

    if (stream_device != nullptr && stream_device != a.device) {
        throw std::invalid_argument(std::string(kOp) + ": stream must belong to the same device as inputs");
    }
}

void validate_linear_fp8_inputs(
    const LinearTensorMeta& a,
    const LinearTensorMeta& a_scale,
    const LinearTensorMeta& w,
    const LinearTensorMeta& w_scale,
    const LinearTensorMeta* out,
    DataType out_dtype,
    const void* stream_device) {
    constexpr const char* kOp = "amiom::ops::linear_fp8";
    validate_tensor_basic(a, kOp, "a", 2u);
    validate_tensor_basic(a_scale, kOp, "a_scale", 2u);
    validate_tensor_basic(w, kOp, "w", 2u);
    validate_tensor_basic(w_scale, kOp, "w_scale", 2u);
    if (out != nullptr) {
        validate_tensor_basic(*out, kOp, "out", 2u);
    }

    if (a.dtype != DataType::F8_E4M3) {
        throw std::invalid_argument(
            std::string(kOp) + ": a must have dtype F8_E4M3, got " + std::string(dtype_name(a.dtype)));
    }
    if (a_scale.dtype != DataType::U8) {
        throw std::invalid_argument(
            std::string(kOp) + ": a_scale must have dtype U8, got " + std::string(dtype_name(a_scale.dtype)));
    }
    if (w.dtype != DataType::F8_E4M3) {
        throw std::invalid_argument(
            std::string(kOp) + ": w must have dtype F8_E4M3, got " + std::string(dtype_name(w.dtype)));
    }
    if (w_scale.dtype != DataType::U8) {
        throw std::invalid_argument(
            std::string(kOp) + ": w_scale must have dtype U8, got " + std::string(dtype_name(w_scale.dtype)));
    }
    if (!is_fp8_out_dtype(out_dtype)) {
        throw std::invalid_argument(
            std::string(kOp) + ": unsupported output dtype " + std::string(dtype_name(out_dtype)) +
            " (expected BF16 or F32)");
    }

    if (a_scale.device != a.device || w.device != a.device || w_scale.device != a.device) {
        throw std::invalid_argument(std::string(kOp) + ": all inputs must reside on the same device");
    }

    const std::size_t m = (*a.shape)[0];
    const std::size_t k_a = (*a.shape)[1];
    const std::size_t n = (*w.shape)[0];
    const std::size_t k_w = (*w.shape)[1];
    if (k_a != k_w) {
        throw std::invalid_argument(
            std::string(kOp) + ": inner dimension mismatch between a " + a.shape->to_string() + " and w " +
            w.shape->to_string());
    }
    if (k_a % kLinearFp8BlockSize != 0u) {
        throw std::invalid_argument(
            std::string(kOp) + ": K dimension must be a multiple of 32, got " + std::to_string(k_a));
    }

    const std::size_t k_blocks = k_a / kLinearFp8BlockSize;
    const std::size_t n_blocks = ceil_div(n, kLinearFp8BlockSize);
    const Shape expected_a_scale{m, k_blocks};
    const Shape expected_w_scale{n_blocks, k_blocks};
    if (*a_scale.shape != expected_a_scale) {
        throw std::invalid_argument(
            std::string(kOp) + ": shape mismatch for a_scale " + a_scale.shape->to_string() + " (expected " +
            expected_a_scale.to_string() + ")");
    }
    if (*w_scale.shape != expected_w_scale) {
        throw std::invalid_argument(
            std::string(kOp) + ": shape mismatch for w_scale " + w_scale.shape->to_string() + " (expected " +
            expected_w_scale.to_string() + ")");
    }

    if (out != nullptr) {
        if (out->dtype != out_dtype) {
            throw std::invalid_argument(
                std::string(kOp) + ": out dtype mismatch (" + std::string(dtype_name(out->dtype)) + ")");
        }
        if (out->device != a.device) {
            throw std::invalid_argument(std::string(kOp) + ": out must reside on the same device as inputs");
        }
        const Shape expected_out{m, n};
        if (*out->shape != expected_out) {
            throw std::invalid_argument(
                std::string(kOp) + ": shape mismatch for out " + out->shape->to_string() + " (expected " +
                expected_out.to_string() + ")");
        }
        if (ranges_overlap(*out, a)) {
            throw std::invalid_argument(std::string(kOp) + ": out must not alias a");
        }
        if (ranges_overlap(*out, a_scale)) {
            throw std::invalid_argument(std::string(kOp) + ": out must not alias a_scale");
        }
        if (ranges_overlap(*out, w)) {
            throw std::invalid_argument(std::string(kOp) + ": out must not alias w");
        }
        if (ranges_overlap(*out, w_scale)) {
            throw std::invalid_argument(std::string(kOp) + ": out must not alias w_scale");
        }
    }

    if (stream_device != nullptr && stream_device != a.device) {
        throw std::invalid_argument(std::string(kOp) + ": stream must belong to the same device as inputs");
    }
}

void validate_grouped_linear_inputs(
    const LinearTensorMeta& a,
    const LinearTensorMeta& w,
    const LinearTensorMeta* out,
    GroupedLayout layout,
    const LinearTensorMeta* workspace,
    const void* stream_device) {
    constexpr const char* kOp = "amiom::ops::grouped_linear";
    if (layout != GroupedLayout::GroupFirst && layout != GroupedLayout::RowFirst) {
        throw std::invalid_argument(std::string(kOp) + ": invalid GroupedLayout value");
    }
    validate_tensor_basic(a, kOp, "a", 3u);
    validate_tensor_basic(w, kOp, "w", 3u);
    if (out != nullptr) {
        validate_tensor_basic(*out, kOp, "out", 3u);
    }

    if (!is_grouped_linear_dtype(a.dtype)) {
        throw std::invalid_argument(
            std::string(kOp) + ": unsupported dtype " + std::string(dtype_name(a.dtype)) + " (strictly BF16 or F32)");
    }
    if (w.dtype != a.dtype) {
        throw std::invalid_argument(
            std::string(kOp) + ": dtype mismatch between a (" + std::string(dtype_name(a.dtype)) + ") and w (" +
            std::string(dtype_name(w.dtype)) + ")");
    }
    if (a.device != w.device) {
        throw std::invalid_argument(std::string(kOp) + ": a and w must reside on the same device");
    }

    const std::size_t g_a = (layout == GroupedLayout::GroupFirst) ? (*a.shape)[0] : (*a.shape)[1];
    const std::size_t r = (layout == GroupedLayout::GroupFirst) ? (*a.shape)[1] : (*a.shape)[0];
    const std::size_t k_a = (*a.shape)[2];
    const std::size_t g_w = (*w.shape)[0];
    const std::size_t n = (*w.shape)[1];
    const std::size_t k_w = (*w.shape)[2];
    if (g_a != g_w) {
        throw std::invalid_argument(
            std::string(kOp) + ": group dimension mismatch between a " + a.shape->to_string() + " and w " +
            w.shape->to_string());
    }
    if (k_a != k_w) {
        throw std::invalid_argument(
            std::string(kOp) + ": inner dimension mismatch between a " + a.shape->to_string() + " and w " +
            w.shape->to_string());
    }

    if (out != nullptr) {
        if (out->dtype != a.dtype) {
            throw std::invalid_argument(
                std::string(kOp) + ": dtype mismatch between inputs (" + std::string(dtype_name(a.dtype)) +
                ") and out (" + std::string(dtype_name(out->dtype)) + ")");
        }
        if (out->device != a.device) {
            throw std::invalid_argument(std::string(kOp) + ": out must reside on the same device as inputs");
        }
        const Shape expected_out = (layout == GroupedLayout::GroupFirst) ? Shape{g_w, r, n} : Shape{r, g_w, n};
        if (*out->shape != expected_out) {
            throw std::invalid_argument(
                std::string(kOp) + ": shape mismatch for out " + out->shape->to_string() + " (expected " +
                expected_out.to_string() + ")");
        }
        if (ranges_overlap(*out, a)) {
            throw std::invalid_argument(std::string(kOp) + ": out must not alias a");
        }
        if (ranges_overlap(*out, w)) {
            throw std::invalid_argument(std::string(kOp) + ": out must not alias w");
        }
    }

    if (workspace != nullptr) {
        validate_workspace_meta(*workspace, a, w, out, kOp);
    }

    if (stream_device != nullptr && stream_device != a.device) {
        throw std::invalid_argument(std::string(kOp) + ": stream must belong to the same device as inputs");
    }
}

void execute_dense_gemm(
    Device& device,
    const void* a,
    const void* b,
    void* out,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    std::size_t batch,
    std::size_t lda,
    std::size_t stride_a,
    std::size_t ldb,
    std::size_t stride_b,
    std::size_t ldc,
    std::size_t stride_c,
    bool trans_b,
    DataType dtype,
    void* workspace,
    std::size_t workspace_bytes,
    hipStream_t stream) {
    if (m == 0u || n == 0u || batch == 0u) {
        return;
    }

    if (k == 0u) {
        const std::size_t elem_bytes = dtype_info(dtype).block_bytes;
        AMIOM_HIP_CHECK(hipMemsetAsync(out, 0, batch * m * n * elem_bytes, stream));
        return;
    }

    const LinearBackendKind backend = select_dense_backend(m, n, k, batch);
    if (backend == LinearBackendKind::SkinnyGemv) {
        if (trans_b) {
            launch_skinny_dense_nt_kernel(
                a, b, out, m, n, k, batch, lda, stride_a, ldb, stride_b, ldc, stride_c, dtype, stream);
        } else {
            launch_skinny_dense_nn_kernel(a, b, out, m, n, k, dtype, stream);
        }
        return;
    }

    const std::size_t eff_ws_bytes = (workspace != nullptr) ? workspace_bytes : 0u;
    void* const eff_ws_ptr = (eff_ws_bytes > 0u) ? workspace : nullptr;

    hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
    const bool is_capturing =
        (hipStreamIsCapturing(stream, &cap_status) == hipSuccess && cap_status != hipStreamCaptureStatusNone);
    if (cap_status == hipStreamCaptureStatusInvalidated) {
        const hipError_t last_err = hipGetLastError();
        const hipError_t report_err = (last_err != hipSuccess) ? last_err : hipErrorStreamCaptureInvalidated;
        throw HipError(
            report_err,
            format_capture_gemm_context(
                "stream capture already invalidated before dense GEMM",
                0,
                last_err,
                true,
                m,
                n,
                k,
                batch,
                dtype,
                eff_ws_bytes));
    }

    // ROCm 10.2 hipblasLtCreate calls legacy-stream hipMemset, which aborts with
    // hipErrorStreamCaptureImplicit if any stream is capturing. Only use hipBLASLt
    // during capture when the device handle is already initialized; otherwise fall
    // through to the capture-safe custom kernel.
    if (!is_capturing || device.has_hipblaslt_handle()) {
        hipblasLtHandle_t handle = nullptr;
        std::shared_ptr<const CachedHipBlasLtPlan> plan;
        {
            ScopedRelaxedCaptureMode relaxed_capture(is_capturing);
            handle = device.hipblaslt_handle();
            const HipBlasLtPlanKey key{
                .device_ordinal = device.ordinal(),
                .handle = reinterpret_cast<std::uintptr_t>(handle),
                .m = m,
                .n = n,
                .k = k,
                .batch = batch,
                .lda = lda,
                .stride_a = stride_a,
                .ldb = ldb,
                .stride_b = stride_b,
                .ldc = ldc,
                .stride_c = stride_c,
                .trans_b = trans_b,
                .dtype = dtype,
                .workspace_bytes = eff_ws_bytes,
            };
            const HipBlasLtTuneContext tune{
                .a = a,
                .b = b,
                .out = out,
                .workspace = eff_ws_ptr,
                .workspace_bytes = eff_ws_bytes,
                .stream = stream,
                .allow_tune = !is_capturing,
            };
            plan = hipblaslt_plan_cache().get_or_create(handle, key, tune);
        }

        if (plan && plan->has_algo) {
            const float alpha = 1.0f;
            const float beta = 0.0f;
            const hipblasStatus_t st = hipblasLtMatmul(
                handle,
                plan->matmul_desc,
                &alpha,
                b,
                plan->layout_a,
                a,
                plan->layout_b,
                &beta,
                out,
                plan->layout_c,
                out,
                plan->layout_c,
                &plan->heuristic.algo,
                eff_ws_ptr,
                eff_ws_bytes,
                stream);
            if (st == HIPBLAS_STATUS_SUCCESS) {
                AMIOM_HIP_CHECK(hipGetLastError());
                return;
            }
            const hipError_t last_err = hipGetLastError();
            hipStreamCaptureStatus post_cap = hipStreamCaptureStatusNone;
            const bool post_invalidated = is_capturing && (hipStreamIsCapturing(stream, &post_cap) == hipSuccess &&
                                                           post_cap == hipStreamCaptureStatusInvalidated);
            if (is_capturing && (post_invalidated || last_err != hipSuccess)) {
                const hipError_t report_err = (last_err != hipSuccess) ? last_err : hipErrorStreamCaptureInvalidated;
                throw HipError(
                    report_err,
                    format_capture_gemm_context(
                        "hipblasLtMatmul failed during stream capture",
                        static_cast<int>(st),
                        last_err,
                        post_invalidated,
                        m,
                        n,
                        k,
                        batch,
                        dtype,
                        eff_ws_bytes));
            }
        }
    }

    if (trans_b) {
        launch_skinny_dense_nt_kernel(
            a, b, out, m, n, k, batch, lda, stride_a, ldb, stride_b, ldc, stride_c, dtype, stream);
    } else {
        launch_skinny_dense_nn_kernel(a, b, out, m, n, k, dtype, stream);
    }
}

}  // namespace detail

Tensor linear(const Tensor& a, const Tensor& w, Stream* stream, Tensor* workspace) {
    const detail::LinearTensorMeta a_meta = extract_meta(a);
    const detail::LinearTensorMeta w_meta = extract_meta(w);
    detail::LinearTensorMeta ws_meta{};
    const detail::LinearTensorMeta* ws_ptr = nullptr;
    if (workspace != nullptr) {
        ws_meta = extract_meta(*workspace);
        ws_ptr = &ws_meta;
    }
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;
    detail::validate_linear_inputs(a_meta, w_meta, nullptr, ws_ptr, stream_device);

    Tensor out = create_device_tensor(Shape{a.shape()[0], w.shape()[0]}, a.dtype(), a.device(), a.layout());
    linear(a, w, out, stream, workspace);
    return out;
}

void linear(const Tensor& a, const Tensor& w, Tensor& out, Stream* stream, Tensor* workspace) {
    const detail::LinearTensorMeta a_meta = extract_meta(a);
    const detail::LinearTensorMeta w_meta = extract_meta(w);
    const detail::LinearTensorMeta out_meta = extract_meta(out);
    detail::LinearTensorMeta ws_meta{};
    const detail::LinearTensorMeta* ws_ptr = nullptr;
    if (workspace != nullptr) {
        ws_meta = extract_meta(*workspace);
        ws_ptr = &ws_meta;
    }
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;
    detail::validate_linear_inputs(a_meta, w_meta, &out_meta, ws_ptr, stream_device);

    const std::size_t m = a.shape()[0];
    const std::size_t k = a.shape()[1];
    const std::size_t n = w.shape()[0];
    if (m == 0u || n == 0u) {
        return;
    }

    Stream& target_stream = (stream != nullptr) ? *stream : a.device().compute_stream();
    amiom::detail::ScopedDevice guard(a.device().ordinal());
    detail::execute_dense_gemm(
        a.device(),
        a.data(),
        w.data(),
        out.data(),
        m,
        n,
        k,
        1u,
        k,
        0u,
        k,
        0u,
        n,
        0u,
        true,
        a.dtype(),
        (workspace != nullptr) ? workspace->data() : nullptr,
        (workspace != nullptr) ? workspace->byte_size() : 0u,
        target_stream.raw());
}

Tensor linear_fp8(
    const Tensor& a,
    const Tensor& a_scale,
    const Tensor& w,
    const Tensor& w_scale,
    DataType out_dtype,
    Stream* stream) {
    const detail::LinearTensorMeta a_meta = extract_meta(a);
    const detail::LinearTensorMeta as_meta = extract_meta(a_scale);
    const detail::LinearTensorMeta w_meta = extract_meta(w);
    const detail::LinearTensorMeta ws_meta = extract_meta(w_scale);
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;
    detail::validate_linear_fp8_inputs(a_meta, as_meta, w_meta, ws_meta, nullptr, out_dtype, stream_device);

    Tensor out =
        create_device_tensor(Shape{a.shape()[0], w.shape()[0]}, out_dtype, a.device(), StorageLayout::RowMajor);
    linear_fp8(a, a_scale, w, w_scale, out, stream);
    return out;
}

void linear_fp8(
    const Tensor& a, const Tensor& a_scale, const Tensor& w, const Tensor& w_scale, Tensor& out, Stream* stream) {
    const detail::LinearTensorMeta a_meta = extract_meta(a);
    const detail::LinearTensorMeta as_meta = extract_meta(a_scale);
    const detail::LinearTensorMeta w_meta = extract_meta(w);
    const detail::LinearTensorMeta ws_meta = extract_meta(w_scale);
    const detail::LinearTensorMeta out_meta = extract_meta(out);
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;
    detail::validate_linear_fp8_inputs(a_meta, as_meta, w_meta, ws_meta, &out_meta, out.dtype(), stream_device);

    const std::size_t m = a.shape()[0];
    const std::size_t k = a.shape()[1];
    const std::size_t n = w.shape()[0];
    const detail::LinearBackendKind backend = detail::select_fp8_backend(m, n, k);
    if (backend == detail::LinearBackendKind::Empty) {
        return;
    }

    Stream& target_stream = (stream != nullptr) ? *stream : a.device().compute_stream();
    amiom::detail::ScopedDevice guard(a.device().ordinal());
    if (backend == detail::LinearBackendKind::ZeroOut) {
        AMIOM_HIP_CHECK(hipMemsetAsync(out.data(), 0, out.byte_size(), target_stream.raw()));
        return;
    }
    if (backend == detail::LinearBackendKind::SkinnyGemv) {
        detail::launch_fp8_skinny_kernel(
            a.data(), a_scale.data(), w.data(), w_scale.data(), out.data(), m, n, k, out.dtype(), target_stream.raw());
    } else {
        detail::launch_fp8_wmma_kernel(
            a.data(), a_scale.data(), w.data(), w_scale.data(), out.data(), m, n, k, out.dtype(), target_stream.raw());
    }
}

Tensor grouped_linear(const Tensor& a, const Tensor& w, GroupedLayout layout, Stream* stream, Tensor* workspace) {
    const detail::LinearTensorMeta a_meta = extract_meta(a);
    const detail::LinearTensorMeta w_meta = extract_meta(w);
    detail::LinearTensorMeta ws_meta{};
    const detail::LinearTensorMeta* ws_ptr = nullptr;
    if (workspace != nullptr) {
        ws_meta = extract_meta(*workspace);
        ws_ptr = &ws_meta;
    }
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;
    detail::validate_grouped_linear_inputs(a_meta, w_meta, nullptr, layout, ws_ptr, stream_device);

    const std::size_t g = w.shape()[0];
    const std::size_t n = w.shape()[1];
    const std::size_t r = (layout == GroupedLayout::GroupFirst) ? a.shape()[1] : a.shape()[0];
    const Shape out_shape = (layout == GroupedLayout::GroupFirst) ? Shape{g, r, n} : Shape{r, g, n};
    Tensor out = create_device_tensor(out_shape, a.dtype(), a.device(), a.layout());
    grouped_linear(a, w, out, layout, stream, workspace);
    return out;
}

void grouped_linear(
    const Tensor& a, const Tensor& w, Tensor& out, GroupedLayout layout, Stream* stream, Tensor* workspace) {
    const detail::LinearTensorMeta a_meta = extract_meta(a);
    const detail::LinearTensorMeta w_meta = extract_meta(w);
    const detail::LinearTensorMeta out_meta = extract_meta(out);
    detail::LinearTensorMeta ws_meta{};
    const detail::LinearTensorMeta* ws_ptr = nullptr;
    if (workspace != nullptr) {
        ws_meta = extract_meta(*workspace);
        ws_ptr = &ws_meta;
    }
    const void* stream_device = (stream != nullptr) ? static_cast<const void*>(&stream->device()) : nullptr;
    detail::validate_grouped_linear_inputs(a_meta, w_meta, &out_meta, layout, ws_ptr, stream_device);

    const std::size_t g = w.shape()[0];
    const std::size_t n = w.shape()[1];
    const std::size_t k = w.shape()[2];
    const std::size_t r = (layout == GroupedLayout::GroupFirst) ? a.shape()[1] : a.shape()[0];
    if (g == 0u || r == 0u || n == 0u) {
        return;
    }

    const std::size_t lda = (layout == GroupedLayout::GroupFirst) ? k : (g * k);
    const std::size_t stride_a = (layout == GroupedLayout::GroupFirst) ? (r * k) : k;
    const std::size_t ldc = (layout == GroupedLayout::GroupFirst) ? n : (g * n);
    const std::size_t stride_c = (layout == GroupedLayout::GroupFirst) ? (r * n) : n;

    Stream& target_stream = (stream != nullptr) ? *stream : a.device().compute_stream();
    amiom::detail::ScopedDevice guard(a.device().ordinal());
    detail::execute_dense_gemm(
        a.device(),
        a.data(),
        w.data(),
        out.data(),
        r,
        n,
        k,
        g,
        lda,
        stride_a,
        k,
        n * k,
        ldc,
        stride_c,
        true,
        a.dtype(),
        (workspace != nullptr) ? workspace->data() : nullptr,
        (workspace != nullptr) ? workspace->byte_size() : 0u,
        target_stream.raw());
}

}  // namespace amiom::ops
