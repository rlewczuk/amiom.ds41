// SPDX-License-Identifier: Apache-2.0

#include "engram/streamer.hpp"

#include <fcntl.h>
#include <hip/hip_runtime.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "amiom/dtype.hpp"
#include "amiom/engram/lookup.hpp"
#include "amiom/error.hpp"
#include "amiom/event.hpp"
#include "amiom/graph.hpp"
#include "amiom/layout.hpp"
#include "amiom/loader/io.hpp"
#include "amiom/shape.hpp"
#include "engram/gguf_tables.hpp"
#include "engram/io_uring_reader.hpp"
#include "shim/scoped_device.hpp"

namespace amiom::engram {

namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t kPageSize = 4096;

double ms_since(Clock::time_point t0) noexcept {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

bool refuses_o_direct(int err) noexcept {
    return err == EINVAL || err == EOPNOTSUPP || err == ENOTSUP || err == EFAULT;
}

void validate_session_index(int session, const char* fn) {
    if (session < 0 || session >= kSessions) {
        throw std::out_of_range(
            std::string(fn) + ": session " + std::to_string(session) + " outside 0 .. " +
            std::to_string(kSessions - 1));
    }
}

void validate_rank(int rank, std::size_t device_count, const char* fn) {
    if (device_count == 0) {
        throw std::out_of_range(
            std::string(fn) + ": rank " + std::to_string(rank) + " invalid in host-only mode (no devices)");
    }
    if (rank < 0 || static_cast<std::size_t>(rank) >= device_count) {
        throw std::out_of_range(
            std::string(fn) + ": rank " + std::to_string(rank) + " outside 0 .. " + std::to_string(device_count - 1));
    }
}

void validate_tokens_in_vocab(const HashPolicy& policy, std::span<const std::int32_t> tokens, const char* fn) {
    const std::int32_t vocab = policy.vocab();
    for (const std::int32_t tok : tokens) {
        if (tok < 0 || tok >= vocab) {
            throw std::out_of_range(
                std::string(fn) + ": token " + std::to_string(tok) + " outside vocabulary 0 .. " +
                std::to_string(vocab - 1));
        }
    }
}

void pread_remaining(int fd, std::byte* dst, std::uint64_t offset, std::size_t len, const std::filesystem::path& path) {
    std::size_t done = 0;
    while (done < len) {
        const ssize_t n = ::pread(fd, dst + done, len - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::system_error(
                errno, std::generic_category(), "EngramStreamer: pread failed for " + path.string());
        }
        if (n == 0) {
            throw std::runtime_error(
                "EngramStreamer: unexpected EOF reading " + path.string() + " at offset " +
                std::to_string(offset + done));
        }
        done += static_cast<std::size_t>(n);
    }
}

struct TableFile {
    int layer = 0;
    gguf::Type type = gguf::Type::I8;
    std::uint64_t row_bytes = kRowBytes;
    std::uint64_t data_offset = 0;
    std::uint64_t rows = 0;
    std::uint64_t file_size = 0;
    std::filesystem::path path;
    int buffered_fd = -1;
    int direct_fd = -1;
    std::atomic<bool> use_direct{false};

    TableFile() = default;
    TableFile(const TableFile&) = delete;
    TableFile& operator=(const TableFile&) = delete;

    ~TableFile() {
        if (direct_fd >= 0) {
            ::close(direct_fd);
        }
        if (buffered_fd >= 0) {
            ::close(buffered_fd);
        }
    }
};

class PinnedStaging {
public:
    PinnedStaging() = default;
    ~PinnedStaging() noexcept { release(); }
    PinnedStaging(const PinnedStaging&) = delete;
    PinnedStaging& operator=(const PinnedStaging&) = delete;

    PinnedStaging(PinnedStaging&& other) noexcept :
        pinned_ptr_(std::exchange(other.pinned_ptr_, nullptr)),
        device_ordinal_(other.device_ordinal_),
        host_vec_(std::move(other.host_vec_)) {}

    PinnedStaging& operator=(PinnedStaging&& other) noexcept {
        if (this != &other) {
            release();
            pinned_ptr_ = std::exchange(other.pinned_ptr_, nullptr);
            device_ordinal_ = other.device_ordinal_;
            host_vec_ = std::move(other.host_vec_);
        }
        return *this;
    }

    void allocate_host(std::size_t count) {
        release();
        host_vec_.resize(count);
    }

    void allocate_pinned(int device_ordinal, std::size_t count) {
        release();
        if (count == 0) {
            return;
        }
        amiom::detail::ScopedDevice guard(device_ordinal);
        void* ptr = nullptr;
        AMIOM_HIP_CHECK(hipHostMalloc(&ptr, count * sizeof(BFloat16), hipHostMallocPortable));
        pinned_ptr_ = static_cast<BFloat16*>(ptr);
        device_ordinal_ = device_ordinal;
    }

    void release() noexcept {
        if (pinned_ptr_ != nullptr) {
            amiom::detail::ScopedDeviceNoThrow guard(device_ordinal_);
            (void)hipHostFree(pinned_ptr_);
            pinned_ptr_ = nullptr;
        }
        host_vec_.clear();
    }

    BFloat16* data() noexcept { return pinned_ptr_ != nullptr ? pinned_ptr_ : host_vec_.data(); }
    const BFloat16* data() const noexcept { return pinned_ptr_ != nullptr ? pinned_ptr_ : host_vec_.data(); }

private:
    BFloat16* pinned_ptr_ = nullptr;
    int device_ordinal_ = 0;
    std::vector<BFloat16> host_vec_;
};

struct RankStaging {
    std::array<Tensor, kEngramLayers> device_buf;
    std::array<Event, kEngramLayers> h2d_done;
    std::array<Event, kEngramLayers> compute_done;
    std::array<bool, kEngramLayers> h2d_recorded{false, false};
    std::array<bool, kEngramLayers> compute_consumed{false, false};
    std::array<bool, kEngramLayers> wait_compute_done{false, false};

    RankStaging(Device& dev, std::size_t max_rows) :
        device_buf{
            create_device_tensor(
                Shape{max_rows, static_cast<std::size_t>(kTokenValues)}, DataType::BF16, dev, StorageLayout::RowMajor),
            create_device_tensor(
                Shape{max_rows, static_cast<std::size_t>(kTokenValues)}, DataType::BF16, dev, StorageLayout::RowMajor),
        },
        h2d_done{Event(dev, /*enable_timing=*/false), Event(dev, /*enable_timing=*/false)},
        compute_done{Event(dev, /*enable_timing=*/false), Event(dev, /*enable_timing=*/false)} {}
};

struct Generation {
    std::uint64_t step_id = 0;
    std::size_t num_rows = 0;
    std::vector<int> target_ranks;
    std::vector<bool> rank_targeted;
    std::array<std::vector<std::uint32_t>, kEngramLayers> row_ids;
    std::array<PinnedStaging, kEngramLayers> host_staging;
    std::vector<RankStaging> ranks;
    std::array<bool, kEngramLayers> layer_ready{true, true};
    std::array<std::exception_ptr, kEngramLayers> layer_error{};
    bool worker_done = true;

    BFloat16* host_staging_ptr(std::size_t t) noexcept { return host_staging[t].data(); }
    const BFloat16* host_staging_ptr(std::size_t t) const noexcept { return host_staging[t].data(); }
};

struct MissedRow {
    std::uint32_t row_id = 0;
    std::size_t slot_begin = 0;
    std::size_t slot_end = 0;
};

struct PinGuard {
    RowCache& cache;
    std::vector<std::uint64_t>& handles;
    ~PinGuard() {
        for (const std::uint64_t h : handles) {
            try {
                cache.unpin(h);
            } catch (...) {  // NOLINT(bugprone-empty-catch): destructor must not throw
            }
        }
        handles.clear();
    }
};

}  // namespace

struct EngramStreamer::State {
    const HashPolicy& policy;
    EngramStreamConfig cfg;
    std::vector<Device*> devices;
    std::array<TableFile, kEngramLayers> tables;
    std::size_t max_row_bytes = kRowBytes;

    RowCache cache;
    std::unique_ptr<IoUringReader> reader;
    std::array<SessionHasherState, kSessions> sessions{};
    std::vector<Generation> generations;

    // Worker-only scratch buffers (reused across steps to avoid steady-state allocations).
    std::vector<std::uint64_t> work_pairs;
    std::vector<MissedRow> missed_rows;
    std::vector<std::uint64_t> unique_pages;
    std::vector<std::uint64_t> pinned_handles;
    std::vector<std::byte> raw_scratch;
    std::array<BFloat16, kRowValues> decoded_scratch{};
    std::vector<IoReadReq> io_reqs;
    std::vector<IoReadCqe> io_cqes;
    std::vector<std::size_t> direct_retry;
    io::AlignedBuffer page_buf;

    mutable std::mutex mutex;
    std::condition_variable cv;
    std::deque<std::size_t> pending_queue;
    std::size_t current_gen_idx = 0;
    bool has_begun = false;
    bool stop = false;
    bool hold_l14 = false;
    bool io_uring_active = false;
    EngramStreamStats worker_stats{};
    mutable EngramStreamStats stats_snapshot{};

    std::thread worker;

    static std::size_t compute_max_row_bytes(const GgufSet& gguf) {
        const auto infos = detail::gguf_engram_tables(gguf);
        std::size_t m = kRowBytes;
        for (const auto& info : infos) {
            m = std::max<std::size_t>(m, static_cast<std::size_t>(info.row_bytes));
        }
        return m;
    }

    static void validate_config(const EngramStreamConfig& c, const std::vector<Device*>& devs) {
        if (c.queue_depth == 0) {
            throw std::invalid_argument("EngramStreamer: queue_depth must be > 0");
        }
        if (c.l1_priority_credits == 0) {
            throw std::invalid_argument("EngramStreamer: l1_priority_credits must be > 0");
        }
        if (c.num_staging_generations < 2) {
            throw std::invalid_argument("EngramStreamer: num_staging_generations must be >= 2");
        }
        if (c.max_rows == 0) {
            throw std::invalid_argument("EngramStreamer: max_rows must be > 0");
        }
        for (const Device* d : devs) {
            if (d == nullptr) {
                throw std::invalid_argument("EngramStreamer: devices list contains null Device*");
            }
        }
    }

    State(const GgufSet& gguf, const HashPolicy& p, std::vector<Device*> devs, const EngramStreamConfig& c) :
        policy(p),
        cfg(c),
        devices((validate_config(c, devs), std::move(devs))),
        max_row_bytes(compute_max_row_bytes(gguf)),
        cache(c.row_cache_bytes, max_row_bytes),
        reader(std::make_unique<IoUringReader>(c.queue_depth)),
        generations(static_cast<std::size_t>(c.num_staging_generations)),
        raw_scratch(max_row_bytes),
        io_uring_active(reader->using_io_uring()) {
        const auto infos = detail::gguf_engram_tables(gguf);
        if (policy.layers() != kEngramLayers) {
            throw std::invalid_argument("EngramStreamer: HashPolicy layer count mismatch");
        }
        for (std::size_t t = 0; t < kEngramLayers; ++t) {
            if (policy.tables().tables[t].layer != infos[t].layer) {
                throw std::invalid_argument(
                    "EngramStreamer: policy table " + std::to_string(t) + " layer " +
                    std::to_string(policy.tables().tables[t].layer) + " mismatches GgufSet layer " +
                    std::to_string(infos[t].layer));
            }
            if (infos[t].rows < policy.tables().tables[t].rows) {
                throw std::invalid_argument(
                    "EngramStreamer: table " + std::to_string(t) + " has fewer rows than policy");
            }
            TableFile& tf = tables[t];
            tf.layer = infos[t].layer;
            tf.type = infos[t].type;
            tf.row_bytes = infos[t].row_bytes;
            tf.data_offset = infos[t].offset;
            tf.rows = infos[t].rows;
            tf.path = infos[t].path;

            tf.buffered_fd = ::open(tf.path.c_str(), O_RDONLY | O_CLOEXEC);
            if (tf.buffered_fd < 0) {
                throw std::system_error(
                    errno, std::generic_category(), "EngramStreamer: cannot open " + tf.path.string());
            }
            ::posix_fadvise(tf.buffered_fd, 0, 0, POSIX_FADV_RANDOM);

            struct stat st{};
            if (::fstat(tf.buffered_fd, &st) != 0) {
                throw std::system_error(
                    errno, std::generic_category(), "EngramStreamer: cannot stat " + tf.path.string());
            }
            tf.file_size = static_cast<std::uint64_t>(st.st_size);

            if (cfg.use_o_direct) {
                const int dfd = ::open(tf.path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
                if (dfd >= 0) {
                    tf.direct_fd = dfd;
                    tf.use_direct.store(true, std::memory_order_relaxed);
                } else if (!refuses_o_direct(errno)) {
                    throw std::system_error(
                        errno, std::generic_category(), "EngramStreamer: O_DIRECT open failed for " + tf.path.string());
                }
            }
        }

        const std::size_t max_slots = cfg.max_rows * static_cast<std::size_t>(kColumns);
        const std::size_t max_bf16 = cfg.max_rows * static_cast<std::size_t>(kTokenValues);
        for (Generation& gen : generations) {
            gen.rank_targeted.assign(devices.size(), false);
            gen.target_ranks.reserve(devices.size());
            for (std::size_t t = 0; t < kEngramLayers; ++t) {
                gen.row_ids[t].resize(max_slots);
                if (devices.empty()) {
                    gen.host_staging[t].allocate_host(max_bf16);
                } else {
                    gen.host_staging[t].allocate_pinned(devices[0]->ordinal(), max_bf16);
                }
            }
            if (!devices.empty()) {
                gen.ranks.reserve(devices.size());
                for (Device* dev : devices) {
                    gen.ranks.emplace_back(*dev, cfg.max_rows);
                }
            }
        }

        work_pairs.reserve(max_slots);
        missed_rows.reserve(max_slots);
        unique_pages.reserve(max_slots);
        pinned_handles.reserve(max_slots);
        io_reqs.reserve(cfg.queue_depth);
        io_cqes.reserve(cfg.queue_depth);
        direct_retry.reserve(cfg.queue_depth);

        worker = std::thread([this] { worker_loop(); });
    }

    ~State() {
        {
            const std::lock_guard<std::mutex> lock(mutex);
            stop = true;
            hold_l14 = false;
        }
        cv.notify_all();
        if (worker.joinable()) {
            worker.join();
        }
        // Synchronize all recorded H2D and in-flight compute events before freeing staging/device buffers.
        for (Generation& gen : generations) {
            for (std::size_t r = 0; r < gen.ranks.size(); ++r) {
                RankStaging& rs = gen.ranks[r];
                for (std::size_t t = 0; t < kEngramLayers; ++t) {
                    if (rs.h2d_recorded[t]) {
                        try {
                            rs.h2d_done[t].synchronize();
                        } catch (...) {  // NOLINT(bugprone-empty-catch): destructor must not throw
                        }
                        rs.h2d_recorded[t] = false;
                    }
                    if (rs.compute_consumed[t]) {
                        try {
                            Stream& compute = devices[r]->compute_stream();
                            if (!Graph::is_capturing(compute)) {
                                rs.compute_done[t].record(compute);
                                rs.compute_done[t].synchronize();
                            }
                        } catch (...) {  // NOLINT(bugprone-empty-catch): destructor must not throw
                        }
                        rs.compute_consumed[t] = false;
                    }
                }
            }
            for (std::size_t t = 0; t < kEngramLayers; ++t) {
                gen.host_staging[t].release();
            }
        }
    }

    std::size_t layer_index(int layer, const char* fn) const {
        for (std::size_t t = 0; t < kEngramLayers; ++t) {
            if (tables[t].layer == layer) {
                return t;
            }
        }
        throw std::out_of_range(std::string(fn) + ": layer " + std::to_string(layer) + " has no Engram table");
    }

    void process_completed_cqes(
        TableFile& tbl, std::size_t completed, bool allow_direct_fallback, std::uint64_t& bytes_read_out) {
        for (std::size_t i = 0; i < completed; ++i) {
            const IoReadCqe& cqe = io_cqes[i];
            const std::size_t p_idx = static_cast<std::size_t>(cqe.tag);
            const std::uint64_t page_off = unique_pages[p_idx] * kPageSize;
            const std::uint64_t expected_avail =
                (page_off < tbl.file_size) ? std::min<std::uint64_t>(kPageSize, tbl.file_size - page_off) : 0;

            if (cqe.res < 0) {
                const int err = -cqe.res;
                if (allow_direct_fallback && refuses_o_direct(err)) {
                    tbl.use_direct.store(false, std::memory_order_release);
                    direct_retry.push_back(p_idx);
                    continue;
                }
                const char* kind = allow_direct_fallback ? "read" : "buffered fallback read";
                throw std::system_error(
                    err,
                    std::generic_category(),
                    std::string("EngramStreamer: ") + kind + " failed for " + tbl.path.string());
            }

            const auto got = static_cast<std::uint64_t>(cqe.res);
            bytes_read_out += got;
            if (got < expected_avail) {
                const std::size_t rem = static_cast<std::size_t>(expected_avail - got);
                pread_remaining(
                    tbl.buffered_fd, page_buf.data() + p_idx * kPageSize + got, page_off + got, rem, tbl.path);
                bytes_read_out += rem;
            }
        }
    }

    void read_pages_batch(TableFile& tbl, std::size_t base_idx, std::size_t count, std::uint64_t& bytes_read_out) {
        io_reqs.resize(count);
        io_cqes.resize(count);
        const bool used_direct = tbl.use_direct.load(std::memory_order_acquire) && tbl.direct_fd >= 0;
        const int fd = used_direct ? tbl.direct_fd : tbl.buffered_fd;

        for (std::size_t i = 0; i < count; ++i) {
            const std::size_t p_idx = base_idx + i;
            io_reqs[i] = IoReadReq{
                .fd = fd,
                .offset = unique_pages[p_idx] * kPageSize,
                .length = kPageSize,
                .dst = page_buf.data() + p_idx * kPageSize,
                .tag = static_cast<std::uint64_t>(p_idx),
            };
        }

        const std::size_t completed = reader->submit_and_wait(io_reqs, io_cqes);
        if (completed != count) {
            throw std::runtime_error("EngramStreamer: io_uring completed fewer requests than submitted");
        }

        direct_retry.clear();
        process_completed_cqes(tbl, completed, /*allow_direct_fallback=*/used_direct, bytes_read_out);

        if (!direct_retry.empty()) {
            io_reqs.resize(direct_retry.size());
            io_cqes.resize(direct_retry.size());
            for (std::size_t i = 0; i < direct_retry.size(); ++i) {
                const std::size_t p_idx = direct_retry[i];
                io_reqs[i] = IoReadReq{
                    .fd = tbl.buffered_fd,
                    .offset = unique_pages[p_idx] * kPageSize,
                    .length = kPageSize,
                    .dst = page_buf.data() + p_idx * kPageSize,
                    .tag = static_cast<std::uint64_t>(p_idx),
                };
            }
            const std::size_t retried = reader->submit_and_wait(io_reqs, io_cqes);
            if (retried != direct_retry.size()) {
                throw std::runtime_error("EngramStreamer: buffered fallback retry incomplete");
            }
            process_completed_cqes(tbl, retried, /*allow_direct_fallback=*/false, bytes_read_out);
        }
    }

    struct LayerMetrics {
        std::uint64_t row_lookups = 0;
        std::uint64_t unique_rows = 0;
        std::uint64_t pages_requested = 0;
        std::uint64_t pages_deduped = 0;
        std::uint64_t nvme_bytes_read = 0;
        double read_ms = 0.0;
        double h2d_ms = 0.0;
    };

    LayerMetrics process_layer(Generation& gen, std::size_t t) {
        LayerMetrics m{};
        const std::size_t total_slots = gen.num_rows * static_cast<std::size_t>(kColumns);
        if (total_slots == 0) {
            return m;
        }

        const auto t_read_0 = Clock::now();
        TableFile& tbl = tables[t];
        const std::uint32_t* ids = gen.row_ids[t].data();
        BFloat16* out_bf16 = gen.host_staging_ptr(t);

        // 1. Row deduplication via sort on (row_id << 32 | slot_idx): groups identical rows and
        // orders unique rows by ascending file offset for linear 4 KiB page deduplication.
        work_pairs.resize(total_slots);
        for (std::size_t s = 0; s < total_slots; ++s) {
            work_pairs[s] = (static_cast<std::uint64_t>(ids[s]) << 32) | static_cast<std::uint64_t>(s);
        }
        std::sort(work_pairs.begin(), work_pairs.end());

        m.row_lookups = total_slots;
        missed_rows.clear();
        pinned_handles.clear();
        const PinGuard pin_guard{cache, pinned_handles};

        const auto tbl_idx = static_cast<std::uint8_t>(t);
        const auto row_bytes_sz = static_cast<std::size_t>(tbl.row_bytes);
        const std::span<std::byte> raw_span(raw_scratch.data(), row_bytes_sz);

        // 2. Probe RowCache for each unique row; pin and decode hits immediately, queue misses.
        std::size_t i = 0;
        while (i < total_slots) {
            const auto row_id = static_cast<std::uint32_t>(work_pairs[i] >> 32);
            if (static_cast<std::uint64_t>(row_id) >= tbl.rows) {
                throw std::out_of_range(
                    "EngramStreamer: row_id " + std::to_string(row_id) + " >= table rows " + std::to_string(tbl.rows));
            }
            std::size_t end = i + 1;
            while (end < total_slots && static_cast<std::uint32_t>(work_pairs[end] >> 32) == row_id) {
                ++end;
            }
            ++m.unique_rows;

            std::uint64_t pin_handle = 0;
            if (cache.lookup_and_pin(tbl_idx, row_id, raw_span, pin_handle)) {
                pinned_handles.push_back(pin_handle);
                dequantize_engram_row(tbl.type, raw_span, decoded_scratch);
                for (std::size_t k = i; k < end; ++k) {
                    const auto slot = static_cast<std::size_t>(work_pairs[k] & 0xFFFFFFFFULL);
                    std::memcpy(
                        out_bf16 + slot * static_cast<std::size_t>(kRowValues),
                        decoded_scratch.data(),
                        static_cast<std::size_t>(kRowValues) * sizeof(BFloat16));
                }
            } else {
                const std::uint64_t byte_off = tbl.data_offset + static_cast<std::uint64_t>(row_id) * tbl.row_bytes;
                const std::uint64_t first_page = byte_off / kPageSize;
                const std::uint64_t last_page = (byte_off + tbl.row_bytes - 1) / kPageSize;
                const std::uint64_t pages_touched = last_page - first_page + 1;
                m.pages_requested += pages_touched * static_cast<std::uint64_t>(end - i);
                missed_rows.push_back(MissedRow{.row_id = row_id, .slot_begin = i, .slot_end = end});
            }
            i = end;
        }

        // 3. 4 KiB page deduplication + aligned IoUringReader reads for missed rows.
        if (!missed_rows.empty()) {
            unique_pages.clear();
            for (const MissedRow& mr : missed_rows) {
                const std::uint64_t byte_off = tbl.data_offset + static_cast<std::uint64_t>(mr.row_id) * tbl.row_bytes;
                const std::uint64_t first_page = byte_off / kPageSize;
                const std::uint64_t last_page = (byte_off + tbl.row_bytes - 1) / kPageSize;
                for (std::uint64_t p = first_page; p <= last_page; ++p) {
                    unique_pages.push_back(p);
                }
            }
            std::sort(unique_pages.begin(), unique_pages.end());
            unique_pages.erase(std::unique(unique_pages.begin(), unique_pages.end()), unique_pages.end());

            const std::size_t n_pages = unique_pages.size();
            m.pages_deduped = n_pages;
            const std::size_t needed_buf = n_pages * kPageSize;
            if (page_buf.size() < needed_buf) {
                page_buf.resize(needed_buf);
            }

            // Respect L1 priority credits when chunking Layer-1 submissions.
            const std::size_t batch_limit =
                (t == 0) ? static_cast<std::size_t>(std::min(cfg.queue_depth, cfg.l1_priority_credits))
                         : static_cast<std::size_t>(cfg.queue_depth);
            for (std::size_t base = 0; base < n_pages; base += batch_limit) {
                const std::size_t count = std::min(batch_limit, n_pages - base);
                read_pages_batch(tbl, base, count, m.nvme_bytes_read);
            }

            // 4. Extract raw rows (assembling page-straddling rows), decode, scatter, and admit to RowCache.
            std::size_t page_cursor = 0;
            for (const MissedRow& mr : missed_rows) {
                const std::uint64_t byte_off = tbl.data_offset + static_cast<std::uint64_t>(mr.row_id) * tbl.row_bytes;
                const std::uint64_t first_page = byte_off / kPageSize;
                const auto in_page_off = static_cast<std::size_t>(byte_off % kPageSize);
                while (unique_pages[page_cursor] < first_page) {
                    ++page_cursor;
                }

                const std::byte* raw_ptr = nullptr;
                if (in_page_off + row_bytes_sz <= kPageSize) {
                    raw_ptr = page_buf.data() + page_cursor * kPageSize + in_page_off;
                } else {
                    const std::size_t part1 = kPageSize - in_page_off;
                    const std::size_t part2 = row_bytes_sz - part1;
                    std::memcpy(raw_scratch.data(), page_buf.data() + page_cursor * kPageSize + in_page_off, part1);
                    std::memcpy(raw_scratch.data() + part1, page_buf.data() + (page_cursor + 1) * kPageSize, part2);
                    raw_ptr = raw_scratch.data();
                }

                const std::span<const std::byte> row_raw(raw_ptr, row_bytes_sz);
                dequantize_engram_row(tbl.type, row_raw, decoded_scratch);
                for (std::size_t k = mr.slot_begin; k < mr.slot_end; ++k) {
                    const auto slot = static_cast<std::size_t>(work_pairs[k] & 0xFFFFFFFFULL);
                    std::memcpy(
                        out_bf16 + slot * static_cast<std::size_t>(kRowValues),
                        decoded_scratch.data(),
                        static_cast<std::size_t>(kRowValues) * sizeof(BFloat16));
                }
                (void)cache.insert(tbl_idx, mr.row_id, row_raw);
            }
        }

        m.read_ms = ms_since(t_read_0);

        // 5. Async H2D on each target rank's transfer_stream() + record per-layer Event.
        if (!devices.empty() && !gen.target_ranks.empty()) {
            const auto t_h2d_0 = Clock::now();
            const std::size_t copy_bytes = gen.num_rows * static_cast<std::size_t>(kTokenValues) * sizeof(BFloat16);
            const std::span<const std::byte> src_bytes(
                reinterpret_cast<const std::byte*>(gen.host_staging_ptr(t)), copy_bytes);
            for (const int rank : gen.target_ranks) {
                const auto r = static_cast<std::size_t>(rank);
                Device& dev = *devices[r];
                Stream& xfer = dev.transfer_stream();
                if (gen.ranks[r].wait_compute_done[t]) {
                    gen.ranks[r].compute_done[t].wait(xfer);
                    gen.ranks[r].wait_compute_done[t] = false;
                }
                copy_to_device(xfer, src_bytes, gen.ranks[r].device_buf[t], 0);
                gen.ranks[r].h2d_done[t].record(xfer);
                gen.ranks[r].h2d_recorded[t] = true;
            }
            m.h2d_ms = ms_since(t_h2d_0);
        }

        return m;
    }

    void worker_loop() {
        while (true) {
            std::size_t gen_idx = 0;
            {
                std::unique_lock<std::mutex> lock(mutex);
                cv.wait(lock, [this] { return stop || !pending_queue.empty(); });
                if (stop && pending_queue.empty()) {
                    return;
                }
                gen_idx = pending_queue.front();
                pending_queue.pop_front();
            }

            Generation& gen = generations[gen_idx];
            bool l1_had_reads = false;

            for (std::size_t t = 0; t < kEngramLayers; ++t) {
                if (t == 1) {
                    std::unique_lock<std::mutex> lock(mutex);
                    cv.wait(lock, [this] { return !hold_l14 || stop; });
                }

                LayerMetrics metrics{};
                std::exception_ptr err;
                try {
                    metrics = process_layer(gen, t);
                } catch (...) {
                    err = std::current_exception();
                }

                if (t == 0 && metrics.pages_deduped > 0) {
                    l1_had_reads = true;
                }

                {
                    const std::lock_guard<std::mutex> lock(mutex);
                    worker_stats.row_lookups += metrics.row_lookups;
                    worker_stats.unique_rows += metrics.unique_rows;
                    worker_stats.pages_requested += metrics.pages_requested;
                    worker_stats.pages_deduped += metrics.pages_deduped;
                    worker_stats.nvme_bytes_read += metrics.nvme_bytes_read;
                    if (t == 1 && l1_had_reads && metrics.pages_deduped > 0) {
                        ++worker_stats.l1_submitted_before_l14;
                    }
                    worker_stats.last_read_ms[t] = metrics.read_ms;
                    worker_stats.last_h2d_ms[t] = metrics.h2d_ms;
                    gen.layer_error[t] = err;
                    gen.layer_ready[t] = true;
                    if (t + 1 == kEngramLayers) {
                        gen.worker_done = true;
                    }
                }
                cv.notify_all();
            }
        }
    }
};

EngramStreamer::EngramStreamer(
    const GgufSet& gguf, const HashPolicy& policy, std::vector<Device*> devices, const EngramStreamConfig& cfg) :
    state_(std::make_unique<State>(gguf, policy, std::move(devices), cfg)) {}

EngramStreamer::~EngramStreamer() = default;

void EngramStreamer::begin_step(
    std::uint64_t step_id,
    std::span<const std::int32_t> session_ids,
    std::span<const std::int32_t> token_ids,
    std::span<const int> ranks) {
    State& s = *state_;

    // Validate all inputs before mutating any session or generation state.
    if (session_ids.size() != token_ids.size()) {
        throw std::invalid_argument(
            "EngramStreamer::begin_step: session_ids size " + std::to_string(session_ids.size()) +
            " != token_ids size " + std::to_string(token_ids.size()));
    }
    if (token_ids.size() > s.cfg.max_rows) {
        throw std::invalid_argument(
            "EngramStreamer::begin_step: token count " + std::to_string(token_ids.size()) + " exceeds max_rows " +
            std::to_string(s.cfg.max_rows));
    }
    for (const std::int32_t sid : session_ids) {
        validate_session_index(sid, "EngramStreamer::begin_step");
    }
    validate_tokens_in_vocab(s.policy, token_ids, "EngramStreamer::begin_step");

    std::vector<int> resolved_ranks;
    if (s.devices.empty()) {
        if (!ranks.empty()) {
            throw std::invalid_argument("EngramStreamer::begin_step: ranks must be empty in host-only mode");
        }
    } else if (ranks.empty()) {
        resolved_ranks.resize(s.devices.size());
        for (std::size_t r = 0; r < s.devices.size(); ++r) {
            resolved_ranks[r] = static_cast<int>(r);
        }
    } else {
        resolved_ranks.reserve(ranks.size());
        for (const int rank : ranks) {
            validate_rank(rank, s.devices.size(), "EngramStreamer::begin_step");
            if (std::find(resolved_ranks.begin(), resolved_ranks.end(), rank) == resolved_ranks.end()) {
                resolved_ranks.push_back(rank);
            }
        }
    }

    const auto gen_idx = static_cast<std::size_t>(step_id % static_cast<std::uint64_t>(s.generations.size()));
    Generation& gen = s.generations[gen_idx];

    // Synchronize only the target generation's prior worker execution and prior H2D events before reusing
    // host staging, and record GPU compute_done events so transfer_stream() waits for prior compute reads
    // before overwriting device_buf (zero CPU stall).
    {
        std::unique_lock<std::mutex> lock(s.mutex);
        s.cv.wait(lock, [&gen] { return gen.worker_done; });
    }
    for (std::size_t r = 0; r < gen.ranks.size(); ++r) {
        RankStaging& rs = gen.ranks[r];
        for (std::size_t t = 0; t < kEngramLayers; ++t) {
            if (rs.h2d_recorded[t]) {
                rs.h2d_done[t].synchronize();
                rs.h2d_recorded[t] = false;
            }
            if (rs.compute_consumed[t]) {
                Stream& compute = s.devices[r]->compute_stream();
                if (!Graph::is_capturing(compute)) {
                    rs.compute_done[t].record(compute);
                    rs.wait_compute_done[t] = true;
                }
                rs.compute_consumed[t] = false;
            }
        }
    }

    // Hash all tokens via per-session SessionHasherState (same exact semantics as Hasher::run).
    const std::size_t n = token_ids.size();
    const auto cols = static_cast<std::size_t>(kColumns);
    for (std::size_t r = 0; r < n; ++r) {
        SessionHasherState& st = s.sessions[static_cast<std::size_t>(session_ids[r])];
        const std::span<const std::int32_t> prev(st.tail.data(), st.tail_len);
        const std::int32_t tok = token_ids[r];
        for (std::size_t t = 0; t < kEngramLayers; ++t) {
            s.policy.rows(static_cast<int>(t), prev, tok, std::span(gen.row_ids[t].data() + r * cols, cols));
        }
        if (st.tail_len < static_cast<std::uint8_t>(kHistory)) {
            st.tail[st.tail_len++] = tok;
        } else {
            for (std::size_t h = 0; h + 1 < static_cast<std::size_t>(kHistory); ++h) {
                st.tail[h] = st.tail[h + 1];
            }
            st.tail[kHistory - 1] = tok;
        }
        ++st.next_pos;
    }

    gen.step_id = step_id;
    gen.num_rows = n;
    gen.target_ranks = std::move(resolved_ranks);
    std::fill(gen.rank_targeted.begin(), gen.rank_targeted.end(), false);
    for (const int rank : gen.target_ranks) {
        gen.rank_targeted[static_cast<std::size_t>(rank)] = true;
    }

    {
        const std::lock_guard<std::mutex> lock(s.mutex);
        gen.layer_ready = {false, false};
        gen.layer_error = {nullptr, nullptr};
        gen.worker_done = false;
        s.current_gen_idx = gen_idx;
        s.has_begun = true;
        ++s.worker_stats.steps;
        s.pending_queue.push_back(gen_idx);
    }
    s.cv.notify_all();
}

void EngramStreamer::wait_layer_on_compute(int rank, int layer, Stream& compute_stream) {
    State& s = *state_;
    validate_rank(rank, s.devices.size(), "EngramStreamer::wait_layer_on_compute");
    const auto r = static_cast<std::size_t>(rank);
    if (&compute_stream.device() != s.devices[r]) {
        throw std::invalid_argument(
            "EngramStreamer::wait_layer_on_compute: compute_stream does not belong to devices[rank]");
    }
    const std::size_t t = s.layer_index(layer, "EngramStreamer::wait_layer_on_compute");

    std::exception_ptr err;
    const Event* h2d_event = nullptr;
    {
        std::unique_lock<std::mutex> lock(s.mutex);
        if (!s.has_begun) {
            throw std::logic_error("EngramStreamer::wait_layer_on_compute: no step begun");
        }
        Generation& gen = s.generations[s.current_gen_idx];
        if (!gen.rank_targeted[r]) {
            throw std::invalid_argument(
                "EngramStreamer::wait_layer_on_compute: rank " + std::to_string(rank) +
                " was not targeted by the current step");
        }
        s.cv.wait(lock, [&gen, t] { return gen.layer_ready[t]; });
        err = gen.layer_error[t];
        if (!err) {
            if (gen.ranks[r].h2d_recorded[t]) {
                h2d_event = &gen.ranks[r].h2d_done[t];
            }
            if (&compute_stream == &s.devices[r]->compute_stream()) {
                gen.ranks[r].compute_consumed[t] = true;
            }
        }
    }
    if (err) {
        std::rethrow_exception(err);
    }
    if (h2d_event != nullptr) {
        h2d_event->wait(compute_stream);
    }
}

Tensor EngramStreamer::layer_rows_device(int rank, int layer) const {
    const State& s = *state_;
    validate_rank(rank, s.devices.size(), "EngramStreamer::layer_rows_device");
    const auto r = static_cast<std::size_t>(rank);
    const std::size_t t = s.layer_index(layer, "EngramStreamer::layer_rows_device");
    const std::lock_guard<std::mutex> lock(s.mutex);
    if (!s.has_begun) {
        throw std::logic_error("EngramStreamer::layer_rows_device: no step begun");
    }
    const Generation& gen = s.generations[s.current_gen_idx];
    if (!gen.rank_targeted[r]) {
        throw std::invalid_argument(
            "EngramStreamer::layer_rows_device: rank " + std::to_string(rank) +
            " was not targeted by the current step");
    }
    return gen.ranks[r].device_buf[t].view(
        0, Shape{gen.num_rows, static_cast<std::size_t>(kTokenValues)}, DataType::BF16, StorageLayout::RowMajor);
}

void EngramStreamer::wait_layer_host(int layer) {
    State& s = *state_;
    const std::size_t t = s.layer_index(layer, "EngramStreamer::wait_layer_host");
    std::exception_ptr err;
    {
        std::unique_lock<std::mutex> lock(s.mutex);
        if (!s.has_begun) {
            throw std::logic_error("EngramStreamer::wait_layer_host: no step begun");
        }
        const Generation& gen = s.generations[s.current_gen_idx];
        s.cv.wait(lock, [&gen, t] { return gen.layer_ready[t]; });
        err = gen.layer_error[t];
    }
    if (err) {
        std::rethrow_exception(err);
    }
}

std::span<const BFloat16> EngramStreamer::layer_rows_host(int layer) const {
    const State& s = *state_;
    const std::size_t t = s.layer_index(layer, "EngramStreamer::layer_rows_host");
    const std::lock_guard<std::mutex> lock(s.mutex);
    if (!s.has_begun) {
        throw std::logic_error("EngramStreamer::layer_rows_host: no step begun");
    }
    const Generation& gen = s.generations[s.current_gen_idx];
    if (!gen.layer_ready[t]) {
        throw std::logic_error("EngramStreamer::layer_rows_host: layer not ready (call wait_layer_host first)");
    }
    return std::span<const BFloat16>(gen.host_staging_ptr(t), gen.num_rows * static_cast<std::size_t>(kTokenValues));
}

void EngramStreamer::reset_session(int session) {
    validate_session_index(session, "EngramStreamer::reset_session");
    state_->sessions[static_cast<std::size_t>(session)] = SessionHasherState{};
}

void EngramStreamer::seed_session(int session, std::int64_t pos, std::span<const std::int32_t> tail) {
    validate_session_index(session, "EngramStreamer::seed_session");
    const auto expected_tail = std::min<std::int64_t>(kHistory, pos);
    if (pos < 0 || static_cast<std::int64_t>(tail.size()) != expected_tail) {
        throw std::invalid_argument(
            "EngramStreamer::seed_session: pos " + std::to_string(pos) + " with " + std::to_string(tail.size()) +
            " tail ids, expected " + std::to_string(expected_tail));
    }
    validate_tokens_in_vocab(state_->policy, tail, "EngramStreamer::seed_session");

    SessionHasherState st{};
    st.next_pos = pos;
    st.tail_len = static_cast<std::uint8_t>(tail.size());
    std::copy(tail.begin(), tail.end(), st.tail.begin());
    state_->sessions[static_cast<std::size_t>(session)] = st;
}

SessionHasherState EngramStreamer::save_session_state(int session) const {
    validate_session_index(session, "EngramStreamer::save_session_state");
    return state_->sessions[static_cast<std::size_t>(session)];
}

void EngramStreamer::restore_session_state(int session, const SessionHasherState& state) {
    validate_session_index(session, "EngramStreamer::restore_session_state");
    const auto expected_tail = std::min<std::int64_t>(kHistory, state.next_pos);
    if (state.next_pos < 0 || state.tail_len > static_cast<std::uint8_t>(kHistory) ||
        static_cast<std::int64_t>(state.tail_len) != expected_tail) {
        throw std::invalid_argument("EngramStreamer::restore_session_state: invalid next_pos / tail_len");
    }
    validate_tokens_in_vocab(
        state_->policy,
        std::span<const std::int32_t>(state.tail.data(), state.tail_len),
        "EngramStreamer::restore_session_state");

    SessionHasherState clean{};
    clean.next_pos = state.next_pos;
    clean.tail_len = state.tail_len;
    std::copy_n(state.tail.begin(), state.tail_len, clean.tail.begin());
    state_->sessions[static_cast<std::size_t>(session)] = clean;
}

const EngramStreamStats& EngramStreamer::stats() const {
    const State& s = *state_;
    const std::lock_guard<std::mutex> lock(s.mutex);
    s.stats_snapshot = s.worker_stats;
    s.stats_snapshot.cache = s.cache.stats();
    s.stats_snapshot.io_uring_active = s.io_uring_active;
    return s.stats_snapshot;
}

namespace detail {

void StreamerAccess::use_pread_fallback(EngramStreamer& streamer) {
    EngramStreamer::State& s = *streamer.state_;
    std::unique_lock<std::mutex> lock(s.mutex);
    s.cv.wait(lock, [&s] {
        if (!s.pending_queue.empty()) {
            return false;
        }
        return std::all_of(
            s.generations.begin(), s.generations.end(), [](const Generation& g) { return g.worker_done; });
    });
    s.reader = make_pread_fallback_reader(s.cfg.queue_depth);
    s.io_uring_active = s.reader->using_io_uring();
}

void StreamerAccess::set_hold_l14(EngramStreamer& streamer, bool hold) {
    EngramStreamer::State& s = *streamer.state_;
    {
        const std::lock_guard<std::mutex> lock(s.mutex);
        s.hold_l14 = hold;
    }
    s.cv.notify_all();
}

bool StreamerAccess::is_layer_ready(const EngramStreamer& streamer, int layer) {
    const EngramStreamer::State& s = *streamer.state_;
    const std::size_t t = s.layer_index(layer, "StreamerAccess::is_layer_ready");
    const std::lock_guard<std::mutex> lock(s.mutex);
    if (!s.has_begun) {
        return false;
    }
    return s.generations[s.current_gen_idx].layer_ready[t];
}

bool StreamerAccess::table_using_o_direct(const EngramStreamer& streamer, std::size_t table_idx) {
    const EngramStreamer::State& s = *streamer.state_;
    if (table_idx >= kEngramLayers) {
        throw std::out_of_range("StreamerAccess::table_using_o_direct: invalid table_idx");
    }
    return s.tables[table_idx].use_direct.load(std::memory_order_acquire);
}

}  // namespace detail

}  // namespace amiom::engram
