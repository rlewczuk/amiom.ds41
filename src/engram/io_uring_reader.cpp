// SPDX-License-Identifier: Apache-2.0

#include "engram/io_uring_reader.hpp"

#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>

namespace amiom::engram {

namespace {

constexpr std::uint32_t kMaxQueueDepth = 32768;

int sys_io_uring_setup(unsigned entries, struct io_uring_params* params) noexcept {
    return static_cast<int>(::syscall(__NR_io_uring_setup, entries, params));
}

int sys_io_uring_enter(int ring_fd, unsigned to_submit, unsigned min_complete, unsigned flags) noexcept {
    return static_cast<int>(::syscall(__NR_io_uring_enter, ring_fd, to_submit, min_complete, flags, nullptr, 0));
}

void validate_queue_depth(std::uint32_t queue_depth) {
    if (queue_depth == 0 || queue_depth > kMaxQueueDepth) {
        throw std::invalid_argument(
            "IoUringReader: queue_depth " + std::to_string(queue_depth) + " must be in 1 .. " +
            std::to_string(kMaxQueueDepth));
    }
}

void validate_requests(std::span<const IoReadReq> reqs, std::span<IoReadCqe> cqes) {
    if (cqes.size() < reqs.size()) {
        throw std::invalid_argument(
            "IoUringReader::submit_and_wait: cqes size " + std::to_string(cqes.size()) + " is smaller than reqs size " +
            std::to_string(reqs.size()));
    }
    const auto max_len = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    for (std::size_t i = 0; i < reqs.size(); ++i) {
        const IoReadReq& req = reqs[i];
        if (req.fd < 0) {
            throw std::invalid_argument("IoUringReader::submit_and_wait: negative fd at index " + std::to_string(i));
        }
        if (req.length > 0 && req.dst == nullptr) {
            throw std::invalid_argument(
                "IoUringReader::submit_and_wait: null dst for non-zero length at index " + std::to_string(i));
        }
        if (req.length > max_len) {
            throw std::invalid_argument(
                "IoUringReader::submit_and_wait: length exceeds INT32_MAX at index " + std::to_string(i));
        }
    }
}

std::int32_t pread_request(const IoReadReq& req) noexcept {
    if (req.length == 0) {
        return 0;
    }
    auto* dst = static_cast<std::byte*>(req.dst);
    std::size_t done = 0;
    while (done < req.length) {
        const ssize_t n = ::pread(req.fd, dst + done, req.length - done, static_cast<off_t>(req.offset + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return done > 0 ? static_cast<std::int32_t>(done) : -errno;
        }
        if (n == 0) {
            break;
        }
        done += static_cast<std::size_t>(n);
    }
    return static_cast<std::int32_t>(done);
}

}  // namespace

struct IoUringReader::State {
    std::uint32_t queue_depth = 0;
    bool using_uring = false;

    int ring_fd = -1;
    void* sq_ptr = MAP_FAILED;
    std::size_t sq_sz = 0;
    void* cq_ptr = MAP_FAILED;
    std::size_t cq_sz = 0;
    struct io_uring_sqe* sqes = nullptr;
    std::size_t sqes_sz = 0;

    unsigned sq_entries = 0;
    unsigned cq_entries = 0;
    unsigned* sq_head = nullptr;
    unsigned* sq_tail = nullptr;
    unsigned* sq_ring_mask = nullptr;
    unsigned* sq_array = nullptr;

    unsigned* cq_head = nullptr;
    unsigned* cq_tail = nullptr;
    unsigned* cq_ring_mask = nullptr;
    struct io_uring_cqe* cqes = nullptr;

    State() = default;
    State(const State&) = delete;
    State& operator=(const State&) = delete;

    ~State() {
        if (sqes != nullptr && sqes != MAP_FAILED) {
            ::munmap(sqes, sqes_sz);
        }
        if (cq_ptr != MAP_FAILED && cq_ptr != sq_ptr) {
            ::munmap(cq_ptr, cq_sz);
        }
        if (sq_ptr != MAP_FAILED) {
            ::munmap(sq_ptr, sq_sz);
        }
        if (ring_fd >= 0) {
            ::close(ring_fd);
        }
    }
};

IoUringReader::IoUringReader(std::unique_ptr<State> state) : state_(std::move(state)) {}

IoUringReader::IoUringReader(std::uint32_t queue_depth) : state_(std::make_unique<State>()) {
    validate_queue_depth(queue_depth);
    State& s = *state_;
    s.queue_depth = queue_depth;

    struct io_uring_params params{};
    const int fd = sys_io_uring_setup(queue_depth, &params);
    if (fd < 0) {
        const int err = errno;
        if (err == ENOSYS || err == EPERM || err == EACCES) {
            s.using_uring = false;
            return;
        }
        throw std::system_error(err, std::generic_category(), "IoUringReader: io_uring_setup failed");
    }

    s.ring_fd = fd;
    s.sq_entries = params.sq_entries;
    s.cq_entries = params.cq_entries;
    s.queue_depth = params.sq_entries;

    s.sq_sz =
        static_cast<std::size_t>(params.sq_off.array) + static_cast<std::size_t>(params.sq_entries) * sizeof(unsigned);
    s.cq_sz = static_cast<std::size_t>(params.cq_off.cqes) +
              static_cast<std::size_t>(params.cq_entries) * sizeof(struct io_uring_cqe);
    const bool single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0U;
    if (single_mmap) {
        if (s.cq_sz > s.sq_sz) {
            s.sq_sz = s.cq_sz;
        }
        s.cq_sz = s.sq_sz;
    }

    s.sq_ptr =
        ::mmap(nullptr, s.sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, s.ring_fd, IORING_OFF_SQ_RING);
    if (s.sq_ptr == MAP_FAILED) {
        throw std::system_error(errno, std::generic_category(), "IoUringReader: mmap SQ ring failed");
    }

    if (single_mmap) {
        s.cq_ptr = s.sq_ptr;
    } else {
        s.cq_ptr =
            ::mmap(nullptr, s.cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, s.ring_fd, IORING_OFF_CQ_RING);
        if (s.cq_ptr == MAP_FAILED) {
            throw std::system_error(errno, std::generic_category(), "IoUringReader: mmap CQ ring failed");
        }
    }

    s.sqes_sz = static_cast<std::size_t>(params.sq_entries) * sizeof(struct io_uring_sqe);
    void* sqes_map =
        ::mmap(nullptr, s.sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, s.ring_fd, IORING_OFF_SQES);
    if (sqes_map == MAP_FAILED) {
        throw std::system_error(errno, std::generic_category(), "IoUringReader: mmap SQEs failed");
    }
    s.sqes = static_cast<struct io_uring_sqe*>(sqes_map);

    auto* sb = static_cast<std::uint8_t*>(s.sq_ptr);
    auto* cb = static_cast<std::uint8_t*>(s.cq_ptr);
    s.sq_head = reinterpret_cast<unsigned*>(sb + params.sq_off.head);
    s.sq_tail = reinterpret_cast<unsigned*>(sb + params.sq_off.tail);
    s.sq_ring_mask = reinterpret_cast<unsigned*>(sb + params.sq_off.ring_mask);
    s.sq_array = reinterpret_cast<unsigned*>(sb + params.sq_off.array);

    s.cq_head = reinterpret_cast<unsigned*>(cb + params.cq_off.head);
    s.cq_tail = reinterpret_cast<unsigned*>(cb + params.cq_off.tail);
    s.cq_ring_mask = reinterpret_cast<unsigned*>(cb + params.cq_off.ring_mask);
    s.cqes = reinterpret_cast<struct io_uring_cqe*>(cb + params.cq_off.cqes);
    s.using_uring = true;
}

IoUringReader::~IoUringReader() = default;

std::size_t IoUringReader::submit_and_wait(std::span<const IoReadReq> reqs, std::span<IoReadCqe> cqes) {
    validate_requests(reqs, cqes);
    if (reqs.empty()) {
        return 0;
    }

    State& s = *state_;
    if (!s.using_uring) {
        for (std::size_t i = 0; i < reqs.size(); ++i) {
            cqes[i] = IoReadCqe{.tag = reqs[i].tag, .res = pread_request(reqs[i])};
        }
        return reqs.size();
    }

    const std::size_t chunk_cap = std::min<std::size_t>(s.sq_entries, s.cq_entries);
    const unsigned sq_mask = *s.sq_ring_mask;
    const unsigned cq_mask = *s.cq_ring_mask;
    std::size_t out_idx = 0;

    for (std::size_t base = 0; base < reqs.size(); base += chunk_cap) {
        const auto count = static_cast<unsigned>(std::min<std::size_t>(chunk_cap, reqs.size() - base));
        const unsigned tail = __atomic_load_n(s.sq_tail, __ATOMIC_RELAXED);

        for (unsigned i = 0; i < count; ++i) {
            const IoReadReq& req = reqs[base + i];
            const unsigned idx = (tail + i) & sq_mask;
            struct io_uring_sqe& sqe = s.sqes[idx];
            std::memset(&sqe, 0, sizeof(sqe));
            sqe.opcode = IORING_OP_READ;
            sqe.fd = req.fd;
            sqe.off = req.offset;
            sqe.addr = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(req.dst));
            sqe.len = static_cast<std::uint32_t>(req.length);
            sqe.user_data = req.tag;
            s.sq_array[idx] = idx;
        }

        const unsigned new_tail = tail + count;
        __atomic_store_n(s.sq_tail, new_tail, __ATOMIC_RELEASE);

        unsigned reaped = 0;
        while (reaped < count) {
            const unsigned sq_h = __atomic_load_n(s.sq_head, __ATOMIC_ACQUIRE);
            const unsigned to_submit = new_tail - sq_h;
            const unsigned remaining = count - reaped;
            const int ret = sys_io_uring_enter(s.ring_fd, to_submit, remaining, IORING_ENTER_GETEVENTS);
            if (ret < 0) {
                const int err = errno;
                if (err != EINTR && err != EAGAIN && err != EBUSY) {
                    throw std::system_error(err, std::generic_category(), "IoUringReader: io_uring_enter failed");
                }
            }

            unsigned head = __atomic_load_n(s.cq_head, __ATOMIC_RELAXED);
            const unsigned ctail = __atomic_load_n(s.cq_tail, __ATOMIC_ACQUIRE);
            while (head != ctail && reaped < count) {
                const struct io_uring_cqe& cqe = s.cqes[head & cq_mask];
                cqes[out_idx++] = IoReadCqe{.tag = cqe.user_data, .res = cqe.res};
                ++head;
                ++reaped;
            }
            __atomic_store_n(s.cq_head, head, __ATOMIC_RELEASE);
        }
    }

    return out_idx;
}

bool IoUringReader::using_io_uring() const { return state_->using_uring; }

std::uint32_t IoUringReader::queue_depth() const { return state_->queue_depth; }

namespace detail {

std::unique_ptr<IoUringReader> make_pread_fallback_reader(std::uint32_t queue_depth) {
    validate_queue_depth(queue_depth);
    auto s = std::make_unique<IoUringReader::State>();
    s->queue_depth = queue_depth;
    s->using_uring = false;
    return std::unique_ptr<IoUringReader>(new IoUringReader(std::move(s)));
}

}  // namespace detail

}  // namespace amiom::engram
