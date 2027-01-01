#ifndef DHADAK_SPSC_RING_BUFFER_HPP
#define DHADAK_SPSC_RING_BUFFER_HPP

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <type_traits>

namespace dhadak {

// Lock-free, single-producer single-consumer ring buffer with zero heap allocation
// and zero mutexes on push/pop paths. Capacity must be a power of two >= 2.
template <typename T>
class SpscRingBuffer {
    static_assert(std::is_trivially_copyable_v<T>, "SpscRingBuffer requires trivially copyable T");

public:
    explicit SpscRingBuffer(size_t capacity) : capacity_(capacity), mask_(capacity - 1U) {
        if (capacity < 2U || (capacity & (capacity - 1U)) != 0U) {
            throw std::invalid_argument("SpscRingBuffer capacity must be a power of two >= 2");
        }
        buffer_ = std::make_unique<T[]>(capacity_);
        // Zero all backing bytes (including struct padding) deterministically on construction.
        wipe();
    }

    SpscRingBuffer(const SpscRingBuffer&) = delete;
    SpscRingBuffer& operator=(const SpscRingBuffer&) = delete;

    [[nodiscard]] size_t capacity() const noexcept { return capacity_; }

    [[nodiscard]] size_t size() const noexcept {
        // Load write before read; a concurrent observer can still see read > write
        // when the consumer advances between the two loads, so clamp underflow to 0.
        const uint64_t write = write_idx_.load(std::memory_order_acquire);
        const uint64_t read = read_idx_.load(std::memory_order_acquire);
        return (write >= read) ? static_cast<size_t>(write - read) : 0U;
    }

    template <typename Generator>
    [[nodiscard]] bool push_generated(size_t count, Generator&& make_item) noexcept {
        if (count == 0U) {
            return false;
        }
        const uint64_t write = write_idx_.load(std::memory_order_relaxed);
        if (!has_space(write, count)) {
            return false;
        }
        for (size_t i = 0; i < count; ++i) {
            buffer_[static_cast<size_t>((write + i) & mask_)] = make_item(i);
        }
        write_idx_.store(write + count, std::memory_order_release);
        return true;
    }

    [[nodiscard]] bool push(const T* items, size_t count) noexcept {
        if (items == nullptr || count == 0U) {
            return false;
        }
        const uint64_t write = write_idx_.load(std::memory_order_relaxed);
        if (!has_space(write, count)) {
            return false;
        }
        const size_t start = static_cast<size_t>(write & mask_);
        const size_t first_chunk = std::min(count, capacity_ - start);
        std::memcpy(buffer_.get() + start, items, first_chunk * sizeof(T));
        if (first_chunk < count) {
            std::memcpy(buffer_.get(), items + first_chunk, (count - first_chunk) * sizeof(T));
        }
        write_idx_.store(write + count, std::memory_order_release);
        return true;
    }

    template <typename ShouldContinue, typename Visitor>
    [[nodiscard]] size_t pop_while_visit(
        size_t max_count,
        ShouldContinue&& should_continue,
        Visitor&& visit
    ) noexcept {
        if (max_count == 0U) {
            return 0U;
        }
        const uint64_t read = read_idx_.load(std::memory_order_relaxed);
        const uint64_t write = write_idx_.load(std::memory_order_acquire);
        const uint64_t avail = (write >= read) ? (write - read) : 0U;
        const size_t limit = std::min(static_cast<size_t>(avail), max_count);
        size_t popped = 0U;
        T prev{};
        for (; popped < limit; ++popped) {
            const T elem = buffer_[static_cast<size_t>((read + popped) & mask_)];
            if (popped > 0U && !should_continue(prev, elem)) {
                break;
            }
            visit(popped, elem);
            prev = elem;
        }
        if (popped > 0U) {
            read_idx_.store(read + popped, std::memory_order_release);
        }
        return popped;
    }

    template <typename ShouldContinue>
    [[nodiscard]] size_t pop_while(
        T* out,
        size_t max_count,
        ShouldContinue&& should_continue
    ) noexcept {
        if (out == nullptr) {
            return 0U;
        }
        return pop_while_visit(
            max_count,
            std::forward<ShouldContinue>(should_continue),
            [out](size_t idx, const T& elem) noexcept { out[idx] = elem; }
        );
    }

    [[nodiscard]] size_t pop(T* out, size_t max_count) noexcept {
        return pop_while(out, max_count, [](const T&, const T&) noexcept { return true; });
    }

    // Caller must quiesce concurrent push/pop threads (e.g. via AudioCaptureEngine's
    // in_flight_ handshake) before invoking wipe().
    void wipe() noexcept {
        // Call memset through a volatile function pointer so the compiler cannot
        // dead-store-eliminate the privacy wipe while still using vectorized clears.
        using MemsetFn = void* (*)(void*, int, size_t);
        static volatile MemsetFn secure_memset = &std::memset;
        secure_memset(buffer_.get(), 0, capacity_ * sizeof(T));
        write_idx_.store(0U, std::memory_order_release);
        read_idx_.store(0U, std::memory_order_release);
    }

    [[nodiscard]] bool all_bytes_zero() const noexcept {
        const auto* bytes = reinterpret_cast<const uint8_t*>(buffer_.get());
        const size_t total_bytes = capacity_ * sizeof(T);
        for (size_t i = 0; i < total_bytes; ++i) {
            if (bytes[i] != 0U) {
                return false;
            }
        }
        return true;
    }

private:
    [[nodiscard]] bool has_space(uint64_t write, size_t count) const noexcept {
        const uint64_t read = read_idx_.load(std::memory_order_acquire);
        const uint64_t used = (write >= read) ? (write - read) : 0U;
        return count <= capacity_ - used;
    }

    size_t capacity_{0U};
    size_t mask_{0U};
    std::unique_ptr<T[]> buffer_{};
    // Separate cache lines prevent false sharing between producer and consumer cores.
    alignas(64) std::atomic<uint64_t> write_idx_{0U};
    alignas(64) std::atomic<uint64_t> read_idx_{0U};
};

}  // namespace dhadak

#endif  // DHADAK_SPSC_RING_BUFFER_HPP
