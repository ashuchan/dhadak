#ifndef DHADAK_AUDIO_CAPTURE_ENGINE_HPP
#define DHADAK_AUDIO_CAPTURE_ENGINE_HPP

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "dhadak/tutorcore.h"
#include "spsc_ring_buffer.hpp"

namespace dhadak {

struct AudioSample {
    float sample{0.0F};
    uint64_t timestamp_frame{0U};
};

class RingChannel {
public:
    explicit RingChannel(size_t capacity);

    [[nodiscard]] dhadak_status_t push(
        const float* samples,
        size_t count,
        uint64_t start_timestamp_frame
    ) noexcept;

    [[nodiscard]] dhadak_status_t pop(
        float* out_samples,
        size_t max_count,
        uint64_t* out_first_timestamp_frame,
        size_t* out_popped
    ) noexcept;

    void wipe_and_reset_timestamps() noexcept;

    [[nodiscard]] size_t size() const noexcept { return ring_.size(); }
    [[nodiscard]] size_t capacity() const noexcept { return ring_.capacity(); }
    [[nodiscard]] uint64_t dropped() const noexcept {
        return dropped_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] bool all_bytes_zero() const noexcept { return ring_.all_bytes_zero(); }

private:
    SpscRingBuffer<AudioSample> ring_;
    std::atomic<uint64_t> dropped_{0U};
    uint64_t last_pushed_ts_{0U};
    bool has_pushed_{false};
};

class AudioCaptureEngine {
public:
    AudioCaptureEngine(
        uint32_t sample_rate_hz,
        size_t ring_capacity,
        dhadak_loopback_source_t loopback_source
    );
    ~AudioCaptureEngine() noexcept;

    AudioCaptureEngine(const AudioCaptureEngine&) = delete;
    AudioCaptureEngine& operator=(const AudioCaptureEngine&) = delete;

    [[nodiscard]] dhadak_status_t push_mic(
        const float* samples,
        size_t count,
        uint64_t start_timestamp_frame
    ) noexcept;

    [[nodiscard]] dhadak_status_t pop_mic(
        float* out_samples,
        size_t max_count,
        uint64_t* out_first_timestamp_frame,
        size_t* out_popped
    ) noexcept;

    [[nodiscard]] dhadak_status_t push_ref(
        const float* samples,
        size_t count,
        uint64_t start_timestamp_frame
    ) noexcept;

    [[nodiscard]] dhadak_status_t pop_ref(
        float* out_samples,
        size_t max_count,
        uint64_t* out_first_timestamp_frame,
        size_t* out_popped
    ) noexcept;

    dhadak_status_t stop() noexcept;
    dhadak_status_t revoke_permission() noexcept;

    [[nodiscard]] size_t mic_size() const noexcept { return mic_channel_.size(); }
    [[nodiscard]] size_t ref_size() const noexcept { return ref_channel_.size(); }
    [[nodiscard]] size_t capacity() const noexcept { return mic_channel_.capacity(); }
    [[nodiscard]] uint64_t dropped_mic() const noexcept { return mic_channel_.dropped(); }
    [[nodiscard]] uint64_t dropped_ref() const noexcept { return ref_channel_.dropped(); }
    [[nodiscard]] uint32_t sample_rate_hz() const noexcept { return sample_rate_hz_; }
    [[nodiscard]] dhadak_loopback_source_t loopback_source() const noexcept {
        return loopback_source_;
    }
    [[nodiscard]] bool is_active() const noexcept {
        return active_.load(std::memory_order_acquire);
    }
    [[nodiscard]] bool is_wiped() const noexcept;

private:
    class InFlightGuard {
    public:
        explicit InFlightGuard(std::atomic<uint64_t>& counter) noexcept : counter_(counter) {
            // seq_cst participates in the Dekker-style handshake with active_ /
            // permission_revoked_ stores in quiesce_and_wipe() so no worker slips past wipe.
            counter_.fetch_add(1U, std::memory_order_seq_cst);
        }
        ~InFlightGuard() noexcept {
            // release synchronizes with quiesce_and_wipe()'s seq_cst load of in_flight_.
            counter_.fetch_sub(1U, std::memory_order_release);
        }
        InFlightGuard(const InFlightGuard&) = delete;
        InFlightGuard& operator=(const InFlightGuard&) = delete;

    private:
        std::atomic<uint64_t>& counter_;
    };

    [[nodiscard]] dhadak_status_t check_active_state() const noexcept;
    [[nodiscard]] dhadak_status_t push_channel(
        RingChannel& channel,
        const float* samples,
        size_t count,
        uint64_t start_timestamp_frame
    ) noexcept;
    [[nodiscard]] dhadak_status_t pop_channel(
        RingChannel& channel,
        float* out_samples,
        size_t max_count,
        uint64_t* out_first_timestamp_frame,
        size_t* out_popped
    ) noexcept;
    dhadak_status_t quiesce_and_wipe(bool revoke) noexcept;

    RingChannel mic_channel_;
    RingChannel ref_channel_;
    uint32_t sample_rate_hz_{DHADAK_NATIVE_SAMPLE_RATE_HZ};
    dhadak_loopback_source_t loopback_source_{DHADAK_LOOPBACK_OS_LATENCY_FALLBACK};
    std::atomic<bool> active_{true};
    std::atomic<bool> permission_revoked_{false};
    std::atomic<bool> wiping_{false};
    std::atomic<bool> wiped_{false};
    std::atomic<uint64_t> in_flight_{0U};
};

}  // namespace dhadak

#endif  // DHADAK_AUDIO_CAPTURE_ENGINE_HPP
