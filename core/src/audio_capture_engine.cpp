#include "audio_capture_engine.hpp"

#include <limits>
#include <thread>

namespace dhadak {

RingChannel::RingChannel(size_t capacity) : ring_(capacity) {}

dhadak_status_t RingChannel::push(
    const float* samples,
    size_t count,
    uint64_t start_timestamp_frame
) noexcept {
    if (samples == nullptr || count == 0U) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    // Reject ranges whose inclusive end timestamp would wrap uint64_t.
    if (start_timestamp_frame > std::numeric_limits<uint64_t>::max() - (count - 1U)) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    // last_pushed_ts_ is inclusive, so <= rejects duplicate, overlapping, or regressed frames
    // while allowing forward gaps (which pop() splits into separate contiguous blocks).
    if (has_pushed_ && start_timestamp_frame <= last_pushed_ts_) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    const bool ok = ring_.push_generated(
        count,
        [samples, start_timestamp_frame](size_t i) noexcept {
            return AudioSample{samples[i], start_timestamp_frame + i};
        }
    );
    if (!ok) {
        dropped_.fetch_add(count, std::memory_order_relaxed);
        return DHADAK_STATUS_BUFFER_FULL;
    }
    last_pushed_ts_ = start_timestamp_frame + (count - 1U);
    has_pushed_ = true;
    return DHADAK_STATUS_OK;
}

dhadak_status_t RingChannel::pop(
    float* out_samples,
    size_t max_count,
    uint64_t* out_first_timestamp_frame,
    size_t* out_popped
) noexcept {
    if (out_popped != nullptr) {
        *out_popped = 0U;
    }
    if (out_first_timestamp_frame != nullptr) {
        *out_first_timestamp_frame = 0U;
    }
    if (out_samples == nullptr || max_count == 0U ||
        out_first_timestamp_frame == nullptr || out_popped == nullptr) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    uint64_t first_ts = 0U;
    const size_t popped = ring_.pop_while_visit(
        max_count,
        [](const AudioSample& prev, const AudioSample& curr) noexcept {
            return curr.timestamp_frame == prev.timestamp_frame + 1U;
        },
        [out_samples, &first_ts](size_t idx, const AudioSample& elem) noexcept {
            if (idx == 0U) {
                first_ts = elem.timestamp_frame;
            }
            out_samples[idx] = elem.sample;
        }
    );
    if (popped == 0U) {
        return DHADAK_STATUS_BUFFER_EMPTY;
    }
    *out_first_timestamp_frame = first_ts;
    *out_popped = popped;
    return DHADAK_STATUS_OK;
}

void RingChannel::wipe_and_reset_timestamps() noexcept {
    ring_.wipe();
    // Preserve dropped_ counters for post-stop observability.
    last_pushed_ts_ = 0U;
    has_pushed_ = false;
}

AudioCaptureEngine::AudioCaptureEngine(
    uint32_t sample_rate_hz,
    size_t ring_capacity,
    dhadak_loopback_source_t loopback_source
)
    : mic_channel_(ring_capacity),
      ref_channel_(ring_capacity),
      sample_rate_hz_(sample_rate_hz),
      loopback_source_(loopback_source) {}

AudioCaptureEngine::~AudioCaptureEngine() noexcept {
    (void)stop();
}

dhadak_status_t AudioCaptureEngine::check_active_state() const noexcept {
    // seq_cst pairs with active_/permission_revoked_ stores in quiesce_and_wipe().
    if (permission_revoked_.load(std::memory_order_seq_cst)) {
        return DHADAK_STATUS_PERMISSION_DENIED;
    }
    if (!active_.load(std::memory_order_seq_cst)) {
        return DHADAK_STATUS_NOT_ACTIVE;
    }
    return DHADAK_STATUS_OK;
}

dhadak_status_t AudioCaptureEngine::push_channel(
    RingChannel& channel,
    const float* samples,
    size_t count,
    uint64_t start_timestamp_frame
) noexcept {
    InFlightGuard guard(in_flight_);
    const dhadak_status_t state = check_active_state();
    if (state != DHADAK_STATUS_OK) {
        return state;
    }
    return channel.push(samples, count, start_timestamp_frame);
}

dhadak_status_t AudioCaptureEngine::pop_channel(
    RingChannel& channel,
    float* out_samples,
    size_t max_count,
    uint64_t* out_first_timestamp_frame,
    size_t* out_popped
) noexcept {
    if (out_popped != nullptr) {
        *out_popped = 0U;
    }
    if (out_first_timestamp_frame != nullptr) {
        *out_first_timestamp_frame = 0U;
    }
    InFlightGuard guard(in_flight_);
    const dhadak_status_t state = check_active_state();
    if (state != DHADAK_STATUS_OK) {
        return state;
    }
    return channel.pop(out_samples, max_count, out_first_timestamp_frame, out_popped);
}

dhadak_status_t AudioCaptureEngine::push_mic(
    const float* samples,
    size_t count,
    uint64_t start_timestamp_frame
) noexcept {
    return push_channel(mic_channel_, samples, count, start_timestamp_frame);
}

dhadak_status_t AudioCaptureEngine::pop_mic(
    float* out_samples,
    size_t max_count,
    uint64_t* out_first_timestamp_frame,
    size_t* out_popped
) noexcept {
    return pop_channel(mic_channel_, out_samples, max_count, out_first_timestamp_frame, out_popped);
}

dhadak_status_t AudioCaptureEngine::push_ref(
    const float* samples,
    size_t count,
    uint64_t start_timestamp_frame
) noexcept {
    return push_channel(ref_channel_, samples, count, start_timestamp_frame);
}

dhadak_status_t AudioCaptureEngine::pop_ref(
    float* out_samples,
    size_t max_count,
    uint64_t* out_first_timestamp_frame,
    size_t* out_popped
) noexcept {
    return pop_channel(ref_channel_, out_samples, max_count, out_first_timestamp_frame, out_popped);
}

dhadak_status_t AudioCaptureEngine::quiesce_and_wipe(bool revoke) noexcept {
    // Store permission_revoked_ before active_ so concurrent stop() cannot mask a revocation
    // as NOT_ACTIVE instead of PERMISSION_DENIED in check_active_state().
    if (revoke) {
        permission_revoked_.store(true, std::memory_order_seq_cst);
    }
    active_.store(false, std::memory_order_seq_cst);

    while (in_flight_.load(std::memory_order_seq_cst) != 0U) {
        std::this_thread::yield();
    }

    // Serialize concurrent stop()/revoke_permission() calls without a mutex,
    // ensuring every caller observes a completed wipe before returning OK.
    while (wiping_.exchange(true, std::memory_order_acq_rel)) {
        std::this_thread::yield();
    }
    if (!wiped_.load(std::memory_order_acquire)) {
        mic_channel_.wipe_and_reset_timestamps();
        ref_channel_.wipe_and_reset_timestamps();
        wiped_.store(true, std::memory_order_release);
    }
    wiping_.store(false, std::memory_order_release);
    return DHADAK_STATUS_OK;
}

dhadak_status_t AudioCaptureEngine::stop() noexcept {
    return quiesce_and_wipe(false);
}

dhadak_status_t AudioCaptureEngine::revoke_permission() noexcept {
    return quiesce_and_wipe(true);
}

bool AudioCaptureEngine::is_wiped() const noexcept {
    if (!wiped_.load(std::memory_order_acquire) ||
        active_.load(std::memory_order_acquire) ||
        in_flight_.load(std::memory_order_acquire) != 0U) {
        return false;
    }
    return mic_channel_.all_bytes_zero() && ref_channel_.all_bytes_zero();
}

}  // namespace dhadak
