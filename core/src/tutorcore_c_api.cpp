#include "dhadak/tutorcore.h"

#include <memory>

#include "audio_capture_engine.hpp"
#include "instrument_profile.hpp"
#include "loopback_estimator.hpp"
#include "tuner_engine.hpp"

struct dhadak_capture_session_t {
    dhadak::AudioCaptureEngine engine;

    dhadak_capture_session_t(
        uint32_t sample_rate_hz,
        size_t ring_capacity,
        dhadak_loopback_source_t loopback_source
    )
        : engine(sample_rate_hz, ring_capacity, loopback_source) {}
};

namespace {

bool is_valid_ring_capacity(size_t capacity) noexcept {
    return capacity >= 2U && capacity <= DHADAK_MAX_RING_CAPACITY &&
           (capacity & (capacity - 1U)) == 0U;
}

bool is_valid_loopback_source(int32_t raw) noexcept {
    return raw >= static_cast<int32_t>(DHADAK_LOOPBACK_CHIRP_SAFE_DB) &&
           raw <= static_cast<int32_t>(DHADAK_LOOPBACK_OS_LATENCY_FALLBACK);
}

}  // namespace

extern "C" {

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_session_create(
    uint32_t sample_rate_hz,
    size_t ring_capacity,
    int32_t loopback_source,
    int permission_granted,
    dhadak_capture_session_t** out_session
) {
    if (out_session == nullptr) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    *out_session = nullptr;
    // Validate raw int32_t before casting to the enum to avoid UB on out-of-range values.
    if (!is_valid_loopback_source(loopback_source)) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    const size_t effective_capacity =
        (ring_capacity == 0U) ? static_cast<size_t>(DHADAK_DEFAULT_RING_CAPACITY) : ring_capacity;
    if (!is_valid_ring_capacity(effective_capacity)) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    if (permission_granted == 0) {
        return DHADAK_STATUS_PERMISSION_DENIED;
    }
    if (sample_rate_hz != DHADAK_NATIVE_SAMPLE_RATE_HZ) {
        return DHADAK_STATUS_UNSUPPORTED_SAMPLE_RATE;
    }

    try {
        const auto source = static_cast<dhadak_loopback_source_t>(loopback_source);
        auto session = std::make_unique<dhadak_capture_session_t>(
            sample_rate_hz, effective_capacity, source
        );
        *out_session = session.release();
        return DHADAK_STATUS_OK;
    } catch (...) {
        *out_session = nullptr;
        return DHADAK_STATUS_INTERNAL_ERROR;
    }
}

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_session_stop(
    dhadak_capture_session_t* session
) {
    if (session == nullptr) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    return session->engine.stop();
}

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_session_revoke_permission(
    dhadak_capture_session_t* session
) {
    if (session == nullptr) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    return session->engine.revoke_permission();
}

DHADAK_API void DHADAK_CALL dhadak_session_destroy(
    dhadak_capture_session_t* session
) {
    delete session;
}

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_session_push_mic(
    dhadak_capture_session_t* session,
    const float* samples,
    size_t count,
    uint64_t start_timestamp_frame
) {
    if (session == nullptr) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    return session->engine.push_mic(samples, count, start_timestamp_frame);
}

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_session_pop_mic(
    dhadak_capture_session_t* session,
    float* out_samples,
    size_t max_count,
    uint64_t* out_first_timestamp_frame,
    size_t* out_popped
) {
    if (out_first_timestamp_frame != nullptr) {
        *out_first_timestamp_frame = 0U;
    }
    if (out_popped != nullptr) {
        *out_popped = 0U;
    }
    if (session == nullptr) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    return session->engine.pop_mic(out_samples, max_count, out_first_timestamp_frame, out_popped);
}

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_session_push_ref(
    dhadak_capture_session_t* session,
    const float* samples,
    size_t count,
    uint64_t start_timestamp_frame
) {
    if (session == nullptr) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    return session->engine.push_ref(samples, count, start_timestamp_frame);
}

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_session_pop_ref(
    dhadak_capture_session_t* session,
    float* out_samples,
    size_t max_count,
    uint64_t* out_first_timestamp_frame,
    size_t* out_popped
) {
    if (out_first_timestamp_frame != nullptr) {
        *out_first_timestamp_frame = 0U;
    }
    if (out_popped != nullptr) {
        *out_popped = 0U;
    }
    if (session == nullptr) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    return session->engine.pop_ref(out_samples, max_count, out_first_timestamp_frame, out_popped);
}

DHADAK_API size_t DHADAK_CALL dhadak_session_mic_size(const dhadak_capture_session_t* session) {
    return (session != nullptr) ? session->engine.mic_size() : 0U;
}

DHADAK_API size_t DHADAK_CALL dhadak_session_ref_size(const dhadak_capture_session_t* session) {
    return (session != nullptr) ? session->engine.ref_size() : 0U;
}

DHADAK_API size_t DHADAK_CALL dhadak_session_capacity(const dhadak_capture_session_t* session) {
    return (session != nullptr) ? session->engine.capacity() : 0U;
}

DHADAK_API uint64_t DHADAK_CALL dhadak_session_dropped_mic(const dhadak_capture_session_t* session) {
    return (session != nullptr) ? session->engine.dropped_mic() : 0U;
}

DHADAK_API uint64_t DHADAK_CALL dhadak_session_dropped_ref(const dhadak_capture_session_t* session) {
    return (session != nullptr) ? session->engine.dropped_ref() : 0U;
}

DHADAK_API uint32_t DHADAK_CALL dhadak_session_sample_rate_hz(
    const dhadak_capture_session_t* session
) {
    return (session != nullptr) ? session->engine.sample_rate_hz() : 0U;
}

DHADAK_API dhadak_loopback_source_t DHADAK_CALL dhadak_session_loopback_source(
    const dhadak_capture_session_t* session
) {
    return (session != nullptr)
               ? session->engine.loopback_source()
               : DHADAK_LOOPBACK_OS_LATENCY_FALLBACK;
}

DHADAK_API int DHADAK_CALL dhadak_session_is_active(const dhadak_capture_session_t* session) {
    return (session != nullptr && session->engine.is_active()) ? 1 : 0;
}

DHADAK_API int DHADAK_CALL dhadak_session_is_wiped(const dhadak_capture_session_t* session) {
    return (session != nullptr && session->engine.is_wiped()) ? 1 : 0;
}

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_estimate_loopback_offset_ms(
    const float* ref_samples,
    size_t ref_count,
    const float* mic_samples,
    size_t mic_count,
    uint32_t sample_rate_hz,
    double max_delay_ms,
    double* out_offset_ms
) {
    try {
        return dhadak::estimate_loopback_offset_ms(
            ref_samples, ref_count, mic_samples, mic_count, sample_rate_hz, max_delay_ms, out_offset_ms
        );
    } catch (...) {
        if (out_offset_ms != nullptr) {
            *out_offset_ms = 0.0;
        }
        return DHADAK_STATUS_INTERNAL_ERROR;
    }
}

DHADAK_API const char* DHADAK_CALL dhadak_status_message(dhadak_status_t status) {
    switch (status) {
        case DHADAK_STATUS_OK:
            return "ok";
        case DHADAK_STATUS_INVALID_ARG:
            return "invalid argument";
        case DHADAK_STATUS_UNSUPPORTED_SAMPLE_RATE:
            return "unsupported sample rate (must be 48000 Hz)";
        case DHADAK_STATUS_PERMISSION_DENIED:
            return "microphone permission denied";
        case DHADAK_STATUS_BUFFER_FULL:
            return "ring buffer full";
        case DHADAK_STATUS_BUFFER_EMPTY:
            return "ring buffer empty";
        case DHADAK_STATUS_NOT_ACTIVE:
            return "capture session is not active";
        case DHADAK_STATUS_INTERNAL_ERROR:
            return "internal error";
        default:
            return "unknown status";
    }
}

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_instrument_profile_validate(
    const dhadak_instrument_profile_t* profile
) {
    return dhadak::validate_instrument_profile(profile);
}

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_instrument_profile_get_seed(
    const char* profile_id,
    dhadak_instrument_profile_t* out_profile
) {
    return dhadak::get_seed_instrument_profile(profile_id, out_profile);
}

DHADAK_API size_t DHADAK_CALL dhadak_instrument_profile_seed_count(void) {
    return dhadak::seed_instrument_profile_count();
}

DHADAK_API const char* DHADAK_CALL dhadak_instrument_profile_seed_id(size_t index) {
    return dhadak::seed_instrument_profile_id(index);
}

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_instrument_profile_with_overrides(
    const dhadak_instrument_profile_t* base_profile,
    int32_t capo_fret,
    int32_t handedness,
    dhadak_instrument_profile_t* out_profile
) {
    return dhadak::instrument_profile_with_overrides(
        base_profile, capo_fret, handedness, out_profile
    );
}

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_instrument_profile_target_pitch(
    const dhadak_instrument_profile_t* profile,
    uint32_t string_index,
    int32_t* out_sounding_midi,
    double* out_target_freq_hz
) {
    return dhadak::instrument_profile_target_pitch(
        profile, string_index, out_sounding_midi, out_target_freq_hz
    );
}

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_tuner_detect_pitch(
    const float* samples,
    size_t count,
    uint32_t sample_rate_hz,
    double* out_freq_hz,
    double* out_confidence
) {
    try {
        return dhadak::tuner_detect_pitch(
            samples, count, sample_rate_hz, out_freq_hz, out_confidence
        );
    } catch (...) {
        if (out_freq_hz != nullptr) {
            *out_freq_hz = 0.0;
        }
        if (out_confidence != nullptr) {
            *out_confidence = 0.0;
        }
        return DHADAK_STATUS_INTERNAL_ERROR;
    }
}

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_tuner_evaluate(
    const float* samples,
    size_t count,
    uint32_t sample_rate_hz,
    const dhadak_instrument_profile_t* profile,
    int32_t target_string_index,
    dhadak_tune_result_t* out_result
) {
    try {
        return dhadak::tuner_evaluate(
            samples, count, sample_rate_hz, profile, target_string_index, out_result
        );
    } catch (...) {
        if (out_result != nullptr) {
            *out_result = dhadak_tune_result_t{};
        }
        return DHADAK_STATUS_INTERNAL_ERROR;
    }
}

DHADAK_API const char* DHADAK_CALL dhadak_tuner_status_message(int32_t status) {
    return dhadak::tuner_status_message(status);
}

}  // extern "C"
