#ifndef DHADAK_TUTORCORE_H
#define DHADAK_TUTORCORE_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#if defined(DHADAK_TUTORCORE_BUILDING)
#define DHADAK_API __declspec(dllexport)
#else
#define DHADAK_API __declspec(dllimport)
#endif
#define DHADAK_CALL __cdecl
#elif defined(__GNUC__) || defined(__clang__)
#define DHADAK_API __attribute__((visibility("default")))
#define DHADAK_CALL
#else
#define DHADAK_API
#define DHADAK_CALL
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define DHADAK_NATIVE_SAMPLE_RATE_HZ 48000U
#define DHADAK_DEFAULT_RING_CAPACITY 65536U
/* 16M slots * 16 bytes = 256 MiB per buffer (~512 MiB total cap). */
#define DHADAK_MAX_RING_CAPACITY (16U * 1024U * 1024U)

typedef enum dhadak_status_t {
    DHADAK_STATUS_OK = 0,
    DHADAK_STATUS_INVALID_ARG = 1,
    DHADAK_STATUS_UNSUPPORTED_SAMPLE_RATE = 2,
    DHADAK_STATUS_PERMISSION_DENIED = 3,
    DHADAK_STATUS_BUFFER_FULL = 4,
    DHADAK_STATUS_BUFFER_EMPTY = 5,
    DHADAK_STATUS_NOT_ACTIVE = 6,
    DHADAK_STATUS_INTERNAL_ERROR = 7
} dhadak_status_t;

typedef enum dhadak_loopback_source_t {
    DHADAK_LOOPBACK_CHIRP_SAFE_DB = 0,
    DHADAK_LOOPBACK_DRIVER_REPORTED_USB_DI = 1,
    DHADAK_LOOPBACK_OS_LATENCY_FALLBACK = 2
} dhadak_loopback_source_t;

typedef struct dhadak_capture_session_t dhadak_capture_session_t;

/*
 * Concurrency & Lifecycle Contract:
 * - Dual SPSC invariant: at most one producer thread per channel (push_mic, push_ref)
 *   and at most one consumer thread per channel (pop_mic, pop_ref).
 * - stop(), revoke_permission(), and is_wiped() are safe against active push/pop threads
 *   via a lock-free in-flight handshake (zero mutexes, zero heap allocations).
 * - dhadak_session_destroy() frees the handle itself; callers MUST join/stop all threads
 *   referencing the session before calling destroy().
 * - stop() and revoke_permission() are terminal (no restart). stop() causes subsequent
 *   push/pop to return NOT_ACTIVE; revoke_permission() yields PERMISSION_DENIED.
 */

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_session_create(
    uint32_t sample_rate_hz,
    size_t ring_capacity,
    int32_t loopback_source,
    int permission_granted,
    dhadak_capture_session_t** out_session
);

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_session_stop(
    dhadak_capture_session_t* session
);

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_session_revoke_permission(
    dhadak_capture_session_t* session
);

DHADAK_API void DHADAK_CALL dhadak_session_destroy(
    dhadak_capture_session_t* session
);

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_session_push_mic(
    dhadak_capture_session_t* session,
    const float* samples,
    size_t count,
    uint64_t start_timestamp_frame
);

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_session_pop_mic(
    dhadak_capture_session_t* session,
    float* out_samples,
    size_t max_count,
    uint64_t* out_first_timestamp_frame,
    size_t* out_popped
);

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_session_push_ref(
    dhadak_capture_session_t* session,
    const float* samples,
    size_t count,
    uint64_t start_timestamp_frame
);

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_session_pop_ref(
    dhadak_capture_session_t* session,
    float* out_samples,
    size_t max_count,
    uint64_t* out_first_timestamp_frame,
    size_t* out_popped
);

DHADAK_API size_t DHADAK_CALL dhadak_session_mic_size(
    const dhadak_capture_session_t* session
);

DHADAK_API size_t DHADAK_CALL dhadak_session_ref_size(
    const dhadak_capture_session_t* session
);

DHADAK_API size_t DHADAK_CALL dhadak_session_capacity(
    const dhadak_capture_session_t* session
);

DHADAK_API uint64_t DHADAK_CALL dhadak_session_dropped_mic(
    const dhadak_capture_session_t* session
);

DHADAK_API uint64_t DHADAK_CALL dhadak_session_dropped_ref(
    const dhadak_capture_session_t* session
);

DHADAK_API uint32_t DHADAK_CALL dhadak_session_sample_rate_hz(
    const dhadak_capture_session_t* session
);

DHADAK_API dhadak_loopback_source_t DHADAK_CALL dhadak_session_loopback_source(
    const dhadak_capture_session_t* session
);

DHADAK_API int DHADAK_CALL dhadak_session_is_active(
    const dhadak_capture_session_t* session
);

DHADAK_API int DHADAK_CALL dhadak_session_is_wiped(
    const dhadak_capture_session_t* session
);

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_estimate_loopback_offset_ms(
    const float* ref_samples,
    size_t ref_count,
    const float* mic_samples,
    size_t mic_count,
    uint32_t sample_rate_hz,
    double max_delay_ms,
    double* out_offset_ms
);

DHADAK_API const char* DHADAK_CALL dhadak_status_message(dhadak_status_t status);

/* -------------------------------------------------------------------------
 * U2: InstrumentProfile v1 & Missing-Fundamental Monophonic Tuner Engine
 *
 * Real-Time & Thread-Safety Contract:
 * - dhadak_instrument_profile_*: pure, noexcept, zero heap allocations,
 *   deterministic, and thread-safe for immutable inputs.
 *   dhadak_instrument_profile_with_overrides() safely supports aliasing
 *   (base_profile == out_profile).
 * - dhadak_tuner_*: pure, deterministic, volatile RAM only (zero disk I/O),
 *   may allocate temporary heap scratch buffers. Strictly for the non-RT
 *   inline retune screen; NEVER call from Thread 1 real-time audio callbacks
 *   (per ADR-0001 Section 3D).
 *   Effective lag-bounded detection range is ~60-1200 Hz (48 kHz); tones well
 *   above 1200 Hz whose subharmonic 2*T lies inside [40, 800] may octave-fold,
 *   so callers should scope use to guitar/ukulele open and capoed strings.
 *
 * String Indexing Convention (ADR-0001 Section 4 Minor 8 & Appendix A):
 * - string_index = 0 is always the top physical string facing the player's
 *   eyes (E2 on right-handed guitar, G4 on high-G ukulele; assumes standard
 *   lefty-strung orientation when handedness == DHADAK_HANDEDNESS_LEFT).
 * - midi_tuning[] always stores uncapoed open MIDI pitches; sounding pitch
 *   equals midi_tuning[i] + capo_fret.
 *
 * Struct Tail Policy:
 * - dhadak_instrument_profile_validate() ignores unused tail slots at index
 *   >= string_count or >= reentrant_count.
 * - dhadak_instrument_profile_get_seed() and
 *   dhadak_instrument_profile_with_overrides() always zero-initialize the full
 *   output struct (scrubbing all tail slots).
 *
 * Error vs. ABSTAIN Contract:
 * - Non-DHADAK_STATUS_OK return: out-parameter struct/scalars are zeroed.
 * - DHADAK_STATUS_OK with status == DHADAK_TUNER_STATUS_ABSTAIN
 *   (abstain_reason is SILENT or LOW_CONFIDENCE): has_pitch = 0,
 *   matched_string_index = -1, target_midi = 0, is_detuned = 0, and all double
 *   fields are 0.0.
 * - dhadak_tuner_detect_pitch() on SILENT or LOW_CONFIDENCE returns
 *   DHADAK_STATUS_OK with *out_freq_hz = 0.0 and *out_confidence = 0.0.
 * ------------------------------------------------------------------------- */

#define DHADAK_INSTRUMENT_SCHEMA_VERSION "1.0.0"
#define DHADAK_MAX_SCHEMA_VERSION_LEN 16U
#define DHADAK_MAX_STRINGS 12U
#define DHADAK_MAX_PROFILE_ID_LEN 64U
#define DHADAK_MAX_MIDI_PITCH 127
#define DHADAK_MAX_ANALYSIS_FREQ_HZ 24000.0
#define DHADAK_TUNER_MIN_SAMPLES 3072U
#define DHADAK_TUNER_IN_TUNE_CENTS 5.0
#define DHADAK_TUNER_DETUNED_CENTS 20.0

typedef enum dhadak_instrument_family_t {
    DHADAK_INSTRUMENT_GUITAR = 0,
    DHADAK_INSTRUMENT_UKULELE = 1
} dhadak_instrument_family_t;

typedef enum dhadak_handedness_t {
    DHADAK_HANDEDNESS_RIGHT = 0,
    DHADAK_HANDEDNESS_LEFT = 1
} dhadak_handedness_t;

typedef enum dhadak_string_material_t {
    DHADAK_STRING_MATERIAL_STEEL = 0,
    DHADAK_STRING_MATERIAL_NYLON = 1,
    DHADAK_STRING_MATERIAL_FLUOROCARBON = 2,
    DHADAK_STRING_MATERIAL_WOUND_NYLON = 3,
    DHADAK_STRING_MATERIAL_NICKEL_WOUND = 4
} dhadak_string_material_t;

typedef enum dhadak_input_path_t {
    DHADAK_INPUT_PATH_BUILTIN_MIC = 0,
    DHADAK_INPUT_PATH_USB_DI = 1,
    DHADAK_INPUT_PATH_ELECTRIC_AMP_MIC = 2,
    DHADAK_INPUT_PATH_UNPLUGGED_ELECTRIC = 3
} dhadak_input_path_t;

typedef enum dhadak_tuner_status_t {
    DHADAK_TUNER_STATUS_IN_TUNE = 0,
    DHADAK_TUNER_STATUS_FLAT = 1,
    DHADAK_TUNER_STATUS_SHARP = 2,
    DHADAK_TUNER_STATUS_DETUNED = 3,
    DHADAK_TUNER_STATUS_ABSTAIN = 4
} dhadak_tuner_status_t;

typedef enum dhadak_tuner_abstain_reason_t {
    DHADAK_TUNER_ABSTAIN_NONE = 0,
    DHADAK_TUNER_ABSTAIN_SILENT = 1,
    DHADAK_TUNER_ABSTAIN_LOW_CONFIDENCE = 2
} dhadak_tuner_abstain_reason_t;

/* Fixed-size zero-pointer POD struct (344 bytes exact on LP64 and LLP64). */
typedef struct dhadak_instrument_profile_t {
    char schema_version[DHADAK_MAX_SCHEMA_VERSION_LEN];
    char profile_id[DHADAK_MAX_PROFILE_ID_LEN];
    int32_t family;
    uint32_t string_count;
    int32_t midi_tuning[DHADAK_MAX_STRINGS];
    int32_t is_reentrant;
    uint32_t reentrant_count;
    uint32_t reentrant_string_indices[DHADAK_MAX_STRINGS];
    double scale_length_mm;
    int32_t fret_range_min;
    int32_t fret_range_max;
    int32_t capo_fret;
    int32_t handedness;
    int32_t string_material;
    int32_t input_path;
    double decay_tau_ms[DHADAK_MAX_STRINGS];
    double harmonic_rolloff_db_oct;
    double attack_transient_low_hz;
    double attack_transient_high_hz;
} dhadak_instrument_profile_t;

/* Fixed-size zero-pointer POD struct (72 bytes exact on LP64 and LLP64). */
typedef struct dhadak_tune_result_t {
    int32_t status;
    int32_t abstain_reason;
    int32_t has_pitch;
    int32_t matched_string_index;
    int32_t target_midi;
    int32_t is_detuned;
    double target_freq_hz;
    double detected_freq_hz;
    double cents_offset;
    double confidence;
    double fundamental_salience;
    double harmonic_salience;
} dhadak_tune_result_t;

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_instrument_profile_validate(
    const dhadak_instrument_profile_t* profile
);

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_instrument_profile_get_seed(
    const char* profile_id,
    dhadak_instrument_profile_t* out_profile
);

DHADAK_API size_t DHADAK_CALL dhadak_instrument_profile_seed_count(void);

DHADAK_API const char* DHADAK_CALL dhadak_instrument_profile_seed_id(size_t index);

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_instrument_profile_with_overrides(
    const dhadak_instrument_profile_t* base_profile,
    int32_t capo_fret,
    int32_t handedness,
    dhadak_instrument_profile_t* out_profile
);

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_instrument_profile_target_pitch(
    const dhadak_instrument_profile_t* profile,
    uint32_t string_index,
    int32_t* out_sounding_midi,
    double* out_target_freq_hz
);

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_tuner_detect_pitch(
    const float* samples,
    size_t count,
    uint32_t sample_rate_hz,
    double* out_freq_hz,
    double* out_confidence
);

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_tuner_evaluate(
    const float* samples,
    size_t count,
    uint32_t sample_rate_hz,
    const dhadak_instrument_profile_t* profile,
    int32_t target_string_index,
    dhadak_tune_result_t* out_result
);

DHADAK_API const char* DHADAK_CALL dhadak_tuner_status_message(int32_t status);

/* -------------------------------------------------------------------------
 * U3: Streaming DSP Feature Extractor, Health Gate & String Check
 *
 * Execution & Thread-Safety Contract:
 * - ALL dhadak_dsp_* entry points run strictly on Thread 2 (non-RT streaming
 *   DSP, 20-50 ms hop at 48 kHz only). NEVER call from Thread 1 real-time
 *   audio callbacks (ADR-0001 Section 3).
 * - Stateless buffer-in / POD-out, strictly volatile RAM (zero disk I/O,
 *   zero network calls, zero third-party SDKs), thread-safe for read-only
 *   inputs. May allocate temporary heap scratch buffers freed before return.
 *
 * Error, Aliasing & Capacity Preconditions:
 * - Caller guarantees out_hops/out_onset_ms capacity >= max_hops/max_onsets.
 * - On ANY non-OK return from extract_features / detect_onsets, *out_*_count
 *   is set to 0 (when non-NULL) and out_*[0..max-1] is zeroed (when non-NULL
 *   and max > 0). max_hops == 0 / max_onsets == 0 still reject NULL pointers
 *   with DHADAK_STATUS_INVALID_ARG.
 * - dhadak_dsp_cancel_clicks targets percussive/metronome click bleed (not
 *   harmonic backing tracks sharing chord tones) and assumes bar-sized buffers
 *   (dense continuous references > 35% active exit early as passthrough).
 *   out_samples == mic_samples
 *   is allowed (in-place safe: FIR solved before writing). mic_samples ==
 *   ref_samples is allowed (both read-only). Partial non-identical overlap
 *   with mic_samples and ANY overlap with ref_samples (including
 *   out_samples == mic_samples == ref_samples) return INVALID_ARG, zeroing
 *   out_stats (if non-NULL) while skipping out_samples zeroing. On internal
 *   error (INTERNAL_ERROR), out_stats is zeroed and out_samples is left
 *   untouched (aliasing-safe).
 * - dhadak_dsp_evaluate_slot_health sets hop_count == 0, rms_dbfs == 0.0, and
 *   slot_abstain_reason == SLOT_LOW_CONFIDENCE when no hops fall in the slot;
 *   callers must gate on slot_abstain_reason / hop_count > 0.
 * - dhadak_dsp_check_string accepts target_string_index = -1 (auto-match) or
 *   0..string_count-1; preserves expected_tau_ms when string is specified and
 *   zeroes all measured fields and confidence on OK with classification == ABSTAIN.
 *   Tuner DETUNED (>20 cents) maps to classification == ABSTAIN with
 *   abstain_reason == DHADAK_ABSTAIN_LOW_CONFIDENCE.
 * ------------------------------------------------------------------------- */

#define DHADAK_DSP_WINDOW_SIZE 2048U
#define DHADAK_DSP_MIN_HOP_MS 20U
#define DHADAK_DSP_DEFAULT_HOP_MS 20U
#define DHADAK_DSP_MAX_HOP_MS 50U
#define DHADAK_DSP_CHROMA_BINS 12U
#define DHADAK_DSP_STRING_CHECK_MIN_SAMPLES 6000U
#define DHADAK_DSP_CLICK_FILTER_TAPS 48U

typedef enum dhadak_abstain_reason_t {
    DHADAK_ABSTAIN_NONE = 0,
    DHADAK_ABSTAIN_SILENT = 1,
    DHADAK_ABSTAIN_CLIPPING = 2,
    DHADAK_ABSTAIN_LOW_SNR = 3,
    DHADAK_ABSTAIN_HIGH_REVERB = 4,
    DHADAK_ABSTAIN_DETUNED = 5,
    DHADAK_ABSTAIN_WRONG_INSTRUMENT = 6,
    DHADAK_ABSTAIN_AMP_COMPRESSED = 7,
    DHADAK_ABSTAIN_BT_HFP_DEGRADED = 8,
    DHADAK_ABSTAIN_LOW_CONFIDENCE = 9
} dhadak_abstain_reason_t;

typedef enum dhadak_slot_abstain_reason_t {
    DHADAK_SLOT_ABSTAIN_NONE = 0,
    DHADAK_SLOT_ABSTAIN_SPEECH_BLEED = 1,
    DHADAK_SLOT_ABSTAIN_TRANSIENT_NOISE = 2,
    DHADAK_SLOT_ABSTAIN_LOW_CONFIDENCE = 3
} dhadak_slot_abstain_reason_t;

typedef enum dhadak_articulation_t {
    DHADAK_ARTICULATION_CLEAN = 0,
    DHADAK_ARTICULATION_BUZZ = 1,
    DHADAK_ARTICULATION_DEAD = 2,
    DHADAK_ARTICULATION_ABSTAIN = 3
} dhadak_articulation_t;

/* Fixed-size zero-pointer POD struct (200 bytes exact on LP64 and LLP64, align 8). */
typedef struct dhadak_hop_features_t {
    uint64_t frame_index;
    double timestamp_ms;
    double rms_energy;
    double rms_dbfs;
    double peak_abs;
    double onset_strength;
    double spectral_flux;
    double spectral_centroid_hz;
    double spectral_tilt_db_oct;
    double harmonic_chroma[DHADAK_DSP_CHROMA_BINS];
    double decay_tau_ms_proxy;
    double rattle_energy_2_6khz;
    double snr_db_estimate;
    int32_t is_clipped;
    int32_t is_onset;
} dhadak_hop_features_t;

/* Fixed-size zero-pointer POD struct (56 bytes exact on LP64 and LLP64, align 8). */
typedef struct dhadak_bar_health_t {
    int32_t abstain_reason;
    int32_t clipping_flag;
    double snr_db;
    double rms_dbfs;
    double peak_abs;
    double rt60_proxy_ms;
    double tuning_offset_cents_max;
    double confidence;
} dhadak_bar_health_t;

/* Fixed-size zero-pointer POD struct (72 bytes exact on LP64 and LLP64, align 8). */
typedef struct dhadak_slot_health_t {
    int32_t slot_abstain_reason;
    uint32_t hop_count;
    double slot_start_ms;
    double slot_end_ms;
    double rms_dbfs;
    double snr_db;
    double spectral_flatness;
    double speech_band_ratio;
    double chroma_stability;
    double confidence;
} dhadak_slot_health_t;

/* Fixed-size zero-pointer POD struct (24 bytes exact on LP64 and LLP64, align 8). */
typedef struct dhadak_click_cancel_stats_t {
    int32_t ref_energy_active;
    int32_t filter_applied;
    double estimated_delay_ms;
    double estimated_reduction_db;
} dhadak_click_cancel_stats_t;

/* Fixed-size zero-pointer POD struct (64 bytes exact on LP64 and LLP64, align 8). */
typedef struct dhadak_string_check_result_t {
    int32_t classification;
    int32_t abstain_reason;
    double expected_tau_ms;
    double measured_tau_ms;
    double decay_ratio;
    double rattle_ratio_2_6khz;
    double fundamental_salience;
    double upper_harmonic_ratio;
    double confidence;
} dhadak_string_check_result_t;

DHADAK_API size_t DHADAK_CALL dhadak_dsp_expected_hop_count(
    size_t sample_count,
    uint32_t hop_ms
);

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_dsp_extract_features(
    const float* samples,
    size_t count,
    uint32_t sample_rate_hz,
    uint32_t hop_ms,
    dhadak_hop_features_t* out_hops,
    size_t max_hops,
    size_t* out_hop_count
);

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_dsp_detect_onsets(
    const float* samples,
    size_t count,
    uint32_t sample_rate_hz,
    uint32_t hop_ms,
    double* out_onset_ms,
    size_t max_onsets,
    size_t* out_onset_count
);

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_dsp_evaluate_bar_health(
    const float* samples,
    size_t count,
    uint32_t sample_rate_hz,
    uint32_t hop_ms,
    double tuning_offset_cents_max,
    dhadak_bar_health_t* out_result
);

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_dsp_evaluate_slot_health(
    const float* samples,
    size_t count,
    uint32_t sample_rate_hz,
    uint32_t hop_ms,
    double slot_start_ms,
    double slot_end_ms,
    dhadak_slot_health_t* out_result
);

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_dsp_cancel_clicks(
    const float* mic_samples,
    size_t mic_count,
    const float* ref_samples,
    size_t ref_count,
    uint32_t sample_rate_hz,
    int32_t delay_samples,
    float* out_samples,
    dhadak_click_cancel_stats_t* out_stats
);

DHADAK_API dhadak_status_t DHADAK_CALL dhadak_dsp_check_string(
    const float* samples,
    size_t count,
    uint32_t sample_rate_hz,
    const dhadak_instrument_profile_t* profile,
    int32_t target_string_index,
    dhadak_string_check_result_t* out_result
);

DHADAK_API const char* DHADAK_CALL dhadak_abstain_reason_message(int32_t reason);

DHADAK_API const char* DHADAK_CALL dhadak_slot_abstain_reason_message(int32_t reason);

DHADAK_API const char* DHADAK_CALL dhadak_articulation_message(int32_t articulation);

#ifdef __cplusplus
}
#endif

#endif /* DHADAK_TUTORCORE_H */
