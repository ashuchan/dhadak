#include "strum_scorer.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "dsp_features.hpp"
#include "dsp_fft.hpp"
#include "dsp_health_gate.hpp"
#include "instrument_profile.hpp"
#include "strum_align.hpp"
#include "strum_articulation.hpp"
#include "strum_chord.hpp"
#include "strum_direction.hpp"

namespace dhadak::strum {
namespace {

static_assert(sizeof(dhadak_chord_voicing_t) == 392U, "chord_voicing must be 392 B");
static_assert(sizeof(dhadak_expected_slot_t) == 416U, "expected_slot must be 416 B");
static_assert(sizeof(dhadak_strum_bar_request_t) == 13848U, "request must be 13848 B");
static_assert(sizeof(dhadak_timing_drift_t) == 32U, "timing_drift must be 32 B");
static_assert(sizeof(dhadak_stroke_event_t) == 168U, "stroke_event must be 168 B");
static_assert(sizeof(dhadak_telemetry_frame_t) == 11040U, "telemetry_frame must be 11040 B");

static_assert(static_cast<int32_t>(DHADAK_STROKE_ART_CLEAN) == static_cast<int32_t>(DHADAK_ARTICULATION_CLEAN));
static_assert(static_cast<int32_t>(DHADAK_STROKE_ART_BUZZ) == static_cast<int32_t>(DHADAK_ARTICULATION_BUZZ));
static_assert(static_cast<int32_t>(DHADAK_STROKE_ART_DEAD) == static_cast<int32_t>(DHADAK_ARTICULATION_DEAD));
static_assert(static_cast<int32_t>(DHADAK_STROKE_ART_ABSTAIN) == static_cast<int32_t>(DHADAK_ARTICULATION_ABSTAIN));

inline constexpr size_t kMaxSamplesPerBar = static_cast<size_t>(DHADAK_NATIVE_SAMPLE_RATE_HZ) * 60U;

template <size_t N>
void copy_cstr_zero_tail(char (&dst)[N], const char* src) noexcept {
    size_t i = 0U;
    while (i + 1U < N && src[i] != '\0') {
        dst[i] = src[i];
        ++i;
    }
    while (i < N) {
        dst[i] = '\0';
        ++i;
    }
}

bool is_valid_meter_den(uint32_t den) noexcept {
    return den == 1U || den == 2U || den == 4U || den == 8U || den == 16U || den == 32U;
}

bool validate_chord(
    const dhadak_chord_voicing_t& chord,
    const dhadak_instrument_profile_t& profile
) noexcept {
    if (chord.pitch_class_mask == 0U || chord.pitch_class_mask > 0x0FFFU) {
        return false;
    }
    if (chord.voicing_count > DHADAK_MAX_VOICINGS) {
        return false;
    }
    for (uint32_t v = 0U; v < chord.voicing_count; ++v) {
        for (uint32_t s = 0U; s < profile.string_count; ++s) {
            const int32_t fret = chord.frets[v][s];
            if (fret < -1 || fret > profile.fret_range_max) {
                return false;
            }
            // Subtraction prevents signed int32 overflow when fret_range_max is near INT32_MAX.
            if (fret >= 0 && fret > DHADAK_MAX_MIDI_PITCH - (profile.midi_tuning[s] + profile.capo_fret)) {
                return false;
            }
        }
    }
    return true;
}

bool validate_gesture_direction_pair(int32_t gesture, int32_t expected_dir) noexcept {
    switch (gesture) {
        case DHADAK_GESTURE_STRUM:
            return expected_dir == DHADAK_STROKE_DOWN || expected_dir == DHADAK_STROKE_UP;
        case DHADAK_GESTURE_CHUCK:
            return expected_dir == DHADAK_STROKE_CHUCK;
        case DHADAK_GESTURE_PALM_MUTE:
            return expected_dir == DHADAK_STROKE_PALM_MUTE;
        default:
            return false;
    }
}

bool validate_request(
    const dhadak_strum_bar_request_t& req,
    const dhadak_instrument_profile_t& profile,
    double buffer_dur_ms,
    std::vector<double>& out_expected_grid_ms
) {
    size_t id_len = 0U;
    if (!dhadak::bounded_cstr_len(req.exercise_id, DHADAK_MAX_EXERCISE_ID_LEN - 1U, id_len) ||
        id_len == 0U) {
        return false;
    }
    for (size_t i = 0U; i < id_len; ++i) {
        if (!dhadak::is_profile_id_char(req.exercise_id[i])) {
            return false;
        }
    }
    if (req.meter_num < 1U || req.meter_num > 32U || !is_valid_meter_den(req.meter_den)) {
        return false;
    }
    if (!dsp::is_valid_hop_ms(req.hop_ms)) {
        return false;
    }
    if (!std::isfinite(req.target_bpm) || req.target_bpm < DHADAK_MIN_TARGET_BPM ||
        req.target_bpm > DHADAK_MAX_TARGET_BPM) {
        return false;
    }
    if (!std::isfinite(req.swing_ratio) || req.swing_ratio < DHADAK_SWING_RATIO_MIN ||
        req.swing_ratio > DHADAK_SWING_RATIO_MAX) {
        return false;
    }
    if (!std::isfinite(req.bar_start_ms) || req.bar_start_ms < 0.0 ||
        req.bar_start_ms > buffer_dur_ms) {
        return false;
    }
    if (!std::isfinite(req.bar_duration_ms) || req.bar_duration_ms <= 0.0 ||
        req.bar_duration_ms > DHADAK_MAX_BAR_DURATION_MS) {
        return false;
    }
    if (!std::isfinite(req.loopback_offset_ms) || req.loopback_offset_ms < 0.0 ||
        req.loopback_offset_ms > DHADAK_MAX_LOOPBACK_OFFSET_MS ||
        req.loopback_offset_ms >= buffer_dur_ms ||
        req.bar_start_ms + req.loopback_offset_ms >= buffer_dur_ms) {
        return false;
    }
    if (!std::isfinite(req.tuning_offset_cents_max) || req.tuning_offset_cents_max < 0.0 ||
        req.tuning_offset_cents_max > DHADAK_MAX_TUNING_OFFSET_CENTS) {
        return false;
    }
    if (req.loopback_source < DHADAK_LOOPBACK_CHIRP_SAFE_DB ||
        req.loopback_source > DHADAK_LOOPBACK_OS_LATENCY_FALLBACK) {
        return false;
    }
    if (req.has_prev_chord != 0 && req.has_prev_chord != 1) {
        return false;
    }
    if (req.has_prev_chord == 1 && !validate_chord(req.prev_chord, profile)) {
        return false;
    }
    if (req.expected_slot_count < 1U || req.expected_slot_count > DHADAK_MAX_EXPECTED_SLOTS) {
        return false;
    }

    const double bar_end_ms = req.bar_start_ms + req.bar_duration_ms;
    out_expected_grid_ms.resize(req.expected_slot_count);
    double prev_beat = -1.0;
    for (uint32_t i = 0U; i < req.expected_slot_count; ++i) {
        const auto& slot = req.expected_slots[i];
        if (!std::isfinite(slot.beat_position) || slot.beat_position < 0.0 ||
            slot.beat_position <= prev_beat) {
            return false;
        }
        prev_beat = slot.beat_position;
        if (slot.subdivision < DHADAK_SUBDIV_QUARTER || slot.subdivision > DHADAK_SUBDIV_TRIPLET) {
            return false;
        }
        if (slot.accent < DHADAK_ACCENT_STRONG || slot.accent > DHADAK_ACCENT_GHOST) {
            return false;
        }
        if (!validate_gesture_direction_pair(slot.gesture, slot.expected_direction)) {
            return false;
        }
        if (!validate_chord(slot.chord, profile)) {
            return false;
        }
        const double t_grid = slot_expected_time_ms(
            req.bar_start_ms, req.target_bpm, req.swing_ratio, slot.beat_position, slot.subdivision
        );
        if (!std::isfinite(t_grid) || t_grid < 0.0 || t_grid >= bar_end_ms) {
            return false;
        }
        out_expected_grid_ms[i] = t_grid;
    }
    return true;
}

void fill_frame_header(
    dhadak_telemetry_frame_t& out,
    const dhadak_instrument_profile_t& profile,
    const dhadak_strum_bar_request_t& req,
    const dhadak_bar_health_t& bar_health
) noexcept {
    copy_cstr_zero_tail(out.schema_version, DHADAK_TELEMETRY_SCHEMA_VERSION);
    copy_cstr_zero_tail(out.instrument_profile_id, profile.profile_id);
    copy_cstr_zero_tail(out.exercise_id, req.exercise_id);
    char meter_buf[DHADAK_MAX_METER_LEN]{};
    std::snprintf(meter_buf, sizeof(meter_buf), "%u/%u", req.meter_num, req.meter_den);
    copy_cstr_zero_tail(out.meter, meter_buf);
    out.bar_index = req.bar_index;
    out.capo_fret = profile.capo_fret;
    out.target_bpm = req.target_bpm;
    out.swing_ratio = req.swing_ratio;
    out.loopback_offset_ms = req.loopback_offset_ms;
    out.loopback_source = req.loopback_source;
    out.clipping_flag = bar_health.clipping_flag;
    out.snr_db = bar_health.snr_db;
    out.rt60_proxy_ms = bar_health.rt60_proxy_ms;
    out.tuning_offset_cents_max = req.tuning_offset_cents_max;
    out.abstain_reason = bar_health.abstain_reason;
    out.has_wrist_vision_summary = 0;
}

int32_t resolve_slot_abstain(const dhadak_slot_health_t& sh, bool is_missed) noexcept {
    if (sh.hop_count == 0U) {
        return DHADAK_SLOT_ABSTAIN_LOW_CONFIDENCE;
    }
    if (!is_missed) {
        return sh.slot_abstain_reason;
    }
    // Preserve speech/transient noise abstentions, but treat quiet missed slots as genuine
    // non-abstained misses rather than LOW_CONFIDENCE.
    if (sh.slot_abstain_reason == DHADAK_SLOT_ABSTAIN_SPEECH_BLEED ||
        sh.slot_abstain_reason == DHADAK_SLOT_ABSTAIN_TRANSIENT_NOISE) {
        return sh.slot_abstain_reason;
    }
    if (sh.rms_dbfs < dsp::kMinActiveRmsDbfs ||
        sh.slot_abstain_reason == DHADAK_SLOT_ABSTAIN_NONE) {
        return DHADAK_SLOT_ABSTAIN_NONE;
    }
    return DHADAK_SLOT_ABSTAIN_LOW_CONFIDENCE;
}

double compute_frame_confidence(
    const dhadak_bar_health_t& bar_health,
    const std::vector<double>& slot_confs,
    size_t abstained_expected_count,
    uint32_t expected_slot_count
) noexcept {
    double slot_mean = 0.5 * bar_health.confidence;
    if (!slot_confs.empty()) {
        double sum = 0.0;
        for (const double c : slot_confs) {
            sum += c;
        }
        slot_mean = sum / static_cast<double>(slot_confs.size());
    }
    const double abstain_penalty =
        1.0 - (static_cast<double>(abstained_expected_count) /
               static_cast<double>(expected_slot_count));
    return std::clamp((0.55 * bar_health.confidence + 0.45 * slot_mean) * abstain_penalty, 0.0, 1.0);
}

}  // namespace

dhadak_status_t score_bar(
    const float* samples,
    size_t count,
    uint32_t sample_rate_hz,
    const dhadak_instrument_profile_t* profile,
    const dhadak_strum_bar_request_t* request,
    dhadak_telemetry_frame_t* out_frame
) {
    if (out_frame == nullptr) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    *out_frame = dhadak_telemetry_frame_t{};
    if (profile == nullptr || request == nullptr) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    const dhadak_status_t prof_status = dhadak::validate_instrument_profile(profile);
    if (prof_status != DHADAK_STATUS_OK) {
        return prof_status;
    }
    const dhadak_status_t buf_status =
        dsp::validate_audio_buffer(samples, count, sample_rate_hz, DHADAK_DSP_WINDOW_SIZE);
    if (buf_status != DHADAK_STATUS_OK) {
        return buf_status;
    }
    if (count > kMaxSamplesPerBar) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    const double buffer_dur_ms = static_cast<double>(count) * 1000.0 / dsp::kSampleRateHz;
    std::vector<double> expected_grid_ms;
    if (!validate_request(*request, *profile, buffer_dur_ms, expected_grid_ms)) {
        return DHADAK_STATUS_INVALID_ARG;
    }

    // Short-circuit SILENT/CLIPPING from a single scalar pass to avoid wasted FFT work.
    double full_rms = 0.0;
    dsp::BarSliceStats stats{};
    dsp::compute_slice_stats(
        samples, 0U, count, full_rms, stats.rms_dbfs, stats.peak_abs, stats.clipped
    );
    const dhadak_abstain_reason_t slice_abstain = dsp::classify_bar_slice_abstain(stats);
    if (slice_abstain != DHADAK_ABSTAIN_NONE) {
        dhadak_bar_health_t bar_health{};
        bar_health.abstain_reason = slice_abstain;
        bar_health.clipping_flag = stats.clipped ? 1 : 0;
        bar_health.rms_dbfs = stats.rms_dbfs;
        bar_health.peak_abs = stats.peak_abs;
        bar_health.tuning_offset_cents_max = request->tuning_offset_cents_max;
        fill_frame_header(*out_frame, *profile, *request, bar_health);
        out_frame->timing_drift.label = DHADAK_DRIFT_ON_TIME;
        return DHADAK_STATUS_OK;
    }

    std::vector<dhadak_hop_features_t> hops;
    std::vector<dsp::InternalHopAux> aux;
    const dhadak_status_t feat_status = dsp::extract_hop_features_internal(
        samples, count, sample_rate_hz, request->hop_ms, hops, &aux
    );
    if (feat_status != DHADAK_STATUS_OK) {
        return feat_status;
    }
    dhadak_bar_health_t bar_health{};
    const dhadak_status_t health_status = dsp::evaluate_bar_health_from_features(
        stats, hops, aux, request->tuning_offset_cents_max, &bar_health
    );
    if (health_status != DHADAK_STATUS_OK) {
        return health_status;
    }
    fill_frame_header(*out_frame, *profile, *request, bar_health);
    if (bar_health.abstain_reason != DHADAK_ABSTAIN_NONE) {
        out_frame->timing_drift.label = DHADAK_DRIFT_ON_TIME;
        return DHADAK_STATUS_OK;
    }

    const double gap_ms = min_inter_slot_ms(expected_grid_ms);
    const std::vector<DetectedOnset> onsets = detect_bar_onsets_ms(
        samples, count, hops, request->hop_ms, gap_ms, request->expected_slot_count
    );
    const std::vector<AlignedEvent> aligned =
        align_onsets_to_slots(expected_grid_ms, onsets, request->loopback_offset_ms);

    const size_t n_events = std::min(aligned.size(), static_cast<size_t>(DHADAK_MAX_STROKE_EVENTS));
    std::vector<int32_t> expected_slot_abstained(request->expected_slot_count, DHADAK_SLOT_ABSTAIN_NONE);
    std::vector<double> active_rms_for_median;
    std::vector<double> event_rms_dbfs(n_events, -120.0);
    std::vector<uint32_t> event_hop_count(n_events, 0U);
    std::vector<double> slot_confs;
    size_t abstained_expected_count = 0U;
    bool all_strong = true;
    for (uint32_t s = 0U; s < request->expected_slot_count; ++s) {
        if (request->expected_slots[s].accent != DHADAK_ACCENT_STRONG) {
            all_strong = false;
            break;
        }
    }

    DirectionPriorState prior{};
    const double bar_end_grid_ms = request->bar_start_ms + request->bar_duration_ms;

    for (size_t idx = 0U; idx < n_events; ++idx) {
        const AlignedEvent& ev = aligned[idx];
        const dhadak_expected_slot_t& slot = request->expected_slots[ev.slot];
        dhadak_stroke_event_t& out_ev = out_frame->stroke_events[idx];
        out_ev.slot = ev.slot;
        out_ev.is_extra = ev.is_extra;
        out_ev.expected = (ev.is_extra != 0) ? DHADAK_STROKE_NONE : slot.expected_direction;
        out_ev.onset_grid_ms = ev.onset_grid_ms;
        out_ev.onset_err_ms = ev.onset_err_ms;

        double raw_win_start = 0.0;
        double raw_win_end = 0.0;
        if (ev.is_extra != 0) {
            raw_win_start = std::max(0.0, ev.onset_raw_ms - 10.0);
            raw_win_end = std::min(buffer_dur_ms, ev.onset_raw_ms + 120.0);
        } else {
            const double slot_end_grid =
                (ev.slot + 1U < request->expected_slot_count)
                    ? expected_grid_ms[ev.slot + 1U]
                    : bar_end_grid_ms;
            raw_win_start = std::clamp(
                expected_grid_ms[ev.slot] + request->loopback_offset_ms, 0.0, buffer_dur_ms
            );
            raw_win_end =
                std::clamp(slot_end_grid + request->loopback_offset_ms, 0.0, buffer_dur_ms);
        }

        dhadak_slot_health_t sh{};
        if (raw_win_end <= raw_win_start) {
            sh.slot_abstain_reason = DHADAK_SLOT_ABSTAIN_LOW_CONFIDENCE;
            sh.hop_count = 0U;
            sh.rms_dbfs = 0.0;
        } else {
            // raw_win_start/end are finite, non-negative, and strictly ordered above.
            (void)dsp::evaluate_slot_health_from_features(hops, aux, raw_win_start, raw_win_end, &sh);
        }
        event_hop_count[idx] = sh.hop_count;
        event_rms_dbfs[idx] = sh.rms_dbfs;

        double eff_end_raw_ms = raw_win_end;
        double chuck_scan_end_ms = raw_win_end;
        if (ev.is_extra == 0 && ev.is_missed == 0) {
            if (ev.onset_index + 1U < onsets.size()) {
                eff_end_raw_ms = std::min(eff_end_raw_ms, onsets[ev.onset_index + 1U].raw_ms - 10.0);
            }
            // Cap secondary-burst scanning before the next matched expected beat so a slightly
            // rushed next strum is not misclassified as a mid-slot knock inside a chuck slot.
            // Extra (unmatched) knocks are skipped here so they remain detectable as noise.
            for (size_t next = idx + 1U; next < aligned.size(); ++next) {
                const AlignedEvent& nxt = aligned[next];
                if (nxt.is_extra == 0 && nxt.is_missed == 0 && nxt.slot > ev.slot) {
                    chuck_scan_end_ms = std::min(chuck_scan_end_ms, nxt.onset_raw_ms - 10.0);
                    break;
                }
            }
        }
        eff_end_raw_ms = std::max(eff_end_raw_ms, ev.onset_raw_ms);
        chuck_scan_end_ms = std::max(chuck_scan_end_ms, ev.onset_raw_ms);

        int32_t final_abstain = resolve_slot_abstain(sh, ev.is_missed != 0);

        if (ev.is_missed != 0) {
            out_ev.detected = DHADAK_STROKE_MISSED;
            out_ev.dir_conf = 0.0;
            out_ev.slot_abstain_reason = final_abstain;
            out_ev.articulation =
                (final_abstain == DHADAK_SLOT_ABSTAIN_NONE)
                    ? DHADAK_STROKE_ART_MISSED
                    : DHADAK_STROKE_ART_ABSTAIN;
            expected_slot_abstained[ev.slot] = final_abstain;
            if (final_abstain != DHADAK_SLOT_ABSTAIN_NONE) {
                ++abstained_expected_count;
            }
            if (ev.is_extra == 0) {
                reset_direction_prior(prior);
            }
            continue;
        }

        const bool pre_abstained = (final_abstain != DHADAK_SLOT_ABSTAIN_NONE);
        const ChordEvalResult chord_res = evaluate_slot_chord(
            samples,
            count,
            *profile,
            slot.chord,
            ev.onset_raw_ms,
            raw_win_start,
            raw_win_end,
            eff_end_raw_ms,
            hops,
            (ev.is_extra != 0) || pre_abstained || slot.gesture != DHADAK_GESTURE_STRUM
        );

        const ArticulationEvalResult art_res = evaluate_slot_articulation(
            samples,
            count,
            *profile,
            slot,
            sh,
            hops,
            aux,
            chord_res.best_voicing_index,
            ev.onset_raw_ms,
            ev.onset_err_ms,
            eff_end_raw_ms,
            chuck_scan_end_ms,
            false,
            ev.is_extra != 0
        );
        if (art_res.cleared_transient_noise != 0) {
            final_abstain = DHADAK_SLOT_ABSTAIN_NONE;
        }
        const bool slot_abstained = (final_abstain != DHADAK_SLOT_ABSTAIN_NONE);
        out_ev.slot_abstain_reason = final_abstain;
        out_ev.articulation = art_res.articulation;

        if (art_res.detected_override != DHADAK_STROKE_NONE) {
            out_ev.detected = art_res.detected_override;
            out_ev.dir_conf = art_res.dir_conf_override;
            if (ev.is_extra == 0) {
                reset_direction_prior(prior);
            }
        } else {
            const DirectionResult dir_res = detect_stroke_direction(
                samples,
                count,
                *profile,
                chord_res.min_active_f0_hz,
                chord_res.max_active_f0_hz,
                ev.onset_raw_ms,
                eff_end_raw_ms,
                slot_abstained,
                ev.is_extra != 0,
                slot.beat_position,
                prior
            );
            out_ev.detected = dir_res.detected;
            out_ev.dir_conf = dir_res.dir_conf;
        }

        if (ev.is_extra == 0 && !slot_abstained) {
            out_ev.strings_missing_count = chord_res.strings_missing_count;
            for (uint32_t k = 0U; k < chord_res.strings_missing_count; ++k) {
                out_ev.strings_missing[k] = chord_res.strings_missing[k];
            }
            out_ev.extra_open_strings_count = chord_res.extra_open_strings_count;
            for (uint32_t k = 0U; k < chord_res.extra_open_strings_count; ++k) {
                out_ev.extra_open_strings[k] = chord_res.extra_open_strings[k];
            }
        }

        if (ev.is_extra == 0) {
            expected_slot_abstained[ev.slot] = final_abstain;
            if (slot_abstained) {
                ++abstained_expected_count;
            } else {
                if (sh.hop_count > 0U && sh.rms_dbfs >= dsp::kMinActiveRmsDbfs) {
                    active_rms_for_median.push_back(sh.rms_dbfs);
                }
                const double s_conf =
                    (profile->is_reentrant == 0 && slot.gesture == DHADAK_GESTURE_STRUM)
                        ? (0.45 * sh.confidence + 0.30 * chord_res.chroma_cos_sim +
                           0.25 * out_ev.dir_conf)
                        : (0.60 * sh.confidence + 0.40 * chord_res.chroma_cos_sim);
                slot_confs.push_back(s_conf);
            }
        }
    }

    const double bar_med_rms = compute_bar_median_active_rms_dbfs(active_rms_for_median);
    for (size_t idx = 0U; idx < n_events; ++idx) {
        const AlignedEvent& ev = aligned[idx];
        dhadak_stroke_event_t& out_ev = out_frame->stroke_events[idx];
        if (event_hop_count[idx] == 0U ||
            (ev.is_missed != 0 && event_rms_dbfs[idx] < dsp::kMinActiveRmsDbfs)) {
            out_ev.rms_rel_db = -60.0;
        } else {
            out_ev.rms_rel_db = std::clamp(event_rms_dbfs[idx] - bar_med_rms, -60.0, 24.0);
        }
        const bool accent_eligible =
            ev.is_extra == 0 && ev.is_missed == 0 &&
            out_ev.slot_abstain_reason == DHADAK_SLOT_ABSTAIN_NONE;
        out_ev.accent_ok = evaluate_accent_ok(
            request->expected_slots[ev.slot].accent, out_ev.rms_rel_db, all_strong, accent_eligible
        );
    }

    out_frame->stroke_event_count = static_cast<uint32_t>(n_events);
    out_frame->timing_drift =
        compute_timing_drift(aligned, request->expected_slots, expected_slot_abstained);

    double switch_delay_ms = 0.0;
    if (compute_chord_switch_delay_ms(
            *request, profile->string_count, aligned, expected_slot_abstained, switch_delay_ms
        )) {
        out_frame->has_chord_switch_delay = 1;
        out_frame->chord_switch_delay_ms = switch_delay_ms;
    }

    out_frame->confidence = compute_frame_confidence(
        bar_health, slot_confs, abstained_expected_count, request->expected_slot_count
    );
    return DHADAK_STATUS_OK;
}

const char* loopback_source_name(int32_t source) noexcept {
    switch (source) {
        case DHADAK_LOOPBACK_CHIRP_SAFE_DB:
            return "chirp_safe_db";
        case DHADAK_LOOPBACK_DRIVER_REPORTED_USB_DI:
            return "driver_reported_usb_di";
        case DHADAK_LOOPBACK_OS_LATENCY_FALLBACK:
            return "os_latency_fallback";
        default:
            return nullptr;
    }
}

const char* abstain_reason_name(int32_t reason) noexcept {
    switch (reason) {
        case DHADAK_ABSTAIN_NONE:
            return "NONE";
        case DHADAK_ABSTAIN_SILENT:
            return "SILENT";
        case DHADAK_ABSTAIN_CLIPPING:
            return "CLIPPING";
        case DHADAK_ABSTAIN_LOW_SNR:
            return "LOW_SNR";
        case DHADAK_ABSTAIN_HIGH_REVERB:
            return "HIGH_REVERB";
        case DHADAK_ABSTAIN_DETUNED:
            return "DETUNED";
        case DHADAK_ABSTAIN_WRONG_INSTRUMENT:
            return "WRONG_INSTRUMENT";
        case DHADAK_ABSTAIN_AMP_COMPRESSED:
            return "AMP_COMPRESSED";
        case DHADAK_ABSTAIN_BT_HFP_DEGRADED:
            return "BT_HFP_DEGRADED";
        case DHADAK_ABSTAIN_LOW_CONFIDENCE:
            return "LOW_CONFIDENCE";
        default:
            return nullptr;
    }
}

const char* slot_abstain_reason_name(int32_t reason) noexcept {
    switch (reason) {
        case DHADAK_SLOT_ABSTAIN_NONE:
            return "NONE";
        case DHADAK_SLOT_ABSTAIN_SPEECH_BLEED:
            return "SPEECH_BLEED";
        case DHADAK_SLOT_ABSTAIN_TRANSIENT_NOISE:
            return "TRANSIENT_NOISE";
        case DHADAK_SLOT_ABSTAIN_LOW_CONFIDENCE:
            return "SLOT_LOW_CONFIDENCE";
        default:
            return nullptr;
    }
}

const char* timing_drift_label_name(int32_t label) noexcept {
    switch (label) {
        case DHADAK_DRIFT_ON_TIME:
            return "on_time";
        case DHADAK_DRIFT_SLIGHT_RUSH:
            return "slight_rush";
        case DHADAK_DRIFT_RUSHING:
            return "rushing";
        case DHADAK_DRIFT_SLIGHT_DRAG:
            return "slight_drag";
        case DHADAK_DRIFT_DRAGGING:
            return "dragging";
        case DHADAK_DRIFT_UNEVEN_GROOVE:
            return "uneven_groove";
        default:
            return nullptr;
    }
}

const char* stroke_label_name(int32_t label) noexcept {
    switch (label) {
        case DHADAK_STROKE_NONE:
            return "none";
        case DHADAK_STROKE_DOWN:
            return "D";
        case DHADAK_STROKE_UP:
            return "U";
        case DHADAK_STROKE_DIRECTION_UNKNOWN:
            return "direction_unknown";
        case DHADAK_STROKE_MISSED:
            return "missed";
        case DHADAK_STROKE_CHUCK:
            return "chuck";
        case DHADAK_STROKE_PALM_MUTE:
            return "palm_mute";
        default:
            return nullptr;
    }
}

const char* stroke_articulation_name(int32_t articulation) noexcept {
    switch (articulation) {
        case DHADAK_STROKE_ART_CLEAN:
            return "clean";
        case DHADAK_STROKE_ART_BUZZ:
            return "buzz";
        case DHADAK_STROKE_ART_DEAD:
            return "dead";
        case DHADAK_STROKE_ART_ABSTAIN:
            return "abstain";
        case DHADAK_STROKE_ART_CHUCK:
            return "chuck";
        case DHADAK_STROKE_ART_PALM_MUTE:
            return "palm_mute";
        case DHADAK_STROKE_ART_MISSED:
            return "missed";
        default:
            return nullptr;
    }
}

}  // namespace dhadak::strum
