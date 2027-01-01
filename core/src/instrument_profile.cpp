#include "instrument_profile.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace dhadak {
namespace {

static_assert(
    sizeof(dhadak_instrument_profile_t) == 344U,
    "dhadak_instrument_profile_t layout must remain 344 bytes exact"
);

template <size_t N>
constexpr void copy_cstr(char (&dst)[N], const char* src) noexcept {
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

constexpr dhadak_instrument_profile_t make_seed_profile(
    const char* profile_id,
    dhadak_instrument_family_t family,
    uint32_t string_count,
    const std::array<int32_t, DHADAK_MAX_STRINGS>& midi_tuning,
    int32_t is_reentrant,
    uint32_t reentrant_count,
    const std::array<uint32_t, DHADAK_MAX_STRINGS>& reentrant_indices,
    double scale_length_mm,
    int32_t fret_range_min,
    int32_t fret_range_max,
    dhadak_string_material_t material,
    const std::array<double, DHADAK_MAX_STRINGS>& decay_tau_ms,
    double harmonic_rolloff_db_oct,
    double attack_low_hz,
    double attack_high_hz
) noexcept {
    dhadak_instrument_profile_t p{};
    copy_cstr(p.schema_version, DHADAK_INSTRUMENT_SCHEMA_VERSION);
    copy_cstr(p.profile_id, profile_id);
    p.family = static_cast<int32_t>(family);
    p.string_count = string_count;
    for (size_t i = 0U; i < DHADAK_MAX_STRINGS; ++i) {
        p.midi_tuning[i] = midi_tuning[i];
        p.reentrant_string_indices[i] = reentrant_indices[i];
        p.decay_tau_ms[i] = decay_tau_ms[i];
    }
    p.is_reentrant = is_reentrant;
    p.reentrant_count = reentrant_count;
    p.scale_length_mm = scale_length_mm;
    p.fret_range_min = fret_range_min;
    p.fret_range_max = fret_range_max;
    p.capo_fret = 0;
    p.handedness = static_cast<int32_t>(DHADAK_HANDEDNESS_RIGHT);
    p.string_material = static_cast<int32_t>(material);
    p.input_path = static_cast<int32_t>(DHADAK_INPUT_PATH_BUILTIN_MIC);
    p.harmonic_rolloff_db_oct = harmonic_rolloff_db_oct;
    p.attack_transient_low_hz = attack_low_hz;
    p.attack_transient_high_hz = attack_high_hz;
    return p;
}

constexpr std::array<dhadak_instrument_profile_t, 5U> kSeedProfiles = {{
    make_seed_profile(
        "guitar_steel_standard",
        DHADAK_INSTRUMENT_GUITAR,
        6U,
        {{40, 45, 50, 55, 59, 64, 0, 0, 0, 0, 0, 0}},
        0,
        0U,
        {{0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U}},
        648.0,
        0,
        20,
        DHADAK_STRING_MATERIAL_STEEL,
        {{1800.0, 1550.0, 1300.0, 1050.0, 850.0, 680.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}},
        -6.0,
        2500.0,
        12000.0
    ),
    make_seed_profile(
        "guitar_classical_nylon",
        DHADAK_INSTRUMENT_GUITAR,
        6U,
        {{40, 45, 50, 55, 59, 64, 0, 0, 0, 0, 0, 0}},
        0,
        0U,
        {{0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U}},
        650.0,
        0,
        19,
        DHADAK_STRING_MATERIAL_NYLON,
        {{1200.0, 1050.0, 900.0, 720.0, 560.0, 420.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}},
        -10.5,
        2000.0,
        9500.0
    ),
    make_seed_profile(
        "guitar_drop_d",
        DHADAK_INSTRUMENT_GUITAR,
        6U,
        {{38, 45, 50, 55, 59, 64, 0, 0, 0, 0, 0, 0}},
        0,
        0U,
        {{0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U}},
        648.0,
        0,
        20,
        DHADAK_STRING_MATERIAL_STEEL,
        {{1900.0, 1550.0, 1300.0, 1050.0, 850.0, 680.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}},
        -6.0,
        2500.0,
        12000.0
    ),
    make_seed_profile(
        "uke_concert_high_g_reentrant",
        DHADAK_INSTRUMENT_UKULELE,
        4U,
        {{67, 60, 64, 69, 0, 0, 0, 0, 0, 0, 0, 0}},
        1,
        1U,
        {{0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U}},
        380.0,
        0,
        15,
        DHADAK_STRING_MATERIAL_FLUOROCARBON,
        {{280.0, 360.0, 310.0, 260.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}},
        -9.5,
        2500.0,
        11000.0
    ),
    make_seed_profile(
        "uke_concert_low_g",
        DHADAK_INSTRUMENT_UKULELE,
        4U,
        {{55, 60, 64, 69, 0, 0, 0, 0, 0, 0, 0, 0}},
        0,
        0U,
        {{0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U}},
        380.0,
        0,
        15,
        DHADAK_STRING_MATERIAL_WOUND_NYLON,
        {{460.0, 360.0, 310.0, 260.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}},
        -8.5,
        2500.0,
        11000.0
    ),
}};

// Precondition: s is non-null. Checks [0, max_content_len] inclusive so caller buffers must hold max_content_len + 1 bytes.
bool bounded_cstr_len(const char* s, size_t max_content_len, size_t& out_len) noexcept {
    for (size_t i = 0U; i <= max_content_len; ++i) {
        if (s[i] == '\0') {
            out_len = i;
            return true;
        }
    }
    return false;
}

bool is_profile_id_char(char ch) noexcept {
    const auto uc = static_cast<unsigned char>(ch);
    const bool is_alpha = (uc >= 'A' && uc <= 'Z') || (uc >= 'a' && uc <= 'z');
    const bool is_digit = uc >= '0' && uc <= '9';
    return is_alpha || is_digit || uc == '_' || uc == '.' || uc == '-';
}

bool in_enum_range(int32_t raw, int32_t lo, int32_t hi) noexcept {
    return raw >= lo && raw <= hi;
}

bool validate_strings_and_reentrant(const dhadak_instrument_profile_t& p) noexcept {
    if (p.string_count < 1U || p.string_count > DHADAK_MAX_STRINGS) {
        return false;
    }
    if (p.is_reentrant != 0 && p.is_reentrant != 1) {
        return false;
    }
    if (p.is_reentrant == 0) {
        return p.reentrant_count == 0U;
    }
    if (p.reentrant_count < 1U || p.reentrant_count > p.string_count) {
        return false;
    }
    std::array<bool, DHADAK_MAX_STRINGS> seen{};
    for (uint32_t i = 0U; i < p.reentrant_count; ++i) {
        const uint32_t idx = p.reentrant_string_indices[i];
        if (idx >= p.string_count || seen[idx]) {
            return false;
        }
        seen[idx] = true;
    }
    return true;
}

bool validate_tunings_and_acoustics(const dhadak_instrument_profile_t& p) noexcept {
    if (!std::isfinite(p.scale_length_mm) || p.scale_length_mm <= 0.0) {
        return false;
    }
    if (p.fret_range_min < 0 || p.fret_range_max <= p.fret_range_min) {
        return false;
    }
    if (p.capo_fret < 0 || p.capo_fret > p.fret_range_max) {
        return false;
    }
    for (uint32_t i = 0U; i < p.string_count; ++i) {
        const int32_t midi = p.midi_tuning[i];
        if (midi < 0 || midi > DHADAK_MAX_MIDI_PITCH) {
            return false;
        }
        // Subtraction prevents signed int32 overflow when capo_fret is near INT32_MAX.
        if (p.capo_fret > DHADAK_MAX_MIDI_PITCH - midi) {
            return false;
        }
        const double tau_ms = p.decay_tau_ms[i];
        if (!std::isfinite(tau_ms) || tau_ms <= 0.0) {
            return false;
        }
    }
    if (!std::isfinite(p.harmonic_rolloff_db_oct) || p.harmonic_rolloff_db_oct > 0.0) {
        return false;
    }
    const double low_hz = p.attack_transient_low_hz;
    const double high_hz = p.attack_transient_high_hz;
    return std::isfinite(low_hz) && std::isfinite(high_hz) && low_hz > 0.0 && low_hz < high_hz &&
           high_hz <= DHADAK_MAX_ANALYSIS_FREQ_HZ;
}

}  // namespace

dhadak_status_t validate_instrument_profile(const dhadak_instrument_profile_t* profile) noexcept {
    if (profile == nullptr) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    size_t schema_len = 0U;
    if (!bounded_cstr_len(profile->schema_version, DHADAK_MAX_SCHEMA_VERSION_LEN - 1U, schema_len)) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    if (std::strncmp(
            profile->schema_version,
            DHADAK_INSTRUMENT_SCHEMA_VERSION,
            DHADAK_MAX_SCHEMA_VERSION_LEN
        ) != 0) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    size_t id_len = 0U;
    if (!bounded_cstr_len(profile->profile_id, DHADAK_MAX_PROFILE_ID_LEN - 1U, id_len) ||
        id_len == 0U) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    for (size_t i = 0U; i < id_len; ++i) {
        if (!is_profile_id_char(profile->profile_id[i])) {
            return DHADAK_STATUS_INVALID_ARG;
        }
    }
    if (!in_enum_range(
            profile->family,
            static_cast<int32_t>(DHADAK_INSTRUMENT_GUITAR),
            static_cast<int32_t>(DHADAK_INSTRUMENT_UKULELE)
        ) ||
        !in_enum_range(
            profile->handedness,
            static_cast<int32_t>(DHADAK_HANDEDNESS_RIGHT),
            static_cast<int32_t>(DHADAK_HANDEDNESS_LEFT)
        ) ||
        !in_enum_range(
            profile->string_material,
            static_cast<int32_t>(DHADAK_STRING_MATERIAL_STEEL),
            static_cast<int32_t>(DHADAK_STRING_MATERIAL_NICKEL_WOUND)
        ) ||
        !in_enum_range(
            profile->input_path,
            static_cast<int32_t>(DHADAK_INPUT_PATH_BUILTIN_MIC),
            static_cast<int32_t>(DHADAK_INPUT_PATH_UNPLUGGED_ELECTRIC)
        )) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    if (!validate_strings_and_reentrant(*profile) || !validate_tunings_and_acoustics(*profile)) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    return DHADAK_STATUS_OK;
}

dhadak_status_t get_seed_instrument_profile(
    const char* profile_id,
    dhadak_instrument_profile_t* out_profile
) noexcept {
    if (out_profile != nullptr) {
        *out_profile = dhadak_instrument_profile_t{};
    }
    if (profile_id == nullptr || out_profile == nullptr) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    size_t id_len = 0U;
    if (!bounded_cstr_len(profile_id, DHADAK_MAX_PROFILE_ID_LEN - 1U, id_len) || id_len == 0U) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    for (const auto& seed : kSeedProfiles) {
        if (std::strncmp(profile_id, seed.profile_id, DHADAK_MAX_PROFILE_ID_LEN) == 0) {
            *out_profile = seed;
            return DHADAK_STATUS_OK;
        }
    }
    return DHADAK_STATUS_INVALID_ARG;
}

size_t seed_instrument_profile_count() noexcept { return kSeedProfiles.size(); }

const char* seed_instrument_profile_id(size_t index) noexcept {
    if (index >= kSeedProfiles.size()) {
        return nullptr;
    }
    return kSeedProfiles[index].profile_id;
}

dhadak_status_t instrument_profile_with_overrides(
    const dhadak_instrument_profile_t* base_profile,
    int32_t capo_fret,
    int32_t handedness,
    dhadak_instrument_profile_t* out_profile
) noexcept {
    if (out_profile == nullptr) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    const dhadak_status_t base_status = validate_instrument_profile(base_profile);
    if (base_status != DHADAK_STATUS_OK) {
        *out_profile = dhadak_instrument_profile_t{};
        return base_status;
    }

    // Build into a fresh zero-initialized copy so aliasing (base == out) is safe; copy only active
    // slices so unused tail slots are scrubbed without reading potentially uninitialized tail bytes.
    dhadak_instrument_profile_t copy{};
    copy_cstr(copy.schema_version, base_profile->schema_version);
    copy_cstr(copy.profile_id, base_profile->profile_id);
    copy.family = base_profile->family;
    copy.string_count = base_profile->string_count;
    for (uint32_t i = 0U; i < base_profile->string_count; ++i) {
        copy.midi_tuning[i] = base_profile->midi_tuning[i];
        copy.decay_tau_ms[i] = base_profile->decay_tau_ms[i];
    }
    copy.is_reentrant = base_profile->is_reentrant;
    copy.reentrant_count = base_profile->reentrant_count;
    for (uint32_t i = 0U; i < base_profile->reentrant_count; ++i) {
        copy.reentrant_string_indices[i] = base_profile->reentrant_string_indices[i];
    }
    copy.scale_length_mm = base_profile->scale_length_mm;
    copy.fret_range_min = base_profile->fret_range_min;
    copy.fret_range_max = base_profile->fret_range_max;
    copy.capo_fret = capo_fret;
    copy.handedness = handedness;
    copy.string_material = base_profile->string_material;
    copy.input_path = base_profile->input_path;
    copy.harmonic_rolloff_db_oct = base_profile->harmonic_rolloff_db_oct;
    copy.attack_transient_low_hz = base_profile->attack_transient_low_hz;
    copy.attack_transient_high_hz = base_profile->attack_transient_high_hz;

    const dhadak_status_t copy_status = validate_instrument_profile(&copy);
    if (copy_status != DHADAK_STATUS_OK) {
        *out_profile = dhadak_instrument_profile_t{};
        return copy_status;
    }
    *out_profile = copy;
    return DHADAK_STATUS_OK;
}

double midi_to_freq_hz(int32_t midi_pitch) noexcept {
    return 440.0 * std::pow(2.0, static_cast<double>(midi_pitch - 69) / 12.0);
}

dhadak_status_t instrument_profile_target_pitch(
    const dhadak_instrument_profile_t* profile,
    uint32_t string_index,
    int32_t* out_sounding_midi,
    double* out_target_freq_hz
) noexcept {
    if (out_sounding_midi != nullptr) {
        *out_sounding_midi = 0;
    }
    if (out_target_freq_hz != nullptr) {
        *out_target_freq_hz = 0.0;
    }
    if (profile == nullptr || out_sounding_midi == nullptr || out_target_freq_hz == nullptr) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    const dhadak_status_t status = validate_instrument_profile(profile);
    if (status != DHADAK_STATUS_OK) {
        return status;
    }
    if (string_index >= profile->string_count) {
        return DHADAK_STATUS_INVALID_ARG;
    }
    const int32_t sounding_midi = profile->midi_tuning[string_index] + profile->capo_fret;
    *out_sounding_midi = sounding_midi;
    *out_target_freq_hz = midi_to_freq_hz(sounding_midi);
    return DHADAK_STATUS_OK;
}

}  // namespace dhadak
