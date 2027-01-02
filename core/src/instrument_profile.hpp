#ifndef DHADAK_INSTRUMENT_PROFILE_HPP
#define DHADAK_INSTRUMENT_PROFILE_HPP

#include <cstddef>
#include <cstdint>

#include "dhadak/tutorcore.h"

namespace dhadak {

dhadak_status_t validate_instrument_profile(const dhadak_instrument_profile_t* profile) noexcept;

dhadak_status_t get_seed_instrument_profile(
    const char* profile_id,
    dhadak_instrument_profile_t* out_profile
) noexcept;

size_t seed_instrument_profile_count() noexcept;

const char* seed_instrument_profile_id(size_t index) noexcept;

dhadak_status_t instrument_profile_with_overrides(
    const dhadak_instrument_profile_t* base_profile,
    int32_t capo_fret,
    int32_t handedness,
    dhadak_instrument_profile_t* out_profile
) noexcept;

// Precondition: s is non-null. Checks [0, max_content_len] inclusive, so caller buffers must hold max_content_len + 1 bytes.
bool bounded_cstr_len(const char* s, size_t max_content_len, size_t& out_len) noexcept;

bool is_profile_id_char(char ch) noexcept;

double midi_to_freq_hz(int32_t midi_pitch) noexcept;

dhadak_status_t instrument_profile_target_pitch(
    const dhadak_instrument_profile_t* profile,
    uint32_t string_index,
    int32_t* out_sounding_midi,
    double* out_target_freq_hz
) noexcept;

}  // namespace dhadak

#endif  // DHADAK_INSTRUMENT_PROFILE_HPP
