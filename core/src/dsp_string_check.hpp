#ifndef DHADAK_DSP_STRING_CHECK_HPP
#define DHADAK_DSP_STRING_CHECK_HPP

#include <cstddef>
#include <cstdint>

#include "dhadak/tutorcore.h"

namespace dhadak::dsp {

dhadak_status_t check_string(
    const float* samples,
    size_t count,
    uint32_t sample_rate_hz,
    const dhadak_instrument_profile_t* profile,
    int32_t target_string_index,
    dhadak_string_check_result_t* out_result
);

const char* articulation_message(int32_t articulation) noexcept;

}  // namespace dhadak::dsp

#endif  // DHADAK_DSP_STRING_CHECK_HPP
