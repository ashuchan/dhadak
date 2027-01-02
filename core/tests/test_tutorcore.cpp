#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <new>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <malloc.h>
#endif

#include "audio_capture_engine.hpp"
#include "dhadak/tutorcore.h"
#include "dsp_fft.hpp"
#include "instrument_profile.hpp"
#include "spsc_ring_buffer.hpp"
#include "tuner_engine.hpp"

namespace {

std::atomic<bool> g_track_allocs{false};
std::atomic<size_t> g_alloc_count{0U};

void* tracked_malloc(size_t size) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1U, std::memory_order_relaxed);
    }
    return std::malloc(size == 0U ? 1U : size);
}

void* tracked_aligned_alloc(size_t size, size_t alignment) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1U, std::memory_order_relaxed);
    }
    const size_t safe_size = size == 0U ? 1U : size;
    const size_t safe_align = (alignment < sizeof(void*)) ? sizeof(void*) : alignment;
#if defined(_WIN32)
    return _aligned_malloc(safe_size, safe_align);
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, safe_align, safe_size) != 0) {
        return nullptr;
    }
    return ptr;
#endif
}

void tracked_aligned_free(void* ptr) noexcept {
    if (ptr == nullptr) {
        return;
    }
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

}  // namespace

void* operator new(size_t size) {
    if (void* ptr = tracked_malloc(size)) {
        return ptr;
    }
    throw std::bad_alloc();
}
void* operator new[](size_t size) {
    if (void* ptr = tracked_malloc(size)) {
        return ptr;
    }
    throw std::bad_alloc();
}
void* operator new(size_t size, const std::nothrow_t&) noexcept { return tracked_malloc(size); }
void* operator new[](size_t size, const std::nothrow_t&) noexcept { return tracked_malloc(size); }
void* operator new(size_t size, std::align_val_t align) {
    if (void* ptr = tracked_aligned_alloc(size, static_cast<size_t>(align))) {
        return ptr;
    }
    throw std::bad_alloc();
}
void* operator new[](size_t size, std::align_val_t align) {
    if (void* ptr = tracked_aligned_alloc(size, static_cast<size_t>(align))) {
        return ptr;
    }
    throw std::bad_alloc();
}
void* operator new(size_t size, std::align_val_t align, const std::nothrow_t&) noexcept {
    return tracked_aligned_alloc(size, static_cast<size_t>(align));
}
void* operator new[](size_t size, std::align_val_t align, const std::nothrow_t&) noexcept {
    return tracked_aligned_alloc(size, static_cast<size_t>(align));
}

void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, size_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, const std::nothrow_t&) noexcept { std::free(ptr); }
void operator delete[](void* ptr, const std::nothrow_t&) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::align_val_t) noexcept { tracked_aligned_free(ptr); }
void operator delete[](void* ptr, std::align_val_t) noexcept { tracked_aligned_free(ptr); }
void operator delete(void* ptr, size_t, std::align_val_t) noexcept { tracked_aligned_free(ptr); }
void operator delete[](void* ptr, size_t, std::align_val_t) noexcept { tracked_aligned_free(ptr); }
void operator delete(void* ptr, std::align_val_t, const std::nothrow_t&) noexcept {
    tracked_aligned_free(ptr);
}
void operator delete[](void* ptr, std::align_val_t, const std::nothrow_t&) noexcept {
    tracked_aligned_free(ptr);
}

namespace {

int g_failures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::cerr << "FAIL [line " << line << "]: " << expr << '\n';
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void test_spsc_wrap_bounds_and_zero_init() {
    dhadak::SpscRingBuffer<dhadak::AudioSample> ring(8U);
    CHECK(ring.capacity() == 8U);
    CHECK(ring.size() == 0U);
    CHECK(ring.all_bytes_zero());

    dhadak::AudioSample batch[5]{};
    for (size_t i = 0; i < 5U; ++i) {
        batch[i] = {static_cast<float>(i + 1), static_cast<uint64_t>(i)};
    }
    CHECK(ring.push(batch, 5U));
    CHECK(ring.size() == 5U);
    CHECK(!ring.push(batch, 4U));  // Only 3 free slots remain.
    CHECK(ring.size() == 5U);

    dhadak::AudioSample out[8]{};
    CHECK(ring.pop(out, 3U) == 3U);
    CHECK(out[0].timestamp_frame == 0U && out[2].timestamp_frame == 2U);

    // Force wrap-around past slot 7.
    for (size_t i = 0; i < 6U; ++i) {
        batch[0] = {static_cast<float>(100 + i), static_cast<uint64_t>(5 + i)};
        CHECK(ring.push(batch, 1U));
    }
    CHECK(ring.size() == 8U);
    CHECK(!ring.push(batch, 1U));  // Full.

    const size_t popped = ring.pop(out, 8U);
    CHECK(popped == 8U);
    CHECK(ring.size() == 0U);
    CHECK(ring.pop(out, 4U) == 0U);
    for (size_t i = 0; i < 8U; ++i) {
        CHECK(out[i].timestamp_frame == static_cast<uint64_t>(3 + i));
    }

    ring.wipe();
    CHECK(ring.all_bytes_zero());
}

void test_zero_heap_allocations_on_push_pop() {
    dhadak::SpscRingBuffer<dhadak::AudioSample> ring(256U);
    dhadak::AudioSample in_buf[32]{};
    dhadak::AudioSample out_buf[32]{};
    for (size_t i = 0; i < 32U; ++i) {
        in_buf[i] = {0.25F, static_cast<uint64_t>(i)};
    }

    dhadak_capture_session_t* session = nullptr;
    CHECK(dhadak_session_create(
              DHADAK_NATIVE_SAMPLE_RATE_HZ, 256U, DHADAK_LOOPBACK_CHIRP_SAFE_DB, 1, &session
          ) == DHADAK_STATUS_OK);
    float mic[32]{};
    float out_mic[32]{};
    uint64_t first_ts = 0U;
    size_t popped = 0U;

    g_alloc_count.store(0U, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_seq_cst);
    for (uint64_t b = 0; b < 64U; ++b) {
        CHECK(ring.push(in_buf, 32U));
        CHECK(ring.pop(out_buf, 32U) == 32U);
        CHECK(dhadak_session_push_mic(session, mic, 32U, b * 32U) == DHADAK_STATUS_OK);
        CHECK(dhadak_session_pop_mic(session, out_mic, 32U, &first_ts, &popped) ==
              DHADAK_STATUS_OK);
        CHECK(dhadak_session_push_ref(session, mic, 32U, b * 32U) == DHADAK_STATUS_OK);
        CHECK(dhadak_session_pop_ref(session, out_mic, 32U, &first_ts, &popped) ==
              DHADAK_STATUS_OK);
    }
    g_track_allocs.store(false, std::memory_order_seq_cst);
    CHECK(g_alloc_count.load(std::memory_order_relaxed) == 0U);
    dhadak_session_destroy(session);
}

void test_concurrent_spsc_and_control_handshake() {
    dhadak_capture_session_t* session = nullptr;
    CHECK(dhadak_session_create(
              DHADAK_NATIVE_SAMPLE_RATE_HZ, 256U, DHADAK_LOOPBACK_DRIVER_REPORTED_USB_DI, 1, &session
          ) == DHADAK_STATUS_OK);

    constexpr size_t kTotalSamples = 200'000U;
    constexpr size_t kBlock = 32U;
    std::atomic<bool> producer_done{false};
    std::atomic<size_t> received{0U};
    std::atomic<bool> order_ok{true};

    std::thread producer([&]() {
        float buf[kBlock]{};
        for (size_t sent = 0; sent < kTotalSamples; sent += kBlock) {
            for (size_t i = 0; i < kBlock; ++i) {
                buf[i] = static_cast<float>((sent + i) % 1024U) * 0.001F;
            }
            while (dhadak_session_push_mic(session, buf, kBlock, sent) ==
                   DHADAK_STATUS_BUFFER_FULL) {
                std::this_thread::yield();
            }
        }
        producer_done.store(true, std::memory_order_release);
    });

    std::thread consumer([&]() {
        float buf[kBlock]{};
        uint64_t expected_ts = 0U;
        while (received.load(std::memory_order_relaxed) < kTotalSamples) {
            uint64_t first_ts = 0U;
            size_t popped = 0U;
            const dhadak_status_t st =
                dhadak_session_pop_mic(session, buf, kBlock, &first_ts, &popped);
            if (st == DHADAK_STATUS_BUFFER_EMPTY) {
                if (producer_done.load(std::memory_order_acquire) &&
                    dhadak_session_mic_size(session) == 0U) {
                    break;
                }
                std::this_thread::yield();
                continue;
            }
            if (st != DHADAK_STATUS_OK || first_ts != expected_ts) {
                order_ok.store(false, std::memory_order_relaxed);
                break;
            }
            for (size_t i = 0; i < popped; ++i) {
                const float expected_val = static_cast<float>((expected_ts + i) % 1024U) * 0.001F;
                if (buf[i] != expected_val) {
                    order_ok.store(false, std::memory_order_relaxed);
                    break;
                }
            }
            if (!order_ok.load(std::memory_order_relaxed)) {
                break;
            }
            expected_ts += popped;
            received.fetch_add(popped, std::memory_order_relaxed);
        }
    });

    producer.join();
    consumer.join();
    CHECK(order_ok.load());
    CHECK(received.load() == kTotalSamples);
    CHECK(dhadak_session_stop(session) == DHADAK_STATUS_OK);
    CHECK(dhadak_session_is_wiped(session) == 1);
    dhadak_session_destroy(session);

    // Concurrent stop()/revoke_permission()/is_wiped() stress against active push/pop threads.
    CHECK(dhadak_session_create(
              DHADAK_NATIVE_SAMPLE_RATE_HZ, 128U, DHADAK_LOOPBACK_CHIRP_SAFE_DB, 1, &session
          ) == DHADAK_STATUS_OK);
    std::atomic<bool> stop_stress{false};
    std::thread p2([&]() {
        float buf[8]{};
        uint64_t ts = 0U;
        while (!stop_stress.load(std::memory_order_relaxed)) {
            const auto st = dhadak_session_push_mic(session, buf, 8U, ts);
            if (st == DHADAK_STATUS_OK) {
                ts += 8U;
            } else if (st == DHADAK_STATUS_NOT_ACTIVE || st == DHADAK_STATUS_PERMISSION_DENIED) {
                break;
            }
        }
    });
    std::thread c2([&]() {
        float buf[8]{};
        while (!stop_stress.load(std::memory_order_relaxed)) {
            uint64_t first = 0U;
            size_t popped = 0U;
            const auto st = dhadak_session_pop_mic(session, buf, 8U, &first, &popped);
            if (st == DHADAK_STATUS_NOT_ACTIVE || st == DHADAK_STATUS_PERMISSION_DENIED) {
                break;
            }
        }
    });
    std::thread revoker([&]() {
        std::this_thread::yield();
        CHECK(dhadak_session_revoke_permission(session) == DHADAK_STATUS_OK);
        CHECK(dhadak_session_stop(session) == DHADAK_STATUS_OK);
        CHECK(dhadak_session_is_wiped(session) == 1);
        stop_stress.store(true, std::memory_order_relaxed);
    });
    p2.join();
    c2.join();
    revoker.join();
    CHECK(dhadak_session_is_wiped(session) == 1);
    dhadak_session_destroy(session);
}

void test_session_policies_and_timestamp_rules() {
    dhadak_capture_session_t* session = nullptr;

    // Invalid args, capacity limits, raw enum bounds.
    CHECK(dhadak_session_create(48000U, 64U, 0, 1, nullptr) == DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_session_create(48000U, 64U, -1, 1, &session) == DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_session_create(48000U, 64U, 99, 1, &session) == DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_session_create(48000U, 1U, 0, 1, &session) == DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_session_create(48000U, 100U, 0, 1, &session) == DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_session_create(
              48000U, static_cast<size_t>(DHADAK_MAX_RING_CAPACITY) + 1U, 0, 1, &session
          ) == DHADAK_STATUS_INVALID_ARG);
    CHECK(session == nullptr);

    // Permission denied fails closed.
    CHECK(dhadak_session_create(48000U, 64U, 0, 0, &session) == DHADAK_STATUS_PERMISSION_DENIED);
    CHECK(session == nullptr);

    // Strict 48 kHz enforcement.
    for (uint32_t bad_rate : {8000U, 16000U, 44100U, 96000U}) {
        CHECK(dhadak_session_create(bad_rate, 64U, 0, 1, &session) ==
              DHADAK_STATUS_UNSUPPORTED_SAMPLE_RATE);
        CHECK(session == nullptr);
    }

    // Default capacity (0 -> 65536).
    CHECK(dhadak_session_create(48000U, 0U, DHADAK_LOOPBACK_OS_LATENCY_FALLBACK, 1, &session) ==
          DHADAK_STATUS_OK);
    CHECK(dhadak_session_capacity(session) == DHADAK_DEFAULT_RING_CAPACITY);
    CHECK(dhadak_session_sample_rate_hz(session) == DHADAK_NATIVE_SAMPLE_RATE_HZ);
    CHECK(dhadak_session_loopback_source(session) == DHADAK_LOOPBACK_OS_LATENCY_FALLBACK);
    CHECK(dhadak_session_is_active(session) == 1);
    CHECK(dhadak_session_is_wiped(session) == 0);
    dhadak_session_destroy(session);
    dhadak_session_destroy(nullptr);

    // Timestamp monotonicity, overflow, FULL preservation, gapped pop split, and wipe.
    CHECK(dhadak_session_create(48000U, 16U, DHADAK_LOOPBACK_CHIRP_SAFE_DB, 1, &session) ==
          DHADAK_STATUS_OK);
    float block10[10]{};
    float block8[8]{};
    for (int i = 0; i < 10; ++i) {
        block10[i] = 0.5F;
    }
    CHECK(dhadak_session_push_mic(session, block10, 0U, 0U) == DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_session_push_mic(
              session, block10, 4U, std::numeric_limits<uint64_t>::max() - 2U
          ) == DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_session_push_mic(session, block10, 10U, 0U) == DHADAK_STATUS_OK);
    // Overlapping/duplicate/regressed timestamps must be rejected.
    CHECK(dhadak_session_push_mic(session, block8, 4U, 5U) == DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_session_push_mic(session, block8, 4U, 9U) == DHADAK_STATUS_INVALID_ARG);
    // FULL push must increment dropped_mic and leave last_pushed_ts_ unchanged (9).
    CHECK(dhadak_session_push_mic(session, block8, 8U, 10U) == DHADAK_STATUS_BUFFER_FULL);
    CHECK(dhadak_session_dropped_mic(session) == 8U);
    // Retrying ts=10 with 4 samples succeeds because FULL did not advance last_pushed_ts_.
    CHECK(dhadak_session_push_mic(session, block8, 4U, 10U) == DHADAK_STATUS_OK);
    float mic_out[16]{};
    uint64_t mic_first_ts = 0U;
    size_t mic_popped = 0U;
    CHECK(dhadak_session_pop_mic(session, mic_out, 16U, &mic_first_ts, &mic_popped) ==
          DHADAK_STATUS_OK);
    CHECK(mic_first_ts == 0U && mic_popped == 14U);

    // Ref channel gapped push: [0..1] then [100..101] must split on pop, and track dropped_ref.
    CHECK(dhadak_session_push_ref(session, block10, 2U, 0U) == DHADAK_STATUS_OK);
    CHECK(dhadak_session_push_ref(session, block10, 2U, 100U) == DHADAK_STATUS_OK);
    CHECK(dhadak_session_push_ref(session, block10, 13U, 102U) == DHADAK_STATUS_BUFFER_FULL);
    CHECK(dhadak_session_dropped_ref(session) == 13U);
    float out[8]{};
    uint64_t first_ts = 0U;
    size_t popped = 0U;
    CHECK(dhadak_session_pop_ref(session, out, 8U, &first_ts, &popped) == DHADAK_STATUS_OK);
    CHECK(first_ts == 0U && popped == 2U);
    CHECK(dhadak_session_pop_ref(session, out, 8U, &first_ts, &popped) == DHADAK_STATUS_OK);
    CHECK(first_ts == 100U && popped == 2U);
    CHECK(dhadak_session_pop_ref(session, out, 8U, &first_ts, &popped) ==
          DHADAK_STATUS_BUFFER_EMPTY);
    CHECK(dhadak_session_pop_ref(session, out, 0U, &first_ts, &popped) ==
          DHADAK_STATUS_INVALID_ARG);

    CHECK(dhadak_session_stop(session) == DHADAK_STATUS_OK);
    CHECK(dhadak_session_is_wiped(session) == 1);
    CHECK(dhadak_session_dropped_mic(session) == 8U);  // Preserved post-stop.
    CHECK(dhadak_session_dropped_ref(session) == 13U);  // Preserved post-stop.
    CHECK(dhadak_session_push_mic(session, block8, 1U, 200U) == DHADAK_STATUS_NOT_ACTIVE);
    CHECK(dhadak_session_pop_ref(session, out, 4U, &first_ts, &popped) == DHADAK_STATUS_NOT_ACTIVE);
    dhadak_session_destroy(session);

    // Revoke permission yields PERMISSION_DENIED and zero-wipes.
    CHECK(dhadak_session_create(48000U, 16U, DHADAK_LOOPBACK_CHIRP_SAFE_DB, 1, &session) ==
          DHADAK_STATUS_OK);
    CHECK(dhadak_session_push_mic(session, block10, 4U, 0U) == DHADAK_STATUS_OK);
    CHECK(dhadak_session_push_ref(session, block10, 4U, 0U) == DHADAK_STATUS_OK);
    CHECK(dhadak_session_revoke_permission(session) == DHADAK_STATUS_OK);
    CHECK(dhadak_session_is_wiped(session) == 1);
    CHECK(dhadak_session_push_mic(session, block10, 1U, 10U) == DHADAK_STATUS_PERMISSION_DENIED);
    CHECK(dhadak_session_pop_ref(session, out, 4U, &first_ts, &popped) ==
          DHADAK_STATUS_PERMISSION_DENIED);
    dhadak_session_destroy(session);

    // Status message table.
    for (int s = 0; s <= 8; ++s) {
        CHECK(std::strlen(dhadak_status_message(static_cast<dhadak_status_t>(s))) > 0U);
    }
}

std::vector<float> make_test_signal(size_t count, bool sustained_tone) {
    std::vector<float> sig(count, 0.0F);
    const double sr = static_cast<double>(DHADAK_NATIVE_SAMPLE_RATE_HZ);
    for (size_t i = 0; i < count; ++i) {
        const double t = static_cast<double>(i) / sr;
        if (sustained_tone) {
            sig[i] = static_cast<float>(
                0.5 * std::sin(2.0 * 3.141592653589793 * 196.0 * t) +
                0.3 * std::sin(2.0 * 3.141592653589793 * 392.0 * t)
            );
        } else {
            const double env = std::exp(-6.0 * t) * std::min(1.0, t / 0.005);
            const double chirp_f = 180.0 + 1800.0 * t;
            sig[i] = static_cast<float>(
                env * (0.65 * std::sin(2.0 * 3.141592653589793 * chirp_f * t) +
                       0.35 * std::sin(2.0 * 3.141592653589793 * 110.0 * t))
            );
        }
    }
    return sig;
}

void test_loopback_estimator() {
    // 0.7 s at 48 kHz covers up to 300 ms lag with >= 50% overlap.
    constexpr size_t kLen = 33600U;
    const std::vector<float> ref = make_test_signal(kLen, false);
    for (double delay_ms : {0.0, 12.0, 47.5, 135.0, 210.0}) {
        const size_t delay_samples = static_cast<size_t>(std::llround(delay_ms * 48.0));
        std::vector<float> mic(kLen, 0.0F);
        for (size_t i = delay_samples; i < kLen; ++i) {
            mic[i] = 0.85F * ref[i - delay_samples];
        }
        double est_ms = -1.0;
        CHECK(dhadak_estimate_loopback_offset_ms(
                  ref.data(), ref.size(), mic.data(), mic.size(), 48000U, 300.0, &est_ms
              ) == DHADAK_STATUS_OK);
        CHECK(std::fabs(est_ms - delay_ms) <= 5.0);
    }

    // Constant-amplitude sustained tone fallback (coarse envelope variance near zero).
    const std::vector<float> tone = make_test_signal(kLen, true);
    std::vector<float> delayed_tone(kLen, 0.0F);
    constexpr size_t kToneDelay = 48U * 25U;  // 25 ms.
    for (size_t i = kToneDelay; i < kLen; ++i) {
        delayed_tone[i] = tone[i - kToneDelay];
    }
    double tone_est_ms = -1.0;
    CHECK(dhadak_estimate_loopback_offset_ms(
              tone.data(), tone.size(), delayed_tone.data(), delayed_tone.size(), 48000U, 300.0, &tone_est_ms
          ) == DHADAK_STATUS_OK);
    CHECK(std::fabs(tone_est_ms - 25.0) <= 5.0);

    // Truly flat rectified envelope (|x| == 0.5 everywhere) exercises strided signed NCC fallback.
    // Chirped square wave guarantees a unique autocorrelation peak at the true delay.
    std::vector<float> sq_ref(kLen, 0.5F);
    for (size_t i = 0; i < kLen; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(DHADAK_NATIVE_SAMPLE_RATE_HZ);
        const double phase = 2.0 * 3.141592653589793 * (180.0 * t + 900.0 * t * t);
        sq_ref[i] = (std::sin(phase) >= 0.0) ? 0.5F : -0.5F;
    }
    std::vector<float> sq_mic(kLen, 0.0F);
    constexpr size_t kSqDelay = 48U * 15U;  // 15 ms.
    for (size_t i = kSqDelay; i < kLen; ++i) {
        sq_mic[i] = sq_ref[i - kSqDelay];
    }
    double sq_est_ms = -1.0;
    CHECK(dhadak_estimate_loopback_offset_ms(
              sq_ref.data(), sq_ref.size(), sq_mic.data(), sq_mic.size(), 48000U, 300.0, &sq_est_ms
          ) == DHADAK_STATUS_OK);
    CHECK(std::fabs(sq_est_ms - 15.0) <= 5.0);

    // min_overlap prevents lag = mic_count - 1 (single-sample tail) from falsely scoring +1.0.
    std::vector<float> ov_ref = {1.0F, 0.0F, -1.0F, 0.0F, 1.0F, 0.0F, -1.0F, 0.0F};
    std::vector<float> ov_mic = {1.0F, 0.0F, -1.0F, 0.0F, 1.0F, 0.0F, -1.0F, 1.0F};
    double ov_est_ms = -1.0;
    CHECK(dhadak_estimate_loopback_offset_ms(
              ov_ref.data(), ov_ref.size(), ov_mic.data(), ov_mic.size(), 48000U, 10.0, &ov_est_ms
          ) == DHADAK_STATUS_OK);
    CHECK(ov_est_ms == 0.0);

    // Small-signal exact path + error handling.
    const std::vector<float> small_ref = make_test_signal(2048U, false);
    std::vector<float> small_mic(2048U, 0.0F);
    for (size_t i = 240U; i < 2048U; ++i) {  // 5 ms delay.
        small_mic[i] = small_ref[i - 240U];
    }
    double small_est = -1.0;
    CHECK(dhadak_estimate_loopback_offset_ms(
              small_ref.data(), small_ref.size(), small_mic.data(), small_mic.size(), 48000U, 20.0, &small_est
          ) == DHADAK_STATUS_OK);
    CHECK(std::fabs(small_est - 5.0) <= 0.5);

    double out = 0.0;
    CHECK(dhadak_estimate_loopback_offset_ms(
              nullptr, 10U, small_mic.data(), 10U, 48000U, 50.0, &out
          ) == DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_estimate_loopback_offset_ms(
              small_ref.data(), 10U, small_mic.data(), 1U, 48000U, 50.0, &out
          ) == DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_estimate_loopback_offset_ms(
              small_ref.data(), 100U, small_mic.data(), 100U, 44100U, 50.0, &out
          ) == DHADAK_STATUS_UNSUPPORTED_SAMPLE_RATE);
    CHECK(dhadak_estimate_loopback_offset_ms(
              small_ref.data(), 100U, small_mic.data(), 100U, 48000U, 0.0, &out
          ) == DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_estimate_loopback_offset_ms(
              small_ref.data(),
              100U,
              small_mic.data(),
              100U,
              48000U,
              std::numeric_limits<double>::quiet_NaN(),
              &out
          ) == DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_estimate_loopback_offset_ms(
              small_ref.data(),
              100U,
              small_mic.data(),
              100U,
              48000U,
              std::numeric_limits<double>::infinity(),
              &out
          ) == DHADAK_STATUS_INVALID_ARG);

    std::vector<float> silence(256U, 0.0F);
    CHECK(dhadak_estimate_loopback_offset_ms(
              silence.data(), silence.size(), small_mic.data(), small_mic.size(), 48000U, 50.0, &out
          ) == DHADAK_STATUS_INVALID_ARG);

    std::vector<float> nan_sig = small_ref;
    nan_sig[5] = std::numeric_limits<float>::quiet_NaN();
    CHECK(dhadak_estimate_loopback_offset_ms(
              nan_sig.data(), nan_sig.size(), small_mic.data(), small_mic.size(), 48000U, 50.0, &out
          ) == DHADAK_STATUS_INVALID_ARG);
}

void test_c_api_null_and_invalid_guards() {
    float buf[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    uint64_t ts = 99U;
    size_t popped = 99U;

    CHECK(dhadak_session_stop(nullptr) == DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_session_revoke_permission(nullptr) == DHADAK_STATUS_INVALID_ARG);

    CHECK(dhadak_session_push_mic(nullptr, buf, 4U, 0U) == DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_session_push_ref(nullptr, buf, 4U, 0U) == DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_session_pop_mic(nullptr, buf, 4U, &ts, &popped) == DHADAK_STATUS_INVALID_ARG);
    CHECK(ts == 0U && popped == 0U);
    ts = 77U;
    popped = 77U;
    CHECK(dhadak_session_pop_ref(nullptr, buf, 4U, &ts, &popped) == DHADAK_STATUS_INVALID_ARG);
    CHECK(ts == 0U && popped == 0U);
    CHECK(dhadak_session_pop_mic(nullptr, buf, 4U, nullptr, nullptr) == DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_session_pop_ref(nullptr, buf, 4U, nullptr, nullptr) == DHADAK_STATUS_INVALID_ARG);

    CHECK(dhadak_session_mic_size(nullptr) == 0U);
    CHECK(dhadak_session_ref_size(nullptr) == 0U);
    CHECK(dhadak_session_capacity(nullptr) == 0U);
    CHECK(dhadak_session_dropped_mic(nullptr) == 0U);
    CHECK(dhadak_session_dropped_ref(nullptr) == 0U);
    CHECK(dhadak_session_sample_rate_hz(nullptr) == 0U);
    CHECK(dhadak_session_loopback_source(nullptr) == DHADAK_LOOPBACK_OS_LATENCY_FALLBACK);
    CHECK(dhadak_session_is_active(nullptr) == 0);
    CHECK(dhadak_session_is_wiped(nullptr) == 0);
}

static_assert(sizeof(dhadak_instrument_profile_t) == 344U, "profile struct must be 344 bytes");
static_assert(sizeof(dhadak_tune_result_t) == 72U, "tune result struct must be 72 bytes");

double midi_freq_ref(int32_t midi) {
    return 440.0 * std::pow(2.0, static_cast<double>(midi - 69) / 12.0);
}

double cents_diff(double measured_hz, double target_hz) {
    return 1200.0 * std::log2(measured_hz / target_hz);
}

std::vector<float> make_pluck(
    double freq_hz,
    size_t count,
    const std::vector<double>& weights,
    double decay_rate = 2.5
) {
    std::vector<float> sig(count, 0.0F);
    const double sr = static_cast<double>(DHADAK_NATIVE_SAMPLE_RATE_HZ);
    const double nyquist = sr * 0.5;
    const size_t attack_len = static_cast<size_t>(0.004 * sr);
    double peak = 0.0;
    for (size_t i = 0U; i < count; ++i) {
        const double t = static_cast<double>(i) / sr;
        const double attack = std::min(1.0, static_cast<double>(i) / static_cast<double>(attack_len));
        const double env = attack * std::exp(-decay_rate * t);
        double val = 0.0;
        for (size_t h = 0U; h < weights.size(); ++h) {
            const double hf = freq_hz * static_cast<double>(h + 1U);
            if (hf >= nyquist) {
                break;
            }
            val += weights[h] * std::sin(2.0 * 3.14159265358979323846 * hf * t);
        }
        const double s = val * env;
        sig[i] = static_cast<float>(s);
        peak = std::max(peak, std::fabs(s));
    }
    if (peak > 0.0) {
        const double scale = 0.85 / peak;
        for (float& s : sig) {
            s = static_cast<float>(static_cast<double>(s) * scale);
        }
    }
    return sig;
}

std::vector<float> apply_butterworth_hpf2(const std::vector<float>& input, double cutoff_hz) {
    const double sr = static_cast<double>(DHADAK_NATIVE_SAMPLE_RATE_HZ);
    const double omega = 2.0 * 3.14159265358979323846 * cutoff_hz / sr;
    const double cos_w = std::cos(omega);
    const double alpha = std::sin(omega) / std::sqrt(2.0);
    const double a0 = 1.0 + alpha;
    const double b0 = ((1.0 + cos_w) * 0.5) / a0;
    const double b1 = -(1.0 + cos_w) / a0;
    const double b2 = b0;
    const double a1 = (-2.0 * cos_w) / a0;
    const double a2 = (1.0 - alpha) / a0;

    std::vector<float> out(input.size(), 0.0F);
    double x1 = 0.0;
    double x2 = 0.0;
    double y1 = 0.0;
    double y2 = 0.0;
    for (size_t i = 0U; i < input.size(); ++i) {
        const double x0 = static_cast<double>(input[i]);
        const double y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1;
        x1 = x0;
        y2 = y1;
        y1 = y0;
        out[i] = static_cast<float>(y0);
    }
    return out;
}

std::vector<float> add_white_noise(const std::vector<float>& input, double snr_db, uint32_t seed) {
    double sq_sum = 0.0;
    for (float s : input) {
        const double x = static_cast<double>(s);
        sq_sum += x * x;
    }
    const double sig_rms = std::sqrt(sq_sum / static_cast<double>(input.size()));
    const double noise_rms = sig_rms / std::pow(10.0, snr_db / 20.0);

    // Cross-platform deterministic LCG + Box-Muller Gaussian noise.
    uint32_t state = seed;
    auto next_uniform = [&]() -> double {
        state = state * 1664525U + 1013904223U;
        return (static_cast<double>(state >> 8U) + 0.5) / static_cast<double>(0x01000000U);
    };
    std::vector<float> out(input.size(), 0.0F);
    for (size_t i = 0U; i < input.size(); i += 2U) {
        const double u1 = std::max(1e-12, next_uniform());
        const double u2 = next_uniform();
        const double radius = std::sqrt(-2.0 * std::log(u1));
        const double angle = 2.0 * 3.14159265358979323846 * u2;
        const double z0 = radius * std::cos(angle);
        const double z1 = radius * std::sin(angle);
        out[i] = static_cast<float>(
            std::clamp(static_cast<double>(input[i]) + noise_rms * z0, -1.0, 1.0)
        );
        if (i + 1U < input.size()) {
            out[i + 1U] = static_cast<float>(
                std::clamp(static_cast<double>(input[i + 1U]) + noise_rms * z1, -1.0, 1.0)
            );
        }
    }
    return out;
}

bool tune_result_is_abstain_zeroed(const dhadak_tune_result_t& r) {
    return r.has_pitch == 0 && r.matched_string_index == -1 && r.target_midi == 0 &&
           r.is_detuned == 0 && r.target_freq_hz == 0.0 && r.detected_freq_hz == 0.0 &&
           r.cents_offset == 0.0 && r.confidence == 0.0 && r.fundamental_salience == 0.0 &&
           r.harmonic_salience == 0.0;
}

void test_instrument_profile_seeds_and_zero_alloc() {
    CHECK(dhadak_instrument_profile_seed_count() == 5U);
    CHECK(dhadak_instrument_profile_seed_id(5U) == nullptr);
    CHECK(dhadak_instrument_profile_seed_id(999U) == nullptr);

    const char* expected_ids[5] = {
        "guitar_steel_standard",
        "guitar_classical_nylon",
        "guitar_drop_d",
        "uke_concert_high_g_reentrant",
        "uke_concert_low_g",
    };

    dhadak_instrument_profile_t prof{};
    dhadak_instrument_profile_t overridden{};
    int32_t out_midi = 0;
    double out_freq = 0.0;

    g_alloc_count.store(0U, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_seq_cst);
    for (size_t i = 0U; i < 5U; ++i) {
        const char* id = dhadak_instrument_profile_seed_id(i);
        CHECK(id != nullptr && std::strcmp(id, expected_ids[i]) == 0);
        CHECK(dhadak_instrument_profile_get_seed(id, &prof) == DHADAK_STATUS_OK);
        CHECK(dhadak_instrument_profile_validate(&prof) == DHADAK_STATUS_OK);
        CHECK(dhadak_instrument_profile_with_overrides(
                  &prof, 2, DHADAK_HANDEDNESS_LEFT, &overridden
              ) == DHADAK_STATUS_OK);
        CHECK(dhadak_instrument_profile_target_pitch(&overridden, 0U, &out_midi, &out_freq) ==
              DHADAK_STATUS_OK);
    }
    g_track_allocs.store(false, std::memory_order_seq_cst);
    CHECK(g_alloc_count.load(std::memory_order_relaxed) == 0U);

    // Verify ADR-0001 Appendix A exact values for high-G concert ukulele.
    CHECK(dhadak_instrument_profile_get_seed("uke_concert_high_g_reentrant", &prof) ==
          DHADAK_STATUS_OK);
    CHECK(std::strcmp(prof.schema_version, "1.0.0") == 0);
    CHECK(prof.family == DHADAK_INSTRUMENT_UKULELE);
    CHECK(prof.string_count == 4U);
    CHECK(prof.midi_tuning[0] == 67 && prof.midi_tuning[1] == 60 && prof.midi_tuning[2] == 64 &&
          prof.midi_tuning[3] == 69);
    CHECK(prof.is_reentrant == 1 && prof.reentrant_count == 1U &&
          prof.reentrant_string_indices[0] == 0U);
    CHECK(prof.scale_length_mm == 380.0);
    CHECK(prof.fret_range_min == 0 && prof.fret_range_max == 15 && prof.capo_fret == 0);
    CHECK(prof.handedness == DHADAK_HANDEDNESS_RIGHT);
    CHECK(prof.string_material == DHADAK_STRING_MATERIAL_FLUOROCARBON);
    CHECK(prof.input_path == DHADAK_INPUT_PATH_BUILTIN_MIC);
    CHECK(prof.decay_tau_ms[0] == 280.0 && prof.decay_tau_ms[1] == 360.0 &&
          prof.decay_tau_ms[2] == 310.0 && prof.decay_tau_ms[3] == 260.0);
    CHECK(prof.harmonic_rolloff_db_oct == -9.5);
    CHECK(prof.attack_transient_low_hz == 2500.0 && prof.attack_transient_high_hz == 11000.0);

    // Verify classical nylon, Drop-D string 0 = D2 (38), and low-G uke string 0 = G3 (55).
    CHECK(dhadak_instrument_profile_get_seed("guitar_steel_standard", &prof) == DHADAK_STATUS_OK);
    CHECK(prof.family == DHADAK_INSTRUMENT_GUITAR && prof.string_count == 6U);
    CHECK(prof.string_material == DHADAK_STRING_MATERIAL_STEEL && prof.is_reentrant == 0);
    CHECK(prof.midi_tuning[0] == 40 && prof.midi_tuning[1] == 45 && prof.midi_tuning[2] == 50 &&
          prof.midi_tuning[3] == 55 && prof.midi_tuning[4] == 59 && prof.midi_tuning[5] == 64);
    CHECK(dhadak_instrument_profile_get_seed("guitar_classical_nylon", &prof) == DHADAK_STATUS_OK);
    CHECK(prof.family == DHADAK_INSTRUMENT_GUITAR && prof.string_count == 6U);
    CHECK(prof.string_material == DHADAK_STRING_MATERIAL_NYLON && prof.is_reentrant == 0);
    CHECK(prof.scale_length_mm == 650.0 && prof.fret_range_min == 0 && prof.fret_range_max == 19);
    CHECK(prof.midi_tuning[0] == 40 && prof.midi_tuning[1] == 45 && prof.midi_tuning[2] == 50 &&
          prof.midi_tuning[3] == 55 && prof.midi_tuning[4] == 59 && prof.midi_tuning[5] == 64);
    CHECK(dhadak_instrument_profile_get_seed("guitar_drop_d", &prof) == DHADAK_STATUS_OK);
    CHECK(prof.midi_tuning[0] == 38 && prof.is_reentrant == 0);
    CHECK(dhadak_instrument_profile_get_seed("uke_concert_low_g", &prof) == DHADAK_STATUS_OK);
    CHECK(prof.midi_tuning[0] == 55 && prof.is_reentrant == 0 && prof.reentrant_count == 0U);

    // Verify capo target pitch math & aliasing-safe with_overrides.
    CHECK(dhadak_instrument_profile_get_seed("guitar_steel_standard", &prof) == DHADAK_STATUS_OK);
    dhadak_instrument_profile_t base_copy = prof;
    prof.midi_tuning[11] = -999;          // Dirty unused tail slot.
    prof.decay_tau_ms[11] = -123.0;       // Dirty unused tail slot.
    prof.reentrant_string_indices[5] = 99U;
    CHECK(dhadak_instrument_profile_validate(&prof) == DHADAK_STATUS_OK);
    CHECK(dhadak_instrument_profile_with_overrides(&prof, 5, DHADAK_HANDEDNESS_LEFT, &prof) ==
          DHADAK_STATUS_OK);
    CHECK(prof.capo_fret == 5 && prof.handedness == DHADAK_HANDEDNESS_LEFT);
    CHECK(prof.midi_tuning[11] == 0 && prof.decay_tau_ms[11] == 0.0 &&
          prof.reentrant_string_indices[5] == 0U);
    CHECK(dhadak_instrument_profile_target_pitch(&prof, 0U, &out_midi, &out_freq) ==
          DHADAK_STATUS_OK);
    CHECK(out_midi == 45 && std::fabs(out_freq - 110.0) < 1e-9);
    CHECK(base_copy.capo_fret == 0 && base_copy.handedness == DHADAK_HANDEDNESS_RIGHT);

    // Invalid seed lookup & oversized/unterminated profile_id.
    char unterminated[DHADAK_MAX_PROFILE_ID_LEN];
    std::memset(unterminated, 'a', sizeof(unterminated));
    prof.capo_fret = 5;
    CHECK(dhadak_instrument_profile_get_seed(unterminated, &prof) == DHADAK_STATUS_INVALID_ARG);
    CHECK(prof.capo_fret == 0);
    CHECK(dhadak_instrument_profile_get_seed("", &prof) == DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_instrument_profile_get_seed("unknown_seed", &prof) == DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_instrument_profile_get_seed(nullptr, &prof) == DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_instrument_profile_get_seed("guitar_steel_standard", nullptr) ==
          DHADAK_STATUS_INVALID_ARG);
}

void test_instrument_profile_validation_rejections() {
    dhadak_instrument_profile_t base{};
    CHECK(dhadak_instrument_profile_get_seed("guitar_steel_standard", &base) == DHADAK_STATUS_OK);
    CHECK(dhadak_instrument_profile_validate(nullptr) == DHADAK_STATUS_INVALID_ARG);

    auto expect_invalid = [](const dhadak_instrument_profile_t& p) {
        CHECK(dhadak_instrument_profile_validate(&p) == DHADAK_STATUS_INVALID_ARG);
    };

    dhadak_instrument_profile_t p = base;
    std::memset(p.schema_version, '1', sizeof(p.schema_version));
    expect_invalid(p);
    p = base;
    std::strcpy(p.schema_version, "2.0.0");
    expect_invalid(p);
    p = base;
    std::memset(p.profile_id, 'x', sizeof(p.profile_id));
    expect_invalid(p);
    p = base;
    p.profile_id[0] = '\0';
    expect_invalid(p);
    p = base;
    p.profile_id[0] = ' ';
    expect_invalid(p);
    p = base;
    p.profile_id[0] = static_cast<char>(0xC3);  // Non-ASCII negative char safety check.
    expect_invalid(p);

    // Raw enum bounds.
    p = base;
    p.family = -1;
    expect_invalid(p);
    p = base;
    p.family = 9;
    expect_invalid(p);
    p = base;
    p.handedness = 2;
    expect_invalid(p);
    p = base;
    p.string_material = 9;
    expect_invalid(p);
    p = base;
    p.input_path = -1;
    expect_invalid(p);

    // String counts, MIDI, re-entrant invariants.
    p = base;
    p.string_count = 0U;
    expect_invalid(p);
    p = base;
    p.string_count = DHADAK_MAX_STRINGS + 1U;
    expect_invalid(p);
    p = base;
    p.midi_tuning[0] = -1;
    expect_invalid(p);
    p = base;
    p.midi_tuning[0] = 128;
    expect_invalid(p);
    p = base;
    p.is_reentrant = 2;
    expect_invalid(p);
    p = base;
    p.is_reentrant = 0;
    p.reentrant_count = 1U;
    expect_invalid(p);
    p = base;
    p.is_reentrant = 1;
    p.reentrant_count = 0U;
    expect_invalid(p);
    p = base;
    p.is_reentrant = 1;
    p.reentrant_count = 7U;
    expect_invalid(p);
    p = base;
    p.is_reentrant = 1;
    p.reentrant_count = 1U;
    p.reentrant_string_indices[0] = 6U;
    expect_invalid(p);
    p = base;
    p.is_reentrant = 1;
    p.reentrant_count = 2U;
    p.reentrant_string_indices[0] = 1U;
    p.reentrant_string_indices[1] = 1U;
    expect_invalid(p);

    // Geometry, capo overflow, decay, rolloff, attack band.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    p = base;
    p.scale_length_mm = 0.0;
    expect_invalid(p);
    p = base;
    p.scale_length_mm = nan;
    expect_invalid(p);
    p = base;
    p.fret_range_min = -1;
    expect_invalid(p);
    p = base;
    p.fret_range_max = p.fret_range_min;
    expect_invalid(p);
    p = base;
    p.capo_fret = -1;
    expect_invalid(p);
    p = base;
    p.capo_fret = p.fret_range_max + 1;
    expect_invalid(p);
    p = base;
    p.fret_range_max = std::numeric_limits<int32_t>::max();
    p.capo_fret = std::numeric_limits<int32_t>::max();
    expect_invalid(p);
    p = base;
    p.decay_tau_ms[2] = 0.0;
    expect_invalid(p);
    p = base;
    p.decay_tau_ms[2] = inf;
    expect_invalid(p);
    p = base;
    p.harmonic_rolloff_db_oct = 0.5;
    expect_invalid(p);
    p = base;
    p.harmonic_rolloff_db_oct = nan;
    expect_invalid(p);
    p = base;
    p.attack_transient_low_hz = 0.0;
    expect_invalid(p);
    p = base;
    p.attack_transient_low_hz = 12000.0;
    expect_invalid(p);
    p = base;
    p.attack_transient_high_hz = 25000.0;
    expect_invalid(p);
    p = base;
    p.attack_transient_low_hz = inf;
    expect_invalid(p);
    p = base;
    p.attack_transient_high_hz = nan;
    expect_invalid(p);
    p = base;
    p.decay_tau_ms[0] = nan;
    expect_invalid(p);
    p = base;
    p.decay_tau_ms[0] = -1.0;
    expect_invalid(p);
    p = base;
    p.midi_tuning[0] = 120;
    p.capo_fret = 8;
    expect_invalid(p);
    p.capo_fret = 7;  // Exact sounding MIDI 127 boundary is valid.
    CHECK(dhadak_instrument_profile_validate(&p) == DHADAK_STATUS_OK);

    // Valid edge boundaries: punctuation profile_id, multi-index reentrant, rolloff=0, hi=24000.
    p = base;
    std::strcpy(p.profile_id, "Custom_ID-01.v1");
    p.is_reentrant = 1;
    p.reentrant_count = 2U;
    p.reentrant_string_indices[0] = 0U;
    p.reentrant_string_indices[1] = 2U;
    p.harmonic_rolloff_db_oct = 0.0;
    p.attack_transient_high_hz = DHADAK_MAX_ANALYSIS_FREQ_HZ;
    CHECK(dhadak_instrument_profile_validate(&p) == DHADAK_STATUS_OK);

    // with_overrides and target_pitch error paths.
    dhadak_instrument_profile_t out{};
    CHECK(dhadak_instrument_profile_with_overrides(&base, 2, 0, nullptr) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_instrument_profile_with_overrides(nullptr, 2, 0, &out) ==
          DHADAK_STATUS_INVALID_ARG);
    dhadak_instrument_profile_t invalid_base = base;
    invalid_base.string_count = 0U;
    out = base;
    CHECK(dhadak_instrument_profile_with_overrides(&invalid_base, 2, 0, &out) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(out.string_count == 0U && out.capo_fret == 0);
    CHECK(dhadak_instrument_profile_with_overrides(&base, 99, 0, &out) ==
          DHADAK_STATUS_INVALID_ARG);
    out = base;
    CHECK(dhadak_instrument_profile_with_overrides(&base, 0, 2, &out) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(out.string_count == 0U);
    CHECK(dhadak_instrument_profile_with_overrides(&out, 0, -1, &out) ==
          DHADAK_STATUS_INVALID_ARG);
    dhadak_instrument_profile_t aliased_fail = base;
    CHECK(dhadak_instrument_profile_with_overrides(&aliased_fail, 99, 0, &aliased_fail) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(aliased_fail.string_count == 0U && aliased_fail.capo_fret == 0);
    int32_t midi = 99;
    double freq = 99.0;
    CHECK(dhadak_instrument_profile_target_pitch(nullptr, 0U, &midi, &freq) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(midi == 0 && freq == 0.0);
    CHECK(dhadak_instrument_profile_target_pitch(&base, 0U, nullptr, &freq) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_instrument_profile_target_pitch(&base, 0U, &midi, nullptr) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_instrument_profile_target_pitch(&invalid_base, 0U, &midi, &freq) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_instrument_profile_target_pitch(&base, 6U, &midi, &freq) ==
          DHADAK_STATUS_INVALID_ARG);
}

void test_tuner_strings_missing_fundamental_and_capo() {
    dhadak_instrument_profile_t guitar{};
    dhadak_instrument_profile_t drop_d{};
    dhadak_instrument_profile_t high_g{};
    dhadak_instrument_profile_t low_g{};
    CHECK(dhadak_instrument_profile_get_seed("guitar_steel_standard", &guitar) == DHADAK_STATUS_OK);
    CHECK(dhadak_instrument_profile_get_seed("guitar_drop_d", &drop_d) == DHADAK_STATUS_OK);
    CHECK(dhadak_instrument_profile_get_seed("uke_concert_high_g_reentrant", &high_g) ==
          DHADAK_STATUS_OK);
    CHECK(dhadak_instrument_profile_get_seed("uke_concert_low_g", &low_g) == DHADAK_STATUS_OK);

    const std::vector<double> clean_w = {1.0, 0.55, 0.30, 0.18, 0.10};
    const std::vector<double> miss_w = {0.0, 0.70, 0.55, 0.35, 0.20};
    const std::vector<double> h2_dom_w = {0.0, 1.00, 0.35, 0.20, 0.10};
    const std::vector<double> three_f0_w = {0.0, 0.0, 1.00, 0.35, 0.25};
    const std::vector<double> four_f0_step = {0.0, 0.25, 0.25, 1.00, 0.60};
    const std::vector<double> four_f0_direct = {0.0, 0.0, 0.0, 1.00, 0.60};
    constexpr size_t kLen = 8192U;

    auto assert_in_tune = [&](const std::vector<float>& sig,
                              const dhadak_instrument_profile_t& prof,
                              int32_t expected_idx) {
        dhadak_tune_result_t res{};
        CHECK(dhadak_tuner_evaluate(sig.data(), sig.size(), 48000U, &prof, -1, &res) ==
              DHADAK_STATUS_OK);
        CHECK(res.status == DHADAK_TUNER_STATUS_IN_TUNE);
        CHECK(res.abstain_reason == DHADAK_TUNER_ABSTAIN_NONE);
        CHECK(res.has_pitch == 1 && res.is_detuned == 0);
        CHECK(res.matched_string_index == expected_idx);
        const int32_t expected_midi = prof.midi_tuning[expected_idx] + prof.capo_fret;
        CHECK(res.target_midi == expected_midi);
        CHECK(std::fabs(cents_diff(res.detected_freq_hz, midi_freq_ref(expected_midi))) <= 5.0);
        CHECK(std::fabs(res.cents_offset) <= 5.0);
    };

    // All 6 open standard guitar strings (E2-E4).
    for (int32_t i = 0; i < 6; ++i) {
        assert_in_tune(make_pluck(midi_freq_ref(guitar.midi_tuning[i]), kLen, clean_w), guitar, i);
    }
    // Drop-D (D2), high-G uke (G4-C4-E4-A4), low-G uke (G3-C4-E4-A4).
    assert_in_tune(make_pluck(midi_freq_ref(38), kLen, clean_w), drop_d, 0);
    for (int32_t i = 0; i < 4; ++i) {
        assert_in_tune(make_pluck(midi_freq_ref(high_g.midi_tuning[i]), kLen, clean_w), high_g, i);
        assert_in_tune(make_pluck(midi_freq_ref(low_g.midi_tuning[i]), kLen, clean_w), low_g, i);
    }

    // Missing fundamental (h1=0), h2/h3-dominated, 4*f0 rescue, and 120 Hz HPF.
    assert_in_tune(make_pluck(midi_freq_ref(40), kLen, miss_w), guitar, 0);
    assert_in_tune(make_pluck(midi_freq_ref(38), kLen, miss_w), drop_d, 0);
    assert_in_tune(make_pluck(midi_freq_ref(40), kLen, h2_dom_w), guitar, 0);
    assert_in_tune(make_pluck(midi_freq_ref(40), kLen, three_f0_w), guitar, 0);
    assert_in_tune(make_pluck(midi_freq_ref(40), kLen, four_f0_step), guitar, 0);
    assert_in_tune(make_pluck(midi_freq_ref(40), kLen, four_f0_direct), guitar, 0);
    assert_in_tune(apply_butterworth_hpf2(make_pluck(midi_freq_ref(40), kLen, clean_w), 120.0),
                   guitar,
                   0);
    assert_in_tune(apply_butterworth_hpf2(make_pluck(midi_freq_ref(38), kLen, clean_w), 120.0),
                   drop_d,
                   0);

    // Exact minimum buffer length (3072 -> non-cached Hann path) and leading-silence peak select.
    assert_in_tune(make_pluck(midi_freq_ref(40), DHADAK_TUNER_MIN_SAMPLES, clean_w), guitar, 0);
    assert_in_tune(make_pluck(midi_freq_ref(40), DHADAK_TUNER_MIN_SAMPLES, miss_w), guitar, 0);
    std::vector<float> delayed_e2(4096U, 0.0F);
    const auto tail_e2 = make_pluck(midi_freq_ref(40), 4096U, clean_w);
    delayed_e2.insert(delayed_e2.end(), tail_e2.begin(), tail_e2.end());
    assert_in_tune(delayed_e2, guitar, 0);

    // Left-handed string_index = 0 orientation matches E2 (guitar) and G4 (high-G uke).
    dhadak_instrument_profile_t left_guitar{};
    dhadak_instrument_profile_t left_uke{};
    CHECK(dhadak_instrument_profile_with_overrides(&guitar, 0, DHADAK_HANDEDNESS_LEFT,
                                                   &left_guitar) == DHADAK_STATUS_OK);
    CHECK(dhadak_instrument_profile_with_overrides(&high_g, 0, DHADAK_HANDEDNESS_LEFT, &left_uke) ==
          DHADAK_STATUS_OK);
    assert_in_tune(make_pluck(midi_freq_ref(40), kLen, clean_w), left_guitar, 0);
    assert_in_tune(make_pluck(midi_freq_ref(67), kLen, clean_w), left_uke, 0);

    // Verify salience recomputation on direct 4*f0 rescue (fundamental h1 is absent -> near 0).
    dhadak_tune_result_t res4{};
    const auto sig4 = make_pluck(midi_freq_ref(40), kLen, four_f0_direct);
    CHECK(dhadak_tuner_evaluate(sig4.data(), sig4.size(), 48000U, &guitar, 0, &res4) ==
          DHADAK_STATUS_OK);
    CHECK(res4.fundamental_salience < 0.05 && res4.harmonic_salience > 0.7);
    CHECK(res4.confidence >= 0.55);

    // Capo 2, 5 on guitar and capo 2, 5, 15 (C6 = 1046.50 Hz) on high-G uke (0 false DETUNED).
    for (int32_t capo : {2, 5}) {
        dhadak_instrument_profile_t capo_g{};
        CHECK(dhadak_instrument_profile_with_overrides(&guitar, capo, 0, &capo_g) ==
              DHADAK_STATUS_OK);
        for (int32_t i = 0; i < 6; ++i) {
            assert_in_tune(
                make_pluck(midi_freq_ref(capo_g.midi_tuning[i] + capo), kLen, clean_w), capo_g, i
            );
        }
        dhadak_instrument_profile_t capo_u{};
        CHECK(dhadak_instrument_profile_with_overrides(&high_g, capo, 0, &capo_u) ==
              DHADAK_STATUS_OK);
        for (int32_t i = 0; i < 4; ++i) {
            assert_in_tune(
                make_pluck(midi_freq_ref(capo_u.midi_tuning[i] + capo), kLen, clean_w), capo_u, i
            );
        }
    }
    dhadak_instrument_profile_t capo15_u{};
    CHECK(dhadak_instrument_profile_with_overrides(&high_g, 15, 0, &capo15_u) == DHADAK_STATUS_OK);
    assert_in_tune(make_pluck(midi_freq_ref(69 + 15), kLen, clean_w), capo15_u, 3);

    // Unison tie-break selects lowest string_index.
    dhadak_instrument_profile_t unison = low_g;
    unison.midi_tuning[0] = 64;
    unison.midi_tuning[2] = 64;
    assert_in_tune(make_pluck(midi_freq_ref(64), kLen, clean_w), unison, 0);
}

void test_tuner_classification_and_fail_closed() {
    // Exact pure classify_cents boundaries.
    int32_t det = -1;
    CHECK(dhadak::classify_cents(0.0, det) == DHADAK_TUNER_STATUS_IN_TUNE && det == 0);
    CHECK(dhadak::classify_cents(-5.0, det) == DHADAK_TUNER_STATUS_IN_TUNE && det == 0);
    CHECK(dhadak::classify_cents(5.0, det) == DHADAK_TUNER_STATUS_IN_TUNE && det == 0);
    CHECK(dhadak::classify_cents(-5.1, det) == DHADAK_TUNER_STATUS_FLAT && det == 0);
    CHECK(dhadak::classify_cents(5.1, det) == DHADAK_TUNER_STATUS_SHARP && det == 0);
    CHECK(dhadak::classify_cents(-20.0, det) == DHADAK_TUNER_STATUS_FLAT && det == 0);
    CHECK(dhadak::classify_cents(20.0, det) == DHADAK_TUNER_STATUS_SHARP && det == 0);
    CHECK(dhadak::classify_cents(-20.1, det) == DHADAK_TUNER_STATUS_DETUNED && det == 1);
    CHECK(dhadak::classify_cents(20.1, det) == DHADAK_TUNER_STATUS_DETUNED && det == 1);

    dhadak_instrument_profile_t guitar{};
    CHECK(dhadak_instrument_profile_get_seed("guitar_steel_standard", &guitar) == DHADAK_STATUS_OK);
    const std::vector<double> clean_w = {1.0, 0.55, 0.30, 0.18, 0.10};
    const double a2 = midi_freq_ref(45);
    const struct OffsetCase {
        double cents;
        dhadak_tuner_status_t status;
        int32_t is_detuned;
    } cases[] = {
        {-4.0, DHADAK_TUNER_STATUS_IN_TUNE, 0},
        {4.0, DHADAK_TUNER_STATUS_IN_TUNE, 0},
        {-10.0, DHADAK_TUNER_STATUS_FLAT, 0},
        {-19.0, DHADAK_TUNER_STATUS_FLAT, 0},
        {10.0, DHADAK_TUNER_STATUS_SHARP, 0},
        {19.0, DHADAK_TUNER_STATUS_SHARP, 0},
        {-21.0, DHADAK_TUNER_STATUS_DETUNED, 1},
        {-30.0, DHADAK_TUNER_STATUS_DETUNED, 1},
        {21.0, DHADAK_TUNER_STATUS_DETUNED, 1},
        {30.0, DHADAK_TUNER_STATUS_DETUNED, 1},
    };
    for (const auto& c : cases) {
        const double f = a2 * std::pow(2.0, c.cents / 1200.0);
        const auto sig = make_pluck(f, 8192U, clean_w);
        dhadak_tune_result_t res{};
        CHECK(dhadak_tuner_evaluate(sig.data(), sig.size(), 48000U, &guitar, 1, &res) ==
              DHADAK_STATUS_OK);
        CHECK(res.status == c.status && res.is_detuned == c.is_detuned);
        CHECK(std::fabs(res.cents_offset - c.cents) <= 3.0);
    }

    // Standalone detect_pitch on valid tone, silence, and noise.
    double freq = 0.0;
    double conf = 0.0;
    const auto a2_sig = make_pluck(a2, 4096U, clean_w);
    CHECK(dhadak_tuner_detect_pitch(a2_sig.data(), a2_sig.size(), 48000U, &freq, &conf) ==
          DHADAK_STATUS_OK);
    CHECK(std::fabs(cents_diff(freq, a2)) <= 5.0 && conf >= 0.55);

    std::vector<float> silence(4096U, 0.0F);
    std::vector<float> dc(4096U, 0.5F);
    dhadak_tune_result_t res{};
    CHECK(dhadak_tuner_evaluate(silence.data(), silence.size(), 48000U, &guitar, -1, &res) ==
          DHADAK_STATUS_OK);
    CHECK(res.status == DHADAK_TUNER_STATUS_ABSTAIN &&
          res.abstain_reason == DHADAK_TUNER_ABSTAIN_SILENT && tune_result_is_abstain_zeroed(res));
    CHECK(dhadak_tuner_evaluate(dc.data(), dc.size(), 48000U, &guitar, -1, &res) ==
          DHADAK_STATUS_OK);
    CHECK(res.status == DHADAK_TUNER_STATUS_ABSTAIN &&
          res.abstain_reason == DHADAK_TUNER_ABSTAIN_SILENT && tune_result_is_abstain_zeroed(res));
    CHECK(dhadak_tuner_detect_pitch(silence.data(), silence.size(), 48000U, &freq, &conf) ==
          DHADAK_STATUS_OK);
    CHECK(freq == 0.0 && conf == 0.0);

    // Deterministic LCG white noise -> ABSTAIN / LOW_CONFIDENCE.
    std::vector<float> noise(4096U, 0.0F);
    uint32_t rng = 123456789U;
    for (float& s : noise) {
        rng = rng * 1664525U + 1013904223U;
        s = (static_cast<float>(rng >> 8U) / static_cast<float>(0x01000000U)) * 2.0F - 1.0F;
    }
    CHECK(dhadak_tuner_evaluate(noise.data(), noise.size(), 48000U, &guitar, -1, &res) ==
          DHADAK_STATUS_OK);
    CHECK(res.status == DHADAK_TUNER_STATUS_ABSTAIN &&
          res.abstain_reason == DHADAK_TUNER_ABSTAIN_LOW_CONFIDENCE &&
          tune_result_is_abstain_zeroed(res));
    CHECK(dhadak_tuner_detect_pitch(noise.data(), noise.size(), 48000U, &freq, &conf) ==
          DHADAK_STATUS_OK);
    CHECK(freq == 0.0 && conf == 0.0);

    // Validation order: invalid string_index or profile on silent buffer returns INVALID_ARG.
    CHECK(dhadak_tuner_evaluate(silence.data(), silence.size(), 48000U, &guitar, -2, &res) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_tuner_evaluate(silence.data(), silence.size(), 48000U, &guitar, 6, &res) ==
          DHADAK_STATUS_INVALID_ARG);
    dhadak_instrument_profile_t bad_prof = guitar;
    bad_prof.string_count = 0U;
    CHECK(dhadak_tuner_evaluate(silence.data(), silence.size(), 48000U, &bad_prof, -1, &res) ==
          DHADAK_STATUS_INVALID_ARG);

    // Null, short, non-48 kHz, and NaN/Inf (outside window) guards.
    CHECK(dhadak_tuner_detect_pitch(nullptr, 4096U, 48000U, &freq, &conf) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_tuner_detect_pitch(a2_sig.data(), 4096U, 48000U, nullptr, &conf) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_tuner_detect_pitch(a2_sig.data(), 4096U, 48000U, &freq, nullptr) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_tuner_detect_pitch(a2_sig.data(), DHADAK_TUNER_MIN_SAMPLES - 1U, 48000U, &freq,
                                    &conf) == DHADAK_STATUS_INVALID_ARG);
    for (uint32_t bad_sr : {16000U, 44100U, 96000U}) {
        CHECK(dhadak_tuner_detect_pitch(a2_sig.data(), a2_sig.size(), bad_sr, &freq, &conf) ==
              DHADAK_STATUS_UNSUPPORTED_SAMPLE_RATE);
        CHECK(dhadak_tuner_evaluate(a2_sig.data(), a2_sig.size(), bad_sr, &guitar, -1, &res) ==
              DHADAK_STATUS_UNSUPPORTED_SAMPLE_RATE);
    }
    CHECK(dhadak_tuner_evaluate(nullptr, 4096U, 48000U, &guitar, -1, &res) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_tuner_evaluate(a2_sig.data(), 4096U, 48000U, nullptr, -1, &res) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_tuner_evaluate(a2_sig.data(), 4096U, 48000U, &guitar, -1, nullptr) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_tuner_evaluate(a2_sig.data(), DHADAK_TUNER_MIN_SAMPLES - 1U, 48000U, &guitar, -1,
                                &res) == DHADAK_STATUS_INVALID_ARG);

    std::vector<float> nan_tail = make_pluck(a2, 8192U, clean_w);
    nan_tail[8191] = std::numeric_limits<float>::quiet_NaN();
    freq = 99.0;
    conf = 99.0;
    CHECK(dhadak_tuner_detect_pitch(nan_tail.data(), nan_tail.size(), 48000U, &freq, &conf) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(freq == 0.0 && conf == 0.0);
    res.has_pitch = 1;
    res.cents_offset = 12.5;
    CHECK(dhadak_tuner_evaluate(nan_tail.data(), nan_tail.size(), 48000U, &guitar, -1, &res) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(res.has_pitch == 0 && res.cents_offset == 0.0);

    std::vector<float> inf_buf = make_pluck(a2, 4096U, clean_w);
    inf_buf[100] = std::numeric_limits<float>::infinity();
    CHECK(dhadak_tuner_detect_pitch(inf_buf.data(), inf_buf.size(), 48000U, &freq, &conf) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_tuner_evaluate(inf_buf.data(), inf_buf.size(), 48000U, &guitar, -1, &res) ==
          DHADAK_STATUS_INVALID_ARG);

    // E6 (1318.51 Hz), just above the 1200 Hz lag bound, abstains cleanly with LOW_CONFIDENCE.
    const auto above_range = make_pluck(1318.5102276514797, 4096U, {1.0, 0.3, 0.1});
    CHECK(dhadak_tuner_evaluate(above_range.data(), above_range.size(), 48000U, &guitar, -1,
                                &res) == DHADAK_STATUS_OK);
    CHECK(res.status == DHADAK_TUNER_STATUS_ABSTAIN &&
          res.abstain_reason == DHADAK_TUNER_ABSTAIN_LOW_CONFIDENCE &&
          tune_result_is_abstain_zeroed(res));

    // Moderate deterministic noise on A2 (CMNDF min ~0.22) exercises fallback band [0.15, 0.30).
    std::vector<float> noisy_a2 = make_pluck(a2, 4096U, clean_w);
    uint32_t nrng = 987654321U;
    for (float& s : noisy_a2) {
        nrng = nrng * 1664525U + 1013904223U;
        const float n =
            (static_cast<float>(nrng >> 8U) / static_cast<float>(0x01000000U)) * 2.0F - 1.0F;
        s = std::clamp(s + 0.40F * n, -1.0F, 1.0F);
    }
    CHECK(dhadak_tuner_evaluate(noisy_a2.data(), noisy_a2.size(), 48000U, &guitar, 1, &res) ==
          DHADAK_STATUS_OK);
    CHECK(res.has_pitch == 1 && res.matched_string_index == 1 &&
          std::fabs(res.cents_offset) <= 15.0);

    // Status messages accept arbitrary int32_t without enum UB (including -1, 5, and 99).
    for (int32_t s = 0; s <= 4; ++s) {
        CHECK(std::strlen(dhadak_tuner_status_message(s)) > 0U);
    }
    CHECK(std::strcmp(dhadak_tuner_status_message(-1), "unknown tuner status") == 0);
    CHECK(std::strcmp(dhadak_tuner_status_message(5), "unknown tuner status") == 0);
    CHECK(std::strcmp(dhadak_tuner_status_message(99), "unknown tuner status") == 0);
}

void test_tuner_noisy_low_strings_snr_regression() {
    // Regression guard for Major M1: CMNDF valley scanning must not halt on a falling-shoulder
    // noise ripple under 12-15 dB SNR on low guitar strings (E2/D2, clean and HPF 120 Hz).
    dhadak_instrument_profile_t guitar{};
    dhadak_instrument_profile_t drop_d{};
    CHECK(dhadak_instrument_profile_get_seed("guitar_steel_standard", &guitar) == DHADAK_STATUS_OK);
    CHECK(dhadak_instrument_profile_get_seed("guitar_drop_d", &drop_d) == DHADAK_STATUS_OK);

    const std::vector<double> clean_w = {1.0, 0.55, 0.30, 0.18, 0.10};
    constexpr size_t kLen = 12000U;  // 0.25 s at 48 kHz.
    constexpr double kE2Hz = 82.40688922821750;
    constexpr double kD2Hz = 73.41619197935188;

    const struct SnrCase {
        const dhadak_instrument_profile_t* prof;
        double target_hz;
        int32_t expected_midi;
        double snr_db;
        bool apply_hpf120;
    } strict_cases[] = {
        {&guitar, kE2Hz, 40, 15.0, false},
        {&drop_d, kD2Hz, 38, 15.0, false},
        {&drop_d, kD2Hz, 38, 12.0, false},
        {&guitar, kE2Hz, 40, 15.0, true},
    };

    for (const auto& tc : strict_cases) {
        std::vector<float> base = make_pluck(tc.target_hz, kLen, clean_w, 3.0);
        if (tc.apply_hpf120) {
            base = apply_butterworth_hpf2(base, 120.0);
        }
        for (uint32_t seed = 0U; seed < 10U; ++seed) {
            const auto noisy = add_white_noise(base, tc.snr_db, 5000U + seed);
            dhadak_tune_result_t res{};
            CHECK(dhadak_tuner_evaluate(noisy.data(), noisy.size(), 48000U, tc.prof, -1, &res) ==
                  DHADAK_STATUS_OK);
            CHECK(res.status == DHADAK_TUNER_STATUS_IN_TUNE);
            CHECK(res.has_pitch == 1 && res.is_detuned == 0);
            CHECK(res.matched_string_index == 0 && res.target_midi == tc.expected_midi);
            CHECK(std::fabs(cents_diff(res.detected_freq_hz, tc.target_hz)) <= 5.0);
        }
    }

    // E2 at 12 dB SNR: symmetric valley-bottom variance eliminates systematic sharp bias and
    // prevents false DETUNED across all 10 seeds (mean within +/-3 cents, individual within +/-8c).
    const std::vector<float> e2_base = make_pluck(kE2Hz, kLen, clean_w, 3.0);
    double e2_err_sum = 0.0;
    for (uint32_t seed = 0U; seed < 10U; ++seed) {
        const auto noisy = add_white_noise(e2_base, 12.0, 5000U + seed);
        dhadak_tune_result_t res{};
        CHECK(dhadak_tuner_evaluate(noisy.data(), noisy.size(), 48000U, &guitar, -1, &res) ==
              DHADAK_STATUS_OK);
        CHECK(res.has_pitch == 1 && res.is_detuned == 0);
        CHECK(res.matched_string_index == 0 && res.target_midi == 40);
        const double err = cents_diff(res.detected_freq_hz, kE2Hz);
        CHECK(std::fabs(err) <= 8.0);
        e2_err_sum += err;
    }
    CHECK(std::fabs(e2_err_sum / 10.0) <= 3.0);
}

// U3 C ABI size and field-offset guarantees (LP64 and LLP64, align 8).
static_assert(sizeof(dhadak_hop_features_t) == 200U, "hop features must be 200 bytes");
static_assert(offsetof(dhadak_hop_features_t, frame_index) == 0U);
static_assert(offsetof(dhadak_hop_features_t, timestamp_ms) == 8U);
static_assert(offsetof(dhadak_hop_features_t, rms_energy) == 16U);
static_assert(offsetof(dhadak_hop_features_t, rms_dbfs) == 24U);
static_assert(offsetof(dhadak_hop_features_t, peak_abs) == 32U);
static_assert(offsetof(dhadak_hop_features_t, onset_strength) == 40U);
static_assert(offsetof(dhadak_hop_features_t, spectral_flux) == 48U);
static_assert(offsetof(dhadak_hop_features_t, spectral_centroid_hz) == 56U);
static_assert(offsetof(dhadak_hop_features_t, spectral_tilt_db_oct) == 64U);
static_assert(offsetof(dhadak_hop_features_t, harmonic_chroma) == 72U);
static_assert(offsetof(dhadak_hop_features_t, decay_tau_ms_proxy) == 168U);
static_assert(offsetof(dhadak_hop_features_t, rattle_energy_2_6khz) == 176U);
static_assert(offsetof(dhadak_hop_features_t, snr_db_estimate) == 184U);
static_assert(offsetof(dhadak_hop_features_t, is_clipped) == 192U);
static_assert(offsetof(dhadak_hop_features_t, is_onset) == 196U);

static_assert(sizeof(dhadak_bar_health_t) == 56U, "bar health must be 56 bytes");
static_assert(offsetof(dhadak_bar_health_t, abstain_reason) == 0U);
static_assert(offsetof(dhadak_bar_health_t, clipping_flag) == 4U);
static_assert(offsetof(dhadak_bar_health_t, snr_db) == 8U);
static_assert(offsetof(dhadak_bar_health_t, rms_dbfs) == 16U);
static_assert(offsetof(dhadak_bar_health_t, peak_abs) == 24U);
static_assert(offsetof(dhadak_bar_health_t, rt60_proxy_ms) == 32U);
static_assert(offsetof(dhadak_bar_health_t, tuning_offset_cents_max) == 40U);
static_assert(offsetof(dhadak_bar_health_t, confidence) == 48U);

static_assert(sizeof(dhadak_slot_health_t) == 72U, "slot health must be 72 bytes");
static_assert(offsetof(dhadak_slot_health_t, slot_abstain_reason) == 0U);
static_assert(offsetof(dhadak_slot_health_t, hop_count) == 4U);
static_assert(offsetof(dhadak_slot_health_t, slot_start_ms) == 8U);
static_assert(offsetof(dhadak_slot_health_t, slot_end_ms) == 16U);
static_assert(offsetof(dhadak_slot_health_t, rms_dbfs) == 24U);
static_assert(offsetof(dhadak_slot_health_t, snr_db) == 32U);
static_assert(offsetof(dhadak_slot_health_t, spectral_flatness) == 40U);
static_assert(offsetof(dhadak_slot_health_t, speech_band_ratio) == 48U);
static_assert(offsetof(dhadak_slot_health_t, chroma_stability) == 56U);
static_assert(offsetof(dhadak_slot_health_t, confidence) == 64U);

static_assert(sizeof(dhadak_click_cancel_stats_t) == 24U, "click cancel stats must be 24 bytes");
static_assert(offsetof(dhadak_click_cancel_stats_t, ref_energy_active) == 0U);
static_assert(offsetof(dhadak_click_cancel_stats_t, filter_applied) == 4U);
static_assert(offsetof(dhadak_click_cancel_stats_t, estimated_delay_ms) == 8U);
static_assert(offsetof(dhadak_click_cancel_stats_t, estimated_reduction_db) == 16U);

static_assert(sizeof(dhadak_string_check_result_t) == 72U, "string check result must be 72 bytes");
static_assert(offsetof(dhadak_string_check_result_t, classification) == 0U);
static_assert(offsetof(dhadak_string_check_result_t, abstain_reason) == 4U);
static_assert(offsetof(dhadak_string_check_result_t, expected_tau_ms) == 8U);
static_assert(offsetof(dhadak_string_check_result_t, measured_tau_ms) == 16U);
static_assert(offsetof(dhadak_string_check_result_t, decay_ratio) == 24U);
static_assert(offsetof(dhadak_string_check_result_t, rattle_ratio_2_6khz) == 32U);
static_assert(offsetof(dhadak_string_check_result_t, fundamental_salience) == 40U);
static_assert(offsetof(dhadak_string_check_result_t, upper_harmonic_ratio) == 48U);
static_assert(offsetof(dhadak_string_check_result_t, confidence) == 56U);
static_assert(offsetof(dhadak_string_check_result_t, matched_string_index) == 64U);
static_assert(offsetof(dhadak_string_check_result_t, reserved) == 68U);

double u3_next_uniform(uint32_t& state) {
    state = state * 1664525U + 1013904223U;
    return (static_cast<double>(state >> 8U) + 0.5) / static_cast<double>(0x01000000U);
}

std::vector<float> u3_make_white(size_t count, double amp, uint32_t seed) {
    std::vector<float> out(count, 0.0F);
    uint32_t st = seed;
    for (size_t i = 0U; i < count; ++i) {
        out[i] = static_cast<float>(std::clamp(amp * (2.0 * u3_next_uniform(st) - 1.0), -1.0, 1.0));
    }
    return out;
}

std::vector<float> u3_add_pink_noise(const std::vector<float>& input, double snr_db, uint32_t seed) {
    double sq_sum = 0.0;
    for (float s : input) {
        sq_sum += static_cast<double>(s) * static_cast<double>(s);
    }
    const double sig_rms = std::sqrt(sq_sum / static_cast<double>(std::max<size_t>(1U, input.size())));
    const double target_rms = (sig_rms > 0.0) ? (sig_rms / std::pow(10.0, snr_db / 20.0)) : 0.01;
    std::vector<double> noise(input.size(), 0.0);
    double b0 = 0.0, b1 = 0.0, b2 = 0.0, b3 = 0.0, b4 = 0.0, b5 = 0.0, b6 = 0.0;
    uint32_t st = seed;
    double n_sq = 0.0;
    for (size_t i = 0U; i < input.size(); ++i) {
        const double u1 = std::max(1e-12, u3_next_uniform(st));
        const double u2 = u3_next_uniform(st);
        const double w = std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * 3.14159265358979323846 * u2);
        b0 = 0.99886 * b0 + w * 0.0555179;
        b1 = 0.99332 * b1 + w * 0.0750759;
        b2 = 0.96900 * b2 + w * 0.1538520;
        b3 = 0.86650 * b3 + w * 0.3104856;
        b4 = 0.55000 * b4 + w * 0.5329522;
        b5 = -0.7616 * b5 - w * 0.0168980;
        const double p = b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362;
        b6 = w * 0.115926;
        noise[i] = p;
        n_sq += p * p;
    }
    const double n_rms = std::sqrt(n_sq / static_cast<double>(std::max<size_t>(1U, noise.size())));
    const double scale = (n_rms > 1e-12) ? (target_rms / n_rms) : 0.0;
    std::vector<float> out(input.size(), 0.0F);
    for (size_t i = 0U; i < input.size(); ++i) {
        out[i] = static_cast<float>(std::clamp(static_cast<double>(input[i]) + noise[i] * scale, -1.0, 1.0));
    }
    return out;
}

std::vector<float> u3_make_strum_bar(
    const std::vector<double>& freqs,
    const std::vector<double>& beats_s,
    double duration_s = 2.0,
    double decay_rate = 3.0,
    double pluck_dur_s = 0.6
) {
    const size_t n = static_cast<size_t>(std::llround(duration_s * 48000.0));
    std::vector<float> bar(n, 0.0F);
    const std::vector<double> weights = {1.0, 0.55, 0.30, 0.18, 0.10};
    const double gain = 1.0 / static_cast<double>(freqs.size());
    for (double bt : beats_s) {
        const double dur = std::min(pluck_dur_s, std::max(0.1, duration_s - bt));
        const size_t pn = static_cast<size_t>(std::llround(dur * 48000.0));
        for (size_t s = 0U; s < freqs.size(); ++s) {
            const auto pluck = make_pluck(freqs[s], pn, weights, decay_rate);
            const size_t off = static_cast<size_t>(std::llround((bt + static_cast<double>(s) * 0.008) * 48000.0));
            const size_t limit = std::min(n, off + pluck.size());
            for (size_t i = off; i < limit; ++i) {
                bar[i] += pluck[i - off] * static_cast<float>(gain);
            }
        }
    }
    return bar;
}

std::vector<float> u3_make_fdn_reverb(const std::vector<float>& dry, double rt60_s, double drr_db) {
    const size_t delays[4] = {1399U, 1777U, 2063U, 2543U};
    double gains[4]{};
    std::vector<double> bufs[4];
    size_t ptrs[4]{0U, 0U, 0U, 0U};
    for (size_t ch = 0U; ch < 4U; ++ch) {
        gains[ch] = std::pow(10.0, -3.0 * static_cast<double>(delays[ch]) / (rt60_s * 48000.0));
        bufs[ch].assign(delays[ch], 0.0);
    }
    std::vector<double> wet(dry.size(), 0.0);
    double dry_sq = 0.0;
    double wet_sq = 0.0;
    for (size_t i = 0U; i < dry.size(); ++i) {
        const double x = static_cast<double>(dry[i]);
        const double y0 = bufs[0][ptrs[0]];
        const double y1 = bufs[1][ptrs[1]];
        const double y2 = bufs[2][ptrs[2]];
        const double y3 = bufs[3][ptrs[3]];
        const double w = 0.25 * (y0 + y1 + y2 + y3);
        wet[i] = w;
        dry_sq += x * x;
        wet_sq += w * w;
        const double half_sum = 0.5 * (y0 + y1 + y2 + y3);
        const double fb[4] = {y0 - half_sum, y1 - half_sum, y2 - half_sum, y3 - half_sum};
        for (size_t ch = 0U; ch < 4U; ++ch) {
            bufs[ch][ptrs[ch]] = x + gains[ch] * fb[ch];
            ptrs[ch] = (ptrs[ch] + 1U) % delays[ch];
        }
    }
    const double dry_rms = std::sqrt(dry_sq / static_cast<double>(dry.size()));
    const double wet_rms = std::sqrt(wet_sq / static_cast<double>(dry.size()));
    const double wg = (wet_rms > 1e-12) ? (dry_rms * std::pow(10.0, -drr_db / 20.0) / wet_rms) : 0.0;
    std::vector<float> out(dry.size(), 0.0F);
    double peak = 0.0;
    for (size_t i = 0U; i < dry.size(); ++i) {
        const double v = static_cast<double>(dry[i]) + wet[i] * wg;
        peak = std::max(peak, std::fabs(v));
        out[i] = static_cast<float>(v);
    }
    if (peak > 0.95) {
        const float norm = static_cast<float>(0.95 / peak);
        for (float& s : out) {
            s *= norm;
        }
    }
    return out;
}

std::vector<float> u3_make_clicks(const std::vector<double>& times_s, double dur_s, double click_dur_s = 0.012) {
    const size_t n = static_cast<size_t>(std::llround(dur_s * 48000.0));
    const size_t clen = static_cast<size_t>(std::llround(click_dur_s * 48000.0));
    std::vector<float> out(n, 0.0F);
    for (double t0 : times_s) {
        const size_t off = static_cast<size_t>(std::llround(t0 * 48000.0));
        for (size_t i = 0U; i < clen && off + i < n; ++i) {
            const double dt = static_cast<double>(i) / 48000.0;
            const double v = 0.85 * std::sin(2.0 * 3.14159265358979323846 * 1200.0 * dt) * std::exp(-dt / 0.003);
            out[off + i] = static_cast<float>(std::clamp(static_cast<double>(out[off + i]) + v, -1.0, 1.0));
        }
    }
    return out;
}

std::vector<float> u3_make_buzz_pluck(double freq_hz, size_t count, double buzz_hz, uint32_t seed) {
    const std::vector<double> weights = {1.0, 0.55, 0.30, 0.18, 0.10};
    const double sr = static_cast<double>(DHADAK_NATIVE_SAMPLE_RATE_HZ);
    const double nyquist = sr * 0.5;
    const size_t attack_len = static_cast<size_t>(0.004 * sr);
    std::vector<float> sig(count, 0.0F);
    uint32_t st = seed;
    double peak = 0.0;
    for (size_t i = 0U; i < count; ++i) {
        const double t = static_cast<double>(i) / sr;
        const double atk = std::min(1.0, static_cast<double>(i) / static_cast<double>(attack_len));
        const double env = atk * std::exp(-4.0 * t);
        double val = 0.0;
        for (size_t h = 0U; h < weights.size(); ++h) {
            const double hf = freq_hz * static_cast<double>(h + 1U);
            if (hf >= nyquist) {
                break;
            }
            val += weights[h] * std::sin(2.0 * 3.14159265358979323846 * hf * t);
        }
        const double rattle =
            0.35 * std::sin(2.0 * 3.14159265358979323846 * buzz_hz * t + 0.3 * u3_next_uniform(st)) +
            0.25 * std::sin(2.0 * 3.14159265358979323846 * 4190.0 * t + 0.3 * u3_next_uniform(st)) +
            0.15 * (2.0 * u3_next_uniform(st) - 1.0);
        const double s = (val + rattle * std::exp(-2.5 * t)) * env;
        sig[i] = static_cast<float>(s);
        peak = std::max(peak, std::fabs(s));
    }
    if (peak > 0.0) {
        const float scale = static_cast<float>(0.85 / peak);
        for (float& x : sig) {
            x *= scale;
        }
    }
    return sig;
}

void test_dsp_fft_helpers_and_guards() {
    CHECK(!dhadak::dsp::is_valid_hop_ms(19U));
    CHECK(dhadak::dsp::is_valid_hop_ms(20U));
    CHECK(dhadak::dsp::is_valid_hop_ms(50U));
    CHECK(!dhadak::dsp::is_valid_hop_ms(51U));
    CHECK(dhadak_dsp_expected_hop_count(2047U, 20U) == 0U);
    CHECK(dhadak_dsp_expected_hop_count(2048U, 19U) == 0U);
    CHECK(dhadak_dsp_expected_hop_count(2048U, 20U) == 1U);
    CHECK(dhadak_dsp_expected_hop_count(96000U, 20U) == 98U);
    CHECK(dhadak_dsp_expected_hop_count(96000U, 25U) == 79U);

    // Direct guard branches on flatness, Rayleigh SNR, and cosine similarity.
    std::vector<double> tiny_pow(16U, 0.0);
    std::vector<double> scratch(16U, 0.0);
    CHECK(dhadak::dsp::compute_spectral_flatness(tiny_pow, 5U, 3U) == 0.0);
    CHECK(dhadak::dsp::compute_spectral_flatness(tiny_pow, 0U, 16U) == 0.0);
    CHECK(dhadak::dsp::compute_spectral_flatness(tiny_pow, 0U, 15U) == 0.0);
    CHECK(dhadak::dsp::estimate_snr_db_rayleigh(tiny_pow, 5U, 3U, scratch) == 0.0);
    CHECK(dhadak::dsp::estimate_snr_db_rayleigh(tiny_pow, 0U, 16U, scratch) == 0.0);
    CHECK(dhadak::dsp::estimate_snr_db_rayleigh(tiny_pow, 0U, 15U, std::span<double>(scratch).first(4U)) == 0.0);
    CHECK(dhadak::dsp::estimate_snr_db_rayleigh(tiny_pow, 0U, 15U, scratch) == 0.0);
    tiny_pow[4] = 1.0;  // Single-bin pure spike -> median 0 -> est_noise <= floor -> 80 dB.
    CHECK(dhadak::dsp::estimate_snr_db_rayleigh(tiny_pow, 0U, 15U, scratch) == 80.0);
    std::fill(tiny_pow.begin(), tiny_pow.end(), 1.0);
    CHECK(dhadak::dsp::estimate_snr_db_rayleigh(tiny_pow, 0U, 15U, scratch) == 0.0);
    CHECK(std::fabs(dhadak::dsp::compute_spectral_flatness(tiny_pow, 0U, 15U) - 1.0) < 1e-9);

    std::array<double, 4> even_vals{4.0, 1.0, 3.0, 2.0};
    CHECK(std::fabs(dhadak::dsp::median_inplace(even_vals) - 2.5) < 1e-9);
    std::array<double, 5> odd_vals{9.0, 1.0, 5.0, 3.0, 7.0};
    CHECK(std::fabs(dhadak::dsp::median_inplace(odd_vals) - 5.0) < 1e-9);
    CHECK(dhadak::dsp::median_inplace(std::span<double>{}) == 0.0);
    CHECK(dhadak::dsp::q25_inplace(std::span<double>{}) == 0.0);
    CHECK(dhadak::dsp::pct_idx_inplace(std::span<double>{}, 0.5) == 0.0);
    {
        double z_rms = 9.0;
        double z_dbfs = 0.0;
        double z_peak = 9.0;
        bool z_clip = true;
        dhadak::dsp::compute_slice_stats(nullptr, 0U, 0U, z_rms, z_dbfs, z_peak, z_clip);
        CHECK(z_rms == 0.0 && z_dbfs == dhadak::dsp::kMinRmsDbfs && z_peak == 0.0 && !z_clip);
    }

    double zeros[DHADAK_DSP_CHROMA_BINS]{};
    double ones[DHADAK_DSP_CHROMA_BINS]{};
    for (double& x : ones) {
        x = 1.0;
    }
    CHECK(dhadak::dsp::cosine_similarity_12(zeros, ones) == 0.0);
    CHECK(std::fabs(dhadak::dsp::cosine_similarity_12(ones, ones) - 1.0) < 1e-9);

    // Clipping: run length >= 4 triggers clip; run length 3 and isolated peak do not.
    std::vector<float> clip_run(2048U, 0.0F);
    clip_run[10] = 0.999F;
    clip_run[11] = 0.999F;
    clip_run[12] = 0.999F;
    CHECK(!dhadak::dsp::is_slice_clipped(clip_run.data(), 0U, clip_run.size()));
    clip_run[13] = 0.999F;
    CHECK(dhadak::dsp::is_slice_clipped(clip_run.data(), 0U, clip_run.size()));
    std::vector<float> single_peak(2048U, 0.1F);
    single_peak[10] = 1.0F;
    CHECK(!dhadak::dsp::is_slice_clipped(single_peak.data(), 0U, single_peak.size()));
}

void test_dsp_features_and_onsets() {
    const std::vector<double> em_freqs = {82.41, 123.47, 164.81, 196.00, 246.94, 329.63};
    const std::vector<double> beats = {0.20, 0.65, 1.10, 1.55};
    const auto bar = u3_make_strum_bar(em_freqs, beats, 2.0, 3.0, 0.6);

    const size_t n_hops = dhadak_dsp_expected_hop_count(bar.size(), 20U);
    std::vector<dhadak_hop_features_t> hops(n_hops);
    size_t out_count = 999U;
    CHECK(dhadak_dsp_extract_features(bar.data(), bar.size(), 48000U, 20U, hops.data(), n_hops, &out_count) ==
          DHADAK_STATUS_OK);
    CHECK(out_count == n_hops);

    bool saw_centroid = false;
    bool saw_chroma = false;
    bool saw_decay = false;
    for (size_t i = 0U; i < out_count; ++i) {
        CHECK(hops[i].frame_index == i);
        CHECK(std::isfinite(hops[i].rms_dbfs) && std::isfinite(hops[i].spectral_tilt_db_oct));
        if (hops[i].spectral_centroid_hz > 100.0) {
            saw_centroid = true;
        }
        double c_sum = 0.0;
        for (double c : hops[i].harmonic_chroma) {
            c_sum += c;
        }
        if (c_sum > 0.99 && c_sum < 1.01) {
            saw_chroma = true;
        }
        if (hops[i].decay_tau_ms_proxy > 0.0) {
            saw_decay = true;
        }
    }
    CHECK(saw_centroid && saw_chroma && saw_decay);

    // 5-seed onset accuracy check across 5 distinct beat placements: hop=20 clean & 15 dB, hop=25 clean.
    double mae_sum_20_clean = 0.0;
    double mae_sum_20_noisy = 0.0;
    double mae_sum_25_clean = 0.0;
    std::vector<double> onsets(128U, 0.0);
    for (uint32_t seed = 0U; seed < 5U; ++seed) {
        const double shift_s = 0.004 * static_cast<double>(seed);
        const std::vector<double> var_beats = {
            beats[0] + shift_s, beats[1] + shift_s, beats[2] + shift_s, beats[3] + shift_s
        };
        const auto var_bar = u3_make_strum_bar(em_freqs, var_beats, 2.0, 3.0, 0.6);
        size_t o_cnt = 0U;
        CHECK(dhadak_dsp_detect_onsets(var_bar.data(), var_bar.size(), 48000U, 20U, onsets.data(), onsets.size(), &o_cnt) ==
              DHADAK_STATUS_OK);
        CHECK(o_cnt == 4U);
        for (size_t b = 0U; b < 4U && b < o_cnt; ++b) {
            mae_sum_20_clean += std::fabs(onsets[b] - var_beats[b] * 1000.0);
        }

        const auto noisy = add_white_noise(var_bar, 15.0, 900U + seed);
        CHECK(dhadak_dsp_detect_onsets(noisy.data(), noisy.size(), 48000U, 20U, onsets.data(), onsets.size(), &o_cnt) ==
              DHADAK_STATUS_OK);
        CHECK(o_cnt == 4U);
        for (size_t b = 0U; b < 4U && b < o_cnt; ++b) {
            mae_sum_20_noisy += std::fabs(onsets[b] - var_beats[b] * 1000.0);
        }

        CHECK(dhadak_dsp_detect_onsets(var_bar.data(), var_bar.size(), 48000U, 25U, onsets.data(), onsets.size(), &o_cnt) ==
              DHADAK_STATUS_OK);
        CHECK(o_cnt == 4U);
        for (size_t b = 0U; b < 4U && b < o_cnt; ++b) {
            mae_sum_25_clean += std::fabs(onsets[b] - var_beats[b] * 1000.0);
        }
    }
    CHECK((mae_sum_20_clean / 20.0) <= 25.0);
    CHECK((mae_sum_20_noisy / 20.0) <= 25.0);
    CHECK((mae_sum_25_clean / 20.0) <= 25.0);

    // Regression guard for Blocker: valid hop_ms in [43, 50] has hop_samples > kWindowSize (2048).
    // Trailing slice must clamp to count - start with zero heap over-read across all 4 entry points.
    for (uint32_t big_hop_ms : {43U, 50U}) {
        std::vector<float> zero_2048(2048U, 0.0F);
        std::vector<dhadak_hop_features_t> z_hops(4U);
        size_t z_cnt = 99U;
        CHECK(dhadak_dsp_extract_features(zero_2048.data(), zero_2048.size(), 48000U, big_hop_ms,
                                           z_hops.data(), z_hops.size(), &z_cnt) == DHADAK_STATUS_OK);
        CHECK(z_cnt == 1U && z_hops[0].rms_energy == 0.0 && z_hops[0].peak_abs == 0.0 &&
              z_hops[0].is_clipped == 0);
        CHECK(dhadak_dsp_detect_onsets(zero_2048.data(), zero_2048.size(), 48000U, big_hop_ms,
                                       onsets.data(), onsets.size(), &z_cnt) == DHADAK_STATUS_OK);
        CHECK(z_cnt == 0U);
        dhadak_bar_health_t z_bh{};
        CHECK(dhadak_dsp_evaluate_bar_health(zero_2048.data(), zero_2048.size(), 48000U, big_hop_ms,
                                             0.0, &z_bh) == DHADAK_STATUS_OK);
        CHECK(z_bh.abstain_reason == DHADAK_ABSTAIN_SILENT);
        dhadak_slot_health_t z_sh{};
        CHECK(dhadak_dsp_evaluate_slot_health(zero_2048.data(), zero_2048.size(), 48000U, big_hop_ms,
                                              0.0, 200.0, &z_sh) == DHADAK_STATUS_OK);
        CHECK(z_sh.slot_abstain_reason == DHADAK_SLOT_ABSTAIN_LOW_CONFIDENCE);

        std::vector<float> zero_tail(47800U, 0.0F);
        const size_t t_cap = dhadak_dsp_expected_hop_count(zero_tail.size(), big_hop_ms);
        std::vector<dhadak_hop_features_t> t_hops(t_cap);
        CHECK(dhadak_dsp_extract_features(zero_tail.data(), zero_tail.size(), 48000U, big_hop_ms,
                                           t_hops.data(), t_hops.size(), &z_cnt) == DHADAK_STATUS_OK);
        CHECK(z_cnt == t_cap && t_hops.back().rms_energy == 0.0 && t_hops.back().peak_abs == 0.0 &&
              t_hops.back().is_clipped == 0);
        CHECK(dhadak_dsp_detect_onsets(zero_tail.data(), zero_tail.size(), 48000U, big_hop_ms,
                                       onsets.data(), onsets.size(), &z_cnt) == DHADAK_STATUS_OK);
        CHECK(dhadak_dsp_evaluate_bar_health(zero_tail.data(), zero_tail.size(), 48000U, big_hop_ms,
                                             0.0, &z_bh) == DHADAK_STATUS_OK);
        CHECK(dhadak_dsp_evaluate_slot_health(zero_tail.data(), zero_tail.size(), 48000U, big_hop_ms,
                                              0.0, 1000.0, &z_sh) == DHADAK_STATUS_OK);
    }

    // Zero-length/short buffer returns OK with 0 hops/onsets; error paths zero outputs.
    std::vector<float> short_buf(1024U, 0.0F);
    out_count = 7U;
    CHECK(dhadak_dsp_extract_features(short_buf.data(), short_buf.size(), 48000U, 20U, hops.data(), 0U, &out_count) ==
          DHADAK_STATUS_OK);
    CHECK(out_count == 0U);
    out_count = 7U;
    CHECK(dhadak_dsp_detect_onsets(short_buf.data(), short_buf.size(), 48000U, 20U, onsets.data(), 0U, &out_count) ==
          DHADAK_STATUS_OK);
    CHECK(out_count == 0U);

    hops[0].frame_index = 42U;
    out_count = 9U;
    CHECK(dhadak_dsp_extract_features(bar.data(), bar.size(), 48000U, 20U, hops.data(), 2U, &out_count) ==
          DHADAK_STATUS_BUFFER_FULL);
    CHECK(out_count == 0U && hops[0].frame_index == 0U);
    onsets[0] = 55.0;
    out_count = 9U;
    CHECK(dhadak_dsp_detect_onsets(bar.data(), bar.size(), 48000U, 20U, onsets.data(), 1U, &out_count) ==
          DHADAK_STATUS_BUFFER_FULL);
    CHECK(out_count == 0U && onsets[0] == 0.0);

    CHECK(dhadak_dsp_extract_features(nullptr, bar.size(), 48000U, 20U, hops.data(), 2U, &out_count) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_dsp_extract_features(bar.data(), bar.size(), 48000U, 10U, hops.data(), 2U, &out_count) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_dsp_extract_features(bar.data(), bar.size(), 44100U, 20U, hops.data(), 2U, &out_count) ==
          DHADAK_STATUS_UNSUPPORTED_SAMPLE_RATE);
    CHECK(dhadak_dsp_extract_features(bar.data(), bar.size(), 48000U, 20U, nullptr, 2U, &out_count) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_dsp_detect_onsets(bar.data(), bar.size(), 48000U, 20U, nullptr, 2U, &out_count) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_dsp_detect_onsets(bar.data(), bar.size(), 48000U, 20U, onsets.data(), 2U, nullptr) ==
          DHADAK_STATUS_INVALID_ARG);
    auto nan_bar = bar;
    nan_bar.back() = std::numeric_limits<float>::quiet_NaN();
    CHECK(dhadak_dsp_extract_features(nan_bar.data(), nan_bar.size(), 48000U, 20U, hops.data(), n_hops, &out_count) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_dsp_detect_onsets(nan_bar.data(), nan_bar.size(), 48000U, 20U, onsets.data(), onsets.size(), &out_count) ==
          DHADAK_STATUS_INVALID_ARG);
}

void test_dsp_bar_and_slot_health() {
    const std::vector<double> em_freqs = {82.41, 123.47, 164.81, 196.00, 246.94, 329.63};
    const std::vector<double> beats = {0.20, 0.65, 1.10, 1.55};
    const auto dry_em = u3_make_strum_bar(em_freqs, beats, 2.0, 3.0, 0.6);

    dhadak_bar_health_t bh{};
    // Clean dry bar passes with NONE.
    CHECK(dhadak_dsp_evaluate_bar_health(dry_em.data(), dry_em.size(), 48000U, 20U, 0.0, &bh) ==
          DHADAK_STATUS_OK);
    CHECK(bh.abstain_reason == DHADAK_ABSTAIN_NONE && bh.confidence > 0.5 && bh.rt60_proxy_ms <= 450.0);

    // Silent, clipping, low SNR (broadband white), pink dry (no false HIGH_REVERB), quiet gain=0.3.
    std::vector<float> silence(48000U, 0.0F);
    CHECK(dhadak_dsp_evaluate_bar_health(silence.data(), silence.size(), 48000U, 20U, 0.0, &bh) ==
          DHADAK_STATUS_OK);
    CHECK(bh.abstain_reason == DHADAK_ABSTAIN_SILENT);

    auto clipped = dry_em;
    for (float& s : clipped) {
        s = std::clamp(s * 3.0F, -1.0F, 1.0F);
    }
    CHECK(dhadak_dsp_evaluate_bar_health(clipped.data(), clipped.size(), 48000U, 20U, 0.0, &bh) ==
          DHADAK_STATUS_OK);
    CHECK(bh.abstain_reason == DHADAK_ABSTAIN_CLIPPING && bh.clipping_flag == 1);

    const auto noise_only = u3_make_white(48000U, 0.25, 1234U);
    CHECK(dhadak_dsp_evaluate_bar_health(noise_only.data(), noise_only.size(), 48000U, 20U, 0.0, &bh) ==
          DHADAK_STATUS_OK);
    CHECK(bh.abstain_reason == DHADAK_ABSTAIN_LOW_SNR);

    const auto noisy_guitar_5db = add_white_noise(dry_em, 5.0, 1235U);
    CHECK(dhadak_dsp_evaluate_bar_health(noisy_guitar_5db.data(), noisy_guitar_5db.size(), 48000U,
                                         20U, 0.0, &bh) == DHADAK_STATUS_OK);
    CHECK(bh.abstain_reason == DHADAK_ABSTAIN_LOW_SNR && bh.snr_db < 10.0);

    const auto dry_pink = u3_add_pink_noise(dry_em, 15.0, 777U);
    CHECK(dhadak_dsp_evaluate_bar_health(dry_pink.data(), dry_pink.size(), 48000U, 20U, 0.0, &bh) ==
          DHADAK_STATUS_OK);
    CHECK(bh.abstain_reason == DHADAK_ABSTAIN_NONE);

    auto quiet_em = dry_em;
    for (float& s : quiet_em) {
        s *= 0.3F;
    }
    CHECK(dhadak_dsp_evaluate_bar_health(quiet_em.data(), quiet_em.size(), 48000U, 20U, 0.0, &bh) ==
          DHADAK_STATUS_OK);
    CHECK(bh.abstain_reason == DHADAK_ABSTAIN_NONE);

    // Dry 0.35 s room stays dry; long 1.6 s FDN triggers HIGH_REVERB.
    const auto rm035 = u3_make_fdn_reverb(dry_em, 0.35, 3.0);
    CHECK(dhadak_dsp_evaluate_bar_health(rm035.data(), rm035.size(), 48000U, 20U, 0.0, &bh) ==
          DHADAK_STATUS_OK);
    CHECK(bh.abstain_reason == DHADAK_ABSTAIN_NONE);

    const auto wet16 = u3_make_fdn_reverb(dry_em, 1.6, 3.0);
    CHECK(dhadak_dsp_evaluate_bar_health(wet16.data(), wet16.size(), 48000U, 20U, 0.0, &bh) ==
          DHADAK_STATUS_OK);
    CHECK(bh.abstain_reason == DHADAK_ABSTAIN_HIGH_REVERB && bh.rt60_proxy_ms > 650.0);

    // Flat constant-amplitude sine exercises max_atk <= 1e-9 fail-closed-to-dry guard.
    std::vector<float> flat_sine(48000U, 0.0F);
    for (size_t i = 0U; i < flat_sine.size(); ++i) {
        flat_sine[i] = static_cast<float>(0.4 * std::sin(2.0 * 3.14159265358979323846 * 220.0 * static_cast<double>(i) / 48000.0));
    }
    CHECK(dhadak_dsp_evaluate_bar_health(flat_sine.data(), flat_sine.size(), 48000U, 20U, 0.0, &bh) ==
          DHADAK_STATUS_OK);
    CHECK(bh.abstain_reason == DHADAK_ABSTAIN_NONE);

    // DETUNED exact boundary: 20.0 -> NONE, 20.1 -> DETUNED.
    CHECK(dhadak_dsp_evaluate_bar_health(dry_em.data(), dry_em.size(), 48000U, 20U, 20.0, &bh) ==
          DHADAK_STATUS_OK);
    CHECK(bh.abstain_reason == DHADAK_ABSTAIN_NONE);
    CHECK(dhadak_dsp_evaluate_bar_health(dry_em.data(), dry_em.size(), 48000U, 20U, 20.1, &bh) ==
          DHADAK_STATUS_OK);
    CHECK(bh.abstain_reason == DHADAK_ABSTAIN_DETUNED);

    // Band-limited / dithered 5 dB pink noise must stay LOW_SNR (no OLS fail-open); dry LP stays NONE.
    auto butter4_lp = [](const std::vector<float>& src, double fc_hz) {
        std::vector<double> buf(src.size(), 0.0);
        for (size_t i = 0U; i < src.size(); ++i) {
            buf[i] = static_cast<double>(src[i]);
        }
        const double w0 = 2.0 * 3.14159265358979323846 * fc_hz / 48000.0;
        const double cw = std::cos(w0);
        const double sw = std::sin(w0);
        for (double q : {0.541196100146197, 1.3065629648763766}) {
            const double alpha = sw / (2.0 * q);
            const double a0 = 1.0 + alpha;
            const double b0 = ((1.0 - cw) * 0.5) / a0;
            const double b1 = (1.0 - cw) / a0;
            const double b2 = b0;
            const double a1 = (-2.0 * cw) / a0;
            const double a2 = (1.0 - alpha) / a0;
            double x1 = 0.0, x2 = 0.0, y1 = 0.0, y2 = 0.0;
            for (double& x_ref : buf) {
                const double x = x_ref;
                const double y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
                x2 = x1;
                x1 = x;
                y2 = y1;
                y1 = y;
                x_ref = y;
            }
        }
        std::vector<float> out(src.size(), 0.0F);
        for (size_t i = 0U; i < src.size(); ++i) {
            out[i] = static_cast<float>(buf[i]);
        }
        return out;
    };
    const auto dry_lp75 = butter4_lp(dry_em, 7500.0);
    CHECK(dhadak_dsp_evaluate_bar_health(dry_lp75.data(), dry_lp75.size(), 48000U, 20U, 0.0, &bh) ==
          DHADAK_STATUS_OK);
    CHECK(bh.abstain_reason == DHADAK_ABSTAIN_NONE);

    const std::vector<float> zeros_em(dry_em.size(), 0.0F);
    const auto lp_pink = butter4_lp(u3_add_pink_noise(zeros_em, 0.0, 888U), 7500.0);
    double dry_sq = 0.0;
    double n_sq = 0.0;
    for (size_t i = 0U; i < dry_em.size(); ++i) {
        dry_sq += static_cast<double>(dry_em[i]) * static_cast<double>(dry_em[i]);
        n_sq += static_cast<double>(lp_pink[i]) * static_cast<double>(lp_pink[i]);
    }
    const double lp_gain =
        (std::sqrt(dry_sq / static_cast<double>(dry_em.size())) / std::pow(10.0, 5.0 / 20.0)) /
        std::max(1e-18, std::sqrt(n_sq / static_cast<double>(lp_pink.size())));
    std::vector<float> lp_pink_5db(dry_em.size(), 0.0F);
    std::vector<float> lp_pink_5db_dither(dry_em.size(), 0.0F);
    uint32_t dither_st = 999U;
    for (size_t i = 0U; i < dry_em.size(); ++i) {
        const double v = static_cast<double>(dry_em[i]) + static_cast<double>(lp_pink[i]) * lp_gain;
        lp_pink_5db[i] = static_cast<float>(std::clamp(v, -1.0, 1.0));
        const double d = (2.0 * u3_next_uniform(dither_st) - 1.0) * 1e-7;
        lp_pink_5db_dither[i] = static_cast<float>(std::clamp(v + d, -1.0, 1.0));
    }
    CHECK(dhadak_dsp_evaluate_bar_health(lp_pink_5db.data(), lp_pink_5db.size(), 48000U, 20U, 0.0, &bh) ==
          DHADAK_STATUS_OK);
    CHECK(bh.abstain_reason == DHADAK_ABSTAIN_LOW_SNR && bh.snr_db < 10.0);
    CHECK(dhadak_dsp_evaluate_bar_health(lp_pink_5db_dither.data(), lp_pink_5db_dither.size(),
                                         48000U, 20U, 0.0, &bh) == DHADAK_STATUS_OK);
    CHECK(bh.abstain_reason == DHADAK_ABSTAIN_LOW_SNR && bh.snr_db < 10.0);

    // Bar health invalid args zero output.
    bh.abstain_reason = DHADAK_ABSTAIN_DETUNED;
    CHECK(dhadak_dsp_evaluate_bar_health(dry_em.data(), dry_em.size(), 48000U, 20U, -1.0, &bh) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(bh.abstain_reason == 0);
    CHECK(dhadak_dsp_evaluate_bar_health(dry_em.data(), dry_em.size(), 48000U, 20U,
                                         std::numeric_limits<double>::quiet_NaN(), &bh) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_dsp_evaluate_bar_health(dry_em.data(), dry_em.size(), 48000U, 15U, 0.0, &bh) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_dsp_evaluate_bar_health(dry_em.data(), 1000U, 48000U, 20U, 0.0, &bh) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_dsp_evaluate_bar_health(dry_em.data(), dry_em.size(), 48000U, 20U, 0.0, nullptr) ==
          DHADAK_STATUS_INVALID_ARG);

    // Slot health: clean guitar, silent slot, out-of-range empty slot, broadband cough burst, speech bleed, low SNR.
    dhadak_slot_health_t sh{};
    CHECK(dhadak_dsp_evaluate_slot_health(dry_em.data(), dry_em.size(), 48000U, 20U, 200.0, 600.0, &sh) ==
          DHADAK_STATUS_OK);
    CHECK(sh.slot_abstain_reason == DHADAK_SLOT_ABSTAIN_NONE && sh.confidence > 0.4);

    CHECK(dhadak_dsp_evaluate_slot_health(silence.data(), silence.size(), 48000U, 20U, 100.0, 400.0, &sh) ==
          DHADAK_STATUS_OK);
    CHECK(sh.slot_abstain_reason == DHADAK_SLOT_ABSTAIN_LOW_CONFIDENCE && sh.hop_count > 0U);

    CHECK(dhadak_dsp_evaluate_slot_health(dry_em.data(), dry_em.size(), 48000U, 20U, 5000.0, 5500.0, &sh) ==
          DHADAK_STATUS_OK);
    CHECK(sh.slot_abstain_reason == DHADAK_SLOT_ABSTAIN_LOW_CONFIDENCE && sh.hop_count == 0U);

    auto with_cough = dry_em;
    const auto cough = u3_make_white(3840U, 0.7, 321U);  // 80 ms broadband burst
    for (size_t i = 0U; i < cough.size(); ++i) {
        with_cough[52800U + i] = std::clamp(with_cough[52800U + i] + cough[i], -1.0F, 1.0F);
    }
    CHECK(dhadak_dsp_evaluate_slot_health(with_cough.data(), with_cough.size(), 48000U, 20U, 1050.0, 1450.0, &sh) ==
          DHADAK_STATUS_OK);
    CHECK(sh.slot_abstain_reason == DHADAK_SLOT_ABSTAIN_TRANSIENT_NOISE);

    std::vector<float> speech(24000U, 0.0F);
    double ph = 0.0;
    for (size_t i = 0U; i < speech.size(); ++i) {
        const double t = static_cast<double>(i) / 48000.0;
        const double f0 = 260.0 + 95.0 * std::sin(2.0 * 3.14159265358979323846 * 3.5 * t);
        ph += 2.0 * 3.14159265358979323846 * f0 / 48000.0;
        const double env = 0.55 + 0.45 * std::sin(2.0 * 3.14159265358979323846 * 4.2 * t + 0.4);
        const double v = (std::sin(2.0 * ph) + 0.8 * std::sin(3.0 * ph) + 0.6 * std::sin(4.0 * ph) + 0.4 * std::sin(5.0 * ph)) / 2.8;
        speech[i] = static_cast<float>(0.45 * env * v);
    }
    CHECK(dhadak_dsp_evaluate_slot_health(speech.data(), speech.size(), 48000U, 20U, 50.0, 450.0, &sh) ==
          DHADAK_STATUS_OK);
    CHECK(sh.slot_abstain_reason == DHADAK_SLOT_ABSTAIN_SPEECH_BLEED);

    // Slot health invalid args.
    CHECK(dhadak_dsp_evaluate_slot_health(dry_em.data(), dry_em.size(), 48000U, 20U, 300.0, 200.0, &sh) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_dsp_evaluate_slot_health(dry_em.data(), dry_em.size(), 48000U, 20U, -1.0, 200.0, &sh) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_dsp_evaluate_slot_health(dry_em.data(), dry_em.size(), 48000U, 99U, 0.0, 200.0, &sh) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_dsp_evaluate_slot_health(dry_em.data(), dry_em.size(), 48000U, 20U, 0.0, 200.0, nullptr) ==
          DHADAK_STATUS_INVALID_ARG);

    // Message helpers including out-of-range codes.
    for (int32_t i = 0; i <= 9; ++i) {
        CHECK(std::strlen(dhadak_abstain_reason_message(i)) > 0U);
    }
    CHECK(std::strcmp(dhadak_abstain_reason_message(99), "unknown abstain reason") == 0);
    for (int32_t i = 0; i <= 3; ++i) {
        CHECK(std::strlen(dhadak_slot_abstain_reason_message(i)) > 0U);
    }
    CHECK(std::strcmp(dhadak_slot_abstain_reason_message(-1), "unknown slot abstain reason") == 0);
    for (int32_t i = 0; i <= 3; ++i) {
        CHECK(std::strlen(dhadak_articulation_message(i)) > 0U);
    }
    CHECK(std::strcmp(dhadak_articulation_message(42), "unknown articulation") == 0);
}

void test_dsp_click_cancel() {
    const std::vector<double> em_freqs = {82.41, 123.47, 164.81, 196.00, 246.94, 329.63};
    const auto guitar = u3_make_strum_bar(em_freqs, {0.20, 0.70, 1.20, 1.70}, 2.2, 3.0, 0.6);
    const auto ref4 = u3_make_clicks({0.10, 0.60, 1.10, 1.60}, 2.2);
    constexpr size_t kDelay = 1200U;  // 25 ms
    std::vector<float> mic4 = guitar;
    for (size_t i = kDelay; i < mic4.size(); ++i) {
        mic4[i] = static_cast<float>(std::clamp(static_cast<double>(mic4[i]) + 0.55 * ref4[i - kDelay], -1.0, 1.0));
    }

    auto click_residual_reduction_db = [&](const std::vector<float>& canceled) -> double {
        double e_before = 0.0;
        double e_after = 0.0;
        for (double t0 : {0.10, 0.60, 1.10, 1.60}) {
            const size_t s = static_cast<size_t>(std::llround(t0 * 48000.0)) + kDelay;
            for (size_t i = s; i < s + 576U && i < guitar.size(); ++i) {
                const double db = static_cast<double>(mic4[i]) - static_cast<double>(guitar[i]);
                const double da = static_cast<double>(canceled[i]) - static_cast<double>(guitar[i]);
                e_before += db * db;
                e_after += da * da;
            }
        }
        return 10.0 * std::log10(e_before / std::max(1e-18, e_after));
    };

    std::vector<float> out(mic4.size(), 0.0F);
    dhadak_click_cancel_stats_t stats{};
    // Auto-align 4-click cancellation achieves >= 15 dB true click residual reduction
    // (total E_mic/E_out includes preserved overlapping guitar energy).
    CHECK(dhadak_dsp_cancel_clicks(mic4.data(), mic4.size(), ref4.data(), ref4.size(), 48000U, -1, out.data(), &stats) ==
          DHADAK_STATUS_OK);
    CHECK(stats.ref_energy_active == 1 && stats.filter_applied == 1);
    CHECK(stats.estimated_reduction_db > 0.0);
    CHECK(click_residual_reduction_db(out) >= 15.0);
    CHECK(std::fabs(stats.estimated_delay_ms - 25.0) <= 1.0);

    // Explicit delay + in-place (out == mic) allowed and produces matching cancellation.
    auto inplace = mic4;
    dhadak_click_cancel_stats_t stats_ip{};
    CHECK(dhadak_dsp_cancel_clicks(inplace.data(), inplace.size(), ref4.data(), ref4.size(), 48000U,
                                   static_cast<int32_t>(kDelay), inplace.data(), &stats_ip) == DHADAK_STATUS_OK);
    CHECK(stats_ip.filter_applied == 1 && stats_ip.estimated_reduction_db > 0.0);
    CHECK(click_residual_reduction_db(inplace) >= 15.0);

    // Classical nylon E2 decay preservation across active overlapping 120 BPM click windows
    // (500 ms period stays clear of the 300 ms auto-align loopback search window).
    dhadak_instrument_profile_t nylon{};
    CHECK(dhadak_instrument_profile_get_seed("guitar_classical_nylon", &nylon) == DHADAK_STATUS_OK);
    const std::vector<double> clean_w_ny = {1.0, 0.55, 0.30, 0.18, 0.10};
    const auto nylon_e2 = make_pluck(midi_freq_ref(40), 105600U, clean_w_ny, 0.9);
    const std::vector<double> ny_clicks = {0.10, 0.60, 1.10, 1.60};
    const auto ny_ref = u3_make_clicks(ny_clicks, 2.2);
    std::vector<float> ny_mic = nylon_e2;
    for (size_t i = kDelay; i < ny_mic.size(); ++i) {
        ny_mic[i] = static_cast<float>(
            std::clamp(static_cast<double>(ny_mic[i]) + 0.5 * ny_ref[i - kDelay], -1.0, 1.0)
        );
    }
    std::vector<float> ny_out(ny_mic.size(), 0.0F);
    dhadak_click_cancel_stats_t ny_stats{};
    CHECK(dhadak_dsp_cancel_clicks(ny_mic.data(), ny_mic.size(), ny_ref.data(), ny_ref.size(),
                                   48000U, -1, ny_out.data(), &ny_stats) == DHADAK_STATUS_OK);
    CHECK(ny_stats.filter_applied == 1);
    double ny_eb = 0.0;
    double ny_ea = 0.0;
    for (double t0 : ny_clicks) {
        const size_t s = static_cast<size_t>(std::llround(t0 * 48000.0)) + kDelay;
        double g_sq = 0.0;
        double o_sq = 0.0;
        size_t w_n = 0U;
        for (size_t i = s; i < s + 576U && i < nylon_e2.size(); ++i) {
            const double db = static_cast<double>(ny_mic[i]) - static_cast<double>(nylon_e2[i]);
            const double da = static_cast<double>(ny_out[i]) - static_cast<double>(nylon_e2[i]);
            ny_eb += db * db;
            ny_ea += da * da;
            g_sq += static_cast<double>(nylon_e2[i]) * static_cast<double>(nylon_e2[i]);
            o_sq += static_cast<double>(ny_out[i]) * static_cast<double>(ny_out[i]);
            ++w_n;
        }
        const double g_rms = std::sqrt(g_sq / static_cast<double>(std::max<size_t>(1U, w_n)));
        const double o_rms = std::sqrt(o_sq / static_cast<double>(std::max<size_t>(1U, w_n)));
        CHECK(std::fabs(20.0 * std::log10(std::max(1e-12, o_rms) / std::max(1e-12, g_rms))) < 0.5);
    }
    CHECK(10.0 * std::log10(ny_eb / std::max(1e-18, ny_ea)) >= 15.0);
    dhadak_string_check_result_t ny_clean_chk{};
    dhadak_string_check_result_t ny_cancel_chk{};
    CHECK(dhadak_dsp_check_string(nylon_e2.data(), nylon_e2.size(), 48000U, &nylon, 0U,
                                  &ny_clean_chk) == DHADAK_STATUS_OK);
    CHECK(dhadak_dsp_check_string(ny_out.data(), ny_out.size(), 48000U, &nylon, 0U,
                                  &ny_cancel_chk) == DHADAK_STATUS_OK);
    CHECK(ny_clean_chk.classification == DHADAK_ARTICULATION_CLEAN &&
          ny_cancel_chk.classification == DHADAK_ARTICULATION_CLEAN);
    CHECK(std::fabs(ny_cancel_chk.measured_tau_ms - ny_clean_chk.measured_tau_ms) /
              ny_clean_chk.measured_tau_ms < 0.05);

    // 1-click (M=622) passes CV and cancels; silence/uncorrelated ref/short M<=192/impulse M=193 pass through.
    const auto ref1 = u3_make_clicks({0.10}, 1.0);
    std::vector<float> mic1(ref1.size(), 0.0F);
    for (size_t i = 480U; i < mic1.size(); ++i) {
        mic1[i] = 0.5F * ref1[i - 480U];
    }
    std::vector<float> out1(mic1.size(), 0.0F);
    CHECK(dhadak_dsp_cancel_clicks(mic1.data(), mic1.size(), ref1.data(), ref1.size(), 48000U, 480, out1.data(), &stats) ==
          DHADAK_STATUS_OK);
    CHECK(stats.filter_applied == 1 && stats.estimated_reduction_db >= 15.0);

    // Silent ref -> ref_energy_active == 0, passthrough.
    std::vector<float> silent_ref(2048U, 0.0F);
    std::vector<float> small_mic(2048U, 0.1F);
    std::vector<float> small_out(2048U, 0.0F);
    CHECK(dhadak_dsp_cancel_clicks(small_mic.data(), small_mic.size(), silent_ref.data(), silent_ref.size(),
                                   48000U, -1, small_out.data(), &stats) == DHADAK_STATUS_OK);
    CHECK(stats.ref_energy_active == 0 && stats.filter_applied == 0 && small_out[0] == 0.1F);

    // M <= 4*L (192 samples) and single impulse (M=193) fail closed.
    std::vector<float> short_ref(2048U, 0.0F);
    short_ref[100] = 0.8F;
    CHECK(dhadak_dsp_cancel_clicks(small_mic.data(), small_mic.size(), short_ref.data(), short_ref.size(),
                                   48000U, 0, small_out.data(), &stats) == DHADAK_STATUS_OK);
    CHECK(stats.filter_applied == 0);

    // Uncorrelated white ref vs guitar fails closed.
    const auto white_ref = u3_make_white(guitar.size(), 0.3, 55U);
    CHECK(dhadak_dsp_cancel_clicks(guitar.data(), guitar.size(), white_ref.data(), white_ref.size(),
                                   48000U, 0, out.data(), &stats) == DHADAK_STATUS_OK);
    CHECK(stats.filter_applied == 0);

    // mic == ref read-only allowed and dense noise reference skips O(M*L^2) fitting.
    std::vector<float> out_same(white_ref.size(), 0.0F);
    CHECK(dhadak_dsp_cancel_clicks(white_ref.data(), white_ref.size(), white_ref.data(), white_ref.size(),
                                   48000U, 0, out_same.data(), &stats) == DHADAK_STATUS_OK);
    CHECK(stats.ref_energy_active == 1 && stats.filter_applied == 0 && out_same[0] == white_ref[0]);

    // Overlap/aliasing rejections preserve input buffers and zero out_stats.
    auto alias_buf = small_mic;
    stats.filter_applied = 1;
    CHECK(dhadak_dsp_cancel_clicks(alias_buf.data(), 100U, alias_buf.data(), 100U, 48000U, 0,
                                   alias_buf.data(), &stats) == DHADAK_STATUS_INVALID_ARG);
    CHECK(stats.filter_applied == 0 && alias_buf[0] == 0.1F);
    CHECK(dhadak_dsp_cancel_clicks(alias_buf.data(), 100U, short_ref.data(), 100U, 48000U, 0,
                                   alias_buf.data() + 10U, &stats) == DHADAK_STATUS_INVALID_ARG);
    CHECK(alias_buf[10] == 0.1F);
    auto ref_alias = short_ref;
    CHECK(dhadak_dsp_cancel_clicks(alias_buf.data(), 100U, ref_alias.data(), 100U, 48000U, 0,
                                   ref_alias.data() + 10U, &stats) == DHADAK_STATUS_INVALID_ARG);
    CHECK(ref_alias[10] == short_ref[10]);

    // Invalid SR, delay_samples, mic_count=1 auto-align passthrough, NaN buffers.
    CHECK(dhadak_dsp_cancel_clicks(small_mic.data(), 100U, short_ref.data(), 100U, 44100U, 0,
                                   small_out.data(), &stats) == DHADAK_STATUS_UNSUPPORTED_SAMPLE_RATE);
    CHECK(dhadak_dsp_cancel_clicks(small_mic.data(), 100U, short_ref.data(), 100U, 48000U, -2,
                                   small_out.data(), &stats) == DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_dsp_cancel_clicks(small_mic.data(), 100U, short_ref.data(), 100U, 48000U, 100,
                                   small_out.data(), &stats) == DHADAK_STATUS_INVALID_ARG);
    float one_m = 0.5F;
    float one_r = 0.5F;
    float one_o = 0.0F;
    CHECK(dhadak_dsp_cancel_clicks(&one_m, 1U, &one_r, 1U, 48000U, -1, &one_o, &stats) == DHADAK_STATUS_OK);
    CHECK(stats.filter_applied == 0 && one_o == 0.5F);
    auto nan_mic = small_mic;
    nan_mic[5] = std::numeric_limits<float>::quiet_NaN();
    CHECK(dhadak_dsp_cancel_clicks(nan_mic.data(), nan_mic.size(), short_ref.data(), short_ref.size(),
                                   48000U, 0, small_out.data(), &stats) == DHADAK_STATUS_INVALID_ARG);
    CHECK(small_out[0] == 0.0F);
    auto nan_ref = short_ref;
    nan_ref[5] = std::numeric_limits<float>::infinity();
    CHECK(dhadak_dsp_cancel_clicks(small_mic.data(), small_mic.size(), nan_ref.data(), nan_ref.size(),
                                   48000U, 0, small_out.data(), &stats) == DHADAK_STATUS_INVALID_ARG);

    // Narrow non-multiple-of-4 spike clicks (delay=1202) and 24 kHz Nyquist bursts (delay=1201).
    std::vector<float> spike_ref(guitar.size(), 0.0F);
    for (double t0 : {0.10, 0.45, 0.80, 1.15, 1.50}) {
        spike_ref[static_cast<size_t>(std::llround(t0 * 48000.0))] = 0.85F;
    }
    std::vector<float> spike_mic = guitar;
    for (size_t i = 1202U; i < spike_mic.size(); ++i) {
        spike_mic[i] = static_cast<float>(
            std::clamp(static_cast<double>(spike_mic[i]) + 0.55 * spike_ref[i - 1202U], -1.0, 1.0)
        );
    }
    std::vector<float> spike_out(spike_mic.size(), 0.0F);
    CHECK(dhadak_dsp_cancel_clicks(spike_mic.data(), spike_mic.size(), spike_ref.data(),
                                   spike_ref.size(), 48000U, -1, spike_out.data(), &stats) ==
          DHADAK_STATUS_OK);
    CHECK(stats.filter_applied == 1);

    std::vector<float> nyq_ref(guitar.size(), 0.0F);
    for (double t0 : {0.10, 0.60, 1.10, 1.60}) {
        const size_t base = static_cast<size_t>(std::llround(t0 * 48000.0));
        for (size_t k = 0U; k < 16U; ++k) {
            nyq_ref[base + k] = (k % 2U == 0U) ? 0.85F : -0.85F;
        }
    }
    std::vector<float> nyq_mic = guitar;
    for (size_t i = 1201U; i < nyq_mic.size(); ++i) {
        nyq_mic[i] = static_cast<float>(
            std::clamp(static_cast<double>(nyq_mic[i]) + 0.55 * nyq_ref[i - 1201U], -1.0, 1.0)
        );
    }
    std::vector<float> nyq_out(nyq_mic.size(), 0.0F);
    CHECK(dhadak_dsp_cancel_clicks(nyq_mic.data(), nyq_mic.size(), nyq_ref.data(), nyq_ref.size(),
                                   48000U, -1, nyq_out.data(), &stats) == DHADAK_STATUS_OK);
    CHECK(stats.filter_applied == 1);

    // Quiet 4-click bleed (gain=0.15, delay=1200) with loud beat-0 1200 Hz distractor at lag=7200.
    std::vector<float> dist_mic = guitar;
    for (size_t i = kDelay; i < dist_mic.size(); ++i) {
        dist_mic[i] = static_cast<float>(
            std::clamp(static_cast<double>(dist_mic[i]) + 0.15 * ref4[i - kDelay], -1.0, 1.0)
        );
    }
    const size_t dist_off = static_cast<size_t>(std::llround(0.10 * 48000.0)) + 7200U;
    for (size_t k = 0U; k < 576U && dist_off + k < dist_mic.size(); ++k) {
        const double dt = static_cast<double>(k) / 48000.0;
        const double burst =
            0.9 * std::sin(2.0 * 3.14159265358979323846 * 1200.0 * dt) * std::exp(-dt / 0.004);
        dist_mic[dist_off + k] =
            static_cast<float>(std::clamp(static_cast<double>(dist_mic[dist_off + k]) + burst, -1.0, 1.0));
    }
    std::vector<float> dist_out(dist_mic.size(), 0.0F);
    CHECK(dhadak_dsp_cancel_clicks(dist_mic.data(), dist_mic.size(), ref4.data(), ref4.size(),
                                   48000U, -1, dist_out.data(), &stats) == DHADAK_STATUS_OK);
    CHECK(stats.filter_applied == 1 && std::fabs(stats.estimated_delay_ms - 25.0) <= 1.0);
}

void test_dsp_string_check() {
    dhadak_instrument_profile_t guitar{};
    dhadak_instrument_profile_t uke{};
    CHECK(dhadak_instrument_profile_get_seed("guitar_steel_standard", &guitar) == DHADAK_STATUS_OK);
    CHECK(dhadak_instrument_profile_get_seed("uke_concert_high_g_reentrant", &uke) == DHADAK_STATUS_OK);
    constexpr size_t kLen = 19200U;  // 0.4 s
    const std::vector<double> clean_w = {1.0, 0.55, 0.30, 0.18, 0.10};
    const std::vector<double> miss_w = {0.05, 0.70, 0.55, 0.35, 0.20};

    dhadak_string_check_result_t res{};
    // Clean all 6 guitar strings + missing fundamental E2 + noisy clean 15 dB.
    for (uint32_t i = 0U; i < 6U; ++i) {
        const auto sig = make_pluck(midi_freq_ref(guitar.midi_tuning[i]), kLen, clean_w, 3.0);
        CHECK(dhadak_dsp_check_string(sig.data(), sig.size(), 48000U, &guitar, i, &res) == DHADAK_STATUS_OK);
        CHECK(res.classification == DHADAK_ARTICULATION_CLEAN && res.abstain_reason == DHADAK_ABSTAIN_NONE);
        CHECK(res.confidence >= 0.5);
    }
    const auto miss_e2 = make_pluck(midi_freq_ref(40), kLen, miss_w, 3.0);
    CHECK(dhadak_dsp_check_string(miss_e2.data(), miss_e2.size(), 48000U, &guitar, 0U, &res) == DHADAK_STATUS_OK);
    CHECK(res.classification == DHADAK_ARTICULATION_CLEAN);
    const auto noisy_e2 = add_white_noise(make_pluck(midi_freq_ref(40), kLen, clean_w, 3.0), 15.0, 42U);
    CHECK(dhadak_dsp_check_string(noisy_e2.data(), noisy_e2.size(), 48000U, &guitar, 0U, &res) == DHADAK_STATUS_OK);
    CHECK(res.classification == DHADAK_ARTICULATION_CLEAN);

    // BUZZ across E2, A2, D3, G3, E4 (2730 Hz) + B3 (2850 Hz non-coincident) + uke G4.
    for (uint32_t i : {0U, 1U, 2U, 3U, 5U}) {
        const auto buzz = u3_make_buzz_pluck(midi_freq_ref(guitar.midi_tuning[i]), kLen, 2730.0, 100U + i);
        CHECK(dhadak_dsp_check_string(buzz.data(), buzz.size(), 48000U, &guitar, i, &res) == DHADAK_STATUS_OK);
        CHECK(res.classification == DHADAK_ARTICULATION_BUZZ && res.rattle_ratio_2_6khz >= 0.015);
    }
    // Auto-match (-1) recovers missing-fundamental E2 and non-coincident B3 buzz.
    CHECK(dhadak_dsp_check_string(miss_e2.data(), miss_e2.size(), 48000U, &guitar, -1, &res) == DHADAK_STATUS_OK);
    CHECK(res.classification == DHADAK_ARTICULATION_CLEAN && res.expected_tau_ms == guitar.decay_tau_ms[0]);
    CHECK(res.matched_string_index == 0);
    const auto b3_buzz = u3_make_buzz_pluck(midi_freq_ref(59), kLen, 2850.0, 200U);
    CHECK(dhadak_dsp_check_string(b3_buzz.data(), b3_buzz.size(), 48000U, &guitar, 4, &res) == DHADAK_STATUS_OK);
    CHECK(res.classification == DHADAK_ARTICULATION_BUZZ && res.matched_string_index == 4);
    CHECK(dhadak_dsp_check_string(b3_buzz.data(), b3_buzz.size(), 48000U, &guitar, -1, &res) == DHADAK_STATUS_OK);
    CHECK(res.classification == DHADAK_ARTICULATION_BUZZ && res.expected_tau_ms == guitar.decay_tau_ms[4]);
    CHECK(res.matched_string_index == 4);
    const auto uke_buzz = u3_make_buzz_pluck(midi_freq_ref(67), kLen, 2730.0, 300U);
    CHECK(dhadak_dsp_check_string(uke_buzz.data(), uke_buzz.size(), 48000U, &uke, 0U, &res) == DHADAK_STATUS_OK);
    CHECK(res.classification == DHADAK_ARTICULATION_BUZZ);

    // DEAD string (fast decay, intermediate decay < 120 ms, and missing upper harmonics) + ABSTAIN.
    const auto dead_e2 = make_pluck(midi_freq_ref(40), kLen, clean_w, 22.0);
    CHECK(dhadak_dsp_check_string(dead_e2.data(), dead_e2.size(), 48000U, &guitar, 0U, &res) == DHADAK_STATUS_OK);
    CHECK(res.classification == DHADAK_ARTICULATION_DEAD && res.confidence >= 0.5);

    dhadak_instrument_profile_t nylon_sc{};
    CHECK(dhadak_instrument_profile_get_seed("guitar_classical_nylon", &nylon_sc) == DHADAK_STATUS_OK);
    const auto inter_dead = make_pluck(midi_freq_ref(40), kLen, clean_w, 10.0);
    CHECK(dhadak_dsp_check_string(inter_dead.data(), inter_dead.size(), 48000U, &nylon_sc, 0U, &res) ==
          DHADAK_STATUS_OK);
    CHECK(res.classification == DHADAK_ARTICULATION_DEAD && res.decay_ratio >= 0.08 &&
          res.decay_ratio < 0.25 && res.measured_tau_ms < 120.0);

    std::vector<float> pure_f0(kLen, 0.0F);
    for (size_t i = 0U; i < kLen; ++i) {
        const double t = static_cast<double>(i) / 48000.0;
        pure_f0[i] = static_cast<float>(0.7 * std::sin(2.0 * 3.14159265358979323846 * midi_freq_ref(40) * t) *
                                        std::exp(-2.0 * t));
    }
    CHECK(dhadak_dsp_check_string(pure_f0.data(), pure_f0.size(), 48000U, &guitar, 0U, &res) ==
          DHADAK_STATUS_OK);
    CHECK(res.classification == DHADAK_ARTICULATION_DEAD && res.upper_harmonic_ratio < 0.04 &&
          res.decay_ratio < 0.55);

    auto check_abstain_zeroed = [&](dhadak_abstain_reason_t expected_reason) {
        CHECK(res.classification == DHADAK_ARTICULATION_ABSTAIN);
        CHECK(res.abstain_reason == expected_reason);
        CHECK(res.expected_tau_ms == guitar.decay_tau_ms[0]);
        CHECK(res.measured_tau_ms == 0.0 && res.decay_ratio == 0.0 && res.rattle_ratio_2_6khz == 0.0 &&
              res.fundamental_salience == 0.0 && res.upper_harmonic_ratio == 0.0 && res.confidence == 0.0);
    };
    std::vector<float> sil(kLen, 0.0F);
    CHECK(dhadak_dsp_check_string(sil.data(), sil.size(), 48000U, &guitar, 0U, &res) == DHADAK_STATUS_OK);
    check_abstain_zeroed(DHADAK_ABSTAIN_SILENT);

    std::vector<float> clip(kLen, 0.999F);
    CHECK(dhadak_dsp_check_string(clip.data(), clip.size(), 48000U, &guitar, 0U, &res) == DHADAK_STATUS_OK);
    check_abstain_zeroed(DHADAK_ABSTAIN_CLIPPING);

    const auto noise = u3_make_white(kLen, 0.3, 888U);
    CHECK(dhadak_dsp_check_string(noise.data(), noise.size(), 48000U, &guitar, 0U, &res) == DHADAK_STATUS_OK);
    check_abstain_zeroed(DHADAK_ABSTAIN_LOW_SNR);

    // Wrong-string / octave / harmonic pitches (E3, B3, E4, G#4, C#5) MUST ABSTAIN against E2 (0).
    for (int wrong_midi : {52, 59, 64, 68, 73}) {
        const auto wrong_pitch = make_pluck(midi_freq_ref(wrong_midi), kLen, clean_w, 3.0);
        CHECK(dhadak_dsp_check_string(wrong_pitch.data(), wrong_pitch.size(), 48000U, &guitar, 0, &res) ==
              DHADAK_STATUS_OK);
        check_abstain_zeroed(DHADAK_ABSTAIN_LOW_CONFIDENCE);
    }

    // Subnormal decay_tau_ms overflows decay_ratio -> fail closed to ABSTAIN/LOW_CONFIDENCE.
    dhadak_instrument_profile_t subnormal_prof = guitar;
    subnormal_prof.decay_tau_ms[0] = 1e-320;
    const auto clean_e2_sub = make_pluck(midi_freq_ref(40), kLen, clean_w, 3.0);
    CHECK(dhadak_dsp_check_string(clean_e2_sub.data(), clean_e2_sub.size(), 48000U,
                                  &subnormal_prof, 0U, &res) == DHADAK_STATUS_OK);
    CHECK(res.classification == DHADAK_ARTICULATION_ABSTAIN &&
          res.abstain_reason == DHADAK_ABSTAIN_LOW_CONFIDENCE &&
          res.expected_tau_ms == subnormal_prof.decay_tau_ms[0] && res.measured_tau_ms == 0.0 &&
          res.confidence == 0.0);

    // Invalid args.
    CHECK(dhadak_dsp_check_string(sil.data(), sil.size(), 48000U, &guitar, 0, nullptr) == DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_dsp_check_string(sil.data(), sil.size(), 48000U, nullptr, 0, &res) == DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_dsp_check_string(sil.data(), sil.size(), 48000U, &guitar, -2, &res) == DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_dsp_check_string(sil.data(), sil.size(), 48000U, &guitar, 6, &res) == DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_dsp_check_string(sil.data(), 5999U, 48000U, &guitar, 0U, &res) == DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_dsp_check_string(sil.data(), sil.size(), 44100U, &guitar, 0U, &res) ==
          DHADAK_STATUS_UNSUPPORTED_SAMPLE_RATE);
}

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

dhadak_chord_voicing_t u4_make_chord(const int32_t frets6[6]) {
    const int32_t tuning[6] = {40, 45, 50, 55, 59, 64};
    dhadak_chord_voicing_t c{};
    c.voicing_count = 1U;
    for (int s = 0; s < 6; ++s) {
        c.frets[0][s] = frets6[s];
        if (frets6[s] >= 0) {
            c.pitch_class_mask |= (1U << ((tuning[s] + frets6[s]) % 12));
        }
    }
    return c;
}

void u4_mix_chord(
    std::vector<float>& buf,
    const dhadak_instrument_profile_t& prof,
    const int32_t frets[6],
    double onset_s,
    bool upstroke,
    double gain = 1.0,
    double spread_s = 0.008,
    double decay_rate = 3.0,
    double pluck_dur_s = 0.55,
    bool buzz = false,
    int omit_string = -1,
    int stray_string = -1,
    double fade_out_s = 0.0
) {
    const std::vector<double> w = {1.0, 0.55, 0.30, 0.18, 0.10};
    std::vector<int> active;
    for (int s = 0; s < 6; ++s) {
        if (s == omit_string) {
            continue;
        }
        if (frets[s] >= 0 || s == stray_string) {
            active.push_back(s);
        }
    }
    if (upstroke) {
        std::reverse(active.begin(), active.end());
    }
    if (active.empty()) {
        return;
    }
    const double per_gain = (0.85 * gain) / static_cast<double>(active.size());
    const size_t p_len = static_cast<size_t>(pluck_dur_s * 48000.0);
    for (size_t idx = 0U; idx < active.size(); ++idx) {
        const int s = active[idx];
        const int f = (frets[s] >= 0) ? frets[s] : 0;
        const double freq = midi_freq_ref(prof.midi_tuning[s] + prof.capo_fret + f);
        std::vector<float> pluck =
            buzz ? u3_make_buzz_pluck(freq, p_len, 2730.0, 500U + static_cast<uint32_t>(s))
                 : make_pluck(freq, p_len, w, decay_rate);
        const size_t off = static_cast<size_t>(std::llround((onset_s + static_cast<double>(idx) * spread_s) * 48000.0));
        const size_t fade_len = (fade_out_s > 0.0) ? static_cast<size_t>(fade_out_s * 48000.0) : 0U;
        for (size_t i = 0U; i < pluck.size() && off + i < buf.size(); ++i) {
            double fade = 1.0;
            if (fade_len > 0U && pluck.size() - 1U - i < fade_len) {
                fade = static_cast<double>(pluck.size() - 1U - i) / static_cast<double>(fade_len);
            }
            buf[off + i] = static_cast<float>(
                static_cast<double>(buf[off + i]) + static_cast<double>(pluck[i]) * fade * per_gain
            );
        }
    }
}

void u4_mix_chuck(std::vector<float>& buf, double onset_s, double tau_ms, double peak_dbfs, uint32_t seed) {
    const size_t start = static_cast<size_t>(std::llround(onset_s * 48000.0));
    const double peak = std::pow(10.0, peak_dbfs / 20.0);
    const double tau_s = tau_ms * 0.001;
    uint32_t st = seed;
    auto rand_u = [&]() -> double {
        st = st * 1664525U + 1013904223U;
        return (static_cast<double>(st >> 8U) / static_cast<double>(0x01000000U)) * 2.0 - 1.0;
    };
    const size_t atk = 96U;
    for (size_t i = 0U; start + i < buf.size(); ++i) {
        const double t = static_cast<double>(i) / 48000.0;
        const double env = std::min(1.0, static_cast<double>(i) / static_cast<double>(atk)) * std::exp(-t / tau_s);
        if (i > atk && env < 1e-5) {
            break;
        }
        const double v = env * (0.95 * rand_u() + 0.05 * std::sin(2.0 * 3.141592653589793 * 1800.0 * t));
        buf[start + i] = static_cast<float>(std::clamp(static_cast<double>(buf[start + i]) + peak * v, -1.0, 1.0));
    }
}

void u4_mix_cough(std::vector<float>& buf, double onset_s, double dur_s, double amp, uint32_t seed) {
    const size_t start = static_cast<size_t>(std::llround(onset_s * 48000.0));
    const size_t len = static_cast<size_t>(std::llround(dur_s * 48000.0));
    uint32_t st = seed;
    auto rand_u = [&]() -> double {
        st = st * 1664525U + 1013904223U;
        return (static_cast<double>(st >> 8U) / static_cast<double>(0x01000000U)) * 2.0 - 1.0;
    };
    for (size_t i = 0U; i < len && start + i < buf.size(); ++i) {
        const double env = std::sqrt(std::sin(3.141592653589793 * static_cast<double>(i) / static_cast<double>(std::max<size_t>(1U, len - 1U))));
        buf[start + i] = static_cast<float>(std::clamp(static_cast<double>(buf[start + i]) + amp * env * rand_u(), -1.0, 1.0));
    }
}

dhadak_strum_bar_request_t u4_base_req(const dhadak_chord_voicing_t& chord, uint32_t slots = 4U) {
    dhadak_strum_bar_request_t req{};
    std::strcpy(req.exercise_id, "u4_test_001");
    req.bar_index = 0U;
    req.meter_num = 4U;
    req.meter_den = 4U;
    req.hop_ms = 20U;
    req.target_bpm = 120.0;
    req.swing_ratio = 0.50;
    req.bar_start_ms = 0.0;
    req.bar_duration_ms = 2000.0;
    req.loopback_offset_ms = 0.0;
    req.loopback_source = DHADAK_LOOPBACK_CHIRP_SAFE_DB;
    req.tuning_offset_cents_max = 0.0;
    req.expected_slot_count = slots;
    for (uint32_t i = 0U; i < slots; ++i) {
        req.expected_slots[i].beat_position = static_cast<double>(i);
        req.expected_slots[i].subdivision = DHADAK_SUBDIV_QUARTER;
        req.expected_slots[i].expected_direction = (i % 2U == 0U) ? DHADAK_STROKE_DOWN : DHADAK_STROKE_UP;
        req.expected_slots[i].gesture = DHADAK_GESTURE_STRUM;
        req.expected_slots[i].accent = DHADAK_ACCENT_NORMAL;
        req.expected_slots[i].chord = chord;
    }
    return req;
}

void test_strum_scorer_names_and_validation() {
    CHECK(std::strcmp(dhadak_loopback_source_name(0), "chirp_safe_db") == 0);
    CHECK(std::strcmp(dhadak_loopback_source_name(1), "driver_reported_usb_di") == 0);
    CHECK(std::strcmp(dhadak_loopback_source_name(2), "os_latency_fallback") == 0);
    CHECK(dhadak_loopback_source_name(-1) == nullptr && dhadak_loopback_source_name(3) == nullptr);

    CHECK(std::strcmp(dhadak_abstain_reason_name(0), "NONE") == 0);
    CHECK(std::strcmp(dhadak_abstain_reason_name(9), "LOW_CONFIDENCE") == 0);
    CHECK(dhadak_abstain_reason_name(-1) == nullptr && dhadak_abstain_reason_name(10) == nullptr);

    CHECK(std::strcmp(dhadak_slot_abstain_reason_name(0), "NONE") == 0);
    CHECK(std::strcmp(dhadak_slot_abstain_reason_name(3), "SLOT_LOW_CONFIDENCE") == 0);
    CHECK(dhadak_slot_abstain_reason_name(-1) == nullptr && dhadak_slot_abstain_reason_name(4) == nullptr);

    CHECK(std::strcmp(dhadak_timing_drift_label_name(0), "on_time") == 0);
    CHECK(std::strcmp(dhadak_timing_drift_label_name(1), "slight_rush") == 0);
    CHECK(std::strcmp(dhadak_timing_drift_label_name(5), "uneven_groove") == 0);
    CHECK(dhadak_timing_drift_label_name(-1) == nullptr && dhadak_timing_drift_label_name(6) == nullptr);

    CHECK(std::strcmp(dhadak_stroke_label_name(0), "none") == 0);
    CHECK(std::strcmp(dhadak_stroke_label_name(1), "D") == 0);
    CHECK(std::strcmp(dhadak_stroke_label_name(6), "palm_mute") == 0);
    CHECK(dhadak_stroke_label_name(-1) == nullptr && dhadak_stroke_label_name(7) == nullptr);

    CHECK(std::strcmp(dhadak_stroke_articulation_name(0), "clean") == 0);
    CHECK(std::strcmp(dhadak_stroke_articulation_name(6), "missed") == 0);
    CHECK(dhadak_stroke_articulation_name(-1) == nullptr && dhadak_stroke_articulation_name(7) == nullptr);

    dhadak_instrument_profile_t guitar{};
    CHECK(dhadak_instrument_profile_get_seed("guitar_steel_standard", &guitar) == DHADAK_STATUS_OK);
    const int32_t em[6] = {0, 2, 2, 0, 0, 0};
    const auto em_chord = u4_make_chord(em);
    std::vector<float> audio(96000U, 0.0F);
    dhadak_telemetry_frame_t out{};
    auto expect_invalid = [&](const dhadak_strum_bar_request_t& bad) {
        out.bar_index = 999U;
        CHECK(dhadak_strum_score_bar(audio.data(), audio.size(), 48000U, &guitar, &bad, &out) ==
              DHADAK_STATUS_INVALID_ARG);
        CHECK(out.bar_index == 0U);
    };

    const auto ok_req = u4_base_req(em_chord);
    CHECK(dhadak_strum_score_bar(audio.data(), audio.size(), 48000U, &guitar, &ok_req, nullptr) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_strum_score_bar(audio.data(), audio.size(), 48000U, nullptr, &ok_req, &out) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_strum_score_bar(audio.data(), audio.size(), 48000U, &guitar, nullptr, &out) ==
          DHADAK_STATUS_INVALID_ARG);
    CHECK(dhadak_strum_score_bar(audio.data(), audio.size(), 44100U, &guitar, &ok_req, &out) ==
          DHADAK_STATUS_UNSUPPORTED_SAMPLE_RATE);
    CHECK(dhadak_strum_score_bar(audio.data(), 1024U, 48000U, &guitar, &ok_req, &out) ==
          DHADAK_STATUS_INVALID_ARG);
    dhadak_instrument_profile_t bad_prof = guitar;
    bad_prof.string_count = 0U;
    CHECK(dhadak_strum_score_bar(audio.data(), audio.size(), 48000U, &bad_prof, &ok_req, &out) ==
          DHADAK_STATUS_INVALID_ARG);

    std::vector<float> too_long(48000U * 60U + 1U, 0.0F);
    CHECK(dhadak_strum_score_bar(too_long.data(), too_long.size(), 48000U, &guitar, &ok_req, &out) ==
          DHADAK_STATUS_INVALID_ARG);

    auto r = ok_req;
    r.exercise_id[0] = '\0';
    expect_invalid(r);
    r = ok_req;
    std::memset(r.exercise_id, 'a', sizeof(r.exercise_id));
    expect_invalid(r);
    r = ok_req;
    r.exercise_id[2] = '/';
    expect_invalid(r);
    r = ok_req;
    r.meter_num = 0U;
    expect_invalid(r);
    r = ok_req;
    r.meter_den = 3U;
    expect_invalid(r);
    r = ok_req;
    r.hop_ms = 19U;
    expect_invalid(r);
    r = ok_req;
    r.target_bpm = 19.9;
    expect_invalid(r);
    r = ok_req;
    r.target_bpm = 300.1;
    expect_invalid(r);
    r = ok_req;
    r.swing_ratio = 0.49;
    expect_invalid(r);
    r = ok_req;
    r.swing_ratio = 0.68;
    expect_invalid(r);
    r = ok_req;
    r.bar_start_ms = -1.0;
    expect_invalid(r);
    r = ok_req;
    r.bar_duration_ms = 0.0;
    expect_invalid(r);
    r = ok_req;
    r.bar_duration_ms = 30000.1;
    expect_invalid(r);
    r = ok_req;
    r.loopback_offset_ms = -0.1;
    expect_invalid(r);
    r = ok_req;
    r.loopback_offset_ms = 30000.01;
    expect_invalid(r);
    r = ok_req;
    r.loopback_offset_ms = 2000.0;
    expect_invalid(r);
    r = ok_req;
    r.bar_start_ms = 1500.0;
    r.loopback_offset_ms = 600.0;
    expect_invalid(r);
    r = ok_req;
    r.tuning_offset_cents_max = -0.1;
    expect_invalid(r);
    r = ok_req;
    r.tuning_offset_cents_max = 1200.01;
    expect_invalid(r);
    r = ok_req;
    r.loopback_source = 3;
    expect_invalid(r);
    r = ok_req;
    r.has_prev_chord = 2;
    expect_invalid(r);
    r = ok_req;
    r.has_prev_chord = 1;
    r.prev_chord.pitch_class_mask = 0U;
    expect_invalid(r);
    r = ok_req;
    r.expected_slot_count = 0U;
    expect_invalid(r);
    r = ok_req;
    r.expected_slot_count = 33U;
    expect_invalid(r);
    r = ok_req;
    r.expected_slots[1].beat_position = 0.0;
    expect_invalid(r);
    r = ok_req;
    r.expected_slots[0].subdivision = 9;
    expect_invalid(r);
    r = ok_req;
    r.expected_slots[0].accent = 9;
    expect_invalid(r);
    r = ok_req;
    r.expected_slots[0].gesture = DHADAK_GESTURE_CHUCK;
    r.expected_slots[0].expected_direction = DHADAK_STROKE_DOWN;
    expect_invalid(r);
    r = ok_req;
    r.expected_slots[0].gesture = DHADAK_GESTURE_PALM_MUTE;
    r.expected_slots[0].expected_direction = DHADAK_STROKE_UP;
    expect_invalid(r);
    r = ok_req;
    r.expected_slots[0].gesture = 99;
    expect_invalid(r);
    r = ok_req;
    r.expected_slots[0].chord.pitch_class_mask = 0x1000U;
    expect_invalid(r);
    r = ok_req;
    r.expected_slots[0].chord.voicing_count = 9U;
    expect_invalid(r);
    r = ok_req;
    r.expected_slots[0].chord.frets[0][0] = -2;
    expect_invalid(r);
    r = ok_req;
    r.expected_slots[0].beat_position = 10.0;
    expect_invalid(r);

    // Subtraction-overflow guard when fret_range_max is near INT32_MAX [m7-R].
    dhadak_instrument_profile_t extreme_prof = guitar;
    extreme_prof.fret_range_max = std::numeric_limits<int32_t>::max();
    r = ok_req;
    r.expected_slots[0].chord.frets[0][0] = 100;
    CHECK(dhadak_strum_score_bar(audio.data(), audio.size(), 48000U, &extreme_prof, &r, &out) ==
          DHADAK_STATUS_INVALID_ARG);

    // Boundary tuning_offset_cents_max == 1200.0 with audible audio emits DETUNED.
    std::vector<float> loud_audio(96000U, 0.0F);
    u4_mix_chord(loud_audio, guitar, em, 0.0, false);
    r = ok_req;
    r.tuning_offset_cents_max = 1200.0;
    CHECK(dhadak_strum_score_bar(loud_audio.data(), loud_audio.size(), 48000U, &guitar, &r, &out) ==
          DHADAK_STATUS_OK);
    CHECK(out.abstain_reason == DHADAK_ABSTAIN_DETUNED && out.confidence == 0.0);

    // Unused tail slots and prev_chord when has_prev_chord == 0 are ignored.
    r = ok_req;
    r.has_prev_chord = 0;
    r.prev_chord.pitch_class_mask = 0xFFFFU;
    r.expected_slots[31].beat_position = -999.0;
    r.expected_slots[0].chord.frets[0][11] = 99999;
    CHECK(dhadak_strum_score_bar(loud_audio.data(), loud_audio.size(), 48000U, &guitar, &r, &out) ==
          DHADAK_STATUS_OK);
}

void test_strum_scorer_behavior_and_edge_cases() {
    dhadak_instrument_profile_t guitar{};
    dhadak_instrument_profile_t nylon{};
    dhadak_instrument_profile_t uke{};
    CHECK(dhadak_instrument_profile_get_seed("guitar_steel_standard", &guitar) == DHADAK_STATUS_OK);
    CHECK(dhadak_instrument_profile_get_seed("guitar_classical_nylon", &nylon) == DHADAK_STATUS_OK);
    CHECK(dhadak_instrument_profile_get_seed("uke_concert_high_g_reentrant", &uke) == DHADAK_STATUS_OK);

    const int32_t em[6] = {0, 2, 2, 0, 0, 0};
    const int32_t g1[6] = {3, 2, 0, 0, 0, 3};
    const int32_t g2[6] = {3, 2, 0, 0, 3, 3};
    const int32_t d[6] = {-1, -1, 0, 2, 3, 2};
    const auto em_c = u4_make_chord(em);
    const auto g_c = u4_make_chord(g1);
    const auto d_c = u4_make_chord(d);
    dhadak_telemetry_frame_t frame{};

    // 1. Loopback = 118.4 ms (no double subtraction) + D/U direction + 2 reordered voicings -> null switch delay.
    dhadak_chord_voicing_t g_two_a = g_c;
    g_two_a.voicing_count = 2U;
    std::memcpy(g_two_a.frets[1], g2, sizeof(g2));
    dhadak_chord_voicing_t g_two_b = g_two_a;
    std::memcpy(g_two_b.frets[0], g2, sizeof(g2));
    std::memcpy(g_two_b.frets[1], g1, sizeof(g1));
    std::vector<float> buf(static_cast<size_t>(2.5 * 48000.0), 0.0F);
    for (int i = 0; i < 4; ++i) {
        u4_mix_chord(buf, guitar, g1, 0.1184 + 0.5 * i, (i % 2) == 1, 1.0, 0.008);
    }
    auto req = u4_base_req(g_two_a, 4U);
    req.loopback_offset_ms = 118.4;
    req.expected_slots[1].chord = g_two_b;
    req.expected_slots[3].chord = g_two_b;
    CHECK(dhadak_strum_score_bar(buf.data(), buf.size(), 48000U, &guitar, &req, &frame) ==
          DHADAK_STATUS_OK);
    CHECK(frame.abstain_reason == DHADAK_ABSTAIN_NONE);
    CHECK(frame.has_chord_switch_delay == 0 && frame.has_wrist_vision_summary == 0);
    CHECK(std::fabs(frame.loopback_offset_ms - 118.4) < 1e-6);
    CHECK(std::fabs(frame.timing_drift.mean_ms) <= 10.0);
    CHECK(frame.timing_drift.label == DHADAK_DRIFT_ON_TIME);
    CHECK(frame.stroke_event_count == 4U);
    CHECK(frame.stroke_events[0].detected == DHADAK_STROKE_DOWN);
    CHECK(frame.stroke_events[1].detected == DHADAK_STROKE_UP);

    // 1b. [Blocker 1] Clean G alternate voicing (3, 2, 0, 0, 3, 3) on Down & Up strokes
    //     for both dual-voicing G and sole-voicing G-alt must not flag strings_missing (e.g., D4).
    {
        std::vector<float> gab(static_cast<size_t>(1.2 * 48000.0), 0.0F);
        u4_mix_chord(gab, guitar, g2, 0.0, false, 1.0, 0.008, 3.0, 0.35);
        u4_mix_chord(gab, guitar, g2, 0.5, true, 1.0, 0.008, 3.0, 0.35);
        const auto g_alt_only = u4_make_chord(g2);
        for (const auto& ch : {g_two_a, g_alt_only}) {
            auto greq = u4_base_req(ch, 2U);
            greq.bar_duration_ms = 1000.0;
            CHECK(dhadak_strum_score_bar(gab.data(), gab.size(), 48000U, &guitar, &greq, &frame) ==
                  DHADAK_STATUS_OK);
            CHECK(frame.abstain_reason == DHADAK_ABSTAIN_NONE);
            CHECK(frame.stroke_event_count == 2U);
            CHECK(frame.stroke_events[0].detected == DHADAK_STROKE_DOWN);
            CHECK(frame.stroke_events[1].detected == DHADAK_STROKE_UP);
            CHECK(frame.stroke_events[0].articulation == DHADAK_STROKE_ART_CLEAN);
            CHECK(frame.stroke_events[1].articulation == DHADAK_STROKE_ART_CLEAN);
            CHECK(frame.stroke_events[0].strings_missing_count == 0U);
            CHECK(frame.stroke_events[1].strings_missing_count == 0U);
            CHECK(frame.stroke_events[0].extra_open_strings_count == 0U);
            CHECK(frame.stroke_events[1].extra_open_strings_count == 0U);
        }
    }

    // 2. [B1 / Major 1 / Blocker 2] 120 BPM swung-16th (fade-out avoids step clicks) +
    //    dry straight/swung 120 BPM 16th bars with natural 0.45 s tails (no false HIGH_REVERB).
    std::vector<float> sw(static_cast<size_t>(2.2 * 48000.0), 0.0F);
    req = u4_base_req(em_c, 4U);
    req.swing_ratio = 0.67;
    const double beats[4] = {0.0, 0.25, 0.5, 0.75};
    const double times_s[4] = {0.0, 0.5 * 0.67 * 0.5, 0.5 * 0.5, (0.5 + 0.5 * 0.67) * 0.5};
    for (int i = 0; i < 4; ++i) {
        req.expected_slots[i].beat_position = beats[i];
        req.expected_slots[i].subdivision = DHADAK_SUBDIV_SIXTEENTH;
        u4_mix_chord(sw, guitar, em, times_s[i], (i % 2) == 1, 1.0, 0.008, 3.0, 0.075, false, -1, -1, 0.010);
    }
    CHECK(dhadak_strum_score_bar(sw.data(), sw.size(), 48000U, &guitar, &req, &frame) == DHADAK_STATUS_OK);
    CHECK(frame.abstain_reason == DHADAK_ABSTAIN_NONE);
    CHECK(frame.stroke_event_count == 4U);
    for (uint32_t i = 0U; i < 4U; ++i) {
        CHECK(frame.stroke_events[i].detected == ((i % 2U == 0U) ? DHADAK_STROKE_DOWN : DHADAK_STROKE_UP));
        CHECK(std::fabs(frame.stroke_events[i].onset_err_ms) <= 20.0);
    }
    for (double swing : {0.50, 0.67}) {
        std::vector<float> ring16(static_cast<size_t>(2.2 * 48000.0), 0.0F);
        auto r16 = u4_base_req(em_c, 4U);
        r16.swing_ratio = swing;
        const double r_times[4] = {0.0, 0.5 * swing * 0.5, 0.5 * 0.5, (0.5 + 0.5 * swing) * 0.5};
        for (int i = 0; i < 4; ++i) {
            r16.expected_slots[i].beat_position = beats[i];
            r16.expected_slots[i].subdivision = DHADAK_SUBDIV_SIXTEENTH;
            u4_mix_chord(ring16, guitar, em, r_times[i], (i % 2) == 1, 1.0, 0.008, 3.0, 0.45);
        }
        CHECK(dhadak_strum_score_bar(ring16.data(), ring16.size(), 48000U, &guitar, &r16, &frame) ==
              DHADAK_STATUS_OK);
        CHECK(frame.abstain_reason == DHADAK_ABSTAIN_NONE);
        CHECK(frame.rt60_proxy_ms <= 450.0);
        CHECK(frame.stroke_event_count == 4U);
        for (uint32_t i = 0U; i < 4U; ++i) {
            CHECK(std::fabs(frame.stroke_events[i].onset_err_ms) <= 30.0);
        }
    }

    // 3. [M1-R] Chuck tau=20ms @ -6dBFS, tau=30ms @ -12dBFS, tau=45ms @ -12dBFS + secondary knock rejection.
    struct ChuckCase { double tau; double db; };
    for (const ChuckCase cc : {ChuckCase{20.0, -6.0}, ChuckCase{30.0, -12.0}, ChuckCase{45.0, -12.0}}) {
        std::vector<float> cb(static_cast<size_t>(1.5 * 48000.0), 0.0F);
        u4_mix_chord(cb, guitar, em, 0.0, false, 1.0, 0.008, 3.0, 0.45);
        u4_mix_chuck(cb, 0.5, cc.tau, cc.db, 77U);
        auto creq = u4_base_req(em_c, 2U);
        creq.bar_duration_ms = 1000.0;
        creq.expected_slots[1].gesture = DHADAK_GESTURE_CHUCK;
        creq.expected_slots[1].expected_direction = DHADAK_STROKE_CHUCK;
        CHECK(dhadak_strum_score_bar(cb.data(), cb.size(), 48000U, &guitar, &creq, &frame) == DHADAK_STATUS_OK);
        CHECK(frame.stroke_events[1].detected == DHADAK_STROKE_CHUCK);
        CHECK(frame.stroke_events[1].articulation == DHADAK_STROKE_ART_CHUCK);
        CHECK(frame.stroke_events[1].slot_abstain_reason == DHADAK_SLOT_ABSTAIN_NONE);
    }
    // Clean chuck at 0.50 s followed by slightly rushed (-15 ms) next Em beat MUST reward CHUCK.
    {
        std::vector<float> rb(static_cast<size_t>(1.7 * 48000.0), 0.0F);
        u4_mix_chord(rb, guitar, em, 0.0, false, 1.0, 0.008, 3.0, 0.45);
        u4_mix_chuck(rb, 0.5, 30.0, -12.0, 81U);
        u4_mix_chord(rb, guitar, em, 0.985, false, 1.0, 0.008, 3.0, 0.45);
        auto rreq = u4_base_req(em_c, 3U);
        rreq.bar_duration_ms = 1500.0;
        rreq.expected_slots[1].gesture = DHADAK_GESTURE_CHUCK;
        rreq.expected_slots[1].expected_direction = DHADAK_STROKE_CHUCK;
        CHECK(dhadak_strum_score_bar(rb.data(), rb.size(), 48000U, &guitar, &rreq, &frame) == DHADAK_STATUS_OK);
        CHECK(frame.stroke_events[1].detected == DHADAK_STROKE_CHUCK);
        CHECK(frame.stroke_events[1].articulation == DHADAK_STROKE_ART_CHUCK);
        CHECK(frame.stroke_events[1].slot_abstain_reason == DHADAK_SLOT_ABSTAIN_NONE);
        CHECK(frame.stroke_events[2].onset_err_ms < -5.0);
    }
    // Chuck followed by secondary knock at +110 ms (hop_ms = 20 and 50) MUST emit TRANSIENT_NOISE.
    for (uint32_t h_ms : {20U, 50U}) {
        std::vector<float> kb(static_cast<size_t>(1.5 * 48000.0), 0.0F);
        u4_mix_chord(kb, guitar, em, 0.0, false);
        u4_mix_chuck(kb, 0.5, 30.0, -12.0, 88U);
        u4_mix_cough(kb, 0.61, 0.05, 0.08, 99U);
        auto kreq = u4_base_req(em_c, 2U);
        kreq.hop_ms = h_ms;
        kreq.bar_duration_ms = 1000.0;
        kreq.expected_slots[1].gesture = DHADAK_GESTURE_CHUCK;
        kreq.expected_slots[1].expected_direction = DHADAK_STROKE_CHUCK;
        CHECK(dhadak_strum_score_bar(kb.data(), kb.size(), 48000U, &guitar, &kreq, &frame) == DHADAK_STATUS_OK);
        CHECK(frame.stroke_events[1].slot_abstain_reason == DHADAK_SLOT_ABSTAIN_TRANSIENT_NOISE);
    }
    // On-beat symmetric 80 ms cough inside GESTURE_CHUCK MUST remain TRANSIENT_NOISE.
    {
        std::vector<float> sym(static_cast<size_t>(1.5 * 48000.0), 0.0F);
        u4_mix_chord(sym, guitar, em, 0.0, false);
        u4_mix_cough(sym, 0.5, 0.08, 0.55, 111U);
        auto sreq = u4_base_req(em_c, 2U);
        sreq.bar_duration_ms = 1000.0;
        sreq.expected_slots[1].gesture = DHADAK_GESTURE_CHUCK;
        sreq.expected_slots[1].expected_direction = DHADAK_STROKE_CHUCK;
        CHECK(dhadak_strum_score_bar(sym.data(), sym.size(), 48000U, &guitar, &sreq, &frame) == DHADAK_STATUS_OK);
        CHECK(frame.stroke_events[1].slot_abstain_reason == DHADAK_SLOT_ABSTAIN_TRANSIENT_NOISE);
    }

    // 4. [B2] Overflow: 32 expected + 40 extra = 72 -> capped at 64 (32 expected + 32 extras).
    {
        std::vector<float> ov(static_cast<size_t>(13.0 * 48000.0), 0.0F);
        auto oreq = u4_base_req(em_c, 32U);
        oreq.target_bpm = 240.0;  // 250 ms per beat
        oreq.bar_duration_ms = 12500.0;
        for (uint32_t i = 0U; i < 32U; ++i) {
            oreq.expected_slots[i].beat_position = static_cast<double>(i);
            u4_mix_chord(ov, guitar, em, 0.25 * static_cast<double>(i), false, 0.7, 0.002, 12.0, 0.12);
        }
        for (uint32_t e = 0U; e < 40U; ++e) {
            u4_mix_chuck(ov, 8.05 + 0.10 * static_cast<double>(e), 12.0, -8.0, 300U + e);
        }
        CHECK(dhadak_strum_score_bar(ov.data(), ov.size(), 48000U, &guitar, &oreq, &frame) == DHADAK_STATUS_OK);
        CHECK(frame.stroke_event_count == 64U);
    }

    // 5. [m5-R] hop_count == 0 guard (bar_start_ms=25, bar_duration_ms=40, hop_ms=50, 1 slot).
    {
        std::vector<float> h0(static_cast<size_t>(0.5 * 48000.0), 0.0F);
        u4_mix_chord(h0, guitar, em, 0.025, false);
        auto hreq = u4_base_req(em_c, 1U);
        hreq.hop_ms = 50U;
        hreq.target_bpm = 300.0;
        hreq.bar_start_ms = 25.0;
        hreq.bar_duration_ms = 40.0;
        hreq.expected_slots[0].beat_position = 0.0;
        hreq.expected_slots[0].subdivision = DHADAK_SUBDIV_SIXTEENTH;
        CHECK(dhadak_strum_score_bar(h0.data(), h0.size(), 48000U, &guitar, &hreq, &frame) == DHADAK_STATUS_OK);
        CHECK(frame.stroke_events[0].slot_abstain_reason == DHADAK_SLOT_ABSTAIN_LOW_CONFIDENCE);
        CHECK(std::fabs(frame.stroke_events[0].rms_rel_db - (-60.0)) < 1e-6);
    }

    // 6. Re-entrant high-G uke + extreme MIDI >= 110 -> direction_unknown; capo_fret=5 D chord.
    {
        std::vector<float> ub(static_cast<size_t>(1.0 * 48000.0), 0.0F);
        const int32_t u_c[6] = {0, 0, 0, 3, 0, 0};
        dhadak_chord_voicing_t uc{};
        uc.voicing_count = 1U;
        for (int s = 0; s < 4; ++s) {
            uc.frets[0][s] = u_c[s];
            uc.pitch_class_mask |= (1U << ((uke.midi_tuning[s] + u_c[s]) % 12));
        }
        const auto p0 = make_pluck(midi_freq_ref(67), 24000U, {1.0, 0.5, 0.25}, 4.0);
        for (size_t i = 0U; i < p0.size(); ++i) {
            ub[i] = p0[i];
        }
        auto ureq = u4_base_req(uc, 1U);
        ureq.bar_duration_ms = 800.0;
        CHECK(dhadak_strum_score_bar(ub.data(), ub.size(), 48000U, &uke, &ureq, &frame) == DHADAK_STATUS_OK);
        CHECK(frame.stroke_events[0].detected == DHADAK_STROKE_DIRECTION_UNKNOWN);

        dhadak_instrument_profile_t hi = guitar;
        hi.midi_tuning[0] = 110;
        for (int s = 1; s < 6; ++s) {
            hi.midi_tuning[s] = 112 + s;
        }
        auto hfreq = u4_base_req(em_c, 1U);
        hfreq.bar_duration_ms = 800.0;
        CHECK(dhadak_strum_score_bar(ub.data(), ub.size(), 48000U, &hi, &hfreq, &frame) == DHADAK_STATUS_OK);
        CHECK(frame.stroke_events[0].detected == DHADAK_STROKE_DIRECTION_UNKNOWN);

        dhadak_instrument_profile_t capo5{};
        CHECK(dhadak_instrument_profile_with_overrides(&guitar, 5, DHADAK_HANDEDNESS_LEFT, &capo5) == DHADAK_STATUS_OK);
        std::vector<float> db(static_cast<size_t>(1.0 * 48000.0), 0.0F);
        u4_mix_chord(db, capo5, d, 0.05, false, 1.0, 0.010);
        auto dreq = u4_base_req(d_c, 1U);
        dreq.bar_duration_ms = 800.0;
        CHECK(dhadak_strum_score_bar(db.data(), db.size(), 48000U, &capo5, &dreq, &frame) == DHADAK_STATUS_OK);
        CHECK(frame.capo_fret == 5 && frame.stroke_events[0].detected == DHADAK_STROKE_DOWN);
    }

    // 7. Em missing B3/E4 on steel & nylon + stray open E2 on D + SILENT/CLIPPING/LOW_SNR bars.
    {
        for (const auto& prof : {guitar, nylon}) {
            std::vector<float> mb(static_cast<size_t>(1.0 * 48000.0), 0.0F);
            u4_mix_chord(mb, prof, em, 0.0, false, 1.0, 0.008, 3.0, 0.55, false, 4, -1);
            auto mreq = u4_base_req(em_c, 1U);
            mreq.bar_duration_ms = 800.0;
            CHECK(dhadak_strum_score_bar(mb.data(), mb.size(), 48000U, &prof, &mreq, &frame) == DHADAK_STATUS_OK);
            bool saw_b3 = false;
            for (uint32_t k = 0U; k < frame.stroke_events[0].strings_missing_count; ++k) {
                saw_b3 |= (frame.stroke_events[0].strings_missing[k] == 4U);
            }
            CHECK(saw_b3);
        }
        std::vector<float> stb(static_cast<size_t>(1.5 * 48000.0), 0.0F);
        u4_mix_chord(stb, guitar, d, 0.0, false, 1.0, 0.008, 3.0, 0.55, false, -1, 0);
        u4_mix_chord(stb, guitar, d, 0.5, true, 1.0, 0.008, 3.0, 0.55);
        auto streq = u4_base_req(d_c, 2U);
        streq.bar_duration_ms = 1000.0;
        CHECK(dhadak_strum_score_bar(stb.data(), stb.size(), 48000U, &guitar, &streq, &frame) == DHADAK_STATUS_OK);
        CHECK(frame.stroke_event_count >= 1U &&
              frame.stroke_events[0].extra_open_strings_count >= 1U &&
              frame.stroke_events[0].extra_open_strings[0] == 0U);

        std::vector<float> sil(48000U, 0.0F);
        auto sreq = u4_base_req(em_c, 1U);
        sreq.bar_duration_ms = 800.0;
        CHECK(dhadak_strum_score_bar(sil.data(), sil.size(), 48000U, &guitar, &sreq, &frame) == DHADAK_STATUS_OK);
        CHECK(frame.abstain_reason == DHADAK_ABSTAIN_SILENT && frame.stroke_event_count == 0U);
        std::vector<float> clip(48000U, 0.999F);
        CHECK(dhadak_strum_score_bar(clip.data(), clip.size(), 48000U, &guitar, &sreq, &frame) == DHADAK_STATUS_OK);
        CHECK(frame.abstain_reason == DHADAK_ABSTAIN_CLIPPING && frame.clipping_flag == 1);
        const auto noise = u3_make_white(48000U, 0.3, 44U);
        CHECK(dhadak_strum_score_bar(noise.data(), noise.size(), 48000U, &guitar, &sreq, &frame) == DHADAK_STATUS_OK);
        CHECK(frame.abstain_reason == DHADAK_ABSTAIN_LOW_SNR);
    }
}

}  // namespace

int main() {
    test_spsc_wrap_bounds_and_zero_init();
    test_zero_heap_allocations_on_push_pop();
    test_concurrent_spsc_and_control_handshake();
    test_session_policies_and_timestamp_rules();
    test_loopback_estimator();
    test_c_api_null_and_invalid_guards();
    test_instrument_profile_seeds_and_zero_alloc();
    test_instrument_profile_validation_rejections();
    test_tuner_strings_missing_fundamental_and_capo();
    test_tuner_classification_and_fail_closed();
    test_tuner_noisy_low_strings_snr_regression();
    test_dsp_fft_helpers_and_guards();
    test_dsp_features_and_onsets();
    test_dsp_bar_and_slot_health();
    test_dsp_click_cancel();
    test_dsp_string_check();
    test_strum_scorer_names_and_validation();
    test_strum_scorer_behavior_and_edge_cases();
    if (g_failures > 0) {
        std::cerr << "tutorcore_tests FAILED with " << g_failures << " failure(s).\n";
        return 1;
    }
    std::cout << "tutorcore_tests PASSED (all checks green).\n";
    return 0;
}
