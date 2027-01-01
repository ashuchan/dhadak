#include <algorithm>
#include <atomic>
#include <cmath>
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
    if (g_failures > 0) {
        std::cerr << "tutorcore_tests FAILED with " << g_failures << " failure(s).\n";
        return 1;
    }
    std::cout << "tutorcore_tests PASSED (all checks green).\n";
    return 0;
}
