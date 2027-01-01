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
#include "spsc_ring_buffer.hpp"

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

}  // namespace

int main() {
    test_spsc_wrap_bounds_and_zero_init();
    test_zero_heap_allocations_on_push_pop();
    test_concurrent_spsc_and_control_handshake();
    test_session_policies_and_timestamp_rules();
    test_loopback_estimator();
    test_c_api_null_and_invalid_guards();
    if (g_failures > 0) {
        std::cerr << "tutorcore_tests FAILED with " << g_failures << " failure(s).\n";
        return 1;
    }
    std::cout << "tutorcore_tests PASSED (all checks green).\n";
    return 0;
}
