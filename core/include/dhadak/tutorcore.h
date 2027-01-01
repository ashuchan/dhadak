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

#ifdef __cplusplus
}
#endif

#endif /* DHADAK_TUTORCORE_H */
