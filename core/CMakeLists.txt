cmake_minimum_required(VERSION 3.18)
project(dhadak_tutorcore LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

option(DHADAK_ENABLE_SANITIZERS "Enable ASan + UBSan on non-Windows GCC/Clang" OFF)
option(DHADAK_ENABLE_TSAN "Enable ThreadSanitizer on non-Windows GCC/Clang" OFF)
option(DHADAK_ENABLE_COVERAGE "Enable gcov line/branch coverage on non-Windows GCC/Clang" OFF)

find_package(Threads REQUIRED)

add_library(tutorcore SHARED
    src/loopback_estimator.cpp
    src/audio_capture_engine.cpp
    src/instrument_profile.cpp
    src/tuner_engine.cpp
    src/dsp_fft.cpp
    src/dsp_features.cpp
    src/dsp_health_gate.cpp
    src/dsp_click_cancel.cpp
    src/dsp_string_check.cpp
    src/strum_align.cpp
    src/strum_chord.cpp
    src/strum_direction.cpp
    src/strum_articulation.cpp
    src/strum_scorer.cpp
    src/tutorcore_c_api.cpp
)

target_include_directories(tutorcore
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_compile_definitions(tutorcore PRIVATE DHADAK_TUTORCORE_BUILDING)

if(MSVC)
    target_compile_options(tutorcore PRIVATE /W4)
else()
    target_compile_options(tutorcore PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(WIN32)
    # Match tutorcore.dll naming across GNU (zig c++), MinGW, and MSVC toolchains.
    set_target_properties(tutorcore PROPERTIES PREFIX "")
endif()

add_executable(tutorcore_tests
    tests/test_tutorcore.cpp
    src/dsp_fft.cpp
)

target_link_libraries(tutorcore_tests
    PRIVATE
        tutorcore
        Threads::Threads
)

target_include_directories(tutorcore_tests
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

if(MSVC)
    target_compile_options(tutorcore_tests PRIVATE /W4)
else()
    target_compile_options(tutorcore_tests PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(DHADAK_ENABLE_SANITIZERS AND NOT WIN32)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        set(DHADAK_SAN_FLAGS
            -fsanitize=address,undefined
            -fno-sanitize-recover=undefined
            -fno-omit-frame-pointer
            -g
        )
        target_compile_options(tutorcore PRIVATE ${DHADAK_SAN_FLAGS})
        target_link_options(tutorcore PRIVATE ${DHADAK_SAN_FLAGS})
        target_compile_options(tutorcore_tests PRIVATE ${DHADAK_SAN_FLAGS})
        target_link_options(tutorcore_tests PRIVATE ${DHADAK_SAN_FLAGS})
    endif()
endif()

if(DHADAK_ENABLE_TSAN AND NOT WIN32)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        set(DHADAK_TSAN_FLAGS
            -fsanitize=thread
            -fno-omit-frame-pointer
            -g
        )
        target_compile_options(tutorcore PRIVATE ${DHADAK_TSAN_FLAGS})
        target_link_options(tutorcore PRIVATE ${DHADAK_TSAN_FLAGS})
        target_compile_options(tutorcore_tests PRIVATE ${DHADAK_TSAN_FLAGS})
        target_link_options(tutorcore_tests PRIVATE ${DHADAK_TSAN_FLAGS})
    endif()
endif()

if(DHADAK_ENABLE_COVERAGE AND NOT WIN32)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        set(DHADAK_COV_FLAGS --coverage -O0 -g)
        target_compile_options(tutorcore PRIVATE ${DHADAK_COV_FLAGS})
        target_link_options(tutorcore PRIVATE --coverage)
        target_compile_options(tutorcore_tests PRIVATE ${DHADAK_COV_FLAGS})
        target_link_options(tutorcore_tests PRIVATE --coverage)
    endif()
endif()
