cmake_minimum_required(VERSION 3.18)
project(dhadak LANGUAGES CXX)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/core/CMakeLists.txt")
    add_subdirectory(core)
endif()
