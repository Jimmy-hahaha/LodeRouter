cmake_minimum_required(VERSION 3.20)

project(LodeRouter
    VERSION 1.0.0
    DESCRIPTION "A category-aware LLM model router"
    LANGUAGES CXX
)

# ───────── Global settings ─────────
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS
        Debug Release RelWithDebInfo MinSizeRel)
endif()

# ───────── Options ─────────
set(LODEROUTER_LINKER "auto" CACHE STRING
    "Linker backend: auto | mold | default")
set_property(CACHE LODEROUTER_LINKER PROPERTY STRINGS auto mold default)

option(LODEROUTER_USE_PCH "Enable precompiled headers" ON)
option(LODEROUTER_STATIC "Link a mostly static binary (where the toolchain supports it)" OFF)

if(LODEROUTER_STATIC)
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -static-libstdc++ -static-libgcc")
    message(STATUS "Static:  libstdc++/libgcc are linked statically")
endif()

# ───────── Linker selection (mold with graceful fallback) ─────────
set(_loderouter_use_mold FALSE)

if(LODEROUTER_LINKER STREQUAL "mold")
    find_program(MOLD_EXECUTABLE mold)
    if(NOT MOLD_EXECUTABLE)
        message(FATAL_ERROR
            "LODEROUTER_LINKER=mold requested, but mold was not found. "
            "Install mold or configure with -DLODEROUTER_LINKER=default.")
    endif()
    set(_loderouter_use_mold TRUE)
    message(STATUS "Linker: mold (forced) -> ${MOLD_EXECUTABLE}")

elseif(LODEROUTER_LINKER STREQUAL "auto")
    if(UNIX AND NOT APPLE)
        find_program(MOLD_EXECUTABLE mold)
        if(MOLD_EXECUTABLE)
            set(_loderouter_use_mold TRUE)
            message(STATUS "Linker: mold (auto)   -> ${MOLD_EXECUTABLE}")
        else()
            message(STATUS "Linker: system default (mold not found)")
        endif()
    else()
        message(STATUS "Linker: system default (mold unsupported on this platform)")
    endif()

elseif(LODEROUTER_LINKER STREQUAL "default")
    message(STATUS "Linker: system default (requested)")

else()
    message(FATAL_ERROR
        "Unknown LODEROUTER_LINKER='${LODEROUTER_LINKER}'. "
        "Valid values: auto | mold | default.")
endif()

if(_loderouter_use_mold)
    if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.29")
        set(CMAKE_LINKER_TYPE MOLD)
    else()
        add_link_options("-fuse-ld=mold")
    endif()
endif()

# ───────── Targets ─────────
add_executable(LodeRouter
    src/main.cpp
)

# ───────── Precompiled headers (opt-in) ─────────
if(LODEROUTER_USE_PCH)
    target_precompile_headers(LodeRouter
        PRIVATE
            <iostream>
            <string>
            <string_view>
            <vector>
            <memory>
            <unordered_map>
            <optional>
            <functional>
    )
    message(STATUS "PCH:     enabled")
else()
    message(STATUS "PCH:     disabled")
endif()

# ───────── Dependencies ─────────
find_package(Threads REQUIRED)
find_package(OpenSSL REQUIRED)
find_package(fmt CONFIG QUIET)

foreach(_target LodeRouter)
    target_include_directories(${_target}
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_link_libraries(${_target}
        PRIVATE
            Threads::Threads
            OpenSSL::SSL
            OpenSSL::Crypto
            $<$<BOOL:${fmt_FOUND}>:fmt::fmt>
    )
endforeach()

# ───────── Laya judge backend (local ONNX judge, pure C++ runtime) ─────────
# The C++ runtime lives in-tree at laya/cpp (next to the exported model
# artifacts). A sibling checkout at ../laya/cpp is still honoured, so the
# standalone project can live outside this repository.
set(LAYA_DIR "" CACHE PATH
    "Directory of the laya C++ project (contains CMakeLists.txt, laya.cpp, laya.h); auto-detected when empty")

if(LAYA_DIR STREQUAL "")
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/laya/cpp/CMakeLists.txt")
        set(LAYA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/laya/cpp")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../laya/cpp/CMakeLists.txt")
        set(LAYA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../laya/cpp")
    endif()
endif()

if(NOT EXISTS "${LAYA_DIR}/CMakeLists.txt")
    message(FATAL_ERROR
        "laya project not found (tried 'laya/cpp' and '../laya/cpp'). "
        "Restore the in-tree laya/cpp project or configure with -DLAYA_DIR=<path to laya/cpp>.")
endif()

add_subdirectory("${LAYA_DIR}" "${CMAKE_BINARY_DIR}/laya" EXCLUDE_FROM_ALL)

# ───────── Build-time default for the laya model dir (auto-detection fallback) ─────────
set(LAYA_MODEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/laya" CACHE PATH
    "laya ONNX model directory used as the build-time default for auto-detection")
get_filename_component(LAYA_MODEL_DIR "${LAYA_MODEL_DIR}" ABSOLUTE)

# ───────── Vela judge backend (ONNX Runtime encoder) ─────────
# Imported targets are directory-scoped, so the package is also looked up here
# (laya's subdirectory creates its own target internally). A manual probe keeps
# builds working when only headers/libraries are installed (no CMake config).
find_package(onnxruntime CONFIG QUIET)

if(NOT TARGET onnxruntime::onnxruntime)
    find_path(LODEROUTER_ORT_INCLUDE_DIR
        NAMES onnxruntime_cxx_api.h
        HINTS /usr/local/include/onnxruntime /usr/include/onnxruntime /opt/homebrew/include/onnxruntime
    )
    find_library(LODEROUTER_ORT_LIBRARY
        NAMES onnxruntime
        HINTS /usr/local/lib /usr/lib /opt/homebrew/lib
    )
    if(LODEROUTER_ORT_INCLUDE_DIR AND LODEROUTER_ORT_LIBRARY)
        add_library(loderouter_onnxruntime UNKNOWN IMPORTED)
        set_target_properties(loderouter_onnxruntime PROPERTIES
            IMPORTED_LOCATION "${LODEROUTER_ORT_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${LODEROUTER_ORT_INCLUDE_DIR}"
        )
        set(_loderouter_ort_target loderouter_onnxruntime)
    else()
        message(FATAL_ERROR
            "ONNX Runtime was not found for the Vela judge. Install the onnxruntime "
            "development package or configure with -Donnxruntime_DIR=<prefix>/lib/cmake/onnxruntime.")
    endif()
else()
    set(_loderouter_ort_target onnxruntime::onnxruntime)
endif()

target_link_libraries(LodeRouter PRIVATE laya ${_loderouter_ort_target})
target_compile_definitions(LodeRouter PRIVATE
    LODEROUTER_LAYA_MODEL_DIR="${LAYA_MODEL_DIR}"
)

message(STATUS "laya:    ${LAYA_DIR}")
message(STATUS "laya model default: ${LAYA_MODEL_DIR}")
