# psprecomp — a static-recompilation toolkit for PlayStation Portable games.
#
# This file builds two things:
#   1. the `psprecomp` runtime static library — what recompiled game code links
#      against (CPU state, memory map, semantic helpers)
#   2. `allegrexrecomp` — the tool that turns a PSP module into C
#
# A game repo consumes this repo as a git submodule and does:
#     add_subdirectory(psprecomp)
#     add_subdirectory(games/<game>)
# and links its host against the `psprecomp` target.
#
# The core has no external dependencies on purpose. SDL2 and friends only ever
# appear behind an opt-in option, so a fresh clone builds with nothing installed.

cmake_minimum_required(VERSION 3.16)
project(psprecomp C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

if(MSVC)
    add_compile_options(/W3)
    # /MP: the generated corpus is hundreds of translation units, and building
    # them one at a time is the slowest part of the loop. No /bigobj -- the
    # emitter splits its output, so no single unit is large enough to need it.
    add_compile_options(/MP)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
else()
    add_compile_options(-Wall -Wextra -Wno-unused-parameter)
endif()

# --- the runtime library ------------------------------------------------------

add_library(psprecomp STATIC
    src/log.c
    src/cpu.c
    src/mem.c
    src/dispatch.c
    src/ctors.c
    src/render.c
    src/hfps.c
    src/render_vulkan.c
    src/tex_png.c
    src/tex_upscale.c
    src/tex_compress.c
    src/vfpu.c
    src/traps.c
    src/window.c
    src/module.c
    src/hle/hle.c
    src/hle/sysmem.c
    src/hle/threadman.c
    src/hle/power.c
    src/hle/intrman.c
    src/hle/display.c
    src/hle/ge.c
    src/hle/sascore.c
    src/hle/iofilemgr.c
    src/hle/misc.c
    src/hle/audio_hist.c
    src/hle/perf.c
    src/platform.c
)

target_include_directories(psprecomp PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# Runtime VFPU helpers use libm on Unix; propagate it to static-library users.
if(UNIX)
    target_link_libraries(psprecomp PUBLIC m)
endif()

# Real scheduling is experimental; the existing inline model stays the default.
option(PSPRECOMP_REAL_THREADS "Enable experimental cooperative host-thread scheduling" OFF)
target_compile_definitions(psprecomp PUBLIC
    PSPRECOMP_REAL_THREADS=$<BOOL:${PSPRECOMP_REAL_THREADS}>
)
if(WIN32)
    target_link_libraries(psprecomp PUBLIC xinput9_1_0)   # the window's controller input
endif()

# SDL2 window/input backend. Opt-in so the core keeps building with nothing
# installed. Windows uses it too: audio already goes through SDL2 there, and
# one window/input path is less to get wrong.
option(PSPRECOMP_SDL2 "Build the SDL2 window backend (Linux, macOS, Windows, Android)" OFF)
if(PSPRECOMP_SDL2)
    target_compile_definitions(psprecomp PUBLIC PSPRECOMP_SDL2=1)
    if(ANDROID AND SDL2_INCLUDE_DIR AND SDL2_LIBRARY)
        target_include_directories(psprecomp PUBLIC ${SDL2_INCLUDE_DIR})
        target_link_libraries(psprecomp PUBLIC ${SDL2_LIBRARY})
    else()
        find_package(SDL2 REQUIRED)
        if(TARGET SDL2::SDL2)
            target_link_libraries(psprecomp PUBLIC SDL2::SDL2)
        else()
            target_include_directories(psprecomp PUBLIC ${SDL2_INCLUDE_DIRS})
            target_link_libraries(psprecomp PUBLIC ${SDL2_LIBRARIES})
        endif()
    endif()
endif()
if(ANDROID)
    target_link_libraries(psprecomp PUBLIC log android)
endif()
option(PSPRECOMP_VULKAN "Build the Vulkan render backend" OFF)
if(PSPRECOMP_VULKAN)
    find_library(VULKAN_LIBRARY NAMES vulkan vulkan-1 REQUIRED)
    target_compile_definitions(psprecomp PUBLIC PSPRECOMP_VULKAN=1)
    target_link_libraries(psprecomp PUBLIC ${VULKAN_LIBRARY})
endif()

if(PSPRECOMP_REAL_THREADS AND WIN32)
    target_link_libraries(psprecomp PUBLIC winmm)   # timeBeginPeriod
endif()
if(PSPRECOMP_REAL_THREADS AND NOT WIN32)
    find_package(Threads REQUIRED)
    target_link_libraries(psprecomp PUBLIC Threads::Threads)
endif()

# --- the recompiler -----------------------------------------------------------

# The recompiler runs on the build machine by default. A cross build reuses
# the C that a native build already generated (EMOTIONALSENSE_GEN_DIR), unless
# PSPRECOMP_BUILD_RECOMPILER=ON is requested (e.g. for on-device Android builds).
if(CMAKE_CROSSCOMPILING)
    set(_default_build_recompiler OFF)
else()
    set(_default_build_recompiler ON)
endif()
option(PSPRECOMP_BUILD_RECOMPILER "Build allegrexrecomp tool" ${_default_build_recompiler})
if(PSPRECOMP_BUILD_RECOMPILER)
    add_subdirectory(tools/allegrexrecomp)
endif()

# --- tests (only when psprecomp is the top-level project, not a submodule) -----

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    enable_testing()
    add_subdirectory(tests)
endif()
