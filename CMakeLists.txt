cmake_minimum_required(VERSION 3.22)

# =============================================================================
# CMake build configuration for LatentPerturbations
#
# A real-time image effect: a pretrained, TorchScript-exported VAE encodes a
# loaded image into a latent space which is perturbed by a webcam feed (also
# VAE-encoded) and decoded back to an image in real time.  Inference uses the
# PyTorch C++ API (LibTorch) on Apple's Metal (MPS) backend.  Built as a
# Standalone application and a VST3 plugin via JUCE.
#
# External dependencies expected on the build machine:
#   • JUCE 8       — set JUCE_DIR     (default: ~/JUCE)
#   • LibTorch     — set LIBTORCH_DIR (default: ~/Downloads/libtorch)
# =============================================================================

# ---- macOS deployment target ------------------------------------------------
if(APPLE AND NOT CMAKE_OSX_DEPLOYMENT_TARGET)
    # Match the minimum macOS version of the pre-built LibTorch dylibs (14.0)
    # to avoid linker version-mismatch warnings and runtime load issues.
    set(CMAKE_OSX_DEPLOYMENT_TARGET "14.0"
        CACHE STRING "Minimum macOS version for LatentPerturbations")
endif()

project(LatentPerturbations VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD          17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)   # Used by clangd / IDEs

# ---- Locate JUCE ------------------------------------------------------------
set(JUCE_DIR "$ENV{HOME}/JUCE"
    CACHE PATH "JUCE root directory (must contain its own CMakeLists.txt)")

if(NOT EXISTS "${JUCE_DIR}/CMakeLists.txt")
    message(FATAL_ERROR
        "JUCE not found at '${JUCE_DIR}'.\n"
        "  Pass -DJUCE_DIR=/path/to/JUCE on the cmake command line.")
endif()

add_subdirectory("${JUCE_DIR}" JUCE_build EXCLUDE_FROM_ALL)

# ---- Locate LibTorch ---------------------------------------------------------
set(LIBTORCH_DIR "$ENV{HOME}/Downloads/libtorch"
    CACHE PATH "LibTorch root (pre-built, contains include/ lib/ share/cmake/)")

find_package(Torch REQUIRED HINTS "${LIBTORCH_DIR}"
    PATHS "${LIBTORCH_DIR}/share/cmake/Torch")

message(STATUS "LibTorch version : ${Torch_VERSION}")
message(STATUS "LibTorch cxx flags: ${TORCH_CXX_FLAGS}")

# ---- Source files -----------------------------------------------------------
file(GLOB_RECURSE LP_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/Source/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/Source/*.h")

# ---- Plugin / Standalone target ---------------------------------------------
juce_add_plugin(LatentPerturbations
    COMPANY_NAME              "Allendia"
    COMPANY_WEBSITE           "https://allendia.com"
    COMPANY_EMAIL             "support@allendia.com"
    PRODUCT_NAME              "LatentPerturbations"
    DESCRIPTION               "Real-time VAE latent-space webcam perturbation"
    IS_SYNTH                  FALSE
    IS_MIDI_EFFECT            FALSE
    NEEDS_MIDI_INPUT          FALSE
    NEEDS_MIDI_OUTPUT         FALSE
    EDITOR_REQUIRED           TRUE
    NEEDS_CAMERA              TRUE
    CAMERA_PERMISSION_ENABLED TRUE
    CAMERA_PERMISSION_TEXT    "This application uses the camera to perturb the latent space in real time."
    PLUGIN_MANUFACTURER_CODE  Alle
    PLUGIN_CODE               Ltpb
    BUNDLE_ID                 "com.Allendia.LatentPerturbations"
    FORMATS                   Standalone VST3
)

# ---- Sources ----------------------------------------------------------------
target_sources(LatentPerturbations PRIVATE ${LP_SOURCES})

# ---- Include directories ----------------------------------------------------
target_include_directories(LatentPerturbations PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/Source")

# ---- Compile definitions ----------------------------------------------------
target_compile_definitions(LatentPerturbations PRIVATE
    JUCE_VST3_CAN_REPLACE_VST2=0
    JUCE_STRICT_REFCOUNTEDPOINTER=1
    JUCE_USE_CAMERA=1
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0)

# ---- Link libraries ---------------------------------------------------------
target_link_libraries(LatentPerturbations PRIVATE
    juce::juce_audio_utils
    juce::juce_audio_processors
    juce::juce_gui_extra
    juce::juce_video
    ${TORCH_LIBRARIES})

target_include_directories(LatentPerturbations PRIVATE ${TORCH_INCLUDE_DIRS})

# ---- LibTorch compiler flags ------------------------------------------------
if(TORCH_CXX_FLAGS)
    separate_arguments(_torch_flags UNIX_COMMAND "${TORCH_CXX_FLAGS}")
    target_compile_options(LatentPerturbations PRIVATE ${_torch_flags})
endif()

# ---- Generate JuceHeader.h --------------------------------------------------
juce_generate_juce_header(LatentPerturbations)

# ---- Warnings ---------------------------------------------------------------
if(MSVC)
    target_compile_options(LatentPerturbations PRIVATE /W4 /permissive-)
else()
    target_compile_options(LatentPerturbations PRIVATE -Wall -Wextra -Wpedantic
        -Wno-unused-parameter)
endif()

# ---- macOS rpath, frameworks & hardened runtime -----------------------------
if(APPLE)
    set_target_properties(LatentPerturbations PROPERTIES
        XCODE_ATTRIBUTE_ENABLE_HARDENED_RUNTIME YES)

    target_link_options(LatentPerturbations PRIVATE
        "-Wl,-rpath,${LIBTORCH_DIR}/lib")
endif()

# ---- Installation -----------------------------------------------------------
include(GNUInstallDirs)
install(TARGETS LatentPerturbations DESTINATION ${CMAKE_INSTALL_BINDIR})
