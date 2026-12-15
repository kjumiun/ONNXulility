cmake_minimum_required(VERSION 3.20...3.25)
project(onnx_classifier_inference LANGUAGES CXX)
include(../common/Setup.cmake)

set(ONNXRUNTIME_VERSION "1.15.0" CACHE STRING "ONNX Runtime release to download")
set(ONNXRUNTIME_ROOT "" CACHE PATH "Extracted ONNX Runtime C/C++ package")
if(NOT ONNXRUNTIME_ROOT)
    string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" processor)
    if(CMAKE_GENERATOR_PLATFORM STREQUAL "x64")
        set(processor x86_64)
    endif()
    if(WIN32 AND processor MATCHES "^(amd64|x86_64)$" AND CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(runtime_archive "onnxruntime-win-x64-${ONNXRUNTIME_VERSION}.zip")
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND processor MATCHES "^(amd64|x86_64)$")
        set(runtime_archive "onnxruntime-linux-x64-${ONNXRUNTIME_VERSION}.tgz")
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND processor MATCHES "^(aarch64|arm64)$")
        set(runtime_archive "onnxruntime-linux-aarch64-${ONNXRUNTIME_VERSION}.tgz")
    else()
        message(FATAL_ERROR "Set ONNXRUNTIME_ROOT to an ONNX Runtime package for this target")
    endif()
    FetchContent_Declare(onnx_runtime
        URL "https://github.com/microsoft/onnxruntime/releases/download/v${ONNXRUNTIME_VERSION}/${runtime_archive}")
    FetchContent_MakeAvailable(onnx_runtime)
    set(ONNXRUNTIME_ROOT "${onnx_runtime_SOURCE_DIR}")
endif()
foreach(ort_path IN ITEMS ort_include ort_library ort_dll)
    unset(${ort_path} CACHE)
endforeach()
find_path(ort_include onnxruntime_cxx_api.h PATHS "${ONNXRUNTIME_ROOT}/include"
    NO_DEFAULT_PATH REQUIRED)
find_library(ort_library NAMES onnxruntime PATHS "${ONNXRUNTIME_ROOT}/lib"
    NO_DEFAULT_PATH REQUIRED)
add_library(onnxruntime SHARED IMPORTED)
set_target_properties(onnxruntime PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${ort_include}")
if(WIN32)
    find_file(ort_dll onnxruntime.dll PATHS "${ONNXRUNTIME_ROOT}/lib"
        "${ONNXRUNTIME_ROOT}/bin" NO_DEFAULT_PATH REQUIRED)
    set_target_properties(onnxruntime PROPERTIES
        IMPORTED_IMPLIB "${ort_library}" IMPORTED_LOCATION "${ort_dll}")
else()
    set_target_properties(onnxruntime PROPERTIES IMPORTED_LOCATION "${ort_library}")
endif()

find_package(Threads REQUIRED)
add_library(onnx_classifier_inference STATIC src/predictor.cpp src/metadata_reader.cpp)
target_include_directories(onnx_classifier_inference PUBLIC include)
target_link_libraries(onnx_classifier_inference PUBLIC onnx_classifier_features
    PRIVATE onnx_classifier_io onnxruntime Threads::Threads)

if(BUILD_TESTING)
    add_executable(onnx_classifier_infer tests/onnx_classifier_infer.cpp)
    target_link_libraries(onnx_classifier_infer PRIVATE onnx_classifier_inference onnxruntime)
    if(WIN32)
        add_custom_command(TARGET onnx_classifier_infer POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:onnxruntime>" "$<TARGET_FILE_DIR:onnx_classifier_infer>"
            VERBATIM)
    endif()

    set(fixtures "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")
    if(classifier_test_model)
        set(test_model "${classifier_test_model}")
    else()
        set(ONNX_CLASSIFIER_TEST_MODEL_PREFIX "" CACHE FILEPATH "Saved model path without .onnx or .json")
        set(test_model "${ONNX_CLASSIFIER_TEST_MODEL_PREFIX}")
        if(NOT test_model)
            set(test_model "${fixtures}/xor")
        endif()
    endif()
    add_test(NAME onnx_classifier_infer COMMAND onnx_classifier_infer
        "${test_model}.onnx" "${test_model}.json"
        "${fixtures}/external_threshold.onnx" "${fixtures}/external_threshold.json"
        "${fixtures}/float_yx.onnx" "${fixtures}/float_yx.json")
    if(classifier_test_model)
        set_tests_properties(onnx_classifier_infer PROPERTIES FIXTURES_REQUIRED onnx_classifier_model)
    endif()
endif()
