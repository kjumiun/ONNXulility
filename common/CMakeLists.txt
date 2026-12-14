cmake_minimum_required(VERSION 3.20...3.25)
project(onnx_classifier_common LANGUAGES CXX)

include(FetchContent)
set(JSON_Install OFF CACHE BOOL "")
FetchContent_Declare(nlohmann_json
    URL https://codeload.github.com/nlohmann/json/tar.gz/refs/tags/v3.11.3)
FetchContent_MakeAvailable(nlohmann_json)

add_library(onnx_classifier_features STATIC src/feature_batch.cpp)
target_include_directories(onnx_classifier_features PUBLIC include)
target_compile_features(onnx_classifier_features PUBLIC cxx_std_11)
if(MSVC)
    target_compile_options(onnx_classifier_features PUBLIC /utf-8)
endif()

add_library(onnx_classifier_io INTERFACE)
target_include_directories(onnx_classifier_io INTERFACE src)
target_link_libraries(onnx_classifier_io INTERFACE nlohmann_json::nlohmann_json)
