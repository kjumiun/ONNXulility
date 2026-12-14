cmake_minimum_required(VERSION 3.20...3.25)
project(onnx_classifier_training LANGUAGES C CXX)
include(../common/Setup.cmake)

# Protobuf 3.21 declares a policy baseline older than CMake 4 accepts.
if(NOT DEFINED CMAKE_POLICY_VERSION_MINIMUM)
    set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
endif()

set(protobuf_BUILD_TESTS OFF CACHE BOOL "")
set(protobuf_WITH_ZLIB OFF CACHE BOOL "")
set(protobuf_MSVC_STATIC_RUNTIME OFF CACHE BOOL "")
set(protobuf_INSTALL OFF CACHE BOOL "")
set(ONNX_SCHEMA_VERSION "1.15.0" CACHE STRING "ONNX schema release to download")

FetchContent_Declare(protobuf
    URL https://codeload.github.com/protocolbuffers/protobuf/tar.gz/refs/tags/v21.12)
FetchContent_Declare(onnx_schema
    URL "https://codeload.github.com/onnx/onnx/tar.gz/refs/tags/v${ONNX_SCHEMA_VERSION}"
    SOURCE_SUBDIR schema_only)
FetchContent_Declare(eigen
    URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
    SOURCE_SUBDIR headers_only)
FetchContent_Declare(libsvm
    URL https://codeload.github.com/cjlin1/libsvm/tar.gz/refs/tags/v335
    SOURCE_SUBDIR sources_only)
FetchContent_MakeAvailable(protobuf onnx_schema eigen libsvm)
file(STRINGS "${onnx_schema_SOURCE_DIR}/VERSION_NUMBER" onnx_schema_version)

set(schema_dir "${onnx_schema_SOURCE_DIR}/onnx")
add_custom_command(
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/onnx.pb.cc" "${CMAKE_CURRENT_BINARY_DIR}/onnx.pb.h"
    COMMAND protobuf::protoc "--proto_path=${schema_dir}"
        "--cpp_out=${CMAKE_CURRENT_BINARY_DIR}" "${schema_dir}/onnx.proto"
    DEPENDS protobuf::protoc "${schema_dir}/onnx.proto"
    VERBATIM)

add_library(onnx_classifier_training STATIC
    src/trainer.cpp src/training.cpp src/onnx_exporter.cpp src/metadata_writer.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/onnx.pb.cc" "${libsvm_SOURCE_DIR}/svm.cpp")
target_include_directories(onnx_classifier_training PUBLIC include PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_include_directories(onnx_classifier_training SYSTEM PRIVATE "${eigen_SOURCE_DIR}" "${libsvm_SOURCE_DIR}")
target_compile_definitions(onnx_classifier_training PRIVATE ONNX_CLASSIFIER_ONNX_VERSION="${onnx_schema_version}")
target_link_libraries(onnx_classifier_training PUBLIC onnx_classifier_features
    PRIVATE protobuf::libprotobuf onnx_classifier_io)
if(MSVC)
    target_compile_options(onnx_classifier_training PRIVATE /bigobj)
endif()

if(BUILD_TESTING)
    add_executable(onnx_classifier_train tests/onnx_classifier_train.cpp)
    target_link_libraries(onnx_classifier_train PRIVATE onnx_classifier_training)

    if(NOT classifier_test_model)
        set(classifier_test_model "${CMAKE_CURRENT_BINARY_DIR}/onnx_classifier_$<CONFIG>")
    endif()
    add_test(NAME onnx_classifier_train COMMAND onnx_classifier_train
        "${classifier_test_model}.onnx" "${classifier_test_model}.json")
    set_tests_properties(onnx_classifier_train PROPERTIES FIXTURES_SETUP onnx_classifier_model)
endif()
