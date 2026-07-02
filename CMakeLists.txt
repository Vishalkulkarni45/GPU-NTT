cmake_minimum_required(VERSION 3.26)
project(MergeNTT VERSION 1.0 LANGUAGES CXX CUDA)

if(NOT CMAKE_BUILD_TYPE OR CMAKE_BUILD_TYPE STREQUAL "")
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type (Debug or Release)")
endif()
set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS Release Debug)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:-Wall>
    $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
    $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wextra>
)

find_package(CUDAToolkit REQUIRED)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES 75 CACHE STRING "CUDA GPU architectures" FORCE)
endif()

add_library(merge_ntt STATIC
    src/ntt_parameters.cu
    src/ntt_forward.cu
)

target_link_libraries(merge_ntt PUBLIC CUDA::cudart)
target_include_directories(merge_ntt
    PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
)

option(NTT_TESTS "Build tests" OFF)
if(NTT_TESTS)
    enable_testing()

    add_executable(merge_ntt_forward_test tests/forward.cu)
    target_link_libraries(merge_ntt_forward_test PRIVATE merge_ntt)

    add_test(
        NAME merge_ntt_forward
        COMMAND merge_ntt_forward_test 5
    )
endif()

option(NTT_BENCH "Build benchmark" OFF)
if(NTT_BENCH)
    add_executable(merge_ntt_benchmark benchmarks/merge_ntt.cu)
    target_link_libraries(merge_ntt_benchmark PRIVATE merge_ntt)
endif()
