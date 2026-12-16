cmake_minimum_required(VERSION 3.16)
project(edgeops_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(ENABLE_ASAN "Enable AddressSanitizer" OFF)

set(LLAMA_ROOT "/root/rivermind-data/edgeops/llama.cpp")

add_library(edgeops_core STATIC src/edge_llm_engine.cpp)
target_include_directories(edgeops_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${LLAMA_ROOT}/include
    ${LLAMA_ROOT}/ggml/include
)
target_link_directories(edgeops_core PUBLIC ${LLAMA_ROOT}/build/bin)
target_link_libraries(edgeops_core PUBLIC llama pthread)

add_executable(edgeops_demo src/main.cpp)
target_link_libraries(edgeops_demo PRIVATE edgeops_core)

add_executable(edgeops_bench src/bench_main.cpp)
target_link_libraries(edgeops_bench PRIVATE edgeops_core)

foreach(tgt edgeops_demo edgeops_bench)
    if(ENABLE_ASAN)
        target_compile_options(${tgt} PRIVATE -fsanitize=address -fno-omit-frame-pointer -g)
        target_link_options(${tgt} PRIVATE -fsanitize=address)
    endif()
    set_target_properties(${tgt} PROPERTIES BUILD_RPATH "${LLAMA_ROOT}/build/bin")
endforeach()
