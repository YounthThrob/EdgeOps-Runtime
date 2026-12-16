cmake_minimum_required(VERSION 3.16)
project(edgeops_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(ENABLE_ASAN "Enable AddressSanitizer" OFF)

set(LLAMA_ROOT "/root/rivermind-data/edgeops/llama.cpp")

add_executable(edgeops_demo
    src/main.cpp
    src/edge_llm_engine.cpp
)

target_include_directories(edgeops_demo PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${LLAMA_ROOT}/include
    ${LLAMA_ROOT}/ggml/include
)

target_link_directories(edgeops_demo PRIVATE
    ${LLAMA_ROOT}/build/bin
)

target_link_libraries(edgeops_demo PRIVATE llama pthread)

if(ENABLE_ASAN)
    target_compile_options(edgeops_demo PRIVATE -fsanitize=address -fno-omit-frame-pointer -g)
    target_link_options(edgeops_demo PRIVATE -fsanitize=address)
endif()

set_target_properties(edgeops_demo PROPERTIES
    BUILD_RPATH "${LLAMA_ROOT}/build/bin"
)
