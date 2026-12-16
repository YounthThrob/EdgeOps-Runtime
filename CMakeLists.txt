cmake_minimum_required(VERSION 3.16)
project(edgeops_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(LLAMA_ROOT "/root/rivermind-data/edgeops/llama.cpp")

add_executable(edgeops_demo src/main.cpp)

target_include_directories(edgeops_demo PRIVATE
    ${LLAMA_ROOT}/include
    ${LLAMA_ROOT}/ggml/include
)

target_link_directories(edgeops_demo PRIVATE
    ${LLAMA_ROOT}/build/bin
)

target_link_libraries(edgeops_demo PRIVATE llama)

set_target_properties(edgeops_demo PROPERTIES
    BUILD_RPATH "${LLAMA_ROOT}/build/bin"
)
