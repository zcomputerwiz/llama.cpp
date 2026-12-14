add_executable(llama-moe-predictor-check EXCLUDE_FROM_ALL
    llama-moe-predictor.cpp
    moe-predictor-check.cpp)
target_link_libraries(llama-moe-predictor-check PRIVATE ggml)
target_compile_features(llama-moe-predictor-check PRIVATE cxx_std_17)

if (GGML_CUDA)
    find_package(CUDAToolkit REQUIRED)
    add_executable(llama-qwen4-cache-replay EXCLUDE_FROM_ALL cache-replay.cpp)
    target_link_libraries(llama-qwen4-cache-replay PRIVATE ggml CUDA::cudart)
    target_compile_features(llama-qwen4-cache-replay PRIVATE cxx_std_17)
endif()
