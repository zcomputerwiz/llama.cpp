#pragma once

#include "ggml-cuda-expert.h"
#include "llama-moe-predictor.h"

#include <condition_variable>
#include <mutex>
#include <thread>

class live_expert_predictor {
public:
    static std::unique_ptr<live_expert_predictor> create();
    ~live_expert_predictor();
    void begin();
    void accept(size_t rows);
    int forecasts() const { return applied; }
    uint64_t route_hash() const { return digest; }

private:
    void run();
    void update(int first, int end);

    std::unique_ptr<llama_moe_predictor> model;
    ggml_cuda_expert_feedback * io = nullptr;
    std::vector<float> counts, snapshot, result;
    float hidden[2][2048];
    int64_t tokens = 0, due = 0, step = 0;
    int applied = 0;
    uint64_t digest = 0;

    std::mutex mutex;
    std::condition_variable wake;
    bool busy = false, stop = false;
    std::thread worker;
};
