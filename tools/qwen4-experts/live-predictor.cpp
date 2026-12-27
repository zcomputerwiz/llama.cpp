#include "live-predictor.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using predictor = llama_moe_predictor;
static constexpr int width = 40*256;

std::unique_ptr<live_expert_predictor> live_expert_predictor::create() {
    const char * path = std::getenv("GGML_CUDA_EXPERT_PREDICTOR");
    if (!path || !*path || !std::getenv("GGML_CUDA_QWEN4_EXPERT_CACHE")) {
        return nullptr;
    }
    auto reg = ggml_backend_reg_by_name("CUDA");
    using getter = ggml_cuda_expert_feedback * (*)();
    auto get = reg ? reinterpret_cast<getter>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_expert_feedback")) : nullptr;
    auto self = std::make_unique<live_expert_predictor>();
    self->io = get ? get() : nullptr;
    auto m = predictor::load(path, "", 40, 256, 2048);
    if (!self->io || !m || m->layers().size() != 40 || m->hidden_layers() != std::vector<int32_t>{13, 26} ||
            m->reads_turn_embd() || m->horizons().empty() || m->horizons().front() != 128 || m->every() <= 0) {
        fprintf(stderr, "expert predictor unavailable or incompatible, using route counts\n");
        return nullptr;
    }
    for (int i = 0; i < 40; ++i) {
        if (m->layers()[i] != i) {
            return nullptr;
        }
    }
    self->model = std::move(m);
    self->counts.resize(predictor::MAP_PRIOR*width);
    self->worker = std::thread(&live_expert_predictor::run, self.get());
    fprintf(stderr, "expert predictor active, interval %d\n", self->model->every());
    return self;
}

live_expert_predictor::~live_expert_predictor() {
    if (worker.joinable()) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        wake.notify_one();
        worker.join();
    }
}

void live_expert_predictor::begin() {
    std::unique_lock<std::mutex> lock(mutex);
    wake.wait(lock, [this] { return !busy; });
    result.clear();
    tokens = due = 0;
    applied = 0;
    digest = 14695981039346656037ULL;
    std::fill(counts.begin(), counts.end(), 0.0f);
    *io = {};
}

void live_expert_predictor::run() {
    std::unique_lock<std::mutex> lock(mutex);
    for (;;) {
        wake.wait(lock, [this] { return stop || busy; });
        if (stop) {
            return;
        }
        lock.unlock();
        std::vector<const float *> inputs;
        for (auto k : model->maps()) {
            inputs.push_back(k == predictor::MAP_PRIOR ? nullptr : snapshot.data() + k*width);
        }
        std::vector<std::vector<float>> out;
        const bool ok = model->predict(inputs, {hidden[0], hidden[1]}, step, out) && !out.empty() &&
            out.front().size() == width && std::all_of(out.front().begin(), out.front().end(), [](float f) { return f >= 0 && f <= 1; });
        lock.lock();
        if (ok) {
            result = std::move(out.front());
        }
        busy = false;
        wake.notify_one();
    }
}

void live_expert_predictor::update(int first, int end) {
    if (first == end) {
        return;
    }
    for (auto k : {predictor::MAP_LIVE64, predictor::MAP_CTX512, predictor::MAP_ANSWER, predictor::MAP_ANSWER32, predictor::MAP_ANSWER8}) {
        float * map = counts.data() + k*width;
        const float half[] = {64, 512, 0, 0, 0, 0, 32, 8};
        if (half[k]) {
            const float decay = std::exp2((first - end)/half[k]);
            for (int i = 0; i < width; ++i) {
                map[i] *= decay;
            }
        }
        for (int r = first; r < end; ++r) {
            const float w = half[k] ? std::exp2((r + 1 - end)/half[k]) : 1.0f;
            for (int l = 0; l < 40; ++l) {
                for (auto e : io->ids[l][r]) {
                    map[l*256 + e] += w;
                }
            }
        }
    }
}

// The target has synchronized. Only the anchor and the accepted draft prefix are valid.
void live_expert_predictor::accept(size_t rows) {
    if (rows == 0 || rows > 8) {
        return;
    }
    static const bool stats = std::getenv("GGML_CUDA_EXPERT_STATS") != nullptr;
    if (stats) {
        for (const auto & layer : io->ids) {
            for (size_t r = 0; r < rows; ++r) {
                for (uint8_t e : layer[r]) {
                    digest = (digest ^ e)*1099511628211ULL;
                }
            }
        }
    }
    if (tokens == 0) {
        for (int l = 0; l < 40; ++l) {
            for (int e = 0; e < 256; ++e) {
                counts[predictor::MAP_CONTEXT*width + l*256 + e] = counts[predictor::MAP_TURN*width + l*256 + e] = float(io->prompt[l][e]);
            }
        }
    }
    int first = 0;
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (!result.empty()) {
            std::memcpy(io->forecast, result.data(), sizeof(io->forecast));
            result.clear();
            ++applied;
        }
        if (!busy && tokens >= due) {
            update(0, 1);
            first = 1;
            snapshot = counts;
            std::memcpy(hidden, io->hidden, sizeof(hidden));
            step = tokens + 1;
            due = tokens + model->every();
            busy = true;
            wake.notify_one();
        }
    }
    update(first, int(rows));
    tokens += rows;
}
