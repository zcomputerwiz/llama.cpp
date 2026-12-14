// Transfer-only replay of Qwen4-35B-A3B UD-Q4_K_XL on two equal CUDA ranks.
// The schedule knows the misses up front. The resulting times exclude router latency.
#include "ggml.h"
#include "ggml-cpp.h"
#include "gguf.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <future>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int layers = 40;
constexpr int experts = 256;
constexpr int spare = 32;
using byte = unsigned char;
using mask = std::array<byte, experts/8>;

struct transition {
    std::array<mask, layers> before, cold, after;
};

static bool has(const mask & m, int e) {
    return (m[e/8] >> (e%8)) & 1;
}

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

struct shard {
    size_t bytes = 0;
    byte * host = nullptr;
    byte * device = nullptr;
    std::array<int, experts> slot;
    struct spare_slot {
        int id;
        int expert;
    };
    std::vector<spare_slot> free_slots;

    void init(size_t size, int resident) {
        bytes = size;
        check(cudaHostAlloc((void **) &host, experts*bytes, cudaHostAllocPortable));
        check(cudaMalloc((void **) &device, (resident + spare)*bytes));
        slot.fill(-1);
        for (int i = 0; i < resident + spare; ++i) {
            free_slots.push_back({i, -1});
        }
    }

    bool upload(int e, cudaStream_t stream, bool reuse = false) {
        if (free_slots.empty() || slot[e] >= 0) {
            throw std::runtime_error("invalid admission or spare budget exceeded");
        }
        // Reclaim a matching spare before overwriting the oldest unused slot.
        auto it = free_slots.end() - 1;
        if (reuse) {
            it = std::find_if(free_slots.begin(), free_slots.end(), [e](const spare_slot & s) { return s.expert == e; });
            if (it == free_slots.end()) {
                it = free_slots.begin();
            }
        }
        const int id = it->id;
        const bool hit = it->expert == e && reuse;
        free_slots.erase(it);
        slot[e] = id;
        if (hit) {
            return false;
        }
        check(cudaMemcpyAsync(device + bytes*id, host + bytes*e, bytes, cudaMemcpyHostToDevice, stream));
        return true;
    }

    void commit(const mask & after) {
        // Current consumers must finish before a freed slot can be written again.
        for (int e = 0; e < experts; ++e) {
            if (slot[e] >= 0 && !has(after, e)) {
                free_slots.push_back({slot[e], e});
                slot[e] = -1;
            }
            if (has(after, e) != (slot[e] >= 0)) {
                throw std::runtime_error("missing resident expert");
            }
        }
        if (free_slots.size() != spare) {
            throw std::runtime_error("wrong resident count");
        }
    }
};

struct rank_cache {
    int rank;
    cudaStream_t transfer = nullptr;
    std::array<shard, layers> weights;
    std::vector<cudaEvent_t> events;

    explicit rank_cache(int id) : rank(id) {}

    ~rank_cache() {
        cudaSetDevice(rank);
        if (transfer) {
            cudaStreamSynchronize(transfer);
            cudaStreamDestroy(transfer);
        }
        for (auto event : events) {
            cudaEventDestroy(event);
        }
        for (auto & w : weights) {
            if (w.device) {
                cudaFree(w.device);
            }
            if (w.host) {
                cudaFreeHost(w.host);
            }
        }
    }

    void stamp() {
        cudaEvent_t e;
        check(cudaEventCreate(&e));
        events.push_back(e);
        check(cudaEventRecord(e, transfer));
    }

    void verify() {
        check(cudaSetDevice(rank));
        std::vector<byte> copy;
        for (auto & w : weights) {
            int last = *std::max_element(w.slot.begin(), w.slot.end());
            for (auto s : w.free_slots) {
                last = std::max(last, s.id);
            }
            copy.resize((last + 1)*w.bytes);
            check(cudaMemcpy(copy.data(), w.device, copy.size(), cudaMemcpyDeviceToHost));
            for (auto s : w.free_slots) {
                if (s.expert >= 0 && memcmp(copy.data() + s.id*w.bytes, w.host + s.expert*w.bytes, w.bytes) != 0) {
                    throw std::runtime_error("spare shard mismatch");
                }
            }
            for (int e = 0; e < experts; ++e) {
                if (w.slot[e] >= 0) {
                    if (memcmp(copy.data() + w.slot[e]*w.bytes, w.host + e*w.bytes, w.bytes) != 0) {
                        throw std::runtime_error("resident shard mismatch");
                    }
                }
            }
        }
    }
};

static void load(const char * file, rank_cache (&ranks)[2], int resident) {
    ggml_context * meta = nullptr;
    gguf_context_ptr gguf(gguf_init_from_file(file, {true, &meta}));
    ggml_context_ptr ctx(meta);
    std::ifstream in(file, std::ios::binary);
    if (!gguf || !ctx || !in) {
        throw std::runtime_error("cannot read GGUF");
    }
    size_t allocated = 0;
    for (int l = 0; l < layers; ++l) {
        const size_t up = (l < 24 ? 144 : 176)*2048;
        const size_t down = (l < 16 ? 176 : 210)*2048;
        for (auto & r : ranks) {
            check(cudaSetDevice(r.rank));
            r.weights[l].init(2*up + down, resident);
        }
        allocated += (2*up + down)*(resident + spare);
        size_t offset = 0;
        for (const char * kind : {"gate", "up", "down"}) {
            const bool is_down = strcmp(kind, "down") == 0;
            const std::string name = "blk." + std::to_string(l) + ".ffn_" + kind + "_exps.weight";
            const auto * tensor = ggml_get_tensor(meta, name.c_str());
            const size_t half = is_down ? down : up;
            if (!tensor || tensor->ne[0] != (is_down ? 512 : 2048) || tensor->ne[1] != (is_down ? 2048 : 512) ||
                    tensor->ne[2] != experts || tensor->ne[3] != 1 || tensor->nb[2] != 2*half ||
                    tensor->type != (is_down ? (l < 16 ? GGML_TYPE_Q5_K : GGML_TYPE_Q6_K) :
                                              (l < 24 ? GGML_TYPE_Q4_K : GGML_TYPE_Q5_K))) {
                throw std::runtime_error("expected UD-Q4_K_XL shard 1: " + name);
            }
            const int64_t index = gguf_find_tensor(gguf.get(), name.c_str());
            in.seekg(gguf_get_data_offset(gguf.get()) + gguf_get_tensor_offset(gguf.get(), index));
            std::vector<byte> expert(2*half);
            for (int e = 0; e < experts; ++e) {
                if (!in.read((char *) expert.data(), expert.size())) {
                    throw std::runtime_error("short expert tensor");
                }
                // Gate and up split by output row. Down splits each row at the quant block boundary.
                const size_t block = is_down ? half/2048 : half;
                for (auto & r : ranks) {
                    shard & w = r.weights[l];
                    byte * dst = w.host + e*w.bytes + offset;
                    for (size_t i = 0; i < half; i += block) {
                        memcpy(dst + i, expert.data() + 2*i + r.rank*block, block);
                    }
                }
            }
            offset += half;
        }
    }
    printf("Allocated %.1f MiB/rank including %d spare slots per layer\n", allocated/1048576.0, spare);
}

static void run(const char * file, const char * schedule, bool parallel, bool reuse) {
    std::ifstream in(schedule, std::ios::binary);
    uint32_t hdr[3];
    if (!in.read((char *) hdr, sizeof(hdr)) || memcmp(hdr, "Q4EC", 4) ||
            hdr[1] < 1 || hdr[1] > experts || !hdr[2] || hdr[2] > 65536) {
        throw std::runtime_error("bad schedule header");
    }
    std::vector<transition> steps(hdr[2]);
    if (!in.read((char *) steps.data(), steps.size()*sizeof(transition)) || in.peek() != EOF) {
        throw std::runtime_error("bad schedule length");
    }
    rank_cache ranks[2] = {rank_cache(0), rank_cache(1)};
    for (auto & rank : ranks) {
        check(cudaSetDevice(rank.rank));
        check(cudaStreamCreateWithFlags(&rank.transfer, cudaStreamNonBlocking));
    }
    load(file, ranks, hdr[1]);
    for (auto & r : ranks) {
        check(cudaSetDevice(r.rank));
        for (int l = 0; l < layers; ++l) {
            for (int e = 0; e < experts; ++e) {
                if (has(steps.front().before[l], e)) {
                    r.weights[l].upload(e, r.transfer);
                }
            }
            r.weights[l].commit(steps.front().before[l]);
        }
        check(cudaStreamSynchronize(r.transfer));
    }
    size_t bytes[2] = {};
    size_t saved[2] = {};
    auto start = std::chrono::steady_clock::now();
    for (auto & r : ranks) {
        check(cudaSetDevice(r.rank));
        r.stamp();
    }
    const auto submit = [&](rank_cache & r, const transition & step) {
        for (int l = 0; l < layers; ++l) {
            auto & w = r.weights[l];
            for (int e = 0; e < experts; ++e) {
                if (has(step.before[l], e) != (w.slot[e] >= 0)) {
                    throw std::runtime_error("cache state mismatch");
                }
                if (has(step.cold[l], e)) {
                    if (w.upload(e, r.transfer, reuse)) {
                        bytes[r.rank] += w.bytes;
                    } else {
                        saved[r.rank] += w.bytes;
                    }
                }
            }
            w.commit(step.after[l]);
        }
        r.stamp();
    };
    if (parallel) {
        auto worker = [&](int id) {
            check(cudaSetDevice(id));
            for (const auto & step : steps) {
                submit(ranks[id], step);
            }
        };
        auto peer = std::async(std::launch::async, worker, 1);
        worker(0);
        peer.get();
    } else {
        for (const auto & step : steps) {
            for (auto & r : ranks) {
                check(cudaSetDevice(r.rank));
                submit(r, step);
            }
        }
    }
    std::vector<float> spans(steps.size());
    for (auto & r : ranks) {
        check(cudaSetDevice(r.rank));
        check(cudaStreamSynchronize(r.transfer));
        for (size_t i = 0; i < steps.size(); ++i) {
            float ms;
            check(cudaEventElapsedTime(&ms, r.events[i], r.events[i+1]));
            spans[i] = std::max(spans[i], ms);
        }
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::sort(spans.begin(), spans.end());
    printf("%zu rounds: %.2f MiB/rank/round, %.2f ms/round wall, slower-rank p50 %.2f ms p95 %.2f ms\n",
            steps.size(), (bytes[0]+bytes[1])/2097152.0/steps.size(), 1000*seconds/steps.size(), spans[steps.size()/2], spans[steps.size()*95/100]);
    for (auto & r : ranks) {
        r.verify();
    }
    printf("Spare reuse saved %.2f MiB/rank/round. Final resident and spare bytes matched on both ranks\n",
            (saved[0]+saved[1])/2097152.0/steps.size());
}
} // namespace

int main(int argc, char ** argv) {
    bool parallel = false;
    bool reuse = false;
    for (int i = 3; i < argc; ++i) {
        if (!strcmp(argv[i], "--parallel")) {
            parallel = true;
        } else if (!strcmp(argv[i], "--reuse-spares")) {
            reuse = true;
        } else {
            fprintf(stderr, "unknown option: %s\n", argv[i]);
            return 1;
        }
    }
    if (argc < 3) {
        fprintf(stderr, "usage: %s UD-Q4_K_XL-shard1.gguf schedule.bin [--parallel] [--reuse-spares] (pins 20 GiB of RAM)\n", argv[0]);
        return 1;
    }
    try {
        run(argv[1], argv[2], parallel, reuse);
    } catch (const std::exception & e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
