#include "solokv.cuh"
#include "common-arch.cuh"
#include "common-launch.cuh"

#include <cmath>
#include <cstdint>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
#include <mma.h>
#endif

static __device__ __forceinline__ float solokv_fp16_to_f32(uint16_t bits) {
    half h;
    *reinterpret_cast<uint16_t *>(&h) = bits;
    return __half2float(h);
}

static __device__ __forceinline__ uint16_t solokv_f32_to_fp16(float x) {
    const half h = __float2half_rn(x);
    return *reinterpret_cast<const uint16_t *>(&h);
}

static __device__ __forceinline__ uint16_t solokv_load_u16(const uint8_t * ptr) {
    return (uint16_t) ptr[0] | ((uint16_t) ptr[1] << 8);
}

static __device__ __forceinline__ void solokv_store_u16(uint8_t * ptr, uint16_t v) {
    ptr[0] = (uint8_t) (v & 0xFFu);
    ptr[1] = (uint8_t) ((v >> 8) & 0xFFu);
}

// IEEE-754 RNE software FP8 e4m3fn so sm_86/sm_89/sm_90/sm_120 match CPU identically
static __device__ __forceinline__ uint8_t solokv_f32_to_fp8e4m3(float x) {
    const float xc = fminf(fmaxf(x, -448.0f), 448.0f);
    const uint32_t bits = __float_as_uint(xc);
    const uint32_t sign = ((bits >> 31) & 1u) << 7;
    const float ax = fabsf(xc);
    const uint32_t abits = __float_as_uint(ax);
    const int32_t f_exp = (int32_t) ((abits >> 23) & 0xFFu);
    const uint32_t f_mant = abits & 0x7FFFFFu;
    const int32_t sub_q = (int32_t) rintf(ax * 512.0f);
    const uint32_t odd = (f_mant >> 20) & 1u;
    const uint32_t m_rounded = f_mant + 0x7FFFFu + odd;
    const int32_t carry = (int32_t) (m_rounded >> 23);
    const int32_t e_fp8 = (f_exp - 120) + carry;
    const int32_t m_fp8 = (int32_t) ((m_rounded >> 20) & 0x7u);
    int32_t norm_byte = (e_fp8 << 3) | m_fp8;
    norm_byte = max(0, min(0x7E, norm_byte));
    const int32_t mag = (ax < 0.015625f) ? sub_q : norm_byte;
    return (uint8_t) (sign | (uint32_t) mag);
}

static __device__ __forceinline__ float solokv_fp8e4m3_to_f32(uint8_t u) {
    const uint32_t sign = ((uint32_t) u & 0x80u) << 24;
    const uint32_t exp  = ((uint32_t) u >> 3) & 0x0Fu;
    const uint32_t mant = (uint32_t) u & 0x07u;
    if (exp == 0) {
        const float sub = (float) mant * (1.0f / 512.0f);
        return (u & 0x80u) ? -sub : sub;
    }
    const uint32_t bits = sign | ((exp + 120u) << 23) | (mant << 20);
    return __uint_as_float(bits);
}

static __device__ __forceinline__ float solokv_load_elem_dev(
        const uint8_t * data, const uint8_t * scale, int32_t d, int32_t qid) {
    if (qid == 0) {
        return solokv_fp16_to_f32(solokv_load_u16(data + (size_t) d * 2));
    }
    if (qid == 1) {
        const float s = solokv_fp16_to_f32(solokv_load_u16(scale));
        return solokv_fp8e4m3_to_f32(data[d]) * s;
    }
    const int32_t grp = d / 64;
    const int32_t off = d % 64;
    const float s = solokv_fp16_to_f32(solokv_load_u16(scale + (size_t) grp * 2));
    const uint8_t b = data[(size_t) grp * 32 + (off & 31)];
    const int32_t nib = (off < 32) ? (int32_t) (b & 0x0Fu) : (int32_t) (b >> 4);
    return (float) (nib - 8) * s;
}

static __device__ void solokv_pack_slice_dev(
        const float * src, uint8_t * dst_data, uint8_t * dst_scale,
        int32_t dim, int32_t qid, float * smem) {
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;

    if (qid == 0) {
        for (int32_t d = tid; d < dim; d += nthreads) {
            const float v = fminf(fmaxf(src[d], -65504.0f), 65504.0f);
            solokv_store_u16(dst_data + (size_t) d * 2, solokv_f32_to_fp16(v));
        }
        return;
    }

    if (qid == 1) {
        float local_max = 1e-8f;
        for (int32_t d = tid; d < dim; d += nthreads) {
            local_max = fmaxf(local_max, fabsf(src[d]));
        }
        smem[tid] = local_max;
        __syncthreads();
        for (int offset = nthreads / 2; offset > 0; offset >>= 1) {
            if (tid < offset) {
                smem[tid] = fmaxf(smem[tid], smem[tid + offset]);
            }
            __syncthreads();
        }
        const uint16_t sc16 = solokv_f32_to_fp16(smem[0] / 448.0f);
        if (tid == 0) {
            solokv_store_u16(dst_scale, sc16);
        }
        const float inv_s = 1.0f / fmaxf(solokv_fp16_to_f32(sc16), 1e-12f);
        for (int32_t d = tid; d < dim; d += nthreads) {
            dst_data[d] = solokv_f32_to_fp8e4m3(src[d] * inv_s);
        }
        __syncthreads();
        return;
    }

    // int4_g64: process 4 groups of 64 per iteration (blockDim.x == 256)
    const int32_t n_grp = dim / 64;
    const int grp_local = tid >> 6;
    const int j = tid & 63;
    const int n_grp_iter = nthreads >> 6;

    for (int32_t g0 = 0; g0 < n_grp; g0 += n_grp_iter) {
        const int32_t g = g0 + grp_local;
        const bool active = (g < n_grp);
        float v = 0.0f;
        if (active) {
            v = src[(size_t) g * 64 + j];
            smem[tid] = fabsf(v);
        } else {
            smem[tid] = 0.0f;
        }
        __syncthreads();

        for (int offset = 32; offset > 0; offset >>= 1) {
            if (j < offset) {
                smem[tid] = fmaxf(smem[tid], smem[tid + offset]);
            }
            __syncthreads();
        }

        if (active && j < 32) {
            const float amax = fmaxf(smem[grp_local * 64], 1e-8f);
            const uint16_t sc16 = solokv_f32_to_fp16(amax / 7.0f);
            if (j == 0) {
                solokv_store_u16(dst_scale + (size_t) g * 2, sc16);
            }
            const float inv_s = 1.0f / fmaxf(solokv_fp16_to_f32(sc16), 1e-12f);
            const float v_lo = src[(size_t) g * 64 + j];
            const float v_hi = src[(size_t) g * 64 + j + 32];
            int32_t q_lo = (int32_t) rintf(v_lo * inv_s);
            int32_t q_hi = (int32_t) rintf(v_hi * inv_s);
            q_lo = max(-7, min(7, q_lo)) + 8;
            q_hi = max(-7, min(7, q_hi)) + 8;
            dst_data[(size_t) g * 32 + j] = (uint8_t) (q_lo | (q_hi << 4));
        }
        __syncthreads();
    }
}

static __global__ void solokv_pack_f32_kernel(
        const float * __restrict__ stage_r,
        const float * __restrict__ stage_a,
        const void  * __restrict__ slot_idxs,
        uint8_t     * __restrict__ kv_buf,
        int64_t kv_size,
        size_t  sr_nb1,
        size_t  sa_nb1,
        size_t  kv_nb1,
        int32_t r_dim,
        int32_t d_abs,
        int32_t qid_rope,
        int32_t qid_abs,
        int32_t off_cr,
        int32_t off_ca,
        int32_t off_crs,
        int32_t off_cas,
        bool    slot_i64) {
    __shared__ float smem[256];

    const int64_t t = blockIdx.x;
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
    const int64_t slot = slot_i64
            ? static_cast<const int64_t *>(slot_idxs)[t]
            : (int64_t) static_cast<const int32_t *>(slot_idxs)[t];
    if (slot < 0 || slot >= kv_size) {
        return;
    }

    uint8_t * row = kv_buf + (size_t) slot * kv_nb1;
    const float * sr = reinterpret_cast<const float *>(reinterpret_cast<const uint8_t *>(stage_r) + (size_t) t * sr_nb1);
    const float * sa = reinterpret_cast<const float *>(reinterpret_cast<const uint8_t *>(stage_a) + (size_t) t * sa_nb1);

    solokv_pack_slice_dev(sr, row + off_cr, row + off_crs, r_dim, qid_rope, smem);
    solokv_pack_slice_dev(sa, row + off_ca, row + off_cas, d_abs, qid_abs, smem);
}

struct solokv_rope_frequencies {
    static constexpr int capacity = 64;
    float values[capacity];
    bool valid;
};

template<bool prepare_rope, bool parallel_rope, bool half_cache>
static __global__ void solokv_score_f32_kernel(
        const uint8_t * __restrict__ kv_buf,
        const float   * __restrict__ q_rot,
        const float   * __restrict__ q_tilde,
        const void    * __restrict__ dk_rope,
        const int32_t * __restrict__ kv_pos,
        const int32_t * __restrict__ sel_cells,
        float         * __restrict__ dst,
        int64_t d_rot,
        int64_t n_kv,
        int64_t n_out,
        int64_t n_pos_per_embd,
        size_t  kv_nb1,
        size_t  qr_nb1, size_t qr_nb2,
        size_t  qt_nb1, size_t qt_nb2,
        size_t  dk_nb1, size_t dk_nb2,
        size_t  dst_nb1, size_t dst_nb2,
        int32_t r_dim,
        int32_t d_abs,
        int32_t qid_rope,
        int32_t qid_abs,
        int32_t off_cr,
        int32_t off_ca,
        int32_t off_crs,
        int32_t off_cas,
        int32_t n_rep,
        int32_t n_tokens,
        float   kq_scale,
        float   freq_base,
        solokv_rope_frequencies frequencies,
        int32_t sec0,
        int32_t sec1,
        int32_t sec2,
        int32_t rope_mode,
        bool    dk_f16,
        void * rope_cache) {
    extern __shared__ float smem[];
    float * c_rope = smem;
    float * k_pre  = c_rope + r_dim;
    float * k_rot  = k_pre  + d_rot;
    float * s_red  = k_rot  + d_rot;

    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int64_t s   = blockIdx.x;
    const int64_t tok = blockIdx.y;
    const int64_t g   = blockIdx.z;

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int32_t cell = !prepare_rope && sel_cells ? sel_cells[tok * n_out + s] : (int32_t) s;
    if (cell < 0 || cell >= n_kv) {
        for (int32_t r = tid; r < n_rep; r += nthreads) {
            float * out_ptr = reinterpret_cast<float *>(
                reinterpret_cast<uint8_t *>(dst) + (size_t) g * dst_nb2 + (size_t) (tok * n_rep + r) * dst_nb1);
            out_ptr[s] = -INFINITY;
        }
        return;
    }

    const uint8_t * row = kv_buf + (size_t) cell * kv_nb1;
    const size_t cache_offset = ((size_t) g * n_kv + cell) * d_rot;
    float * cached = rope_cache && !half_cache ? static_cast<float *>(rope_cache) + cache_offset : nullptr;
    if (prepare_rope || cached == nullptr) {
        for (int32_t i = tid; i < r_dim; i += nthreads) {
            c_rope[i] = solokv_load_elem_dev(row + off_cr, row + off_crs, i, qid_rope);
        }
        __syncthreads();

        const uint8_t * dk_g = static_cast<const uint8_t *>(dk_rope) + (size_t) g * dk_nb2;
        if constexpr (parallel_rope) {
            constexpr int lanes_per_dim = 8;
            const int lane = tid % lanes_per_dim;
            for (int64_t d = tid / lanes_per_dim; d < d_rot; d += nthreads / lanes_per_dim) {
                const half2 * dk_row = reinterpret_cast<const half2 *>(dk_g + (size_t) d * dk_nb1);
                float acc = 0.0f;
                for (int32_t i = 2 * lane; i < r_dim; i += 2 * lanes_per_dim) {
                    const float2 weights = __half22float2(dk_row[i / 2]);
                    acc += weights.x * c_rope[i];
                    acc += weights.y * c_rope[i + 1];
                }
                for (int offset = lanes_per_dim / 2; offset > 0; offset >>= 1) {
                    acc += __shfl_down_sync(0xffffffff, acc, offset, lanes_per_dim);
                }
                if (lane == 0) {
                    k_pre[d] = acc;
                }
            }
        } else {
            for (int64_t d = tid; d < d_rot; d += nthreads) {
                float acc = 0.0f;
                if (dk_f16) {
                    const uint8_t * dk_row = dk_g + (size_t) d * dk_nb1;
                    for (int32_t i = 0; i < r_dim; ++i) {
                        acc += solokv_fp16_to_f32(solokv_load_u16(dk_row + (size_t) i * 2)) * c_rope[i];
                    }
                } else {
                    const float * dk_row = reinterpret_cast<const float *>(dk_g + (size_t) d * dk_nb1);
                    for (int32_t i = 0; i < r_dim; ++i) {
                        acc += dk_row[i] * c_rope[i];
                    }
                }
                k_pre[d] = acc;
            }
        }
        __syncthreads();

        const int32_t half = (int32_t) (d_rot / 2);
        const int32_t pt = kv_pos[cell];
        const int32_t py = (n_pos_per_embd >= 4) ? kv_pos[n_kv + cell] : pt;
        const int32_t px = (n_pos_per_embd >= 4) ? kv_pos[2 * n_kv + cell] : pt;
        const bool is_imrope = (rope_mode == GGML_ROPE_TYPE_IMROPE);
        const bool is_mrope  = (rope_mode == GGML_ROPE_TYPE_MROPE);
        const bool is_neox   = (rope_mode & GGML_ROPE_TYPE_NEOX) != 0;
        const int32_t sect_dims = sec0 + sec1 + sec2;

        for (int32_t i = tid; i < half; i += nthreads) {
            const int32_t sector = (sect_dims > 0) ? (i % sect_dims) : i;
            int32_t p = pt;
            if (is_imrope) {
                if ((sector % 3) == 1 && sector < 3 * sec1) {
                    p = py;
                } else if ((sector % 3) == 2 && sector < 3 * sec2) {
                    p = px;
                }
            } else if (is_mrope) {
                if (sector < sec0) {
                    p = pt;
                } else if (sector < sec0 + sec1) {
                    p = py;
                } else if (sector < sec0 + sec1 + sec2) {
                    p = px;
                }
            }
            const float inv_freq = frequencies.valid ? frequencies.values[i] :
                powf(freq_base, -2.0f * (float) i / (float) d_rot);
            const float theta = (float) p * inv_freq;
            const float c = cosf(theta);
            const float sn = sinf(theta);
            if (is_neox || is_imrope || is_mrope) {
                const float x0 = k_pre[i];
                const float x1 = k_pre[i + half];
                k_rot[i]        = x0 * c - x1 * sn;
                k_rot[i + half] = x0 * sn + x1 * c;
            } else {
                const float x0 = k_pre[2 * i];
                const float x1 = k_pre[2 * i + 1];
                k_rot[2 * i]     = x0 * c - x1 * sn;
                k_rot[2 * i + 1] = x0 * sn + x1 * c;
            }
        }
        __syncthreads();
    } else {
        k_rot = cached;
    }

    if constexpr (prepare_rope) {
        for (int64_t i = tid; i < d_rot; i += nthreads) {
            if constexpr (half_cache) {
                static_cast<half *>(rope_cache)[cache_offset + i] = __float2half_rn(k_rot[i]);
            } else {
                cached[i] = k_rot[i];
            }
        }
        return;
    }

    // process up to 8 rep heads per pass so C_abs[cell] is decoded only once for typical GQA
    constexpr int MAX_CHUNK = 8;
    const uint8_t * qr_g = reinterpret_cast<const uint8_t *>(q_rot)   + (size_t) g * qr_nb2;
    const uint8_t * qt_g = reinterpret_cast<const uint8_t *>(q_tilde) + (size_t) g * qt_nb2;
    uint8_t * dst_g = reinterpret_cast<uint8_t *>(dst) + (size_t) g * dst_nb2;

    for (int32_t r0 = 0; r0 < n_rep; r0 += MAX_CHUNK) {
        const int32_t r_cnt = min(MAX_CHUNK, n_rep - r0);
        float acc_r[MAX_CHUNK];
        float acc_a[MAX_CHUNK];
#pragma unroll
        for (int k = 0; k < MAX_CHUNK; ++k) {
            acc_r[k] = 0.0f;
            acc_a[k] = 0.0f;
        }

        for (int64_t d = tid; d < d_rot; d += nthreads) {
            const float kv = k_rot[d];
            for (int k = 0; k < r_cnt; ++k) {
                const float * qr = reinterpret_cast<const float *>(qr_g + (size_t) (tok * n_rep + r0 + k) * qr_nb1);
                acc_r[k] += qr[d] * kv;
            }
        }

        for (int32_t d = tid; d < d_abs; d += nthreads) {
            const float cv = solokv_load_elem_dev(row + off_ca, row + off_cas, d, qid_abs);
            for (int k = 0; k < r_cnt; ++k) {
                const float * qt = reinterpret_cast<const float *>(qt_g + (size_t) (tok * n_rep + r0 + k) * qt_nb1);
                acc_a[k] += qt[d] * cv;
            }
        }

        for (int k = 0; k < r_cnt; ++k) {
            s_red[k * nthreads + tid] = acc_r[k] * kq_scale + acc_a[k];
        }
        __syncthreads();

        if (tid < 32) {
            for (int k = 0; k < r_cnt; ++k) {
                const float * partial = s_red + k * nthreads + tid;
                // Match the original reduction order across the four warps.
                float sum = (partial[0] + partial[64]) + (partial[32] + partial[96]);
                for (int offset = 16; offset > 0; offset >>= 1) {
                    sum += __shfl_down_sync(0xffffffff, sum, offset);
                }
                if (tid == 0) {
                    float * out_ptr = reinterpret_cast<float *>(dst_g + (size_t) (tok * n_rep + r0 + k) * dst_nb1);
                    out_ptr[s] = sum;
                }
            }
        }
        if (r0 + MAX_CHUNK < n_rep) {
            __syncthreads();
        }
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
static constexpr int SOLOKV_SCORE_TILE = 32;
static constexpr int SOLOKV_SCORE_WARPS = 4;

static __global__ void solokv_score_pack_q_kernel(
        const uint8_t * __restrict__ q_rot, const uint8_t * __restrict__ q_tilde,
        half * __restrict__ packed,
        size_t qr_nb1, size_t qr_nb2, size_t qt_nb1, size_t qt_nb2, int32_t d_abs) {
    constexpr int d_rot = 64;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int width = d_rot + d_abs;
    ggml_cuda_pdl_lc();
    if (d >= width) {
        return;
    }
    const int64_t head = blockIdx.y;
    const int64_t g = blockIdx.z;
    ggml_cuda_pdl_sync();
    const float value = d < d_rot ?
        reinterpret_cast<const float *>(q_rot + g * qr_nb2 + head * qr_nb1)[d] :
        reinterpret_cast<const float *>(q_tilde + g * qt_nb2 + head * qt_nb1)[d - d_rot];
    packed[(g * gridDim.y + head) * width + d] = __float2half_rn(value);
}

template<bool packed_q, bool half_rope>
static __global__ void solokv_score_int4_tile_kernel(
        const uint8_t * __restrict__ kv_buf,
        const float * __restrict__ q_rot,
        const float * __restrict__ q_tilde,
        const int32_t * __restrict__ sel_cells,
        const void * __restrict__ rope_cache,
        const half * __restrict__ q_half,
        float * __restrict__ dst,
        int64_t n_kv, int64_t n_out,
        size_t kv_nb1, size_t qr_nb1, size_t qr_nb2,
        size_t qt_nb1, size_t qt_nb2, size_t dst_nb1, size_t dst_nb2,
        int32_t d_abs, int32_t off_ca, int32_t off_cas, float kq_scale) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    namespace wmma = nvcuda::wmma;
    constexpr int n_heads = 8;
    constexpr int d_rot = 64;
    constexpr int tile_k = 16;
    constexpr int tile_n = SOLOKV_SCORE_TILE;
    __shared__ __align__(32) half q_tiles[SOLOKV_SCORE_WARPS][packed_q ? 1 : n_heads * tile_k];
    __shared__ __align__(32) half k_tiles[SOLOKV_SCORE_WARPS][tile_n * tile_k];
    __shared__ __align__(32) float score_tiles[SOLOKV_SCORE_WARPS][n_heads * tile_n];
    __shared__ int32_t cell_tiles[SOLOKV_SCORE_WARPS][tile_n];

    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int64_t first = ((int64_t) blockIdx.x * SOLOKV_SCORE_WARPS + warp) * tile_n;
    ggml_cuda_pdl_lc();
    if (first >= n_out) {
        return;
    }
    const int64_t slot = first + lane;
    [[maybe_unused]] half * q_tile = q_tiles[warp];
    half * k_tile = k_tiles[warp];
    float * scores = score_tiles[warp];
    int32_t * cells = cell_tiles[warp];
    const int64_t tok = blockIdx.y;
    const int64_t g = blockIdx.z;
    const int64_t rt = tok * n_heads;
    ggml_cuda_pdl_sync();
    const int32_t cell = slot < n_out ? sel_cells[tok * n_out + slot] : -1;
    const bool valid = cell >= 0 && cell < n_kv;
    cells[lane] = valid ? cell : -1;
    uint8_t * out = reinterpret_cast<uint8_t *>(dst) + g * dst_nb2 + rt * dst_nb1;
    if (!__any_sync(0xffffffff, valid)) {
        if (slot < n_out) {
#pragma unroll
            for (int head = 0; head < n_heads; ++head) {
                reinterpret_cast<float *>(out + head * dst_nb1)[slot] = -INFINITY;
            }
        }
        return;
    }
    __syncwarp();

    [[maybe_unused]] const uint8_t * qr = reinterpret_cast<const uint8_t *>(q_rot) + g * qr_nb2 + rt * qr_nb1;
    [[maybe_unused]] const uint8_t * qt = reinterpret_cast<const uint8_t *>(q_tilde) + g * qt_nb2 + rt * qt_nb1;
    const size_t rope_offset = (size_t) g * n_kv * d_rot;
    wmma::fragment<wmma::matrix_a, n_heads, tile_n, tile_k, half, wmma::row_major> q_frag;
    wmma::fragment<wmma::matrix_b, n_heads, tile_n, tile_k, half, wmma::col_major> k_frag;
    wmma::fragment<wmma::accumulator, n_heads, tile_n, tile_k, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    for (int d0 = 0; d0 < d_rot + d_abs; d0 += tile_k) {
        const bool rotary = d0 < d_rot;
        const int d_tile = rotary ? d0 : d0 - d_rot;
        if constexpr (!packed_q) {
            const uint8_t * q = rotary ? qr : qt;
            const size_t q_stride = rotary ? qr_nb1 : qt_nb1;
            for (int i = lane; i < n_heads * tile_k; i += WARP_SIZE) {
                q_tile[i] = __float2half_rn(reinterpret_cast<const float *>(q + (i / tile_k) * q_stride)[d_tile + i % tile_k]);
            }
        }
        for (int i = lane; i < tile_n * tile_k; i += WARP_SIZE) {
            const int32_t selected = cells[i / tile_k];
            const int d = d_tile + i % tile_k;
            if constexpr (half_rope) {
                if (rotary) {
                    k_tile[i] = selected >= 0 ? static_cast<const half *>(rope_cache)[rope_offset + (size_t) selected * d_rot + d] :
                        __float2half_rn(0.0f);
                    continue;
                }
            }
            float value = 0.0f;
            if (selected >= 0) {
                if (rotary) {
                    value = static_cast<const float *>(rope_cache)[rope_offset + (size_t) selected * d_rot + d];
                } else {
                    const uint8_t * row = kv_buf + (size_t) selected * kv_nb1;
                    value = solokv_load_elem_dev(row + off_ca, row + off_cas, d, 2);
                }
            }
            k_tile[i] = __float2half_rn(value);
        }
        __syncwarp();
        if constexpr (packed_q) {
            const int width = d_rot + d_abs;
            const int64_t head = (g * gridDim.y + tok) * n_heads;
            wmma::load_matrix_sync(q_frag, q_half + head * width + d0, width);
        } else {
            wmma::load_matrix_sync(q_frag, q_tile, tile_k);
        }
        wmma::load_matrix_sync(k_frag, k_tile, tile_k);
        wmma::mma_sync(acc, q_frag, k_frag, acc);
        if (d0 == d_rot - tile_k) {
#pragma unroll
            for (int i = 0; i < acc.num_elements; ++i) {
                acc.x[i] *= kq_scale;
            }
        }
        __syncwarp();
    }
    wmma::store_matrix_sync(scores, acc, tile_n, wmma::mem_row_major);
    __syncwarp();

    if (slot < n_out) {
#pragma unroll
        for (int head = 0; head < n_heads; ++head) {
            reinterpret_cast<float *>(out + head * dst_nb1)[slot] =
                cells[lane] >= 0 ? scores[head * tile_n + lane] : -INFINITY;
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}
#endif

static __global__ void solokv_pv_f32_kernel(
        const uint8_t * __restrict__ kv_buf,
        const float   * __restrict__ p_hist,
        const int32_t * __restrict__ sel_cells,
        float         * __restrict__ dst,
        int64_t n_kv,
        int64_t n_sel,
        size_t  kv_nb1,
        size_t  p_nb1, size_t p_nb2,
        size_t  dst_nb1, size_t dst_nb2,
        int32_t d_abs,
        int32_t qid_abs,
        int32_t off_ca,
        int32_t off_cas,
        int32_t n_rep) {
    const int32_t d = (int32_t) (blockIdx.x * blockDim.x + threadIdx.x);
    ggml_cuda_pdl_lc();
    if (d >= d_abs) {
        return;
    }

    const int64_t rt  = blockIdx.y;
    const int64_t g   = blockIdx.z;
    const int64_t tok = rt / n_rep;

    const float * p_row = reinterpret_cast<const float *>(
        reinterpret_cast<const uint8_t *>(p_hist) + (size_t) g * p_nb2 + (size_t) rt * p_nb1);
    float * out_row = reinterpret_cast<float *>(
        reinterpret_cast<uint8_t *>(dst) + (size_t) g * dst_nb2 + (size_t) rt * dst_nb1);

    ggml_cuda_pdl_sync();
    float acc = 0.0f;
    for (int64_t s = 0; s < n_sel; ++s) {
        const float p = p_row[s];
        if (p == 0.0f) {
            continue;
        }
        const int32_t cell = sel_cells ? sel_cells[tok * n_sel + s] : (int32_t) s;
        if (cell < 0 || cell >= n_kv) {
            continue;
        }
        const uint8_t * row = kv_buf + (size_t) cell * kv_nb1;
        acc += p * solokv_load_elem_dev(row + off_ca, row + off_cas, d, qid_abs);
    }
    out_row[d] = acc;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
static constexpr int SOLOKV_PV_WARPS = 4;

static __global__ void solokv_pv_int4_tile_kernel(
        const uint8_t * __restrict__ kv_buf,
        const float * __restrict__ p_hist,
        const int32_t * __restrict__ sel_cells,
        float * __restrict__ dst,
        int64_t n_kv, int64_t n_sel, size_t kv_nb1,
        size_t p_nb1, size_t p_nb2, size_t dst_nb1, size_t dst_nb2,
        int32_t d_abs, int32_t off_ca, int32_t off_cas) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    namespace wmma = nvcuda::wmma;
    constexpr int n_heads = 8;
    constexpr int tile_k = 16;
    constexpr int tile_n = 32;
    // Keep small probabilities representable in F16.
    constexpr float prob_scale = 1024.0f;
    union alignas(32) value_tile {
        half input[2][tile_k * tile_n];
        float output[n_heads][2 * tile_n];
    };
    __shared__ value_tile value_tiles[SOLOKV_PV_WARPS];
    __shared__ __align__(32) half prob_tiles[SOLOKV_PV_WARPS][n_heads * tile_k];

    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int group = blockIdx.x * SOLOKV_PV_WARPS + warp;
    ggml_cuda_pdl_lc();
    if (group >= d_abs / 64) {
        return;
    }
    const int64_t rt = (int64_t) blockIdx.y * n_heads;
    const int64_t g = blockIdx.z;
    const uint8_t * probs = reinterpret_cast<const uint8_t *>(p_hist) + g * p_nb2 + rt * p_nb1;
    const int32_t * cells = sel_cells + (size_t) blockIdx.y * n_sel;
    half * p_tile = prob_tiles[warp];
    value_tile & values = value_tiles[warp];
    wmma::fragment<wmma::matrix_a, n_heads, tile_n, tile_k, half, wmma::row_major> p_frag;
    wmma::fragment<wmma::matrix_b, n_heads, tile_n, tile_k, half, wmma::row_major> v_frag;
    wmma::fragment<wmma::accumulator, n_heads, tile_n, tile_k, float> lo, hi;
    wmma::fill_fragment(lo, 0.0f);
    wmma::fill_fragment(hi, 0.0f);
    ggml_cuda_pdl_sync();

    for (int64_t s = 0; s < n_sel; s += tile_k) {
        const int32_t cell = lane < tile_k && s + lane < n_sel ? cells[s + lane] : -1;
        const unsigned valid = __ballot_sync(0xffffffff, cell >= 0 && cell < n_kv);
        if (valid == 0) {
            continue;
        }
        for (int i = lane; i < n_heads * tile_k; i += WARP_SIZE) {
            const int k = i % tile_k;
            const float p = (valid & (1u << k)) ? reinterpret_cast<const float *>(probs + (i / tile_k) * p_nb1)[s + k] : 0.0f;
            p_tile[i] = __float2half_rn(p * prob_scale);
        }
        for (int k = 0; k < tile_k; ++k) {
            const int32_t selected = __shfl_sync(0xffffffff, cell, k);
            half v_lo = __float2half_rn(0.0f);
            half v_hi = __float2half_rn(0.0f);
            if (valid & (1u << k)) {
                const uint8_t * row = kv_buf + (size_t) selected * kv_nb1;
                const float scale = solokv_fp16_to_f32(solokv_load_u16(row + off_cas + group * 2));
                const uint8_t value = row[off_ca + group * 32 + lane];
                v_lo = __float2half_rn((float) ((value & 15) - 8) * scale);
                v_hi = __float2half_rn((float) ((value >> 4) - 8) * scale);
            }
            values.input[0][k * tile_n + lane] = v_lo;
            values.input[1][k * tile_n + lane] = v_hi;
        }
        __syncwarp();
        wmma::load_matrix_sync(p_frag, p_tile, tile_k);
        wmma::load_matrix_sync(v_frag, values.input[0], tile_n);
        wmma::mma_sync(lo, p_frag, v_frag, lo);
        wmma::load_matrix_sync(v_frag, values.input[1], tile_n);
        wmma::mma_sync(hi, p_frag, v_frag, hi);
        __syncwarp();
    }

    wmma::store_matrix_sync(&values.output[0][0], lo, 2 * tile_n, wmma::mem_row_major);
    wmma::store_matrix_sync(&values.output[0][tile_n], hi, 2 * tile_n, wmma::mem_row_major);
    __syncwarp();

    uint8_t * out = reinterpret_cast<uint8_t *>(dst) + g * dst_nb2 + rt * dst_nb1;
#pragma unroll
    for (int head = 0; head < n_heads; ++head) {
        float * row = reinterpret_cast<float *>(out + head * dst_nb1) + group * 64;
        row[lane] = values.output[head][lane] / prob_scale;
        row[lane + tile_n] = values.output[head][lane + tile_n] / prob_scale;
    }
#else
    NO_DEVICE_CODE;
#endif
}
#endif

template<int n_splits>
static __global__ void solokv_pv_int4_grouped_kernel(
        const uint8_t * __restrict__ kv_buf,
        const float   * __restrict__ p_hist,
        const int32_t * __restrict__ sel_cells,
        float         * __restrict__ dst,
        int64_t n_kv, int64_t n_sel,
        size_t kv_nb1,
        size_t p_nb1, size_t p_nb2,
        size_t dst_nb1, size_t dst_nb2, size_t split_stride,
        int32_t d_abs, int32_t off_ca, int32_t off_cas) {
    constexpr int n_heads = 8;
    const int32_t split = blockIdx.x % n_splits;
    const int32_t packed = (blockIdx.x / n_splits) * blockDim.x + threadIdx.x;
    // One warp processes both nibbles of each byte in a scale group.
    const int32_t lane = threadIdx.x % WARP_SIZE;
    const int32_t group = packed / 32;
    const int32_t d_lo = group * 64 + lane;
    const int64_t rt = (int64_t) blockIdx.y * n_heads;
    const int64_t g = blockIdx.z;
    ggml_cuda_pdl_lc();
    if (d_lo >= d_abs) {
        return;
    }

    const uint8_t * probs = reinterpret_cast<const uint8_t *>(p_hist) + g * p_nb2 + rt * p_nb1;
    const int32_t * cells = sel_cells + (size_t) blockIdx.y * n_sel;
    float lo[n_heads] = {};
    float hi[n_heads] = {};

    ggml_cuda_pdl_sync();
    const int64_t begin = n_sel * split / n_splits;
    const int64_t end = n_sel * (split + 1) / n_splits;
    for (int64_t s = begin; s < end; ++s) {
        const int32_t cell = cells[s];
        if (cell < 0 || cell >= n_kv) {
            continue;
        }
        const float p_local = lane < n_heads ? reinterpret_cast<const float *>(probs + lane * p_nb1)[s] : 0.0f;
        if (!__any_sync(0xffffffff, p_local != 0.0f)) {
            continue;
        }
        const uint8_t * row = kv_buf + (size_t) cell * kv_nb1;
        const float scale = solokv_fp16_to_f32(solokv_load_u16(row + off_cas + group * 2));
        const uint8_t value = row[off_ca + packed];
        const float v_lo = (float) ((value & 15) - 8) * scale;
        const float v_hi = (float) ((value >> 4) - 8) * scale;
#pragma unroll
        for (int head = 0; head < n_heads; ++head) {
            const float p = __shfl_sync(0xffffffff, p_local, head);
            if (p != 0.0f) {
                lo[head] += p * v_lo;
                hi[head] += p * v_hi;
            }
        }
    }

    uint8_t * output = reinterpret_cast<uint8_t *>(dst) + split * split_stride + g * dst_nb2 + rt * dst_nb1;
#pragma unroll
    for (int head = 0; head < n_heads; ++head) {
        float * out_head = reinterpret_cast<float *>(output + head * dst_nb1);
        out_head[d_lo] = lo[head];
        out_head[d_lo + 32] = hi[head];
    }
}

template<int n_splits>
static __global__ void solokv_pv_sum_kernel(
        const float * __restrict__ partials, float * __restrict__ dst,
        int32_t d_abs, size_t row_stride, size_t group_stride, size_t split_stride) {
    const int32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    ggml_cuda_pdl_lc();
    if (d >= d_abs) {
        return;
    }
    const size_t i = blockIdx.z * group_stride + blockIdx.y * row_stride + d;
    ggml_cuda_pdl_sync();
    float sum = partials[i];
#pragma unroll
    for (int split = 1; split < n_splits; ++split) {
        sum += partials[i + split * split_stride];
    }
    dst[i] = sum;
}

void ggml_cuda_solokv_pack(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * stage_r   = dst->src[0];
    const ggml_tensor * stage_a   = dst->src[1];
    const ggml_tensor * slot_idxs = dst->src[2];
    ggml_tensor * kv_buf          = dst->src[3];

    const int32_t r_dim    = ggml_get_op_params_i32(dst, 0);
    const int32_t d_abs    = ggml_get_op_params_i32(dst, 1);
    const int32_t qid_rope = ggml_get_op_params_i32(dst, 2);
    const int32_t qid_abs  = ggml_get_op_params_i32(dst, 3);
    const int32_t off_cr   = ggml_get_op_params_i32(dst, 4);
    const int32_t off_ca   = ggml_get_op_params_i32(dst, 5);
    const int32_t off_crs  = ggml_get_op_params_i32(dst, 6);
    const int32_t off_cas  = ggml_get_op_params_i32(dst, 7);

    const int64_t n_tokens = stage_r->ne[1];
    if (n_tokens <= 0) {
        return;
    }

    const ggml_cuda_kernel_launch_params pack_params(dim3((uint32_t) n_tokens), dim3(256), 0, ctx.stream());
    ggml_cuda_kernel_launch(solokv_pack_f32_kernel, pack_params,
        static_cast<const float *>(stage_r->data),
        static_cast<const float *>(stage_a->data),
        slot_idxs->data,
        static_cast<uint8_t *>(kv_buf->data),
        kv_buf->ne[1],
        stage_r->nb[1],
        stage_a->nb[1],
        kv_buf->nb[1],
        r_dim, d_abs, qid_rope, qid_abs,
        off_cr, off_ca, off_crs, off_cas,
        slot_idxs->type == GGML_TYPE_I64);
}

void ggml_cuda_solokv_score(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * kv_buf    = dst->src[0];
    const ggml_tensor * q_rot     = dst->src[1];
    const ggml_tensor * q_tilde   = dst->src[2];
    const ggml_tensor * dk_rope   = dst->src[3];
    const ggml_tensor * kv_pos    = dst->src[4];
    const ggml_tensor * sel_cells = dst->src[5];

    const int32_t r_dim     = ggml_get_op_params_i32(dst, 0);
    const int32_t d_abs     = ggml_get_op_params_i32(dst, 1);
    const int32_t qid_rope  = ggml_get_op_params_i32(dst, 2);
    const int32_t qid_abs   = ggml_get_op_params_i32(dst, 3);
    const int32_t off_cr    = ggml_get_op_params_i32(dst, 4);
    const int32_t off_ca    = ggml_get_op_params_i32(dst, 5);
    const int32_t off_crs   = ggml_get_op_params_i32(dst, 6);
    const int32_t off_cas   = ggml_get_op_params_i32(dst, 7);
    const int32_t n_rep     = ggml_get_op_params_i32(dst, 8);
    const int32_t n_tokens  = ggml_get_op_params_i32(dst, 9);
    const float   kq_scale  = ggml_get_op_params_f32(dst, 10);
    const float   freq_base = ggml_get_op_params_f32(dst, 11);
    const int32_t sec0      = ggml_get_op_params_i32(dst, 12);
    const int32_t sec1      = ggml_get_op_params_i32(dst, 13);
    const int32_t sec2      = ggml_get_op_params_i32(dst, 14);
    const int32_t rope_mode = ggml_get_op_params_i32(dst, 15);

    const int64_t d_rot = q_rot->ne[0];
    const int64_t g_cnt = q_rot->ne[2];
    const int64_t n_kv  = kv_buf->ne[1];
    const int64_t n_out = dst->ne[0];
    if (n_out <= 0 || n_tokens <= 0 || g_cnt <= 0) {
        return;
    }

    const int block_size = 128;
    const size_t smem_bytes = (size_t) (r_dim + 2 * d_rot + 8 * block_size) * sizeof(float);
    const dim3 grid((uint32_t) n_out, (uint32_t) n_tokens, (uint32_t) g_cnt);

    // Prefill can reuse the reconstructed rotary keys across queries.
    const size_t rope_elements = (size_t) n_kv * g_cnt * d_rot;
    static const bool cache_enabled = std::getenv("GGML_CUDA_SOLOKV_NO_ROPE_CACHE") == nullptr;
    constexpr size_t max_rope_cache_bytes = 32 * 1024 * 1024;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    static const bool tiled_score = std::getenv("GGML_CUDA_SOLOKV_NO_TILED_SCORE") == nullptr;
    static const bool half_cache_enabled = std::getenv("GGML_CUDA_SOLOKV_NO_HALF_ROPE_CACHE") == nullptr;
    const bool use_tiles = tiled_score && sel_cells && qid_abs == 2 && d_rot == 64 && n_rep == 8 &&
        ampere_mma_available(ggml_cuda_info().devices[ctx.device].cc);
    const bool half_cache = use_tiles && half_cache_enabled;
#else
    constexpr bool half_cache = false;
#endif
    const size_t rope_element_size = half_cache ? sizeof(half) : sizeof(float);
    const bool cache_rope = cache_enabled && n_tokens >= 16 &&
        n_kv <= n_out * n_tokens / 4 && rope_elements <= max_rope_cache_bytes / rope_element_size;
    ggml_cuda_pool_alloc<char> rope_cache(ctx.pool());
    if (cache_rope) {
        rope_cache.alloc(rope_elements * rope_element_size);
    }

    static const bool precompute_enabled = std::getenv("GGML_CUDA_SOLOKV_NO_ROPE_FREQ") == nullptr;
    static thread_local float previous_base = 0.0f;
    static thread_local int64_t previous_dims = 0;
    static thread_local solokv_rope_frequencies frequencies{};
    if (d_rot != previous_dims || freq_base != previous_base) {
        previous_dims = d_rot;
        previous_base = freq_base;
        frequencies.valid = precompute_enabled && d_rot / 2 <= solokv_rope_frequencies::capacity;
        if (frequencies.valid) {
            for (int64_t i = 0; i < d_rot / 2; ++i) {
                frequencies.values[i] = std::pow(freq_base, -2.0f * (float) i / (float) d_rot);
            }
        }
    }

    const auto launch = [&](auto prepare, auto parallel, auto half_tag, dim3 launch_grid) {
        const ggml_cuda_kernel_launch_params launch_params(launch_grid, dim3(block_size), smem_bytes, ctx.stream());
        ggml_cuda_kernel_launch(
            solokv_score_f32_kernel<decltype(prepare)::value, decltype(parallel)::value, decltype(half_tag)::value>,
            launch_params,
            static_cast<const uint8_t *>(kv_buf->data),
            static_cast<const float *>(q_rot->data),
            static_cast<const float *>(q_tilde->data),
            dk_rope->data,
            static_cast<const int32_t *>(kv_pos->data),
            sel_cells ? static_cast<const int32_t *>(sel_cells->data) : nullptr,
            static_cast<float *>(dst->data),
            d_rot, n_kv, n_out, kv_pos->ne[0] / n_kv,
            kv_buf->nb[1],
            q_rot->nb[1], q_rot->nb[2],
            q_tilde->nb[1], q_tilde->nb[2],
            dk_rope->nb[1], dk_rope->nb[2],
            dst->nb[1], dst->nb[2],
            r_dim, d_abs, qid_rope, qid_abs,
            off_cr, off_ca, off_crs, off_cas,
            n_rep, n_tokens, kq_scale, freq_base, frequencies,
            sec0, sec1, sec2, rope_mode,
            dk_rope->type == GGML_TYPE_F16, rope_cache.get());
    };
    if (cache_rope) {
        const dim3 rope_grid((uint32_t) n_kv, 1, (uint32_t) g_cnt);
        if (half_cache) {
            launch(std::true_type{}, std::false_type{}, std::true_type{}, rope_grid);
        } else {
            launch(std::true_type{}, std::false_type{}, std::false_type{}, rope_grid);
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
        if (use_tiles) {
            constexpr int block_cols = SOLOKV_SCORE_TILE * SOLOKV_SCORE_WARPS;
            const dim3 tiles((n_out + block_cols - 1) / block_cols, n_tokens, g_cnt);
            const auto launch_tile = [&](auto packed, auto half_tag, const half * q_half) {
                const ggml_cuda_kernel_launch_params tile_params(tiles, dim3(SOLOKV_SCORE_WARPS * WARP_SIZE), 0, ctx.stream());
                ggml_cuda_kernel_launch(
                    solokv_score_int4_tile_kernel<decltype(packed)::value, decltype(half_tag)::value>,
                    tile_params,
                    static_cast<const uint8_t *>(kv_buf->data),
                    static_cast<const float *>(q_rot->data),
                    static_cast<const float *>(q_tilde->data),
                    static_cast<const int32_t *>(sel_cells->data), rope_cache.get(), q_half, static_cast<float *>(dst->data),
                    n_kv, n_out, kv_buf->nb[1], q_rot->nb[1], q_rot->nb[2], q_tilde->nb[1], q_tilde->nb[2],
                    dst->nb[1], dst->nb[2], d_abs, off_ca, off_cas, kq_scale);
            };
            static const bool pack_q = std::getenv("GGML_CUDA_SOLOKV_NO_PACKED_SCORE_Q") == nullptr;
            const size_t q_elements = (size_t) (d_rot + d_abs) * n_tokens * n_rep * g_cnt;
            if (pack_q && n_out >= 128 && q_elements <= 8 * 1024 * 1024) {
                constexpr int pack_block = 256;
                const dim3 pack_grid((d_rot + d_abs + pack_block - 1) / pack_block, n_tokens * n_rep, g_cnt);
                ggml_cuda_pool_alloc<half> q_half(ctx.pool(), q_elements);
                const ggml_cuda_kernel_launch_params pack_q_params(pack_grid, dim3(pack_block), 0, ctx.stream());
                ggml_cuda_kernel_launch(solokv_score_pack_q_kernel, pack_q_params,
                    static_cast<const uint8_t *>(q_rot->data), static_cast<const uint8_t *>(q_tilde->data), q_half.get(),
                    q_rot->nb[1], q_rot->nb[2], q_tilde->nb[1], q_tilde->nb[2], d_abs);
                if (half_cache) {
                    launch_tile(std::true_type{}, std::true_type{}, q_half.get());
                } else {
                    launch_tile(std::true_type{}, std::false_type{}, q_half.get());
                }
            } else {
                if (half_cache) {
                    launch_tile(std::false_type{}, std::true_type{}, nullptr);
                } else {
                    launch_tile(std::false_type{}, std::false_type{}, nullptr);
                }
            }
            return;
        }
#endif
    }
    static const bool parallel_enabled = std::getenv("GGML_CUDA_SOLOKV_NO_PARALLEL_ROPE") == nullptr;
    if (parallel_enabled && n_tokens < 16 && d_rot == 64 && r_dim % 16 == 0 &&
            reinterpret_cast<uintptr_t>(dk_rope->data) % alignof(half2) == 0 &&
            dk_rope->type == GGML_TYPE_F16 && GGML_CUDA_CC_IS_NVIDIA(ggml_cuda_info().devices[ctx.device].cc)) {
        launch(std::false_type{}, std::true_type{}, std::false_type{}, grid);
    } else {
        launch(std::false_type{}, std::false_type{}, std::false_type{}, grid);
    }
}

void ggml_cuda_solokv_pv(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * kv_buf    = dst->src[0];
    const ggml_tensor * p_hist    = dst->src[1];
    const ggml_tensor * sel_cells = dst->src[2];

    const int32_t d_abs   = ggml_get_op_params_i32(dst, 0);
    const int32_t qid_abs = ggml_get_op_params_i32(dst, 1);
    const int32_t off_ca  = ggml_get_op_params_i32(dst, 2);
    const int32_t off_cas = ggml_get_op_params_i32(dst, 3);
    const int32_t n_rep   = ggml_get_op_params_i32(dst, 4);

    const int64_t rt_cnt = p_hist->ne[1];
    const int64_t g_cnt  = p_hist->ne[2];
    const int64_t n_kv   = kv_buf->ne[1];
    const int64_t n_sel  = p_hist->ne[0];
    if (d_abs <= 0 || rt_cnt <= 0 || g_cnt <= 0) {
        return;
    }

    const int block_size = 128;
    const dim3 grid((uint32_t) ((d_abs + block_size - 1) / block_size), (uint32_t) rt_cnt, (uint32_t) g_cnt);

    static const bool grouped_enabled = std::getenv("GGML_CUDA_SOLOKV_NO_GROUPED_PV") == nullptr;
    static const bool split_enabled = std::getenv("GGML_CUDA_SOLOKV_NO_SPLIT_PV") == nullptr;
    const int64_t n_tokens = ggml_get_op_params_i32(dst, 5);
    const bool long_history = n_sel >= 512 && n_kv >= 512;
    if (grouped_enabled && qid_abs == 2 && n_rep == 8 && sel_cells && (n_tokens > 8 || long_history)) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
        static const bool tiled_enabled = std::getenv("GGML_CUDA_SOLOKV_NO_TILED_PV") == nullptr;
        if (tiled_enabled && n_tokens >= 16 && long_history &&
                ampere_mma_available(ggml_cuda_info().devices[ctx.device].cc)) {
            const dim3 tiles((d_abs / 64 + SOLOKV_PV_WARPS - 1) / SOLOKV_PV_WARPS, n_tokens, g_cnt);
            const ggml_cuda_kernel_launch_params tile_params(tiles, dim3(SOLOKV_PV_WARPS * WARP_SIZE), 0, ctx.stream());
            ggml_cuda_kernel_launch(solokv_pv_int4_tile_kernel, tile_params,
                static_cast<const uint8_t *>(kv_buf->data), static_cast<const float *>(p_hist->data),
                static_cast<const int32_t *>(sel_cells->data), static_cast<float *>(dst->data),
                n_kv, n_sel, kv_buf->nb[1], p_hist->nb[1], p_hist->nb[2],
                dst->nb[1], dst->nb[2], d_abs, off_ca, off_cas);
            return;
        }
#endif
        constexpr int grouped_block_size = 64;
        const int tiles = (d_abs / 2 + grouped_block_size - 1) / grouped_block_size;
        const auto launch = [&](auto splits, float * output, size_t split_stride) {
            const dim3 grouped_grid(tiles * decltype(splits)::value, (uint32_t) n_tokens, (uint32_t) g_cnt);
            const ggml_cuda_kernel_launch_params grouped_params(grouped_grid, dim3(grouped_block_size), 0, ctx.stream());
            ggml_cuda_kernel_launch(
                solokv_pv_int4_grouped_kernel<decltype(splits)::value>,
                grouped_params,
                static_cast<const uint8_t *>(kv_buf->data),
                static_cast<const float *>(p_hist->data),
                static_cast<const int32_t *>(sel_cells->data), output,
                n_kv, n_sel, kv_buf->nb[1], p_hist->nb[1], p_hist->nb[2],
                dst->nb[1], dst->nb[2], split_stride, d_abs, off_ca, off_cas);
        };

        const auto launch_split = [&](auto splits) {
            constexpr int n_splits = decltype(splits)::value;
            const size_t split_stride = dst->nb[2] * g_cnt;
            ggml_cuda_pool_alloc<float> partials(ctx.pool(), n_splits * split_stride / sizeof(float));
            launch(splits, partials.get(), split_stride);
            const ggml_cuda_kernel_launch_params sum_params(grid, dim3(block_size), 0, ctx.stream());
            ggml_cuda_kernel_launch(solokv_pv_sum_kernel<n_splits>, sum_params,
                partials.get(), static_cast<float *>(dst->data), d_abs, dst->nb[1] / sizeof(float),
                dst->nb[2] / sizeof(float), split_stride / sizeof(float));
        };
        if (split_enabled && n_tokens <= 8) {
            if (n_tokens <= 2) {
                launch_split(std::integral_constant<int, 8>{});
            } else {
                launch_split(std::integral_constant<int, 4>{});
            }
        } else {
            launch(std::integral_constant<int, 1>{}, static_cast<float *>(dst->data), 0);
        }
        return;
    }

    const ggml_cuda_kernel_launch_params pv_params(grid, dim3(block_size), 0, ctx.stream());
    ggml_cuda_kernel_launch(solokv_pv_f32_kernel, pv_params,
        static_cast<const uint8_t *>(kv_buf->data),
        static_cast<const float *>(p_hist->data),
        sel_cells ? static_cast<const int32_t *>(sel_cells->data) : nullptr,
        static_cast<float *>(dst->data),
        n_kv, n_sel,
        kv_buf->nb[1],
        p_hist->nb[1], p_hist->nb[2],
        dst->nb[1], dst->nb[2],
        d_abs, qid_abs, off_ca, off_cas, n_rep);
}

bool ggml_cuda_solokv_supported(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_SOLOKV_PACK:
            return op->src[0] && op->src[1] && op->src[2] && op->src[3] &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   (op->src[2]->type == GGML_TYPE_I64 || op->src[2]->type == GGML_TYPE_I32) &&
                   op->src[3]->type == GGML_TYPE_I8;
        case GGML_OP_SOLOKV_SCORE:
            return op->src[0] && op->src[1] && op->src[2] && op->src[3] && op->src[4] &&
                   op->type == GGML_TYPE_F32 &&
                   op->src[0]->type == GGML_TYPE_I8 &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   op->src[2]->type == GGML_TYPE_F32 &&
                   (op->src[3]->type == GGML_TYPE_F16 || op->src[3]->type == GGML_TYPE_F32) &&
                   op->src[4]->type == GGML_TYPE_I32 &&
                   (!op->src[5] || op->src[5]->type == GGML_TYPE_I32);
        case GGML_OP_SOLOKV_PV:
            return op->src[0] && op->src[1] &&
                   op->type == GGML_TYPE_F32 &&
                   op->src[0]->type == GGML_TYPE_I8 &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   (!op->src[2] || op->src[2]->type == GGML_TYPE_I32);
        default:
            return false;
    }
}
