#include "solokv.cuh"
#include "common-arch.cuh"
#include "common-reduce.cuh"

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
            float sn, c;
            sincosf(theta, &sn, &c);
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

        if constexpr (parallel_rope) {
            // Fast path for INT4 c_abs: one uint32_t (8 nibbles) and one scale per thread.
            if (qid_abs == 2 && (d_abs % 64 == 0) && ((d_abs / 64) * 8 <= nthreads) &&
                    ((qt_nb1 & 15) == 0) && ((reinterpret_cast<uintptr_t>(q_tilde) & 15) == 0) &&
                    ((off_ca & 3) == 0) && ((kv_nb1 & 3) == 0)) {
                const int32_t n_words = (d_abs / 64) * 8;
                if (tid < n_words) {
                    const int32_t grp = tid >> 3;
                    const int32_t w   = tid & 7;
                    const int32_t d_lo = grp * 64 + w * 4;
                    const int32_t d_hi = d_lo + 32;
                    const float sc = solokv_fp16_to_f32(solokv_load_u16(row + off_cas + (size_t) grp * 2));
                    const uint32_t word = *reinterpret_cast<const uint32_t *>(row + off_ca + (size_t) grp * 32 + w * 4);
                    const float v0 = (float) ((int32_t) (word & 0xFu) - 8);
                    const float v1 = (float) ((int32_t) ((word >> 8) & 0xFu) - 8);
                    const float v2 = (float) ((int32_t) ((word >> 16) & 0xFu) - 8);
                    const float v3 = (float) ((int32_t) ((word >> 24) & 0xFu) - 8);
                    const float v4 = (float) ((int32_t) ((word >> 4) & 0xFu) - 8);
                    const float v5 = (float) ((int32_t) ((word >> 12) & 0xFu) - 8);
                    const float v6 = (float) ((int32_t) ((word >> 20) & 0xFu) - 8);
                    const float v7 = (float) ((int32_t) ((word >> 28) & 0xFu) - 8);
                    for (int k = 0; k < r_cnt; ++k) {
                        const uint8_t * qt_row = qt_g + (size_t) (tok * n_rep + r0 + k) * qt_nb1;
                        const float4 qlo = *reinterpret_cast<const float4 *>(qt_row + (size_t) d_lo * 4);
                        const float4 qhi = *reinterpret_cast<const float4 *>(qt_row + (size_t) d_hi * 4);
                        const float s_loc = (qlo.x * v0 + qlo.y * v1 + qlo.z * v2 + qlo.w * v3) +
                                            (qhi.x * v4 + qhi.y * v5 + qhi.z * v6 + qhi.w * v7);
                        acc_a[k] += s_loc * sc;
                    }
                }
            } else {
                for (int32_t d = tid; d < d_abs; d += nthreads) {
                    const float cv = solokv_load_elem_dev(row + off_ca, row + off_cas, d, qid_abs);
                    for (int k = 0; k < r_cnt; ++k) {
                        const float * qt = reinterpret_cast<const float *>(qt_g + (size_t) (tok * n_rep + r0 + k) * qt_nb1);
                        acc_a[k] += qt[d] * cv;
                    }
                }
            }
        } else {
            for (int32_t d = tid; d < d_abs; d += nthreads) {
                const float cv = solokv_load_elem_dev(row + off_ca, row + off_cas, d, qid_abs);
                for (int k = 0; k < r_cnt; ++k) {
                    const float * qt = reinterpret_cast<const float *>(qt_g + (size_t) (tok * n_rep + r0 + k) * qt_nb1);
                    acc_a[k] += qt[d] * cv;
                }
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
static __device__ __forceinline__ void solokv_compute_rope_warp_f16(
        const uint8_t * kv_buf,
        const half2     dk_s[64][33],
        const int32_t * kv_pos,
        half          * dst_c,
        int64_t         cell,
        int64_t         n_kv,
        int64_t         n_pos_per_embd,
        size_t          kv_nb1,
        int32_t         off_cr,
        int32_t         off_crs,
        float           inv_freq,
        int32_t         sector,
        int32_t         sec0,
        int32_t         sec1,
        int32_t         sec2,
        bool            is_imrope,
        bool            is_mrope,
        int             lane) {
    const uint8_t * row = kv_buf + (size_t) cell * kv_nb1;
    const float s = solokv_fp16_to_f32(solokv_load_u16(row + off_crs));
    const float c0 = solokv_fp8e4m3_to_f32(row[off_cr + 2 * lane]) * s;
    const float c1 = solokv_fp8e4m3_to_f32(row[off_cr + 2 * lane + 1]) * s;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
#pragma unroll 8
    for (int k2 = 0; k2 < 32; ++k2) {
        const float cl = __shfl_sync(0xffffffff, c0, k2);
        const float ch = __shfl_sync(0xffffffff, c1, k2);
        const float2 w0 = __half22float2(dk_s[lane][k2]);
        const float2 w1 = __half22float2(dk_s[lane + 32][k2]);
        acc0 = fmaf(w0.x, cl, fmaf(w0.y, ch, acc0));
        acc1 = fmaf(w1.x, cl, fmaf(w1.y, ch, acc1));
    }

    const int32_t pt = kv_pos[cell];
    int32_t p = pt;
    if (is_imrope) {
        if ((sector % 3) == 1 && sector < 3 * sec1) {
            p = (n_pos_per_embd >= 4) ? kv_pos[n_kv + cell] : pt;
        } else if ((sector % 3) == 2 && sector < 3 * sec2) {
            p = (n_pos_per_embd >= 4) ? kv_pos[2 * n_kv + cell] : pt;
        }
    } else if (is_mrope) {
        if (sector < sec0) {
            p = pt;
        } else if (sector < sec0 + sec1) {
            p = (n_pos_per_embd >= 4) ? kv_pos[n_kv + cell] : pt;
        } else if (sector < sec0 + sec1 + sec2) {
            p = (n_pos_per_embd >= 4) ? kv_pos[2 * n_kv + cell] : pt;
        }
    }
    float sn, c;
    sincosf((float) p * inv_freq, &sn, &c);
    dst_c[lane]      = __float2half_rn(acc0 * c - acc1 * sn);
    dst_c[lane + 32] = __float2half_rn(acc0 * sn + acc1 * c);
}

static __global__ void solokv_prepare_rope_f16_kernel(
        const uint8_t * __restrict__ kv_buf,
        const void    * __restrict__ dk_rope,
        const int32_t * __restrict__ kv_pos,
        half          * __restrict__ rope_cache,
        int64_t n_kv,
        int64_t n_pos_per_embd,
        size_t  kv_nb1,
        size_t  dk_nb1, size_t dk_nb2,
        int32_t off_cr,
        int32_t off_crs,
        solokv_rope_frequencies frequencies,
        int32_t sec0,
        int32_t sec1,
        int32_t sec2,
        int32_t rope_mode) {
    constexpr int warps = 8;
    // Odd second stride avoids bank conflicts when lanes index distinct rows.
    __shared__ half2 dk_s[64][33];

    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int64_t g = blockIdx.z;

    const uint8_t * dk_g = static_cast<const uint8_t *>(dk_rope) + (size_t) g * dk_nb2;
    for (int idx = threadIdx.x; idx < 64 * 32; idx += warps * WARP_SIZE) {
        const int d = idx >> 5;
        const int k2 = idx & 31;
        dk_s[d][k2] = reinterpret_cast<const half2 *>(dk_g + (size_t) d * dk_nb1)[k2];
    }
    __syncthreads();

    const bool is_imrope = (rope_mode == GGML_ROPE_TYPE_IMROPE);
    const bool is_mrope  = (rope_mode == GGML_ROPE_TYPE_MROPE);
    const int32_t sect_dims = sec0 + sec1 + sec2;
    const int32_t sector = (sect_dims > 0) ? (lane % sect_dims) : lane;
    const float inv_freq = frequencies.values[lane];

    for (int64_t cell = (int64_t) blockIdx.x * warps + warp; cell < n_kv; cell += (int64_t) gridDim.x * warps) {
        half * dst_c = rope_cache + ((size_t) g * n_kv + cell) * 64;
        solokv_compute_rope_warp_f16(kv_buf, dk_s, kv_pos, dst_c, cell, n_kv, n_pos_per_embd, kv_nb1,
                off_cr, off_crs, inv_freq, sector, sec0, sec1, sec2, is_imrope, is_mrope, lane);
    }
}

static constexpr int SOLOKV_ROPE_HASH_MASK = 16383;

template<bool use_lookup, bool first_tok = false, bool pack_q = false>
static __global__ void solokv_prepare_rope_sel_f16_kernel(
        const uint8_t * __restrict__ kv_buf,
        const void    * __restrict__ dk_rope,
        const int32_t * __restrict__ kv_pos,
        const int32_t * __restrict__ sel_cells,
        half          * __restrict__ rope_sel,
        int32_t       * __restrict__ rope_idx,
        uint32_t      * __restrict__ hash_slot,
        int64_t n_kv,
        int64_t n_out,
        int64_t n_tokens,
        int64_t n_pos_per_embd,
        size_t  kv_nb1,
        size_t  dk_nb1, size_t dk_nb2,
        int32_t off_cr,
        int32_t off_crs,
        solokv_rope_frequencies frequencies,
        int32_t sec0,
        int32_t sec1,
        int32_t sec2,
        int32_t rope_mode,
        const uint8_t * __restrict__ q_rot = nullptr,
        const uint8_t * __restrict__ q_tilde = nullptr,
        half          * __restrict__ q_half = nullptr,
        size_t  qr_nb1 = 0, size_t qr_nb2 = 0,
        size_t  qt_nb1 = 0, size_t qt_nb2 = 0,
        int32_t d_abs = 0,
        float   kq_scale = 0.0f,
        uint32_t sel_blocks = 0,
        int32_t n_rep = 0) {
    if constexpr (pack_q) {
        // Pack queries in separate thread blocks alongside rotary preparation to drop one launch boundary.
        if (blockIdx.x >= sel_blocks) {
            constexpr int d_rot = 64;
            const int width = d_rot + d_abs;
            const uint32_t pack_x = (uint32_t) ((width + blockDim.x - 1) / blockDim.x);
            const uint32_t pi = blockIdx.x - sel_blocks;
            const int64_t head = first_tok
                ? (int64_t) (pi / pack_x)
                : (int64_t) blockIdx.y * n_rep + (int64_t) (pi / pack_x);
            const int d = (int) (pi % pack_x) * blockDim.x + threadIdx.x;
            const int64_t n_heads = n_tokens * n_rep;
            if (head < n_heads && d < width) {
                const int64_t g = blockIdx.z;
                const float value = d < d_rot ?
                    reinterpret_cast<const float *>(q_rot + g * qr_nb2 + head * qr_nb1)[d] * kq_scale :
                    reinterpret_cast<const float *>(q_tilde + g * qt_nb2 + head * qt_nb1)[d - d_rot];
                q_half[(g * n_heads + head) * width + d] = __float2half_rn(value);
            }
            return;
        }
    }
    constexpr int warps = 8;
    __shared__ half2 dk_s[64][33];

    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int64_t tok = first_tok ? 0 : (int64_t) blockIdx.y + use_lookup;
    const int64_t g = blockIdx.z;
    const int64_t slot = (int64_t) blockIdx.x * warps + warp;

    const uint8_t * dk_g = static_cast<const uint8_t *>(dk_rope) + (size_t) g * dk_nb2;
    for (int idx = threadIdx.x; idx < 64 * 32; idx += warps * WARP_SIZE) {
        const int d = idx >> 5;
        const int k2 = idx & 31;
        dk_s[d][k2] = reinterpret_cast<const half2 *>(dk_g + (size_t) d * dk_nb1)[k2];
    }
    __syncthreads();

    if (slot >= n_out) {
        return;
    }

    const int64_t out_slot = tok * n_out + slot;
    const int32_t cell = sel_cells[out_slot];
    if (cell < 0 || cell >= n_kv) {
        return;
    }

    // Reuse rotary keys computed for token 0 when later verify tokens select the same cell.
    if constexpr (use_lookup && !first_tok) {
        const uint32_t cand = hash_slot[cell & SOLOKV_ROPE_HASH_MASK];
        if (cand < n_out && sel_cells[cand] == cell) {
            if (g == 0 && lane == 0) {
                rope_idx[out_slot] = (int32_t) cand;
            }
            return;
        }
    }

    const bool is_imrope = (rope_mode == GGML_ROPE_TYPE_IMROPE);
    const bool is_mrope  = (rope_mode == GGML_ROPE_TYPE_MROPE);
    const int32_t sect_dims = sec0 + sec1 + sec2;
    const int32_t sector = (sect_dims > 0) ? (lane % sect_dims) : lane;
    const float inv_freq = frequencies.values[lane];

    half * dst_c = rope_sel + ((size_t) g * n_tokens * n_out + out_slot) * 64;
    solokv_compute_rope_warp_f16(kv_buf, dk_s, kv_pos, dst_c, cell, n_kv, n_pos_per_embd, kv_nb1,
            off_cr, off_crs, inv_freq, sector, sec0, sec1, sec2, is_imrope, is_mrope, lane);

    if constexpr (use_lookup) {
        if (g == 0 && lane == 0) {
            rope_idx[out_slot] = (int32_t) out_slot;
            if constexpr (first_tok) {
                atomicMin(hash_slot + (cell & SOLOKV_ROPE_HASH_MASK), (uint32_t) slot);
            }
        }
    }
}

static constexpr int SOLOKV_SCORE_TILE = 32;
static constexpr int SOLOKV_SCORE_WARPS = 4;

static __global__ void solokv_score_pack_q_kernel(
        const uint8_t * __restrict__ q_rot, const uint8_t * __restrict__ q_tilde,
        half * __restrict__ packed,
        size_t qr_nb1, size_t qr_nb2, size_t qt_nb1, size_t qt_nb2, int32_t d_abs, float kq_scale) {
    constexpr int d_rot = 64;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int width = d_rot + d_abs;
    if (d >= width) {
        return;
    }
    const int64_t head = blockIdx.y;
    const int64_t g = blockIdx.z;
    const float value = d < d_rot ?
        reinterpret_cast<const float *>(q_rot + g * qr_nb2 + head * qr_nb1)[d] * kq_scale :
        reinterpret_cast<const float *>(q_tilde + g * qt_nb2 + head * qt_nb1)[d - d_rot];
    packed[(g * gridDim.y + head) * width + d] = __float2half_rn(value);
}

static __device__ __forceinline__ uint4 solokv_nib16_pack_half2(
        uint4 u, bool hi_nib, half2 sc2, half2 h1032, uint4 & out1) {
    const uint32_t words[4] = { u.x, u.y, u.z, u.w };
    const uint32_t shift = hi_nib ? 4u : 0u;
    half2 h[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t w = words[j] >> shift;
        const uint32_t p0 = (w & 0x0000000Fu) | ((w << 8) & 0x000F0000u) | 0x64006400u;
        const uint32_t p1 = ((w >> 16) & 0x0000000Fu) | ((w >> 8) & 0x000F0000u) | 0x64006400u;
        h[2 * j + 0] = __hmul2(__hsub2(*reinterpret_cast<const half2 *>(&p0), h1032), sc2);
        h[2 * j + 1] = __hmul2(__hsub2(*reinterpret_cast<const half2 *>(&p1), h1032), sc2);
    }
    const uint4 * src4 = reinterpret_cast<const uint4 *>(h);
    out1 = src4[1];
    return src4[0];
}

static __device__ __forceinline__ void solokv_unpack_nib16_row(
        uint4 u, bool hi_nib, half2 sc2, half2 h1032, uint4 * dst4) {
    uint4 out1;
    dst4[0] = solokv_nib16_pack_half2(u, hi_nib, sc2, h1032, out1);
    dst4[1] = out1;
}

template<bool packed_q, bool half_rope, bool indexed_rope = false, int n_tiles = 1>
static __global__ void solokv_score_int4_tile_kernel(
        const uint8_t * __restrict__ kv_buf,
        const float * __restrict__ q_rot,
        const float * __restrict__ q_tilde,
        const int32_t * __restrict__ sel_cells,
        const void * __restrict__ rope_cache,
        const int32_t * __restrict__ rope_idx,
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
    __shared__ __align__(32) half k_tiles[SOLOKV_SCORE_WARPS][n_tiles][tile_n * tile_k];
    __shared__ __align__(32) float score_tiles[SOLOKV_SCORE_WARPS][n_heads * tile_n];
    [[maybe_unused]] __shared__ int32_t cell_tiles[SOLOKV_SCORE_WARPS][half_rope ? 1 : n_tiles][half_rope ? 1 : tile_n];

    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int64_t first = ((int64_t) blockIdx.x * SOLOKV_SCORE_WARPS + warp) * (n_tiles * tile_n);
    if (first >= n_out) {
        return;
    }
    [[maybe_unused]] half * q_tile = q_tiles[warp];
    float * scores = score_tiles[warp];
    const int64_t tok = blockIdx.y;
    const int64_t g = blockIdx.z;
    const int64_t rt = tok * n_heads;
    uint8_t * out = reinterpret_cast<uint8_t *>(dst) + g * dst_nb2 + rt * dst_nb1;

    int64_t slots[n_tiles];
    int32_t my_cells[n_tiles];
    bool valid[n_tiles];
    bool any_valid = false;
#pragma unroll
    for (int t = 0; t < n_tiles; ++t) {
        slots[t] = first + t * tile_n + lane;
        const int32_t cell = slots[t] < n_out ? sel_cells[tok * n_out + slots[t]] : -1;
        valid[t] = cell >= 0 && cell < n_kv;
        my_cells[t] = valid[t] ? cell : -1;
        if constexpr (!half_rope) {
            cell_tiles[warp][t][lane] = my_cells[t];
        }
        any_valid |= valid[t];
    }
    if (!__any_sync(0xffffffff, any_valid)) {
#pragma unroll
        for (int t = 0; t < n_tiles; ++t) {
            if (slots[t] < n_out) {
#pragma unroll
                for (int head = 0; head < n_heads; ++head) {
                    reinterpret_cast<float *>(out + head * dst_nb1)[slots[t]] = -INFINITY;
                }
            }
        }
        return;
    }
    if constexpr (!half_rope) {
        __syncwarp();
    }

    [[maybe_unused]] const uint8_t * qr = reinterpret_cast<const uint8_t *>(q_rot) + g * qr_nb2 + rt * qr_nb1;
    [[maybe_unused]] const uint8_t * qt = reinterpret_cast<const uint8_t *>(q_tilde) + g * qt_nb2 + rt * qt_nb1;
    const size_t rope_offset = indexed_rope ? ((size_t) g * gridDim.y * n_out * d_rot) : ((size_t) g * n_kv * d_rot);
    [[maybe_unused]] int32_t ridx[n_tiles];
    const uint8_t * my_rows[n_tiles];
#pragma unroll
    for (int t = 0; t < n_tiles; ++t) {
        if constexpr (indexed_rope) {
            const int64_t out_slot = tok * n_out + slots[t];
            ridx[t] = rope_idx && valid[t] ? rope_idx[out_slot] : (int32_t) out_slot;
        } else {
            ridx[t] = my_cells[t];
        }
        my_rows[t] = valid[t] ? (kv_buf + (size_t) my_cells[t] * kv_nb1) : nullptr;
    }
    [[maybe_unused]] const int width = d_rot + d_abs;
    [[maybe_unused]] const int64_t q_head = (g * gridDim.y + tok) * n_heads;
    const half2 h1032 = __float2half2_rn(1032.0f);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    wmma::fragment<wmma::matrix_a, n_heads, tile_n, tile_k, half, wmma::row_major> q_frag;
    wmma::fragment<wmma::matrix_b, n_heads, tile_n, tile_k, half, wmma::col_major> k_frag;
    wmma::fragment<wmma::accumulator, n_heads, tile_n, tile_k, float> acc[n_tiles];
#pragma unroll
    for (int t = 0; t < n_tiles; ++t) {
        wmma::fill_fragment(acc[t], 0.0f);
    }

    // Rotary section (d_rot == 64): kq_scale is already folded into q_half when packed_q is true.
    for (int d0 = 0; d0 < d_rot; d0 += tile_k) {
        if constexpr (!packed_q) {
            for (int i = lane; i < n_heads * tile_k; i += WARP_SIZE) {
                q_tile[i] = __float2half_rn(reinterpret_cast<const float *>(qr + (i / tile_k) * qr_nb1)[d0 + i % tile_k]);
            }
        }
#pragma unroll
        for (int t = 0; t < n_tiles; ++t) {
            half * k_tile = k_tiles[warp][t];
            if constexpr (half_rope) {
                uint4 * dst4 = reinterpret_cast<uint4 *>(k_tile + lane * tile_k);
                if (valid[t]) {
                    const uint4 * src4 = reinterpret_cast<const uint4 *>(static_cast<const half *>(rope_cache) + rope_offset + (size_t) ridx[t] * d_rot + d0);
                    dst4[0] = src4[0];
                    dst4[1] = src4[1];
                } else {
                    dst4[0] = z4;
                    dst4[1] = z4;
                }
            } else {
                for (int i = lane; i < tile_n * tile_k; i += WARP_SIZE) {
                    const int32_t selected = cell_tiles[warp][t][i / tile_k];
                    k_tile[i] = __float2half_rn(selected >= 0 ? static_cast<const float *>(rope_cache)[rope_offset + (size_t) selected * d_rot + d0 + i % tile_k] : 0.0f);
                }
            }
        }
        __syncwarp();
        if constexpr (packed_q) {
            wmma::load_matrix_sync(q_frag, q_half + q_head * width + d0, width);
        } else {
            wmma::load_matrix_sync(q_frag, q_tile, tile_k);
        }
#pragma unroll
        for (int t = 0; t < n_tiles; ++t) {
            wmma::load_matrix_sync(k_frag, k_tiles[warp][t], tile_k);
            wmma::mma_sync(acc[t], q_frag, k_frag, acc[t]);
        }
        __syncwarp();
    }
    if constexpr (!packed_q) {
#pragma unroll
        for (int t = 0; t < n_tiles; ++t) {
#pragma unroll
            for (int i = 0; i < acc[t].num_elements; ++i) {
                acc[t].x[i] *= kq_scale;
            }
        }
    }

    // Absolute section: one scale and two 16-byte loads cover each 64-dim group (4 tiles).
    const int n_grp = d_abs / 64;
    for (int grp = 0; grp < n_grp; ++grp) {
        half2 sc2[n_tiles];
        uint4 b0[n_tiles];
        uint4 b1[n_tiles];
#pragma unroll
        for (int t = 0; t < n_tiles; ++t) {
            const half sc_h = valid[t] ? __ushort_as_half(solokv_load_u16(my_rows[t] + off_cas + grp * 2)) : __float2half_rn(0.0f);
            sc2[t] = __half2half2(sc_h);
            b0[t] = valid[t] ? *reinterpret_cast<const uint4 *>(my_rows[t] + off_ca + grp * 32) : z4;
            b1[t] = valid[t] ? *reinterpret_cast<const uint4 *>(my_rows[t] + off_ca + grp * 32 + 16) : z4;
        }

#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int d_tile = grp * 64 + sub * tile_k;
            [[maybe_unused]] const int d0 = d_rot + d_tile;
            if constexpr (!packed_q) {
                for (int i = lane; i < n_heads * tile_k; i += WARP_SIZE) {
                    q_tile[i] = __float2half_rn(reinterpret_cast<const float *>(qt + (i / tile_k) * qt_nb1)[d_tile + i % tile_k]);
                }
            }
#pragma unroll
            for (int t = 0; t < n_tiles; ++t) {
                uint4 * dst4 = reinterpret_cast<uint4 *>(k_tiles[warp][t] + lane * tile_k);
                if (valid[t]) {
                    solokv_unpack_nib16_row((sub & 1) ? b1[t] : b0[t], sub >= 2, sc2[t], h1032, dst4);
                } else {
                    dst4[0] = z4;
                    dst4[1] = z4;
                }
            }
            __syncwarp();
            if constexpr (packed_q) {
                wmma::load_matrix_sync(q_frag, q_half + q_head * width + d0, width);
            } else {
                wmma::load_matrix_sync(q_frag, q_tile, tile_k);
            }
#pragma unroll
            for (int t = 0; t < n_tiles; ++t) {
                wmma::load_matrix_sync(k_frag, k_tiles[warp][t], tile_k);
                wmma::mma_sync(acc[t], q_frag, k_frag, acc[t]);
            }
            __syncwarp();
        }
    }
#pragma unroll
    for (int t = 0; t < n_tiles; ++t) {
        wmma::store_matrix_sync(scores, acc[t], tile_n, wmma::mem_row_major);
        __syncwarp();
        if (slots[t] < n_out) {
#pragma unroll
            for (int head = 0; head < n_heads; ++head) {
                reinterpret_cast<float *>(out + head * dst_nb1)[slots[t]] =
                    my_cells[t] >= 0 ? scores[head * tile_n + lane] : -INFINITY;
            }
        }
        if (t + 1 < n_tiles) {
            __syncwarp();
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

struct alignas(8) solokv_pair_both {
    int32_t c0;
    uint16_t s0;
    uint16_t s1;
};

static constexpr int SOLOKV_PAIR_HT_SIZE = 4096;
static constexpr int SOLOKV_PAIR_HT_MASK = SOLOKV_PAIR_HT_SIZE - 1;

static __global__ void solokv_pair_build_kernel(
        const int32_t * __restrict__ sel_cells,
        solokv_pair_both * __restrict__ both_list,
        uint16_t * __restrict__ solo0,
        uint16_t * __restrict__ solo1,
        int4 * __restrict__ counts,
        int64_t n_kv,
        int64_t n_out,
        int64_t n_pools) {
    __shared__ int32_t ht[SOLOKV_PAIR_HT_SIZE];
    __shared__ int32_t matched0[1024];
    __shared__ int n_both;
    __shared__ int n_o0;
    __shared__ int n_o1;

    const int tid = threadIdx.x;
    const int64_t p = blockIdx.x;
    const int64_t t0 = 2 * p;
    const int64_t t1 = t0 + 1;
    const int32_t * row0 = sel_cells + t0 * n_out;
    const int32_t * row1 = sel_cells + t1 * n_out;

    for (int i = tid; i < SOLOKV_PAIR_HT_SIZE; i += blockDim.x) {
        ht[i] = -1;
    }
    for (int i = tid; i < n_pools; i += blockDim.x) {
        matched0[i] = 0;
    }
    if (tid == 0) {
        n_both = 0;
        n_o0 = 0;
        n_o1 = 0;
    }
    __syncthreads();

    const auto is_contig_pool = [&](const int32_t * row, int s, int32_t & c0) -> bool {
        const int32_t * ptr = row + (size_t) s * 4;
        const int32_t v0 = ptr[0];
        const int32_t v1 = ptr[1];
        const int32_t v2 = ptr[2];
        const int32_t v3 = ptr[3];
        c0 = v0;
        return v0 >= 0 && (int64_t) v0 + 3 < n_kv && v1 == v0 + 1 && v2 == v0 + 2 && v3 == v0 + 3;
    };

    for (int s = tid; s < n_pools; s += blockDim.x) {
        int32_t c0;
        if (is_contig_pool(row0, s, c0)) {
            const uint32_t h = ((uint32_t) c0 * 2654435761u) >> 20;
            atomicCAS(&ht[h & SOLOKV_PAIR_HT_MASK], -1, s);
        }
    }
    __syncthreads();

    for (int s = tid; s < n_pools; s += blockDim.x) {
        int32_t c0;
        if (is_contig_pool(row1, s, c0)) {
            const uint32_t h = ((uint32_t) c0 * 2654435761u) >> 20;
            const int32_t s0 = ht[h & SOLOKV_PAIR_HT_MASK];
            if (s0 >= 0 && row0[(size_t) s0 * 4] == c0 && atomicExch(&matched0[s0], 1) == 0) {
                const int idx = atomicAdd(&n_both, 1);
                both_list[p * n_pools + idx] = { c0, (uint16_t) s0, (uint16_t) s };
                continue;
            }
        }
        const int idx = atomicAdd(&n_o1, 1);
        solo1[p * n_pools + idx] = (uint16_t) s;
    }
    __syncthreads();

    for (int s = tid; s < n_pools; s += blockDim.x) {
        if (matched0[s] == 0) {
            const int idx = atomicAdd(&n_o0, 1);
            solo0[p * n_pools + idx] = (uint16_t) s;
        }
    }
    __syncthreads();

    if (tid == 0) {
        counts[p] = make_int4(n_both, n_o0, n_o1, 0);
    }
}

// Pair-shared WMMA 16x16x16 score kernel: 16 rows = (t0 heads 0..7, t1 heads 0..7), 16 cols = 4 shared pools.
static __global__ void solokv_score_pair_both_kernel(
        const uint8_t * __restrict__ kv_buf,
        const solokv_pair_both * __restrict__ both_list,
        const int4 * __restrict__ counts,
        const half * __restrict__ rope_cache,
        const half * __restrict__ q_half,
        float * __restrict__ dst,
        int64_t n_kv, int64_t n_out, int64_t n_pools,
        size_t kv_nb1, size_t dst_nb1, size_t dst_nb2,
        int32_t d_abs, int32_t off_ca, int32_t off_cas) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    namespace wmma = nvcuda::wmma;
    constexpr int warps = 4;
    constexpr int d_rot = 64;
    __shared__ __align__(32) half q_smem[warps][16 * 16];
    __shared__ __align__(32) half k_smem[warps][2][16 * 16];
    __shared__ __align__(32) float s_smem[warps][16 * 16];

    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int64_t p = blockIdx.y;
    const int n_both = counts[p].x;
    const int first_pool = ((int) blockIdx.x * warps + warp) * 4;
    if (first_pool >= n_both) {
        return;
    }

    const int64_t g = blockIdx.z;
    const int64_t t0 = 2 * p;
    const int64_t t1 = t0 + 1;
    const int width = d_rot + d_abs;
    const int ci = lane >> 1;
    const int hs = lane & 1;
    const int pi = first_pool + (ci >> 2);
    const int off = ci & 3;
    const bool valid = (pi < n_both);
    const solokv_pair_both be = valid ? both_list[p * n_pools + pi] : solokv_pair_both{ 0, 0, 0 };
    const int32_t cell = be.c0 + off;
    const uint8_t * my_row = valid ? (kv_buf + (size_t) cell * kv_nb1) : nullptr;
    const half * rope_g = rope_cache + (size_t) g * n_kv * d_rot;
    const int64_t q_base0 = (g * (gridDim.y * 2) + t0) * 8;
    const int64_t q_base1 = (g * (gridDim.y * 2) + t1) * 8;
    const int q_row = ci;
    const int64_t q_global_row = q_row < 8 ? (q_base0 + q_row) : (q_base1 + q_row - 8);
    const half2 h1032 = __float2half2_rn(1032.0f);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> q_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> k_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    const int n_grp = d_abs / 64;
    const bool bulk_sc = (n_grp <= 15) && (off_cas >= 2) && (((off_cas - 2) & 15) == 0) &&
        ((size_t) off_cas + (size_t) n_grp * 2 <= kv_nb1);
    uint4 sc0 = z4, sc1 = z4;
    if (valid && bulk_sc) {
        sc0 = *reinterpret_cast<const uint4 *>(my_row + off_cas - 2);
        sc1 = *reinterpret_cast<const uint4 *>(my_row + off_cas + 14);
        sc0.x = __funnelshift_r(sc0.x, sc0.y, 16);
        sc0.y = __funnelshift_r(sc0.y, sc0.z, 16);
        sc0.z = __funnelshift_r(sc0.z, sc0.w, 16);
        sc0.w = __funnelshift_r(sc0.w, sc1.x, 16);
        sc1.x = __funnelshift_r(sc1.x, sc1.y, 16);
        sc1.y = __funnelshift_r(sc1.y, sc1.z, 16);
        sc1.z = __funnelshift_r(sc1.z, sc1.w, 16);
        sc1.w >>= 16;
    }
    // Prefetch grp=0 while finishing the rotary loop to hide scattered DRAM latency.
    uint4 b_cur = (valid && n_grp > 0) ? *reinterpret_cast<const uint4 *>(my_row + off_ca + hs * 16) : z4;
    uint4 r_cur = valid ? *reinterpret_cast<const uint4 *>(rope_g + (size_t) cell * d_rot + hs * 8) : z4;
    for (int d0 = 0; d0 < d_rot; d0 += 16) {
        const uint4 r_nxt = (valid && d0 + 16 < d_rot)
            ? *reinterpret_cast<const uint4 *>(rope_g + (size_t) cell * d_rot + d0 + 16 + hs * 8) : z4;
        *reinterpret_cast<uint4 *>(q_smem[warp] + q_row * 16 + hs * 8) =
            *reinterpret_cast<const uint4 *>(q_half + q_global_row * width + d0 + hs * 8);
        *reinterpret_cast<uint4 *>(k_smem[warp][0] + ci * 16 + hs * 8) = r_cur;
        __syncwarp();
        wmma::load_matrix_sync(q_frag, q_smem[warp], 16);
        wmma::load_matrix_sync(k_frag, k_smem[warp][0], 16);
        wmma::mma_sync(acc, q_frag, k_frag, acc);
        __syncwarp();
        r_cur = r_nxt;
    }

    for (int grp = 0; grp < n_grp; ++grp) {
        const uint4 b_nxt = (valid && grp + 1 < n_grp)
            ? *reinterpret_cast<const uint4 *>(my_row + off_ca + (grp + 1) * 32 + hs * 16) : z4;
        uint16_t sc_bits = 0;
        if (valid) {
            if (bulk_sc) {
                sc_bits = (uint16_t) (sc0.x & 0xFFFFu);
                sc0.x = __funnelshift_r(sc0.x, sc0.y, 16);
                sc0.y = __funnelshift_r(sc0.y, sc0.z, 16);
                sc0.z = __funnelshift_r(sc0.z, sc0.w, 16);
                sc0.w = __funnelshift_r(sc0.w, sc1.x, 16);
                sc1.x = __funnelshift_r(sc1.x, sc1.y, 16);
                sc1.y = __funnelshift_r(sc1.y, sc1.z, 16);
                sc1.z = __funnelshift_r(sc1.z, sc1.w, 16);
                sc1.w >>= 16;
            } else {
                sc_bits = solokv_load_u16(my_row + off_cas + grp * 2);
            }
        }
        const half2 sc2 = __half2half2(__ushort_as_half(sc_bits));
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            const int d_base = d_rot + grp * 64 + hi * 32;
            uint4 * dst4 = reinterpret_cast<uint4 *>(k_smem[warp][hs] + ci * 16);
            if (valid) {
                solokv_unpack_nib16_row(b_cur, hi != 0, sc2, h1032, dst4);
            } else {
                dst4[0] = z4;
                dst4[1] = z4;
            }
            *reinterpret_cast<uint4 *>(q_smem[warp] + q_row * 16 + hs * 8) =
                *reinterpret_cast<const uint4 *>(q_half + q_global_row * width + d_base + hs * 8);
            __syncwarp();
            wmma::load_matrix_sync(q_frag, q_smem[warp], 16);
            wmma::load_matrix_sync(k_frag, k_smem[warp][0], 16);
            wmma::mma_sync(acc, q_frag, k_frag, acc);
            __syncwarp();

            *reinterpret_cast<uint4 *>(q_smem[warp] + q_row * 16 + hs * 8) =
                *reinterpret_cast<const uint4 *>(q_half + q_global_row * width + d_base + 16 + hs * 8);
            __syncwarp();
            wmma::load_matrix_sync(q_frag, q_smem[warp], 16);
            wmma::load_matrix_sync(k_frag, k_smem[warp][1], 16);
            wmma::mma_sync(acc, q_frag, k_frag, acc);
            __syncwarp();
        }
        b_cur = b_nxt;
    }

    wmma::store_matrix_sync(s_smem[warp], acc, 16, wmma::mem_row_major);
    __syncwarp();

    if (valid) {
        uint8_t * out0 = reinterpret_cast<uint8_t *>(dst) + g * dst_nb2 + (t0 * 8) * dst_nb1;
        uint8_t * out1 = reinterpret_cast<uint8_t *>(dst) + g * dst_nb2 + (t1 * 8) * dst_nb1;
        const int col0 = (int) be.s0 * 4 + off;
        const int col1 = (int) be.s1 * 4 + off;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int head = hs * 4 + h;
            reinterpret_cast<float *>(out0 + head * dst_nb1)[col0] = s_smem[warp][head * 16 + ci];
            reinterpret_cast<float *>(out1 + head * dst_nb1)[col1] = s_smem[warp][(8 + head) * 16 + ci];
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

// Unmatched pools and tail cells scored with WMMA 8x32x16.
static __global__ void solokv_score_pair_solo_kernel(
        const uint8_t * __restrict__ kv_buf,
        const int32_t * __restrict__ sel_cells,
        const uint16_t * __restrict__ solo0,
        const uint16_t * __restrict__ solo1,
        const int4 * __restrict__ counts,
        const half * __restrict__ rope_cache,
        const half * __restrict__ q_half,
        float * __restrict__ dst,
        int64_t n_kv, int64_t n_out, int64_t n_pools,
        size_t kv_nb1, size_t dst_nb1, size_t dst_nb2,
        int32_t d_abs, int32_t off_ca, int32_t off_cas) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    namespace wmma = nvcuda::wmma;
    constexpr int warps = 4;
    constexpr int n_heads = 8;
    constexpr int d_rot = 64;
    constexpr int tile_k = 16;
    constexpr int tile_n = 32;
    __shared__ __align__(32) half k_tiles[warps][tile_n * tile_k];
    __shared__ __align__(32) float score_tiles[warps][n_heads * tile_n];

    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int64_t tok = blockIdx.y;
    const int64_t p = tok >> 1;
    const bool is_t1 = (tok & 1) != 0;
    const int4 cnt = counts[p];
    const int n_solo = is_t1 ? cnt.z : cnt.y;
    const int n_tail = (int) (n_out - n_pools * 4);
    const int n_items = n_solo * 4 + n_tail;
    const int first = ((int) blockIdx.x * warps + warp) * tile_n;
    if (first >= n_items) {
        return;
    }

    const int64_t g = blockIdx.z;
    const uint16_t * slist = (is_t1 ? solo1 : solo0) + p * n_pools;
    const int idx = first + lane;
    int32_t slot = -1;
    int32_t my_cell = -1;
    if (idx < n_solo * 4) {
        slot = (int32_t) slist[idx >> 2] * 4 + (idx & 3);
    } else if (idx < n_items) {
        slot = (int32_t) (n_pools * 4 + (idx - n_solo * 4));
    }
    if (slot >= 0 && slot < n_out) {
        const int32_t c = sel_cells[tok * n_out + slot];
        if (c >= 0 && c < n_kv) {
            my_cell = c;
        }
    }
    const bool valid = my_cell >= 0;
    uint8_t * out = reinterpret_cast<uint8_t *>(dst) + g * dst_nb2 + (tok * n_heads) * dst_nb1;
    if (!__any_sync(0xffffffff, valid)) {
        if (slot >= 0 && slot < n_out) {
#pragma unroll
            for (int head = 0; head < n_heads; ++head) {
                reinterpret_cast<float *>(out + head * dst_nb1)[slot] = -INFINITY;
            }
        }
        return;
    }

    const uint8_t * my_row = valid ? (kv_buf + (size_t) my_cell * kv_nb1) : nullptr;
    const half * rope_g = rope_cache + (size_t) g * n_kv * d_rot;
    const int width = d_rot + d_abs;
    const int64_t q_head = (g * gridDim.y + tok) * n_heads;
    const half2 h1032 = __float2half2_rn(1032.0f);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    wmma::fragment<wmma::matrix_a, n_heads, tile_n, tile_k, half, wmma::row_major> q_frag;
    wmma::fragment<wmma::matrix_b, n_heads, tile_n, tile_k, half, wmma::col_major> k_frag;
    wmma::fragment<wmma::accumulator, n_heads, tile_n, tile_k, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    const int n_grp = d_abs / 64;
    const bool bulk_sc = (n_grp <= 15) && (off_cas >= 2) && (((off_cas - 2) & 15) == 0) &&
        ((size_t) off_cas + (size_t) n_grp * 2 <= kv_nb1);
    uint4 sc0 = z4, sc1 = z4;
    if (valid && bulk_sc) {
        sc0 = *reinterpret_cast<const uint4 *>(my_row + off_cas - 2);
        sc1 = *reinterpret_cast<const uint4 *>(my_row + off_cas + 14);
        sc0.x = __funnelshift_r(sc0.x, sc0.y, 16);
        sc0.y = __funnelshift_r(sc0.y, sc0.z, 16);
        sc0.z = __funnelshift_r(sc0.z, sc0.w, 16);
        sc0.w = __funnelshift_r(sc0.w, sc1.x, 16);
        sc1.x = __funnelshift_r(sc1.x, sc1.y, 16);
        sc1.y = __funnelshift_r(sc1.y, sc1.z, 16);
        sc1.z = __funnelshift_r(sc1.z, sc1.w, 16);
        sc1.w >>= 16;
    }
    // Prefetch grp=0 and pipeline next grp to overlap scattered DRAM misses with WMMA.
    uint4 b0_cur = (valid && n_grp > 0) ? *reinterpret_cast<const uint4 *>(my_row + off_ca) : z4;
    uint4 b1_cur = (valid && n_grp > 0) ? *reinterpret_cast<const uint4 *>(my_row + off_ca + 16) : z4;
    const uint4 * r_src0 = valid ? reinterpret_cast<const uint4 *>(rope_g + (size_t) my_cell * d_rot) : nullptr;
    uint4 r0_cur = valid ? r_src0[0] : z4;
    uint4 r1_cur = valid ? r_src0[1] : z4;
    for (int d0 = 0; d0 < d_rot; d0 += tile_k) {
        uint4 r0_nxt = z4, r1_nxt = z4;
        if (valid && d0 + tile_k < d_rot) {
            const uint4 * r_src = reinterpret_cast<const uint4 *>(rope_g + (size_t) my_cell * d_rot + d0 + tile_k);
            r0_nxt = r_src[0];
            r1_nxt = r_src[1];
        }
        uint4 * dst4 = reinterpret_cast<uint4 *>(k_tiles[warp] + lane * tile_k);
        dst4[0] = r0_cur;
        dst4[1] = r1_cur;
        __syncwarp();
        wmma::load_matrix_sync(q_frag, q_half + q_head * width + d0, width);
        wmma::load_matrix_sync(k_frag, k_tiles[warp], tile_k);
        wmma::mma_sync(acc, q_frag, k_frag, acc);
        __syncwarp();
        r0_cur = r0_nxt;
        r1_cur = r1_nxt;
    }

    for (int grp = 0; grp < n_grp; ++grp) {
        const uint4 b0_nxt = (valid && grp + 1 < n_grp) ? *reinterpret_cast<const uint4 *>(my_row + off_ca + (grp + 1) * 32) : z4;
        const uint4 b1_nxt = (valid && grp + 1 < n_grp) ? *reinterpret_cast<const uint4 *>(my_row + off_ca + (grp + 1) * 32 + 16) : z4;
        uint16_t sc_bits = 0;
        if (valid) {
            if (bulk_sc) {
                sc_bits = (uint16_t) (sc0.x & 0xFFFFu);
                sc0.x = __funnelshift_r(sc0.x, sc0.y, 16);
                sc0.y = __funnelshift_r(sc0.y, sc0.z, 16);
                sc0.z = __funnelshift_r(sc0.z, sc0.w, 16);
                sc0.w = __funnelshift_r(sc0.w, sc1.x, 16);
                sc1.x = __funnelshift_r(sc1.x, sc1.y, 16);
                sc1.y = __funnelshift_r(sc1.y, sc1.z, 16);
                sc1.z = __funnelshift_r(sc1.z, sc1.w, 16);
                sc1.w >>= 16;
            } else {
                sc_bits = solokv_load_u16(my_row + off_cas + grp * 2);
            }
        }
        const half2 sc2 = __half2half2(__ushort_as_half(sc_bits));
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            uint4 * dst4 = reinterpret_cast<uint4 *>(k_tiles[warp] + lane * tile_k);
            if (valid) {
                solokv_unpack_nib16_row((sub & 1) ? b1_cur : b0_cur, sub >= 2, sc2, h1032, dst4);
            } else {
                dst4[0] = z4;
                dst4[1] = z4;
            }
            __syncwarp();
            wmma::load_matrix_sync(q_frag, q_half + q_head * width + d_rot + grp * 64 + sub * tile_k, width);
            wmma::load_matrix_sync(k_frag, k_tiles[warp], tile_k);
            wmma::mma_sync(acc, q_frag, k_frag, acc);
            __syncwarp();
        }
        b0_cur = b0_nxt;
        b1_cur = b1_nxt;
    }

    wmma::store_matrix_sync(score_tiles[warp], acc, tile_n, wmma::mem_row_major);
    __syncwarp();
    if (slot >= 0 && slot < n_out) {
#pragma unroll
        for (int head = 0; head < n_heads; ++head) {
            reinterpret_cast<float *>(out + head * dst_nb1)[slot] =
                valid ? score_tiles[warp][head * tile_n + lane] : -INFINITY;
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

static __device__ __forceinline__ void solokv_unpack_nib8_lohi(
        uint2 b, half2 sc2, half2 h1032, uint4 * lo_dst, uint4 * hi_dst) {
    const uint32_t words[2] = { b.x, b.y };
    half2 lo_h[4], hi_h[4];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint32_t wl = words[j];
        const uint32_t wh = wl >> 4;
        const uint32_t lp0 = (wl & 0x0000000Fu) | ((wl << 8) & 0x000F0000u) | 0x64006400u;
        const uint32_t lp1 = ((wl >> 16) & 0x0000000Fu) | ((wl >> 8) & 0x000F0000u) | 0x64006400u;
        const uint32_t hp0 = (wh & 0x0000000Fu) | ((wh << 8) & 0x000F0000u) | 0x64006400u;
        const uint32_t hp1 = ((wh >> 16) & 0x0000000Fu) | ((wh >> 8) & 0x000F0000u) | 0x64006400u;
        lo_h[2 * j + 0] = __hmul2(__hsub2(*reinterpret_cast<const half2 *>(&lp0), h1032), sc2);
        lo_h[2 * j + 1] = __hmul2(__hsub2(*reinterpret_cast<const half2 *>(&lp1), h1032), sc2);
        hi_h[2 * j + 0] = __hmul2(__hsub2(*reinterpret_cast<const half2 *>(&hp0), h1032), sc2);
        hi_h[2 * j + 1] = __hmul2(__hsub2(*reinterpret_cast<const half2 *>(&hp1), h1032), sc2);
    }
    *lo_dst = *reinterpret_cast<const uint4 *>(lo_h);
    *hi_dst = *reinterpret_cast<const uint4 *>(hi_h);
}

template<int s_warps, int n_groups = 1>
static __global__ void solokv_pv_int4_tile_split_kernel(
        const uint8_t * __restrict__ kv_buf,
        const float * __restrict__ p_hist,
        const int32_t * __restrict__ sel_cells,
        float * __restrict__ dst,
        int64_t n_kv, int64_t n_sel, size_t kv_nb1,
        size_t p_nb1, size_t p_nb2, size_t dst_nb1, size_t dst_nb2,
        int32_t off_ca, int32_t off_cas) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    namespace wmma = nvcuda::wmma;
    constexpr int n_heads = 8;
    constexpr int tile_k = 16;
    constexpr int tile_n = 32;
    // Keep small probabilities representable in F16 while leaving headroom above 1.0.
    constexpr float prob_scale = 16384.0f;
    union alignas(32) value_tile {
        half input[2][tile_k * tile_n];
        float output[n_heads][2 * tile_n];
    };
    __shared__ value_tile value_tiles[s_warps];
    __shared__ __align__(32) half prob_tiles[s_warps][n_heads * tile_k];

    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int group0 = blockIdx.x * n_groups;
    const int64_t rt = (int64_t) blockIdx.y * n_heads;
    const int64_t g = blockIdx.z;
    const uint8_t * probs = reinterpret_cast<const uint8_t *>(p_hist) + g * p_nb2 + rt * p_nb1;
    const int32_t * cells = sel_cells + (size_t) blockIdx.y * n_sel;
    half * p_tile = prob_tiles[warp];
    value_tile & values = value_tiles[warp];
    const half2 h1032 = __float2half2_rn(1032.0f);

    wmma::fragment<wmma::matrix_a, n_heads, tile_n, tile_k, half, wmma::row_major> p_frag;
    wmma::fragment<wmma::matrix_b, n_heads, tile_n, tile_k, half, wmma::row_major> v_frag;
    wmma::fragment<wmma::accumulator, n_heads, tile_n, tile_k, float> lo[n_groups], hi[n_groups];
#pragma unroll
    for (int gi = 0; gi < n_groups; ++gi) {
        wmma::fill_fragment(lo[gi], 0.0f);
        wmma::fill_fragment(hi[gi], 0.0f);
    }

    const int sub = lane & 3;
    const int r_off = lane >> 2;
    const uint2 z2 = make_uint2(0u, 0u);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    const auto store_row = [&](int r, bool rv, uint16_t sc_u16, uint2 b) {
        uint4 * lo_dst = reinterpret_cast<uint4 *>(values.input[0] + r * tile_n + sub * 8);
        uint4 * hi_dst = reinterpret_cast<uint4 *>(values.input[1] + r * tile_n + sub * 8);
        if (!rv) {
            *lo_dst = z4;
            *hi_dst = z4;
            return;
        }
        const half2 sc2 = __half2half2(__ushort_as_half(sc_u16));
        solokv_unpack_nib8_lohi(b, sc2, h1032, lo_dst, hi_dst);
    };

    for (int64_t s = (int64_t) warp * tile_k; s < n_sel; s += (int64_t) s_warps * tile_k) {
        const int32_t cell = lane < tile_k && s + lane < n_sel ? cells[s + lane] : -1;
        const unsigned valid = __ballot_sync(0xffffffff, cell >= 0 && cell < n_kv);
        if (valid == 0) {
            continue;
        }
        bool any_nz = false;
#pragma unroll
        for (int i = lane; i < n_heads * tile_k; i += WARP_SIZE) {
            const int k = i % tile_k;
            const float p = (valid & (1u << k)) ? reinterpret_cast<const float *>(probs + (i / tile_k) * p_nb1)[s + k] : 0.0f;
            any_nz |= (p != 0.0f);
            p_tile[i] = __float2half_rn(p * prob_scale);
        }
        if (!__any_sync(0xffffffff, any_nz)) {
            continue;
        }
        // Issue all n_groups INT4 loads up front so they coalesce across contiguous 64-dim groups.
        const int32_t c0 = __shfl_sync(0xffffffff, cell, r_off);
        const int32_t c1 = __shfl_sync(0xffffffff, cell, 8 + r_off);
        const bool v0 = (valid & (1u << r_off)) != 0;
        const bool v1 = (valid & (1u << (8 + r_off))) != 0;
        const uint8_t * row0 = v0 ? (kv_buf + (size_t) c0 * kv_nb1) : nullptr;
        const uint8_t * row1 = v1 ? (kv_buf + (size_t) c1 * kv_nb1) : nullptr;
        uint16_t sc0[n_groups], sc1[n_groups];
        uint2 b0[n_groups], b1[n_groups];
#pragma unroll
        for (int gi = 0; gi < n_groups; ++gi) {
            const int grp = group0 + gi;
            sc0[gi] = v0 ? *reinterpret_cast<const uint16_t *>(row0 + off_cas + grp * 2) : 0;
            sc1[gi] = v1 ? *reinterpret_cast<const uint16_t *>(row1 + off_cas + grp * 2) : 0;
            b0[gi] = v0 ? *reinterpret_cast<const uint2 *>(row0 + off_ca + grp * 32 + sub * 8) : z2;
            b1[gi] = v1 ? *reinterpret_cast<const uint2 *>(row1 + off_ca + grp * 32 + sub * 8) : z2;
        }

        __syncwarp();
        wmma::load_matrix_sync(p_frag, p_tile, tile_k);
#pragma unroll
        for (int gi = 0; gi < n_groups; ++gi) {
            store_row(r_off,     v0, sc0[gi], b0[gi]);
            store_row(8 + r_off, v1, sc1[gi], b1[gi]);
            __syncwarp();
            wmma::load_matrix_sync(v_frag, values.input[0], tile_n);
            wmma::mma_sync(lo[gi], p_frag, v_frag, lo[gi]);
            wmma::load_matrix_sync(v_frag, values.input[1], tile_n);
            wmma::mma_sync(hi[gi], p_frag, v_frag, hi[gi]);
            __syncwarp();
        }
    }

    uint8_t * out = reinterpret_cast<uint8_t *>(dst) + g * dst_nb2 + rt * dst_nb1;
#pragma unroll
    for (int gi = 0; gi < n_groups; ++gi) {
        wmma::store_matrix_sync(&values.output[0][0], lo[gi], 2 * tile_n, wmma::mem_row_major);
        wmma::store_matrix_sync(&values.output[0][tile_n], hi[gi], 2 * tile_n, wmma::mem_row_major);
        __syncthreads();

        if (warp == 0) {
            const int grp = group0 + gi;
#pragma unroll
            for (int head = 0; head < n_heads; ++head) {
                float s_lo = value_tiles[0].output[head][lane];
                float s_hi = value_tiles[0].output[head][lane + tile_n];
#pragma unroll
                for (int w = 1; w < s_warps; ++w) {
                    s_lo += value_tiles[w].output[head][lane];
                    s_hi += value_tiles[w].output[head][lane + tile_n];
                }
                float * row = reinterpret_cast<float *>(out + head * dst_nb1) + grp * 64;
                row[lane] = s_lo / prob_scale;
                row[lane + tile_n] = s_hi / prob_scale;
            }
        }
        if (gi + 1 < n_groups) {
            __syncthreads();
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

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
    // Keep small probabilities representable in F16 while leaving headroom above 1.0.
    constexpr float prob_scale = 16384.0f;
    union alignas(32) value_tile {
        half input[2][tile_k * tile_n];
        float output[n_heads][2 * tile_n];
    };
    __shared__ value_tile value_tiles[SOLOKV_PV_WARPS];
    __shared__ __align__(32) half prob_tiles[SOLOKV_PV_WARPS][n_heads * tile_k];

    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int group = blockIdx.x * SOLOKV_PV_WARPS + warp;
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

template<int n_splits, bool coalesce = true>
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
    if (d_lo >= d_abs) {
        return;
    }

    const uint8_t * probs = reinterpret_cast<const uint8_t *>(p_hist) + g * p_nb2 + rt * p_nb1;
    const int32_t * cells = sel_cells + (size_t) blockIdx.y * n_sel;
    float lo[n_heads] = {};
    float hi[n_heads] = {};

    const int64_t begin = n_sel * split / n_splits;
    const int64_t end = n_sel * (split + 1) / n_splits;
    if constexpr (coalesce) {
        // Read 32 consecutive cells and probabilities coalesced per warp to avoid unaligned row-stride stalls.
        for (int64_t s0 = begin; s0 < end; s0 += WARP_SIZE) {
            const int64_t s = s0 + lane;
            const int32_t cell = s < end ? cells[s] : -1;
            const bool cell_valid = cell >= 0 && cell < n_kv;
            if (__ballot_sync(0xffffffff, cell_valid) == 0) {
                continue;
            }
            float p_reg[n_heads];
            bool any_nz = false;
#pragma unroll
            for (int head = 0; head < n_heads; ++head) {
                const float p = cell_valid ? reinterpret_cast<const float *>(probs + head * p_nb1)[s] : 0.0f;
                p_reg[head] = p;
                any_nz |= (p != 0.0f);
            }
            uint32_t mask = __ballot_sync(0xffffffff, any_nz);
            while (mask != 0) {
                const int k = __ffs(mask) - 1;
                mask &= mask - 1;
                const int32_t c = __shfl_sync(0xffffffff, cell, k);
                const uint8_t * row = kv_buf + (size_t) c * kv_nb1;
                const float scale = solokv_fp16_to_f32(solokv_load_u16(row + off_cas + group * 2));
                const uint8_t value = row[off_ca + packed];
                const float v_lo = (float) ((value & 15) - 8) * scale;
                const float v_hi = (float) ((value >> 4) - 8) * scale;
#pragma unroll
                for (int head = 0; head < n_heads; ++head) {
                    const float p = __shfl_sync(0xffffffff, p_reg[head], k);
                    if (p != 0.0f) {
                        lo[head] += p * v_lo;
                        hi[head] += p * v_hi;
                    }
                }
            }
        }
    } else {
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
    if (d >= d_abs) {
        return;
    }
    const size_t i = blockIdx.z * group_stride + blockIdx.y * row_stride + d;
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

    solokv_pack_f32_kernel<<<(uint32_t) n_tokens, 256, 0, ctx.stream()>>>(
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
    const bool aligned_kv = (kv_buf->nb[1] & 15) == 0 && (off_ca & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(kv_buf->data) & 15) == 0;
    const bool use_tiles = tiled_score && aligned_kv && sel_cells && qid_abs == 2 && d_rot == 64 && n_rep == 8 &&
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
        solokv_score_f32_kernel<decltype(prepare)::value, decltype(parallel)::value, decltype(half_tag)::value><<<launch_grid, block_size, smem_bytes, ctx.stream()>>>(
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
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
        static const bool fast_rope = std::getenv("GGML_CUDA_SOLOKV_NO_FAST_ROPE") == nullptr;
        const bool is_split_rope = rope_mode == GGML_ROPE_TYPE_IMROPE ||
            rope_mode == GGML_ROPE_TYPE_MROPE || (rope_mode & GGML_ROPE_TYPE_NEOX) != 0;
        if (fast_rope && half_cache && r_dim == 64 && d_rot == 64 && qid_rope == 1 && is_split_rope &&
                frequencies.valid && dk_rope->type == GGML_TYPE_F16 &&
                reinterpret_cast<uintptr_t>(dk_rope->data) % alignof(half2) == 0 &&
                dk_rope->nb[1] % alignof(half2) == 0) {
            constexpr int rope_warps = 8;
            const uint32_t rope_blocks = (uint32_t) std::min<int64_t>((n_kv + rope_warps - 1) / rope_warps, 512);
            const dim3 fast_rope_grid(rope_blocks, 1, (uint32_t) g_cnt);
            solokv_prepare_rope_f16_kernel<<<fast_rope_grid, rope_warps * WARP_SIZE, 0, ctx.stream()>>>(
                static_cast<const uint8_t *>(kv_buf->data), dk_rope->data,
                static_cast<const int32_t *>(kv_pos->data), reinterpret_cast<half *>(rope_cache.get()),
                n_kv, kv_pos->ne[0] / n_kv, kv_buf->nb[1], dk_rope->nb[1], dk_rope->nb[2],
                off_cr, off_crs, frequencies, sec0, sec1, sec2, rope_mode);
        } else
#endif
        {
            const dim3 rope_grid((uint32_t) n_kv, 1, (uint32_t) g_cnt);
            if (half_cache) {
                launch(std::true_type{}, std::false_type{}, std::true_type{}, rope_grid);
            } else {
                launch(std::true_type{}, std::false_type{}, std::false_type{}, rope_grid);
            }
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
        if (use_tiles) {
            static const bool score_pair = std::getenv("GGML_CUDA_SOLOKV_NO_PAIR") == nullptr;
            static const bool score_t4 = std::getenv("GGML_CUDA_SOLOKV_NO_SCORE_T4") == nullptr;
            static const bool score_t2 = std::getenv("GGML_CUDA_SOLOKV_NO_SCORE_T2") == nullptr;
            const auto launch_tile = [&](auto packed, auto half_tag, const half * q_half) {
                if constexpr (decltype(packed)::value && decltype(half_tag)::value) {
                    if (score_pair && n_tokens >= 128 && (n_tokens % 2 == 0) && (d_abs % 64 == 0) &&
                            (n_out / 4) <= 1024 && (n_out - (n_out / 4) * 4) <= 32) {
                        const int64_t n_pairs = n_tokens / 2;
                        const int64_t n_pools = n_out / 4;
                        ggml_cuda_pool_alloc<solokv_pair_both> both_list(ctx.pool(), (size_t) n_pairs * n_pools);
                        ggml_cuda_pool_alloc<uint16_t> solo0(ctx.pool(), (size_t) n_pairs * n_pools);
                        ggml_cuda_pool_alloc<uint16_t> solo1(ctx.pool(), (size_t) n_pairs * n_pools);
                        ggml_cuda_pool_alloc<int4> counts(ctx.pool(), (size_t) n_pairs);
                        solokv_pair_build_kernel<<<(uint32_t) n_pairs, 256, 0, ctx.stream()>>>(
                            static_cast<const int32_t *>(sel_cells->data),
                            both_list.get(), solo0.get(), solo1.get(), counts.get(),
                            n_kv, n_out, n_pools);
                        const dim3 both_grid((uint32_t) ((n_pools + 15) / 16), (uint32_t) n_pairs, (uint32_t) g_cnt);
                        solokv_score_pair_both_kernel<<<both_grid, 4 * WARP_SIZE, 0, ctx.stream()>>>(
                            static_cast<const uint8_t *>(kv_buf->data),
                            both_list.get(), counts.get(),
                            reinterpret_cast<const half *>(rope_cache.get()), q_half,
                            static_cast<float *>(dst->data),
                            n_kv, n_out, n_pools, kv_buf->nb[1], dst->nb[1], dst->nb[2],
                            d_abs, off_ca, off_cas);
                        const int64_t n_solo_max = n_pools * 4 + (n_out - n_pools * 4);
                        const dim3 solo_grid((uint32_t) ((n_solo_max + 127) / 128), (uint32_t) n_tokens, (uint32_t) g_cnt);
                        solokv_score_pair_solo_kernel<<<solo_grid, 4 * WARP_SIZE, 0, ctx.stream()>>>(
                            static_cast<const uint8_t *>(kv_buf->data),
                            static_cast<const int32_t *>(sel_cells->data),
                            solo0.get(), solo1.get(), counts.get(),
                            reinterpret_cast<const half *>(rope_cache.get()), q_half,
                            static_cast<float *>(dst->data),
                            n_kv, n_out, n_pools, kv_buf->nb[1], dst->nb[1], dst->nb[2],
                            d_abs, off_ca, off_cas);
                        return;
                    }
                }
                if (score_t4 && n_tokens >= 16) {
                    constexpr int block_cols = SOLOKV_SCORE_TILE * SOLOKV_SCORE_WARPS * 4;
                    const dim3 tiles((n_out + block_cols - 1) / block_cols, n_tokens, g_cnt);
                    solokv_score_int4_tile_kernel<decltype(packed)::value, decltype(half_tag)::value, false, 4><<<tiles, SOLOKV_SCORE_WARPS * WARP_SIZE, 0, ctx.stream()>>>(
                        static_cast<const uint8_t *>(kv_buf->data),
                        static_cast<const float *>(q_rot->data),
                        static_cast<const float *>(q_tilde->data),
                        static_cast<const int32_t *>(sel_cells->data), rope_cache.get(), nullptr, q_half, static_cast<float *>(dst->data),
                        n_kv, n_out, kv_buf->nb[1], q_rot->nb[1], q_rot->nb[2], q_tilde->nb[1], q_tilde->nb[2],
                        dst->nb[1], dst->nb[2], d_abs, off_ca, off_cas, kq_scale);
                } else if (score_t2 && n_tokens >= 16) {
                    constexpr int block_cols = SOLOKV_SCORE_TILE * SOLOKV_SCORE_WARPS * 2;
                    const dim3 tiles((n_out + block_cols - 1) / block_cols, n_tokens, g_cnt);
                    solokv_score_int4_tile_kernel<decltype(packed)::value, decltype(half_tag)::value, false, 2><<<tiles, SOLOKV_SCORE_WARPS * WARP_SIZE, 0, ctx.stream()>>>(
                        static_cast<const uint8_t *>(kv_buf->data),
                        static_cast<const float *>(q_rot->data),
                        static_cast<const float *>(q_tilde->data),
                        static_cast<const int32_t *>(sel_cells->data), rope_cache.get(), nullptr, q_half, static_cast<float *>(dst->data),
                        n_kv, n_out, kv_buf->nb[1], q_rot->nb[1], q_rot->nb[2], q_tilde->nb[1], q_tilde->nb[2],
                        dst->nb[1], dst->nb[2], d_abs, off_ca, off_cas, kq_scale);
                } else {
                    constexpr int block_cols = SOLOKV_SCORE_TILE * SOLOKV_SCORE_WARPS;
                    const dim3 tiles((n_out + block_cols - 1) / block_cols, n_tokens, g_cnt);
                    solokv_score_int4_tile_kernel<decltype(packed)::value, decltype(half_tag)::value, false, 1><<<tiles, SOLOKV_SCORE_WARPS * WARP_SIZE, 0, ctx.stream()>>>(
                        static_cast<const uint8_t *>(kv_buf->data),
                        static_cast<const float *>(q_rot->data),
                        static_cast<const float *>(q_tilde->data),
                        static_cast<const int32_t *>(sel_cells->data), rope_cache.get(), nullptr, q_half, static_cast<float *>(dst->data),
                        n_kv, n_out, kv_buf->nb[1], q_rot->nb[1], q_rot->nb[2], q_tilde->nb[1], q_tilde->nb[2],
                        dst->nb[1], dst->nb[2], d_abs, off_ca, off_cas, kq_scale);
                }
            };
            static const bool pack_q = std::getenv("GGML_CUDA_SOLOKV_NO_PACKED_SCORE_Q") == nullptr;
            const size_t q_elements = (size_t) (d_rot + d_abs) * n_tokens * n_rep * g_cnt;
            if (pack_q && n_out >= 128 && q_elements <= 8 * 1024 * 1024) {
                constexpr int pack_block = 256;
                const dim3 pack_grid((d_rot + d_abs + pack_block - 1) / pack_block, n_tokens * n_rep, g_cnt);
                ggml_cuda_pool_alloc<half> q_half(ctx.pool(), q_elements);
                solokv_score_pack_q_kernel<<<pack_grid, pack_block, 0, ctx.stream()>>>(
                    static_cast<const uint8_t *>(q_rot->data), static_cast<const uint8_t *>(q_tilde->data), q_half.get(),
                    q_rot->nb[1], q_rot->nb[2], q_tilde->nb[1], q_tilde->nb[2], d_abs, kq_scale);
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
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    static const bool verify_tile_enabled = std::getenv("GGML_CUDA_SOLOKV_NO_VERIFY_TILE") == nullptr;
    const bool is_split_rope_v = rope_mode == GGML_ROPE_TYPE_IMROPE ||
        rope_mode == GGML_ROPE_TYPE_MROPE || (rope_mode & GGML_ROPE_TYPE_NEOX) != 0;
    if (verify_tile_enabled && use_tiles && half_cache && !cache_rope && n_tokens >= 2 && n_tokens < 16 &&
            n_out >= 128 && r_dim == 64 && d_rot == 64 && qid_rope == 1 && is_split_rope_v &&
            frequencies.valid && dk_rope->type == GGML_TYPE_F16 &&
            reinterpret_cast<uintptr_t>(dk_rope->data) % alignof(half2) == 0 &&
            dk_rope->nb[1] % alignof(half2) == 0) {
        const size_t n_sel_tot = (size_t) n_tokens * n_out;
        const size_t q_elements = (size_t) (d_rot + d_abs) * n_tokens * n_rep * g_cnt;
        ggml_cuda_pool_alloc<half> rope_sel(ctx.pool(), (size_t) g_cnt * n_sel_tot * d_rot);
        ggml_cuda_pool_alloc<int32_t> rope_idx(ctx.pool());
        ggml_cuda_pool_alloc<uint32_t> hash_slot(ctx.pool());
        ggml_cuda_pool_alloc<half> q_half(ctx.pool());
        static const int lookup_override = [] {
            const char * value = std::getenv("GGML_CUDA_SOLOKV_VERIFY_ROPE_LOOKUP");
            return value ? int(std::atoi(value) != 0) : -1;
        }();
        const bool use_lookup = lookup_override < 0 ? n_tokens > 2 : lookup_override != 0;

        static const bool fuse_pack_q = std::getenv("GGML_CUDA_SOLOKV_NO_FUSE_PACK_Q") == nullptr;
        constexpr int pack_block = 256;
        const uint32_t pack_x = (uint32_t) ((d_rot + d_abs + pack_block - 1) / pack_block);

        constexpr int rope_warps = 8;
        const uint32_t sel_blocks = (uint32_t) ((n_out + rope_warps - 1) / rope_warps);
        const auto prepare = [&](auto lookup, auto first, auto do_pack, uint32_t tokens) {
            const uint32_t extra_x = decltype(do_pack)::value
                ? (decltype(first)::value ? pack_x * (uint32_t) (n_tokens * n_rep) : pack_x * (uint32_t) n_rep)
                : 0u;
            const dim3 grid(sel_blocks + extra_x, tokens, (uint32_t) g_cnt);
            solokv_prepare_rope_sel_f16_kernel<decltype(lookup)::value, decltype(first)::value, decltype(do_pack)::value>
                <<<grid, rope_warps * WARP_SIZE, 0, ctx.stream()>>>(
                    static_cast<const uint8_t *>(kv_buf->data), dk_rope->data,
                    static_cast<const int32_t *>(kv_pos->data), static_cast<const int32_t *>(sel_cells->data),
                    rope_sel.get(), rope_idx.get(), hash_slot.get(),
                    n_kv, n_out, n_tokens, kv_pos->ne[0] / n_kv, kv_buf->nb[1], dk_rope->nb[1], dk_rope->nb[2],
                    off_cr, off_crs, frequencies, sec0, sec1, sec2, rope_mode,
                    static_cast<const uint8_t *>(q_rot->data), static_cast<const uint8_t *>(q_tilde->data), q_half.get(),
                    q_rot->nb[1], q_rot->nb[2], q_tilde->nb[1], q_tilde->nb[2], d_abs, kq_scale, sel_blocks, n_rep);
        };
        if (use_lookup) {
            rope_idx.alloc(n_sel_tot);
            hash_slot.alloc(SOLOKV_ROPE_HASH_MASK + 1);
            // Allocate q_half last to match reverse destruction order in ggml_cuda_pool.
            q_half.alloc(q_elements);
            CUDA_CHECK(cudaMemsetAsync(hash_slot.get(), 0xFF, (SOLOKV_ROPE_HASH_MASK + 1) * sizeof(uint32_t), ctx.stream()));
            if (fuse_pack_q) {
                prepare(std::true_type{}, std::true_type{}, std::true_type{}, 1);
            } else {
                prepare(std::true_type{}, std::true_type{}, std::false_type{}, 1);
            }
            prepare(std::true_type{}, std::false_type{}, std::false_type{}, (uint32_t) (n_tokens - 1));
        } else {
            q_half.alloc(q_elements);
            if (fuse_pack_q) {
                prepare(std::false_type{}, std::false_type{}, std::true_type{}, (uint32_t) n_tokens);
            } else {
                prepare(std::false_type{}, std::false_type{}, std::false_type{}, (uint32_t) n_tokens);
            }
        }

        if (!fuse_pack_q) {
            const dim3 pack_grid(pack_x, n_tokens * n_rep, g_cnt);
            solokv_score_pack_q_kernel<<<pack_grid, pack_block, 0, ctx.stream()>>>(
                static_cast<const uint8_t *>(q_rot->data), static_cast<const uint8_t *>(q_tilde->data), q_half.get(),
                q_rot->nb[1], q_rot->nb[2], q_tilde->nb[1], q_tilde->nb[2], d_abs, kq_scale);
        }

        constexpr int block_cols = SOLOKV_SCORE_TILE * SOLOKV_SCORE_WARPS;
        const dim3 tiles((n_out + block_cols - 1) / block_cols, n_tokens, g_cnt);
        solokv_score_int4_tile_kernel<true, true, true><<<tiles, SOLOKV_SCORE_WARPS * WARP_SIZE, 0, ctx.stream()>>>(
            static_cast<const uint8_t *>(kv_buf->data),
            static_cast<const float *>(q_rot->data),
            static_cast<const float *>(q_tilde->data),
            static_cast<const int32_t *>(sel_cells->data), rope_sel.get(), rope_idx.get(), q_half.get(),
            static_cast<float *>(dst->data),
            n_kv, n_out, kv_buf->nb[1], q_rot->nb[1], q_rot->nb[2], q_tilde->nb[1], q_tilde->nb[2],
            dst->nb[1], dst->nb[2], d_abs, off_ca, off_cas, kq_scale);
        return;
    }
#endif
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
    static const char * pv_splits_env = std::getenv("GGML_CUDA_SOLOKV_PV_SPLITS");
    static const int pv_splits_override = pv_splits_env ? std::atoi(pv_splits_env) : 0;
    const int64_t n_tokens = ggml_get_op_params_i32(dst, 5);
    const bool long_history = n_sel >= 512 && n_kv >= 512;
    if (grouped_enabled && qid_abs == 2 && n_rep == 8 && sel_cells && (n_tokens > 8 || long_history)) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
        static const bool tiled_enabled = std::getenv("GGML_CUDA_SOLOKV_NO_TILED_PV") == nullptr;
        static const bool mg_pv_enabled = std::getenv("GGML_CUDA_SOLOKV_NO_MG_PV") == nullptr;
        static const bool pv_g3_enabled = std::getenv("GGML_CUDA_SOLOKV_NO_PV_G3") == nullptr;
        static const bool verify_pv_tile = std::getenv("GGML_CUDA_SOLOKV_NO_VERIFY_PV_TILE") == nullptr;
        // For 1-4 queries on long histories, split grouped PV beats verify WMMA by hiding random KV latency.
        const bool prefer_split_pv = split_enabled && pv_splits_override != 1 &&
            n_sel >= 1024 && n_tokens <= 4 && (d_abs % 64 == 0) &&
            (n_tokens * g_cnt <= 8);
        const bool can_pv_tile = tiled_enabled && long_history && !prefer_split_pv &&
            (n_tokens >= 16 || (verify_pv_tile && n_tokens >= 2)) &&
            ampere_mma_available(ggml_cuda_info().devices[ctx.device].cc);
        if (can_pv_tile) {
            if (mg_pv_enabled && (d_abs % 64 == 0) &&
                    ((kv_buf->nb[1] | off_ca) & 15) == 0 && (off_cas & 1) == 0 &&
                    (reinterpret_cast<uintptr_t>(kv_buf->data) & 15) == 0) {
                static const bool pv_g5_enabled = std::getenv("GGML_CUDA_SOLOKV_NO_PV_G5") == nullptr;
                const int n_grp_tot = d_abs / 64;
                if (pv_g5_enabled && n_tokens >= 32 && (n_grp_tot % 5 == 0)) {
                    constexpr int pv_warps = 4;
                    const dim3 tiles(n_grp_tot / 5, n_tokens, g_cnt);
                    solokv_pv_int4_tile_split_kernel<pv_warps, 5><<<tiles, pv_warps * WARP_SIZE, 0, ctx.stream()>>>(
                        static_cast<const uint8_t *>(kv_buf->data), static_cast<const float *>(p_hist->data),
                        static_cast<const int32_t *>(sel_cells->data), static_cast<float *>(dst->data),
                        n_kv, n_sel, kv_buf->nb[1], p_hist->nb[1], p_hist->nb[2],
                        dst->nb[1], dst->nb[2], off_ca, off_cas);
                    return;
                }
                if (pv_g3_enabled && n_tokens >= 32 && (n_grp_tot % 3 == 0)) {
                    constexpr int pv_warps = 4;
                    const dim3 tiles(n_grp_tot / 3, n_tokens, g_cnt);
                    solokv_pv_int4_tile_split_kernel<pv_warps, 3><<<tiles, pv_warps * WARP_SIZE, 0, ctx.stream()>>>(
                        static_cast<const uint8_t *>(kv_buf->data), static_cast<const float *>(p_hist->data),
                        static_cast<const int32_t *>(sel_cells->data), static_cast<float *>(dst->data),
                        n_kv, n_sel, kv_buf->nb[1], p_hist->nb[1], p_hist->nb[2],
                        dst->nb[1], dst->nb[2], off_ca, off_cas);
                    return;
                }
                constexpr int pv_warps = 4;
                const dim3 tiles(n_grp_tot, n_tokens, g_cnt);
                solokv_pv_int4_tile_split_kernel<pv_warps, 1><<<tiles, pv_warps * WARP_SIZE, 0, ctx.stream()>>>(
                    static_cast<const uint8_t *>(kv_buf->data), static_cast<const float *>(p_hist->data),
                    static_cast<const int32_t *>(sel_cells->data), static_cast<float *>(dst->data),
                    n_kv, n_sel, kv_buf->nb[1], p_hist->nb[1], p_hist->nb[2],
                    dst->nb[1], dst->nb[2], off_ca, off_cas);
                return;
            }
            const dim3 tiles((d_abs / 64 + SOLOKV_PV_WARPS - 1) / SOLOKV_PV_WARPS, n_tokens, g_cnt);
            solokv_pv_int4_tile_kernel<<<tiles, SOLOKV_PV_WARPS * WARP_SIZE, 0, ctx.stream()>>>(
                static_cast<const uint8_t *>(kv_buf->data), static_cast<const float *>(p_hist->data),
                static_cast<const int32_t *>(sel_cells->data), static_cast<float *>(dst->data),
                n_kv, n_sel, kv_buf->nb[1], p_hist->nb[1], p_hist->nb[2],
                dst->nb[1], dst->nb[2], d_abs, off_ca, off_cas);
            return;
        }
#endif
        constexpr int grouped_block_size = 64;
        const int tiles = (d_abs / 2 + grouped_block_size - 1) / grouped_block_size;
        static const bool coalesce_pv = std::getenv("GGML_CUDA_SOLOKV_NO_COALESCE_PV") == nullptr;
        const auto launch = [&](auto splits, float * output, size_t split_stride) {
            const dim3 grouped_grid(tiles * decltype(splits)::value, (uint32_t) n_tokens, (uint32_t) g_cnt);
            if (coalesce_pv) {
                solokv_pv_int4_grouped_kernel<decltype(splits)::value, true><<<grouped_grid, grouped_block_size, 0, ctx.stream()>>>(
                    static_cast<const uint8_t *>(kv_buf->data),
                    static_cast<const float *>(p_hist->data),
                    static_cast<const int32_t *>(sel_cells->data), output,
                    n_kv, n_sel, kv_buf->nb[1], p_hist->nb[1], p_hist->nb[2],
                    dst->nb[1], dst->nb[2], split_stride, d_abs, off_ca, off_cas);
            } else {
                solokv_pv_int4_grouped_kernel<decltype(splits)::value, false><<<grouped_grid, grouped_block_size, 0, ctx.stream()>>>(
                    static_cast<const uint8_t *>(kv_buf->data),
                    static_cast<const float *>(p_hist->data),
                    static_cast<const int32_t *>(sel_cells->data), output,
                    n_kv, n_sel, kv_buf->nb[1], p_hist->nb[1], p_hist->nb[2],
                    dst->nb[1], dst->nb[2], split_stride, d_abs, off_ca, off_cas);
            }
        };

        const auto launch_split = [&](auto splits) {
            constexpr int n_splits = decltype(splits)::value;
            const size_t split_stride = dst->nb[2] * g_cnt;
            ggml_cuda_pool_alloc<float> partials(ctx.pool(), n_splits * split_stride / sizeof(float));
            launch(splits, partials.get(), split_stride);
            solokv_pv_sum_kernel<n_splits><<<grid, block_size, 0, ctx.stream()>>>(
                partials.get(), static_cast<float *>(dst->data), d_abs, dst->nb[1] / sizeof(float),
                dst->nb[2] / sizeof(float), split_stride / sizeof(float));
        };
        if (split_enabled && n_tokens <= 8 && pv_splits_override != 1) {
            int want_splits = pv_splits_override;
            if (want_splits <= 0) {
                // Target ~128 active (split * token * kv_head) slices to fill SMs while keeping partials inside L2.
                const int64_t target = 128 / std::max<int64_t>(1, n_tokens * g_cnt);
                want_splits = target >= 128 ? 128 : (target >= 64 ? 64 : (target >= 32 ? 32 : 16));
            }
            while (want_splits > 16 && n_sel / want_splits < 16) {
                want_splits /= 2;
            }
            if (want_splits >= 128) {
                launch_split(std::integral_constant<int, 128>{});
            } else if (want_splits >= 64) {
                launch_split(std::integral_constant<int, 64>{});
            } else if (want_splits >= 32) {
                launch_split(std::integral_constant<int, 32>{});
            } else {
                launch_split(std::integral_constant<int, 16>{});
            }
        } else {
            launch(std::integral_constant<int, 1>{}, static_cast<float *>(dst->data), 0);
        }
        return;
    }

    solokv_pv_f32_kernel<<<grid, block_size, 0, ctx.stream()>>>(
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

template<int BLOCK_SIZE, int MAX_PER_THREAD, bool SPLIT_OUT>
static __global__ void solokv_concat_softmax_f32_kernel(
        const float * __restrict__ a,
        const float * __restrict__ b,
        float       * __restrict__ dst_a,
        float       * __restrict__ dst_b,
        int64_t n0,
        int64_t n1) {
    __shared__ float buf_iw[WARP_SIZE];
    const int64_t row = blockIdx.x;
    const int64_t n = n0 + n1;
    const int tid = threadIdx.x;

    const float * ra = a + row * n0;
    const float * rb = b + row * n1;
    float * oa = dst_a + row * (SPLIT_OUT ? n0 : n);
    float * ob = SPLIT_OUT ? (dst_b + row * n1) : (oa + n0);

    float max_val = -INFINITY;
    if constexpr (MAX_PER_THREAD > 0) {
        float vals[MAX_PER_THREAD];
#pragma unroll
        for (int it = 0; it < MAX_PER_THREAD; ++it) {
            const int64_t col = (int64_t) it * BLOCK_SIZE + tid;
            if (col < n) {
                const float v = col < n0 ? ra[col] : rb[col - n0];
                vals[it] = v;
                max_val = fmaxf(max_val, v);
            }
        }
        max_val = block_reduce<block_reduce_method::MAX, BLOCK_SIZE>(max_val, buf_iw);

        float sum = 0.0f;
#pragma unroll
        for (int it = 0; it < MAX_PER_THREAD; ++it) {
            const int64_t col = (int64_t) it * BLOCK_SIZE + tid;
            if (col < n) {
                const float e = expf(vals[it] - max_val);
                vals[it] = e;
                sum += e;
            }
        }
        __syncthreads();
        sum = block_reduce<block_reduce_method::SUM, BLOCK_SIZE>(sum, buf_iw);
        const float inv_sum = 1.0f / sum;

#pragma unroll
        for (int it = 0; it < MAX_PER_THREAD; ++it) {
            const int64_t col = (int64_t) it * BLOCK_SIZE + tid;
            if (col < n) {
                const float p = vals[it] * inv_sum;
                if (col < n0) {
                    oa[col] = p;
                } else {
                    ob[col - n0] = p;
                }
            }
        }
    } else {
        float sum = 0.0f;
        for (int64_t col = tid; col < n; col += BLOCK_SIZE) {
            const float v = col < n0 ? ra[col] : rb[col - n0];
            if (v > max_val) {
                sum = sum * expf(max_val - v) + 1.0f;
                max_val = v;
            } else if (v > -INFINITY) {
                sum += expf(v - max_val);
            }
        }
        const float global_max = block_reduce<block_reduce_method::MAX, BLOCK_SIZE>(max_val, buf_iw);
        if (max_val > -INFINITY) {
            sum *= expf(max_val - global_max);
        }
        __syncthreads();
        sum = block_reduce<block_reduce_method::SUM, BLOCK_SIZE>(sum, buf_iw);
        const float inv_sum = 1.0f / sum;

        for (int64_t col = tid; col < n; col += BLOCK_SIZE) {
            const float v = col < n0 ? ra[col] : rb[col - n0];
            const float p = expf(v - global_max) * inv_sum;
            if (col < n0) {
                oa[col] = p;
            } else {
                ob[col - n0] = p;
            }
        }
    }
}

void ggml_cuda_solokv_concat_softmax(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * a,
        const ggml_tensor * b,
        ggml_tensor * dst_a,
        ggml_tensor * dst_b) {
    const int64_t n0 = a->ne[0];
    const int64_t n1 = b->ne[0];
    const int64_t n = n0 + n1;
    const int64_t nrows = a->ne[1] * a->ne[2] * a->ne[3];
    if (nrows <= 0 || n <= 0) {
        return;
    }

    const float * pa = static_cast<const float *>(a->data);
    const float * pb = static_cast<const float *>(b->data);
    float * oa = static_cast<float *>(dst_a->data);
    float * ob = dst_b ? static_cast<float *>(dst_b->data) : nullptr;
    const bool split_out = (ob != nullptr);
    const uint32_t grid = (uint32_t) nrows;

    const auto launch = [&](auto split_tag) {
        constexpr bool split = decltype(split_tag)::value;
        if (nrows <= 128 && n <= 2560) {
            solokv_concat_softmax_f32_kernel<512, 5, split><<<grid, 512, 0, ctx.stream()>>>(pa, pb, oa, ob, n0, n1);
        } else if (n <= 2048) {
            solokv_concat_softmax_f32_kernel<256, 8, split><<<grid, 256, 0, ctx.stream()>>>(pa, pb, oa, ob, n0, n1);
        } else if (n <= 3072) {
            solokv_concat_softmax_f32_kernel<256, 12, split><<<grid, 256, 0, ctx.stream()>>>(pa, pb, oa, ob, n0, n1);
        } else if (n <= 4096) {
            solokv_concat_softmax_f32_kernel<256, 16, split><<<grid, 256, 0, ctx.stream()>>>(pa, pb, oa, ob, n0, n1);
        } else {
            solokv_concat_softmax_f32_kernel<256, 0, split><<<grid, 256, 0, ctx.stream()>>>(pa, pb, oa, ob, n0, n1);
        }
    };
    if (split_out) {
        launch(std::true_type{});
    } else {
        launch(std::false_type{});
    }
}

static __global__ void solokv_sel_cells_kernel(
        const int32_t * __restrict__ top_k,
        const float   * __restrict__ score,
        const int32_t * __restrict__ pool_idxs,
        const int32_t * __restrict__ tail_idxs,
        const float   * __restrict__ hist_valid,
        int32_t       * __restrict__ dst,
        int64_t kpool,
        int64_t n_pool,
        int64_t n_top_pool,
        int64_t n_sel,
        int64_t hist_rows,
        int64_t tk_s1,
        int64_t sc_s1,
        int64_t pi_s1,
        int64_t ti_s1,
        int64_t hv_s1,
        int64_t dst_s1,
        float   n_kv_f) {
    const int64_t s = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n_sel) {
        return;
    }
    const int64_t tok = blockIdx.y;
    const int64_t n_pool_cells = kpool * n_top_pool;

    int32_t cell = 0;
    float live = 0.0f;
    if (s < n_pool_cells) {
        const int64_t p_slot = s / kpool;
        const int64_t p_off = s - p_slot * kpool;
        const int32_t pool = top_k[tok * tk_s1 + p_slot];
        if (pool >= 0 && pool < n_pool) {
            cell = pool_idxs[(int64_t) pool * pi_s1 + p_off];
            const float sc = score[tok * sc_s1 + pool];
            live = fminf(fmaxf(sc + 1.0f, 0.0f), 1.0f);
        }
    } else {
        cell = tail_idxs[tok * ti_s1 + (s - n_pool_cells)];
        live = fminf(fmaxf(n_kv_f - (float) cell, 0.0f), 1.0f);
    }

    const float is_hist = (cell >= 0 && cell < hist_rows) ? hist_valid[(int64_t) cell * hv_s1] : 0.0f;
    live *= is_hist;
    const float idx_f = (((float) cell + 1.0f) * live) - 1.0f;
    dst[tok * dst_s1 + s] = (int32_t) idx_f;
}

void ggml_cuda_solokv_sel_cells(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * top_k,
        const ggml_tensor * score,
        const ggml_tensor * pool_idxs,
        const ggml_tensor * tail_idxs,
        const ggml_tensor * hist_valid,
        ggml_tensor * dst,
        float n_kv_f) {
    const int64_t n_sel = dst->ne[0];
    const int64_t n_tokens = dst->ne[1];
    if (n_sel <= 0 || n_tokens <= 0) {
        return;
    }
    const dim3 grid((uint32_t) ((n_sel + 255) / 256), (uint32_t) n_tokens);
    solokv_sel_cells_kernel<<<grid, 256, 0, ctx.stream()>>>(
        static_cast<const int32_t *>(top_k->data),
        static_cast<const float *>(score->data),
        static_cast<const int32_t *>(pool_idxs->data),
        static_cast<const int32_t *>(tail_idxs->data),
        static_cast<const float *>(hist_valid->data),
        static_cast<int32_t *>(dst->data),
        pool_idxs->ne[0], pool_idxs->ne[1], top_k->ne[0], n_sel, hist_valid->ne[1],
        top_k->nb[1] / sizeof(int32_t),
        score->nb[1] / sizeof(float),
        pool_idxs->nb[1] / sizeof(int32_t),
        tail_idxs->nb[1] / sizeof(int32_t),
        hist_valid->nb[1] / sizeof(float),
        dst->nb[1] / sizeof(int32_t),
        n_kv_f);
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
