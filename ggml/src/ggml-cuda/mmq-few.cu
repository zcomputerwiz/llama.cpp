#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-float.cuh"
#include "common-math.cuh"
#include "mmq-few.cuh"
#include "allreduce.cuh"
#include "expert-cache.cuh"
#include "graph.cuh"
#include "convert.cuh"
#include "cp-async.cuh"
#include "mma.cuh"
#include "mmvq.cuh"
#include "quantize.cuh"
#include "quantize-unpack.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <type_traits>
#include <cstdlib>

// mul_mat_q_few for NVIDIA uses the int8 MMA fragment layout and cp.async, mul_mat_q_few_wmma for RDNA the WMMA layout. Not on MUSA.
#if !defined(GGML_USE_MUSA)

using namespace ggml_cuda_mma;

// Few-row MMQ: int8 MMA mat-mul for 2-24 src1 columns (block scaled FP4 MMA for NVFP4 with 4-bit src1, FP16 MMA with FP16 src1 for F8_E4M3).
// A CUDA block has 16 src0 rows (32 for 2 column groups on large matrices, not with 4-bit src1).
// Its warps split K in units of 256 values and copy raw src0 rows into their own cp.async ring, src1 is quantized to the MMA fragment layout.
// MUL_MAT_ID: one column group per expert and CUDA block, for short rows the warps split the rows instead of K (64 rows per block).

static constexpr int MMQ_FEW_MAX_NCG = 3;  // max. number of column groups
static constexpr int MMQ_FEW_NROWS   = 16; // src0 rows of one MMA tile
static constexpr int MMQ_FEW_NWARPS  = 4;

template <ggml_type type>
static constexpr __host__ __device__ int mmq_few_unit_size_of() {
    return QK_K/ggml_cuda_type_traits<type>::qk*ggml_cuda_type_traits<type>::bs;
}

// src0 bytes per 256 values, 0 for the types without a few-row decoder.
static constexpr __host__ __device__ int mmq_few_unit_size(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0:    return mmq_few_unit_size_of<GGML_TYPE_Q8_0>();
        case GGML_TYPE_Q2_K:    return mmq_few_unit_size_of<GGML_TYPE_Q2_K>();
        case GGML_TYPE_Q3_K:    return mmq_few_unit_size_of<GGML_TYPE_Q3_K>();
        case GGML_TYPE_Q4_K:    return mmq_few_unit_size_of<GGML_TYPE_Q4_K>();
        case GGML_TYPE_Q5_K:    return mmq_few_unit_size_of<GGML_TYPE_Q5_K>();
        case GGML_TYPE_Q6_K:    return mmq_few_unit_size_of<GGML_TYPE_Q6_K>();
        case GGML_TYPE_IQ3_S:   return mmq_few_unit_size_of<GGML_TYPE_IQ3_S>();
        case GGML_TYPE_IQ4_NL:  return mmq_few_unit_size_of<GGML_TYPE_IQ4_NL>();
        case GGML_TYPE_IQ4_XS:  return mmq_few_unit_size_of<GGML_TYPE_IQ4_XS>();
        case GGML_TYPE_MXFP4:   return mmq_few_unit_size_of<GGML_TYPE_MXFP4>();
        case GGML_TYPE_NVFP4:   return mmq_few_unit_size_of<GGML_TYPE_NVFP4>();
        case GGML_TYPE_F8_E4M3: return QK_K;
        default:                return 0;
    }
}

// Q4_K and Q5_K also need the src1 sums for their mins.
static constexpr __host__ __device__ mmq_q8_1_ds_layout mmq_few_ds_layout(const ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ? MMQ_Q8_1_DS_LAYOUT_DS4 : MMQ_Q8_1_DS_LAYOUT_D4;
}

// Units of 256 values per ring stage: 1 for Q6_K, 3 column groups (fewer free registers) and 32-row tiles (2 blocks per SM), else 2.
// fp4: NVFP4 with 4-bit src1, which has enough free registers for 2 units with 3 column groups.
// F8_E4M3: 1 unit, else a block needs 72 KB of shared memory and only one fits into an SM.
static constexpr __host__ __device__ int mmq_few_nunits_stage(const ggml_type type, const int ncg, const int nmt, const bool fp4) {
    return type == GGML_TYPE_Q6_K || type == GGML_TYPE_F8_E4M3 || (ncg > 2 && !fp4) || nmt > 1 ? 1 : 2;
}

// A third ring stage only makes Q6_K faster, the other types get slower on large matrices.
static constexpr __host__ __device__ int mmq_few_nstages(const ggml_type type) {
    return type == GGML_TYPE_Q6_K ? 3 : 2;
}

// The src0 data of a ring stage does not fill whole 16 byte chunks, it is copied from the preceding 16 byte boundary.
static constexpr __host__ __device__ bool mmq_few_unaligned(const ggml_type type, const int nunits_stage) {
    return (nunits_stage*mmq_few_unit_size(type)) % 16 != 0;
}

// for unaligned data the max. over the 8 possible start offsets
static constexpr __host__ __device__ int mmq_few_nchunks(const ggml_type type, const int nunits_stage) {
    const int nbytes = nunits_stage*mmq_few_unit_size(type);
    return mmq_few_unaligned(type, nunits_stage) ? (14 + nbytes + 15)/16 : nbytes/16;
}

// Unaligned rows are padded to an odd number of 16 byte chunks against bank conflicts, for aligned rows the padding costs more than it saves.
// F8_E4M3: the 8 lanes of each phase of a 16-byte load read 64 bytes from each of 2 adjacent rows, a padding of 64 bytes puts the 2 rows into different banks.
static constexpr __host__ __device__ int mmq_few_sram_stride(const ggml_type type, const int nunits_stage) {
    const int nchunks = mmq_few_nchunks(type, nunits_stage);
    if (type == GGML_TYPE_F8_E4M3) {
        return 16*nchunks + 64;
    }
    return mmq_few_unaligned(type, nunits_stage) && nchunks % 2 == 0 ? 16*(nchunks + 1) : 16*nchunks;
}

static constexpr __host__ __device__ int mmq_few_nbytes_shared(const ggml_type type, const int nmt, const int nunits_stage, const int nstages) {
    return MMQ_FEW_NWARPS*nstages*nmt*MMQ_FEW_NROWS*mmq_few_sram_stride(type, nunits_stage);
}

// With Q6_K and Q8_0 two CUDA blocks with 32-row tiles would not fit into an SM.
static constexpr __host__ __device__ bool mmq_few_tall_supported(const ggml_type type) {
    return type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
           type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_IQ4_XS ||
           type == GGML_TYPE_MXFP4 || type == GGML_TYPE_NVFP4;
}

// The MUL_MAT_ID src1 quantizer keeps the natural value order, the NVFP4 decoder needs the nvfp4 order (see quantize_mmq_few_q8_1).
// F8_E4M3 needs FP16 src1, which has no MUL_MAT_ID quantizer.
static constexpr __host__ __device__ bool mmq_few_id_supported(const ggml_type type) {
    return type != GGML_TYPE_NVFP4 && type != GGML_TYPE_F8_E4M3;
}

// MUL_MAT_ID with fewer than 2 units of 256 values per warp, or MUL_MAT with fewer than 1 unit per warp:
// split the rows across warps so no warp idles.
static constexpr __host__ __device__ bool mmq_few_ksplit(const bool has_ids, const int nunits) {
    return has_ids ? nunits >= 2*MMQ_FEW_NWARPS : nunits >= MMQ_FEW_NWARPS;
}

#if defined(CP_ASYNC_AVAILABLE)

// The src1 fragments of a lane for one unit of 256 values, see quantize.cuh.
struct mmq_few_y_frag {
    int4 qs[4];
    int4 ds[4];
};

static __device__ __forceinline__ void mmq_few_load_y(mmq_few_y_frag & yf, const int4 * y) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        yf.qs[j] = y[j*WARP_SIZE + threadIdx.x];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        yf.ds[j] = y[4*WARP_SIZE + 4*(threadIdx.x % 4) + j];
    }
}

// The src1 fragments of a lane for NVFP4 with 4-bit src1, see MMQ_FEW_FP4_INT4: the B fragments of the 4 blocks of 64 values and the scales of column g.
struct mmq_few_y_fp4 {
    int4 qs[2];
    int4 sc;
};

static __device__ __forceinline__ void mmq_few_load_y(mmq_few_y_fp4 & yf, const int4 * y) {
    yf.qs[0] = y[threadIdx.x];
    yf.qs[1] = y[WARP_SIZE + threadIdx.x];
    yf.sc    = y[2*WARP_SIZE + threadIdx.x/4];
}

// The src1 fragments of a lane for F8_E4M3, see MMQ_FEW_F16_INT4: the B fragments of the 4 blocks of 64 values and the scales of the columns 2t and 2t + 1.
struct mmq_few_y_f16 {
    int4   h[8];
    float2 d;
};

static __device__ __forceinline__ void mmq_few_load_y(mmq_few_y_f16 & yf, const int4 * y) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        yf.h[j] = y[j*WARP_SIZE + threadIdx.x];
    }
    yf.d = ((const float2 *) (y + 8*WARP_SIZE))[threadIdx.x % 4];
}

static __device__ __forceinline__ int2 mmq_few_get_b(const mmq_few_y_frag & yf, const int s) {
    const int4 q = yf.qs[s/2];
    return s % 2 == 0 ? make_int2(q.x, q.y) : make_int2(q.z, q.w);
}

template <mmq_q8_1_ds_layout ds_layout>
static __device__ __forceinline__ float2 mmq_few_get_d(const mmq_few_y_frag & yf, const int s) {
    if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
        const float * d = (const float *) &yf.ds[s/2];
        return make_float2(d[2*(s % 2) + 0], d[2*(s % 2) + 1]);
    } else {
        const half2 * ds = (const half2 *) &yf.ds[s/2];
        return make_float2(__low2float(ds[2*(s % 2) + 0]), __low2float(ds[2*(s % 2) + 1]));
    }
}

static __device__ __forceinline__ float2 mmq_few_get_sum(const mmq_few_y_frag & yf, const int s) {
    const half2 * ds = (const half2 *) &yf.ds[s/2];
    return make_float2(__high2float(ds[2*(s % 2) + 0]), __high2float(ds[2*(s % 2) + 1]));
}

// C.x[0], C.x[1]: row g, columns 2t and 2t+1. C.x[2], C.x[3]: row g+8.
static __device__ __forceinline__ tile<16, 8, int> mmq_few_mma(const int (&lo)[2], const int (&hi)[2], const int2 b) {
    tile<16, 8, int> A;
    A.x[0] = lo[0];
    A.x[1] = lo[1];
    A.x[2] = hi[0];
    A.x[3] = hi[1];
    tile<8, 8, int> B;
    B.x[0] = b.x;
    B.x[1] = b.y;
    tile<16, 8, int> C;
    mma(C, A, B);
    return C;
}

static __device__ __forceinline__ tile<16, 8, int> mmq_few_mma_k16(const int (&a)[2], const int b) {
    tile<16, 4, int> A;
    A.x[0] = a[0];
    A.x[1] = a[1];
    tile<8, 4, int> B;
    B.x[0] = b;
    tile<16, 8, int> C;
    mma(C, A, B);
    return C;
}

// sum_d += d * (C * ls) of sub-block s for all column groups, ls are the src0 row scales
template <ggml_type type, int ncg, typename scale_t>
static __device__ __forceinline__ void mmq_few_mma_add(
        const int (&lo)[2], const int (&hi)[2], const scale_t (&ls)[2], const mmq_few_y_frag (&yf)[ncg], const int s, float (&sum_d)[ncg][4]) {
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
        const tile<16, 8, int> C = mmq_few_mma(lo, hi, mmq_few_get_b(yf[c], s));

        const float2 d = mmq_few_get_d<mmq_few_ds_layout(type)>(yf[c], s);
        sum_d[c][0] += d.x * float(C.x[0]*ls[0]);
        sum_d[c][1] += d.y * float(C.x[1]*ls[0]);
        sum_d[c][2] += d.x * float(C.x[2]*ls[1]);
        sum_d[c][3] += d.y * float(C.x[3]*ls[1]);
    }
}

// Same with one k=16 MMA per half of sub-block s, sc_lo and sc_hi are the scales of the halves (int, or float for NVFP4).
template <ggml_type type, int ncg, typename scale_t>
static __device__ __forceinline__ void mmq_few_mma_k16_add(
        const int (&lo)[2], const int (&hi)[2], const scale_t (&sc_lo)[2], const scale_t (&sc_hi)[2], const mmq_few_y_frag (&yf)[ncg], const int s,
        float (&sum_d)[ncg][4]) {
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
        const int2 b = mmq_few_get_b(yf[c], s);
        const tile<16, 8, int> C_lo = mmq_few_mma_k16(lo, b.x);
        const tile<16, 8, int> C_hi = mmq_few_mma_k16(hi, b.y);

        const float2 d = mmq_few_get_d<mmq_few_ds_layout(type)>(yf[c], s);
        sum_d[c][0] += d.x * float(C_lo.x[0]*sc_lo[0] + C_hi.x[0]*sc_hi[0]);
        sum_d[c][1] += d.y * float(C_lo.x[1]*sc_lo[0] + C_hi.x[1]*sc_hi[0]);
        sum_d[c][2] += d.x * float(C_lo.x[2]*sc_lo[1] + C_hi.x[2]*sc_hi[1]);
        sum_d[c][3] += d.y * float(C_lo.x[3]*sc_lo[1] + C_hi.x[3]*sc_hi[1]);
    }
}

// The int8 scales of the halves are bytes 0 and 1 of sc[r].
template <ggml_type type, int ncg>
static __device__ __forceinline__ void mmq_few_mma_k16_add(
        const int (&lo)[2], const int (&hi)[2], const int (&sc)[2], const mmq_few_y_frag (&yf)[ncg], const int s, float (&sum_d)[ncg][4]) {
    const int sc_lo[2] = {(int8_t) sc[0], (int8_t) sc[1]};
    const int sc_hi[2] = {(int8_t) (sc[0] >> 8), (int8_t) (sc[1] >> 8)};
    mmq_few_mma_k16_add<type>(lo, hi, sc_lo, sc_hi, yf, s, sum_d);
}

template <int ncg>
static __device__ __forceinline__ void mmq_few_add_scaled(float (&sum)[ncg][4], const float (&d)[2], const float (&sum_d)[ncg][4]) {
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            sum[c][l] += d[l/2]*sum_d[c][l];
        }
    }
}

// vec_dot: one unit of 256 values of the 16 rows of a warp, x[0] and x[1] are the rows g and g+8 of lane (g, t).
// The lane decodes the values [4t, 4t + 4) and [16 + 4t, 16 + 4t + 4) of each sub-block, its A fragments.

template <ggml_type type, int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_q45_K(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    using block_t = std::conditional_t<type == GGML_TYPE_Q4_K, block_q4_K, block_q5_K>;
    const int t = threadIdx.x % 4;

    int   qs[2][4][2];
    [[maybe_unused]] int qh[2][2]; // Q5_K: bit s holds the high bit of sub-block s
    int   sc[2][2];
    int   mn[2][2];
    float d[2];
    float dmin[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const block_t * bx = (const block_t *) x[r];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            qs[r][j][0] = get_int_b4(bx->qs + 32*j,      t);
            qs[r][j][1] = get_int_b4(bx->qs + 32*j + 16, t);
        }
        if constexpr (type == GGML_TYPE_Q5_K) {
            qh[r][0] = get_int_b4(bx->qh,      t);
            qh[r][1] = get_int_b4(bx->qh + 16, t);
        }
        const int4 hdr = *(const int4 *) bx; // dm and the 12 scale bytes
        const int scales[3] = {hdr.y, hdr.z, hdr.w};
        sc[r][0] = unpack_scales_q45_K(scales, 0);
        sc[r][1] = unpack_scales_q45_K(scales, 1);
        mn[r][0] = unpack_scales_q45_K(scales, 2);
        mn[r][1] = unpack_scales_q45_K(scales, 3);
        const float2 dm = __half22float2(bx->dm);
        d[r]    = dm.x;
        dmin[r] = dm.y;
    }

    float sum_d[ncg][4] = {{0.0f}};
    float sum_m[ncg][4] = {{0.0f}};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int j     = s/2;
        const int shift = 4*(s % 2);
        int lo[2];
        int hi[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            lo[r] = (qs[r][j][0] >> shift) & 0x0F0F0F0F;
            hi[r] = (qs[r][j][1] >> shift) & 0x0F0F0F0F;
            if constexpr (type == GGML_TYPE_Q5_K) {
                lo[r] |= ((qh[r][0] >> s) & 0x01010101) << 4;
                hi[r] |= ((qh[r][1] >> s) & 0x01010101) << 4;
            }
        }
        const int   ls[2] = {(sc[0][s/4] >> (8*(s % 4))) & 0xFF, (sc[1][s/4] >> (8*(s % 4))) & 0xFF};
        const float m0    = (mn[0][s/4] >> (8*(s % 4))) & 0xFF;
        const float m1    = (mn[1][s/4] >> (8*(s % 4))) & 0xFF;
        mmq_few_mma_add<type>(lo, hi, ls, yf, s, sum_d);
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            const float2 sm = mmq_few_get_sum(yf[c], s);
            sum_m[c][0] += m0 * sm.x;
            sum_m[c][1] += m0 * sm.y;
            sum_m[c][2] += m1 * sm.x;
            sum_m[c][3] += m1 * sm.y;
        }
    }
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            sum[c][l] += d[l/2]*sum_d[c][l] - dmin[l/2]*sum_m[c][l];
        }
    }
}

// Q6_K and Q3_K have a scale per 16 values: one k=16 MMA per half of a sub-block.
template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_q6_K(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

    float d[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        d[r] = __half2float(((const block_q6_K *) x[r])->d);
    }

    float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        int ql[2][2][2]; // [row][ql offset 0 or 32][lo or hi]
        int qh[2][2];
        int sc[2][2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_q6_K * bx = (const block_q6_K *) x[r];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                ql[r][k][0] = get_int_b2(bx->ql + 64*n + 32*k,      t);
                ql[r][k][1] = get_int_b2(bx->ql + 64*n + 32*k + 16, t);
            }
            qh[r][0] = get_int_b2(bx->qh + 32*n,      t);
            qh[r][1] = get_int_b2(bx->qh + 32*n + 16, t);
            sc[r][0] = get_int_b2(bx->scales + 8*n, 0);
            sc[r][1] = get_int_b2(bx->scales + 8*n, 1);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int s = 4*n + j;
            int lo[2];
            int hi[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                lo[r] = __vsub4(((ql[r][j % 2][0] >> (4*(j/2))) & 0x0F0F0F0F) | (((qh[r][0] >> (2*j)) & 0x03030303) << 4), 0x20202020);
                hi[r] = __vsub4(((ql[r][j % 2][1] >> (4*(j/2))) & 0x0F0F0F0F) | (((qh[r][1] >> (2*j)) & 0x03030303) << 4), 0x20202020);
            }
            const int sc_s[2] = {sc[0][j/2] >> (16*(j % 2)), sc[1][j/2] >> (16*(j % 2))}; // scales 2s and 2s+1
            mmq_few_mma_k16_add<GGML_TYPE_Q6_K>(lo, hi, sc_s, yf, s, sum_d);
        }
    }
    mmq_few_add_scaled(sum, d, sum_d);
}

template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_q2_K(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

    int   sc[2][4];
    float d[2];
    float dmin[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const block_q2_K * bx = (const block_q2_K *) x[r];
#pragma unroll
        for (int ksc = 0; ksc < 4; ++ksc) {
            sc[r][ksc] = get_int_b4(bx->scales, ksc);
        }
        const float2 dm = __half22float2(bx->dm);
        d[r]    = dm.x;
        dmin[r] = dm.y;
    }

    float sum_d[ncg][4] = {{0.0f}};
    float sum_m[ncg][4] = {{0.0f}};
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        int qs[2][2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_q2_K * bx = (const block_q2_K *) x[r];
            qs[r][0] = get_int_b4(bx->qs + 32*n,      t);
            qs[r][1] = get_int_b4(bx->qs + 32*n + 16, t);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int s = 4*n + j;
            int lo[2];
            int hi[2];
            int mlo[2];
            int mhi[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int sc_s = sc[r][s/2] >> (16*(s % 2));
                // q is in [0..3] and scale/min are in [0..15], so q*scale <= 45 fits in signed int8 without byte carry.
                lo[r]  = ((qs[r][0] >> (2*j)) & 0x03030303) * ( sc_s        & 0x0F);
                hi[r]  = ((qs[r][1] >> (2*j)) & 0x03030303) * ((sc_s >>  8) & 0x0F);
                mlo[r] = ((sc_s >>  4) & 0x0F) * 0x01010101;
                mhi[r] = ((sc_s >> 12) & 0x0F) * 0x01010101;
            }
#pragma unroll
            for (int c = 0; c < ncg; ++c) {
                const int2 b = mmq_few_get_b(yf[c], s);
                const tile<16, 8, int> C = mmq_few_mma(lo, hi, b);
                const tile<16, 8, int> M = mmq_few_mma(mlo, mhi, b);

                const float2 dy = mmq_few_get_d<MMQ_Q8_1_DS_LAYOUT_D4>(yf[c], s);
                sum_d[c][0] += dy.x * float(C.x[0]);
                sum_d[c][1] += dy.y * float(C.x[1]);
                sum_d[c][2] += dy.x * float(C.x[2]);
                sum_d[c][3] += dy.y * float(C.x[3]);

                sum_m[c][0] += dy.x * float(M.x[0]);
                sum_m[c][1] += dy.y * float(M.x[1]);
                sum_m[c][2] += dy.x * float(M.x[2]);
                sum_m[c][3] += dy.y * float(M.x[3]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            sum[c][l] += d[l/2]*sum_d[c][l] - dmin[l/2]*sum_m[c][l];
        }
    }
}

template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_q3_K(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

    int   hm[2][2];
    int   sc[2][4]; // the 16 scales of a row as int8, minus 32
    float d[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const block_q3_K * bx = (const block_q3_K *) x[r];
        hm[r][0] = ~get_int_b2(bx->hmask,      t); // a set bit means that 4 is subtracted
        hm[r][1] = ~get_int_b2(bx->hmask + 16, t);
#pragma unroll
        for (int ksc = 0; ksc < 4; ++ksc) {
            sc[r][ksc] = unpack_scales_q3_K(bx->scales, ksc);
        }
        d[r] = __half2float(bx->d);
    }

    float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        int qs[2][2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_q3_K * bx = (const block_q3_K *) x[r];
            qs[r][0] = get_int_b2(bx->qs + 32*n,      t);
            qs[r][1] = get_int_b2(bx->qs + 32*n + 16, t);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int s = 4*n + j;
            int lo[2];
            int hi[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                lo[r] = __vsub4((qs[r][0] >> (2*j)) & 0x03030303, ((hm[r][0] >> s) & 0x01010101) << 2);
                hi[r] = __vsub4((qs[r][1] >> (2*j)) & 0x03030303, ((hm[r][1] >> s) & 0x01010101) << 2);
            }
            const int sc_s[2] = {sc[0][s/2] >> (16*(s % 2)), sc[1][s/2] >> (16*(s % 2))}; // scales 2s and 2s+1
            mmq_few_mma_k16_add<GGML_TYPE_Q3_K>(lo, hi, sc_s, yf, s, sum_d);
        }
    }
    mmq_few_add_scaled(sum, d, sum_d);
}

template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_iq4_xs(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

    float d[2];
    int   scales_h[2];
    int   scales_l[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const block_iq4_xs * bx = (const block_iq4_xs *) x[r];
        d[r]        = __half2float(bx->d);
        scales_h[r] = bx->scales_h;
        scales_l[r] = get_int_b4(bx->scales_l, 0);
    }

    float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int lo[2];
        int hi[2];
        int ls[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_iq4_xs * bx = (const block_iq4_xs *) x[r];
            const int2 v = get_int_from_table_16(get_int_b4(bx->qs + 16*s, t), kvalues_iq4nl);
            lo[r] = v.x;
            hi[r] = v.y;
            ls[r] = (((scales_l[r] >> (4*s)) & 0x0F) | (((scales_h[r] >> (2*s)) & 0x03) << 4)) - 32;
        }
        mmq_few_mma_add<GGML_TYPE_IQ4_XS>(lo, hi, ls, yf, s, sum_d);
    }
    mmq_few_add_scaled(sum, d, sum_d);
}

// Q8_0, IQ4_NL and MXFP4 have a block with its own scale per 32 values.
template <ggml_type type, int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_q8_0_iq4_nl(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int   lo[2];
        int   hi[2];
        float d[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if constexpr (type == GGML_TYPE_Q8_0) {
                const block_q8_0 * bx = (const block_q8_0 *) x[r] + s;
                lo[r] = get_int_b2(bx->qs,      t);
                hi[r] = get_int_b2(bx->qs + 16, t);
                d[r]  = __half2float(bx->d);
            } else if constexpr (type == GGML_TYPE_IQ4_NL) {
                const block_iq4_nl * bx = (const block_iq4_nl *) x[r] + s;
                const int2 v = get_int_from_table_16(get_int_b2(bx->qs, t), kvalues_iq4nl);
                lo[r] = v.x;
                hi[r] = v.y;
                d[r]  = __half2float(bx->d);
            } else {
                const uint32_t * xw = (const uint32_t *) x[r];
                const int byte_off  = s*int(sizeof(block_mxfp4)) + 1 + 4*t;
                const int word      = byte_off / 4;
                const int rem       = (s*int(sizeof(block_mxfp4)) + 1) % 4;
                const uint32_t q4   = rem == 0 ? xw[word] : __funnelshift_r(xw[word], xw[word + 1], 8*rem);
                const int2 v        = get_int_from_table_16(q4, kvalues_mxfp4);
                lo[r] = v.x;
                hi[r] = v.y;
                d[r]  = ggml_cuda_e8m0_to_fp32(((const block_mxfp4 *) x[r] + s)->e) * 0.5f;
            }
        }
        mmq_few_mma_add<type>(lo, hi, d, yf, s, sum);
    }
}

template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_iq3_s(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

    float d[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        d[r] = __half2float(((const block_iq3_s *) x[r])->d);
    }

    float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int lo[2];
        int hi[2];
        int ls[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_iq3_s * bx = (const block_iq3_s *) x[r];
            const int qh = bx->qh[s];
            // the values [4k, 4k + 4) of a sub-block come from grid entry k, with the signs in bits 4*(k%2) of byte k/2
            const int k_lo = t;
            const int k_hi = 4 + t;
            const int grid_lo = iq3s_grid[bx->qs[8*s + k_lo] | (((qh >> k_lo) & 1) << 8)];
            const int grid_hi = iq3s_grid[bx->qs[8*s + k_hi] | (((qh >> k_hi) & 1) << 8)];
            const int sign_lo = (bx->signs[4*s + k_lo/2] >> (4*(k_lo % 2))) & 0x0F;
            const int sign_hi = (bx->signs[4*s + k_hi/2] >> (4*(k_hi % 2))) & 0x0F;
            const int mask_lo = __vcmpne4(((sign_lo & 0x03) << 7) | ((sign_lo & 0x0C) << 21), 0x00000000);
            const int mask_hi = __vcmpne4(((sign_hi & 0x03) << 7) | ((sign_hi & 0x0C) << 21), 0x00000000);
            lo[r] = __vsub4(grid_lo ^ mask_lo, mask_lo);
            hi[r] = __vsub4(grid_hi ^ mask_hi, mask_hi);
            ls[r] = 1 + 2*((bx->scales[s/2] >> (4*(s % 2))) & 0x0F);
        }
        mmq_few_mma_add<GGML_TYPE_IQ3_S>(lo, hi, ls, yf, s, sum_d);
    }
    mmq_few_add_scaled(sum, d, sum_d);
}

// The doubled E2M1 values of the 4 nibbles in the low 16 bits of q as int8, like get_int_from_table_16.
static __device__ __forceinline__ int mmq_few_e2m1_x4(const int q) {
    const uint32_t * table32 = (const uint32_t *) kvalues_fp4;
    const uint32_t low  = __byte_perm(table32[0], table32[1], q);
    const uint32_t high = __byte_perm(table32[2], table32[3], q);
    return __byte_perm(low, high, 0x3210 | ((q & 0x8888) >> 1));
}

// NVFP4 has a UE4M3 scale per 16 values: one k=16 MMA per half of a sub-block, the E2M1 values are converted to int8 with a table.
// Byte i of 16 values holds the values i and i + 8. Lane t takes the bytes 2t and 2t + 1, so src1 has the values 2t, 2t + 8, 2t + 1, 2t + 9 in this order (nvfp4_order in quantize.cu).
template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_nvfp4(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

#pragma unroll
    for (int ib = 0; ib < QK_K/QK_NVFP4; ++ib) {
        int   q[2][4];
        float sc[2][4];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_nvfp4 * bx = (const block_nvfp4 *) x[r] + ib;
#pragma unroll
            for (int j = 0; j < QK_NVFP4/QK_NVFP4_SUB; ++j) {
                q[r][j]  = mmq_few_e2m1_x4(*(const uint16_t *) (bx->qs + 8*j + 2*t));
            }
            // The 4 UE4M3 scales, not halved like in ggml_cuda_ue4m3_to_fp32 (the write-back halves). As there, the NaN codes 0x7F and 0xFF give 0.
#ifdef FP8_AVAILABLE
            // 2 scales per conversion
            uint32_t d4 = get_int_b4(bx->d, 0);
            const uint32_t nan = ((d4 & 0x7F7F7F7F) + 0x01010101) & 0x80808080; // 0x80 in the bytes 0x7F and 0xFF
            d4 &= ~(nan | (nan - (nan >> 7)));                                  // these bytes to 0
            const float2 s01 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (d4 & 0xFFFF), __NV_E4M3)));
            const float2 s23 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (d4 >> 16),    __NV_E4M3)));
            sc[r][0] = s01.x;
            sc[r][1] = s01.y;
            sc[r][2] = s23.x;
            sc[r][3] = s23.y;
#else
#pragma unroll
            for (int j = 0; j < QK_NVFP4/QK_NVFP4_SUB; ++j) {
                sc[r][j] = 2.0f*ggml_cuda_ue4m3_to_fp32(bx->d[j]);
            }
#endif // FP8_AVAILABLE
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int   lo[2]    = {q[0][2*h + 0], q[1][2*h + 0]};
            const int   hi[2]    = {q[0][2*h + 1], q[1][2*h + 1]};
            const float sc_lo[2] = {sc[0][2*h + 0], sc[1][2*h + 0]};
            const float sc_hi[2] = {sc[0][2*h + 1], sc[1][2*h + 1]};
            mmq_few_mma_k16_add<GGML_TYPE_NVFP4>(lo, hi, sc_lo, sc_hi, yf, 2*ib + h, sum);
        }
    }
}

// NVFP4 with 4-bit src1: one block scaled FP4 m16n8k64 MMA per block of 64 values, the 32 bit words of src0 and src1 are the MMA fragments.
// Lanes with t % 2 == 0 give the scales of row g, lanes with t % 2 == 1 those of row g + 8, see mma_block_scaled_fp4.
template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_nvfp4_fp4(const char * const (&x)[2], const mmq_few_y_fp4 (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;
    const char * x_sc = t % 2 == 0 ? x[0] : x[1]; // x[t % 2] would put x into local memory

#pragma unroll
    for (int ib = 0; ib < QK_K/QK_NVFP4; ++ib) {
        const block_nvfp4 * bx0 = (const block_nvfp4 *) x[0] + ib;
        const block_nvfp4 * bx1 = (const block_nvfp4 *) x[1] + ib;
        tile<16, 8, int> A;
        A.x[0] = get_int_b4(bx0->qs, t);
        A.x[1] = get_int_b4(bx1->qs, t);
        A.x[2] = get_int_b4(bx0->qs, t + 4);
        A.x[3] = get_int_b4(bx1->qs, t + 4);
        const uint32_t scale_A = get_int_b4(((const block_nvfp4 *) x_sc + ib)->d, 0);
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            const int * qs = (const int *) &yf[c].qs[ib/2];
            tile<8, 8, int> B;
            B.x[0] = qs[2*(ib % 2) + 0];
            B.x[1] = qs[2*(ib % 2) + 1];
            const uint32_t scale_B = ((const int *) &yf[c].sc)[ib];
            mma_block_scaled_fp4<GGML_TYPE_NVFP4>(*(tile<16, 8, float> *) sum[c], A, B, scale_A, scale_B);
        }
    }
}

// The 2 E4M3 values in the low 16 bits of q as half2, exact.
static __device__ __forceinline__ int mmq_few_e4m3x2_to_half2(const int q) {
#ifdef FP8_AVAILABLE
    // sm_89 and newer: one instruction, older GPUs: software conversion in the CUDA headers
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (q & 0xFFFF), __NV_E4M3);
    return int(h.x) | (int(h.y) << 16);
#else
    // CUDA < 11.8 has no cuda_fp8.h
    const half2 h = __floats2half2_rn(ggml_cuda_f8_e4m3_to_fp32(q & 0xFF), ggml_cuda_f8_e4m3_to_fp32((q >> 8) & 0xFF));
    return *(const int *) &h;
#endif // FP8_AVAILABLE
}

// F8_E4M3: FP16 m16n8k16 MMAs with FP32 accumulation, the E4M3 values are converted to FP16. The scale of src1 is per unit and column.
// In each block of 64 values the lane takes the 16 bytes [16t, 16t + 16) of its rows, int j of them is MMA j. src1 has the same k order (MMQ_FEW_F16_INT4).
template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_f8(const char * const (&x)[2], const mmq_few_y_f16 (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

    tile<16, 8, float> C[ncg];
#pragma unroll
    for (int b = 0; b < QK_K/64; ++b) {
        const int4 q0 = *(const int4 *) (x[0] + 64*b + 16*t);
        const int4 q1 = *(const int4 *) (x[1] + 64*b + 16*t);
        const int  q[2][4] = {{q0.x, q0.y, q0.z, q0.w}, {q1.x, q1.y, q1.z, q1.w}};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            // A: k = 2t, 2t + 1 of the rows g and g + 8 (low 16 bits), then k = 2t + 8, 2t + 9 (high 16 bits)
            tile<16, 8, half2> A;
            int * Ai = (int *) A.x;
            Ai[0] = mmq_few_e4m3x2_to_half2(q[0][j]);
            Ai[1] = mmq_few_e4m3x2_to_half2(q[1][j]);
            Ai[2] = mmq_few_e4m3x2_to_half2(q[0][j] >> 16);
            Ai[3] = mmq_few_e4m3x2_to_half2(q[1][j] >> 16);
#pragma unroll
            for (int c = 0; c < ncg; ++c) {
                const int * h = (const int *) &yf[c].h[2*b + j/2];
                tile<8, 8, half2> B;
                int * Bi = (int *) B.x;
                Bi[0] = h[2*(j % 2) + 0];
                Bi[1] = h[2*(j % 2) + 1];
                mma(C[c], A, B);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
        sum[c][0] += yf[c].d.x*C[c].x[0];
        sum[c][1] += yf[c].d.y*C[c].x[1];
        sum[c][2] += yf[c].d.x*C[c].x[2];
        sum[c][3] += yf[c].d.y*C[c].x[3];
    }
}

template <ggml_type type, int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    if constexpr (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_MXFP4) {
        mmq_few_vec_dot_q8_0_iq4_nl<type, ncg>(x, yf, sum);
    } else if constexpr (type == GGML_TYPE_Q2_K) {
        mmq_few_vec_dot_q2_K<ncg>(x, yf, sum);
    } else if constexpr (type == GGML_TYPE_Q3_K) {
        mmq_few_vec_dot_q3_K<ncg>(x, yf, sum);
    } else if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        mmq_few_vec_dot_q45_K<type, ncg>(x, yf, sum);
    } else if constexpr (type == GGML_TYPE_Q6_K) {
        mmq_few_vec_dot_q6_K<ncg>(x, yf, sum);
    } else if constexpr (type == GGML_TYPE_IQ3_S) {
        mmq_few_vec_dot_iq3_s<ncg>(x, yf, sum);
    } else if constexpr (type == GGML_TYPE_IQ4_XS) {
        mmq_few_vec_dot_iq4_xs<ncg>(x, yf, sum);
    } else if constexpr (type == GGML_TYPE_NVFP4) {
        mmq_few_vec_dot_nvfp4<ncg>(x, yf, sum);
    } else {
        static_assert(type == GGML_TYPE_COUNT, "unsupported type");
    }
}

// Writes the sums of a warp to dst, a tensor of type type_dst. Without has_ids, dst points to the sample and channel of the block.
template <ggml_type type, int ncg, int nmt, bool has_ids, bool fp4, ggml_type type_dst, bool has_gate>
static __device__ __forceinline__ void mmq_few_write_back(
        const float (&sum)[nmt][ncg][4], ggml_cuda_float_type_t<type_dst> * dst, const int row0, const int nrows_x, const int ncols,
        const int ncols_dst, const int stride_col_dst, const int stride_channel_dst, const int * pair, const float * y_scale, const float scale_x,
        const ggml_glu_op glu_op, const float glu_limit) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;
#pragma unroll
    for (int m = 0; m < nmt; ++m) {
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
#pragma unroll
            for (int l = 0; l < (has_gate ? 2 : 4); ++l) {
                const int i = (row0 + MMQ_FEW_NROWS*m)/(has_gate ? 2 : 1) + tile<16, 8, int>::get_i(l);
                const int j = c*MMQ_FEW_NCOLS + tile<16, 8, int>::get_j(l);
                if (i < nrows_x && j < ncols) {
                    if constexpr (has_ids) {
                        const int e = pair[2 + j]; // token*n_expert_used + slot
                        float value = sum[m][c][l];
                        if constexpr (has_gate) {
                            value = ggml_cuda_op_glu_single(glu_op, sum[m][c][l + 2], value, glu_limit);
                        }
                        dst[int64_t(e / ncols_dst)*stride_channel_dst + int64_t(e % ncols_dst)*stride_col_dst + i] = ggml_cuda_cast<dst_t>(value);
                    } else if constexpr (type == GGML_TYPE_NVFP4) {
                        dst[int64_t(j)*stride_col_dst + i] = ggml_cuda_cast<dst_t>((fp4 ? y_scale[j]*scale_x : scale_x)*sum[m][c][l]);
                    } else if constexpr (type == GGML_TYPE_F8_E4M3) {
                        dst[int64_t(j)*stride_col_dst + i] = ggml_cuda_cast<dst_t>(scale_x*sum[m][c][l]);
                    } else {
                        dst[int64_t(j)*stride_col_dst + i] = ggml_cuda_cast<dst_t>(sum[m][c][l]);
                    }
                }
            }
        }
    }
    GGML_UNUSED_VARS(ncols_dst, stride_channel_dst, pair, y_scale, scale_x, glu_op, glu_limit);
}

#endif // defined(CP_ASYNC_AVAILABLE)

// has_ids: MUL_MAT_ID, blockIdx.y is a pair of quantize_mmq_few_id_q8_1, its expert is the src0 channel and dst dims 1 and 2 are slot and token.
// fp4: NVFP4 src0 with 4-bit src1, which has a scale per column in y_scale. x_scale is an optional scale of all of src0 (NVFP4, F8_E4M3).
template <ggml_type type, int ncg, int nmt, bool has_ids, bool fp4, bool single_unit, bool has_gate, bool single_stage>
__launch_bounds__(MMQ_FEW_NWARPS*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_q_few(
        const char * x, const int4 * y_ptr, const float * y_scale, const float * x_scale, void * dst,
        const int nunits, const int nrows_x, const int ncols_dst, const int64_t stride_row_x, const int stride_col_dst,
        const int channel_ratio, const int64_t stride_channel_x, const int stride_channel_dst,
        const int sample_ratio, const int64_t stride_sample_x, const int stride_sample_dst, const bool x_is_constant, const int * pairs,
        const ggml_type type_dst, const char * x_gate, const ggml_glu_op glu_op, const float glu_limit) {
#if defined(CP_ASYNC_AVAILABLE)
    constexpr int nwarps    = MMQ_FEW_NWARPS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(warp_size == WARP_SIZE, "unsupported warp size");
    static_assert(!has_ids || (ncg == 1 && nmt == 1), "unsupported MUL_MAT_ID config");
    static_assert(!has_gate || (has_ids && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)), "unsupported grouped gate");
    static_assert(!fp4 || (type == GGML_TYPE_NVFP4 && !has_ids), "4-bit src1 is only supported for NVFP4 MUL_MAT");
    static_assert(type != GGML_TYPE_F8_E4M3 || !has_ids, "F8_E4M3 is only supported for MUL_MAT");

    constexpr bool f16_y = type == GGML_TYPE_F8_E4M3; // FP16 src1
    using y_frag_t = std::conditional_t<fp4, mmq_few_y_fp4, std::conditional_t<f16_y, mmq_few_y_f16, mmq_few_y_frag>>;
    constexpr int y_int4 = fp4 ? MMQ_FEW_FP4_INT4 : (f16_y ? MMQ_FEW_F16_INT4 : MMQ_FEW_Q8_1_INT4);

    constexpr int  unit_size    = mmq_few_unit_size(type);
    constexpr int  nrows        = nmt*MMQ_FEW_NROWS;
    constexpr int  nunits_stage = single_unit ? 1 : mmq_few_nunits_stage(type, ncg, nmt, fp4);
    constexpr int  nstages      = single_stage ? 1 : mmq_few_nstages(type);
    constexpr bool unaligned    = mmq_few_unaligned(type, nunits_stage);
    constexpr int  nchunks      = mmq_few_nchunks(type, nunits_stage);
    constexpr int  sram_stride  = mmq_few_sram_stride(type, nunits_stage);
    constexpr int  nbytes_stage = nrows*sram_stride;
    constexpr int  ncopies      = nrows*nchunks;
    static_assert(unit_size > 0, "unsupported type");

    extern __shared__ char data_mmq_few[];
    char * ring = data_mmq_few + threadIdx.y*nstages*nbytes_stage;

    const bool ksplit   = mmq_few_ksplit(has_ids, nunits);
    const int  row0_blk = blockIdx.x*(ksplit ? nrows : nwarps*nrows);
    const int  row0     = ksplit ? row0_blk : row0_blk + threadIdx.y*nrows;
    const int  iu_begin = ksplit ? nunits_stage*threadIdx.y : 0;
    const int  iu_step  = ksplit ? nunits_stage*nwarps : nunits_stage;

    const int channel_dst = blockIdx.y;
    const int sample_dst  = blockIdx.z;
    const int nchannels   = gridDim.y;

    int ncols = ncols_dst;
    int64_t offset_dst = 0; // with has_ids, the pairs give the dst rows
    [[maybe_unused]] const int * pair = nullptr;
    if constexpr (has_ids) {
        ggml_cuda_pdl_sync(); // the pairs come from the preceding kernel
        pair  = pairs + channel_dst*MMQ_FEW_PAIR_INTS;
        ncols = pair[1];
        if (ncols == 0) {
            return;
        }
        x += int64_t(pair[0])*stride_channel_x;
        if constexpr (has_gate) {
            x_gate += int64_t(pair[0])*stride_channel_x;
        }
    } else {
        x   += int64_t(sample_dst/sample_ratio)*stride_sample_x + int64_t(channel_dst/channel_ratio)*stride_channel_x;
        offset_dst = int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst;
    }
    const int4 * GGML_CUDA_RESTRICT y = y_ptr + (int64_t(sample_dst)*nchannels + channel_dst)*nunits*ncg*y_int4;

    // Pair up and gate rows in each 16-row MMA tile so their sums occupy registers of the same lane.
    const auto weight_row = [&](int row) {
        if constexpr (has_gate) {
            row = min(row, 2*nrows_x - 1);
            const char * weights = (row/8) % 2 ? x_gate : x;
            return weights + int64_t((row/16)*8 + row%8)*stride_row_x;
        } else {
            return x + int64_t(min(row, nrows_x - 1))*stride_row_x;
        }
    };

    // No bounds check for the units, the gate makes nunits a multiple of nunits_stage.
    // The extra bytes of unaligned data are inside the allocation, which ggml aligns and pads to 128 bytes.
    auto load_stage = [&](const int stage, const int iu0) {
        const unsigned int dst_stage = ggml_cuda_cvta_generic_to_shared(ring + stage*nbytes_stage);
#pragma unroll
        for (int c0 = 0; c0 < ncopies; c0 += warp_size) {
            const int c  = c0 + threadIdx.x;
            const int i  = c / nchunks;
            const int ic = c % nchunks;
            if (ncopies % warp_size == 0 || c < ncopies) {
                const char * src = weight_row(row0 + i) + int64_t(iu0)*unit_size;
                if constexpr (unaligned) {
                    const int off = (uintptr_t) src % 16;
                    if (16*ic < off + nunits_stage*unit_size) {
                        cp_async_cg_16<0>(dst_stage + i*sram_stride + 16*ic, src - off + 16*ic);
                    }
                } else {
                    cp_async_cg_16<0>(dst_stage + i*sram_stride + 16*ic, src + 16*ic);
                }
            }
        }
    };

    // offsets of the rows of this lane from their 16 byte boundary
    int off_row[2*nmt] = {0};
    if constexpr (unaligned) {
#pragma unroll
        for (int r = 0; r < 2*nmt; ++r) {
            off_row[r] = (uintptr_t) weight_row(row0 + int(threadIdx.x)/4 + 8*r) % 16;
        }
    }

    // Only weights, which no preceding kernel writes, are read before the PDL wait.
    if (!x_is_constant) {
        ggml_cuda_pdl_sync();
    }

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    // DGX Spark DRAM serves the short row pieces of the stage copies slowly, so the rows of the block are first prefetched into L2 in address order.
    if constexpr (!has_gate) {
        const int     tid       = threadIdx.y*warp_size + threadIdx.x;
        const int     nrows_blk = min(ksplit ? nrows : nwarps*nrows, nrows_x - row0_blk);
        const int64_t row_bytes = int64_t(nunits)*unit_size;
        const bool    contig    = stride_row_x == row_bytes;
        for (int ir = 0; ir < (contig ? 1 : nrows_blk); ++ir) {
            const uintptr_t p0 = (uintptr_t) (x + int64_t(row0_blk + ir)*stride_row_x);
            const uintptr_t p1 = p0 + (contig ? nrows_blk*row_bytes : row_bytes);
            for (uintptr_t p = (p0 & ~uintptr_t(127)) + 128*tid; p < p1; p += 128*nwarps*warp_size) {
                ggml_cuda_prefetch_l2((const void *) p);
            }
        }
    }
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_GB10

    // Start the routed expert tile before loading activation fragments.
    constexpr bool preload_expert = single_stage && has_ids;
    constexpr int preload = preload_expert ? 1 : nstages - 1;
#pragma unroll
    for (int stage = 0; stage < preload; ++stage) {
        const int iu0 = iu_begin + stage*iu_step;
        if (iu0 < nunits) {
            load_stage(stage, iu0);
        }
        cp_async_commit_group();
    }
    if (x_is_constant) {
        ggml_cuda_pdl_sync();
    }

    auto load_y = [&](y_frag_t (&yf)[ncg], const int iu) {
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            mmq_few_load_y(yf[c], y + (int64_t(iu)*ncg + c)*y_int4);
        }
    };

    // The next src1 fragments are loaded right after the MMAs that use the current ones, an earlier load is slower.
    y_frag_t yf[nunits_stage][ncg];
    if (iu_begin < nunits) {
#pragma unroll
        for (int k = 0; k < nunits_stage; ++k) {
            load_y(yf[k], iu_begin + k);
        }
    }

    float sum[nmt][ncg][4] = {{{0.0f}}};

    for (int iter = 0, iu0 = iu_begin; iu0 < nunits; ++iter, iu0 += iu_step) {
        if constexpr (!preload_expert) {
            const int iu_load = iu0 + (nstages - 1)*iu_step;
            if (iu_load < nunits) {
                load_stage((iter + nstages - 1) % nstages, iu_load);
            }
            cp_async_commit_group();
        }

        const bool has_next = iu0 + iu_step < nunits;

        cp_async_wait_group<nstages - 1>();
        ggml_cuda_syncwarp();

        const char * xs = ring + (iter % nstages)*nbytes_stage;
        const int off_stage = unaligned ? (iu0*unit_size) % 16 : 0;
#pragma unroll
        for (int k = 0; k < nunits_stage; ++k) {
#pragma unroll
            for (int m = 0; m < nmt; ++m) {
                const char * const xr[2] = {
                    xs + (MMQ_FEW_NROWS*m + threadIdx.x/4 + 0)*sram_stride + (off_row[2*m + 0] + off_stage) % 16 + k*unit_size,
                    xs + (MMQ_FEW_NROWS*m + threadIdx.x/4 + 8)*sram_stride + (off_row[2*m + 1] + off_stage) % 16 + k*unit_size,
                };
                if constexpr (fp4) {
                    mmq_few_vec_dot_nvfp4_fp4<ncg>(xr, yf[k], sum[m]);
                } else if constexpr (f16_y) {
                    mmq_few_vec_dot_f8<ncg>(xr, yf[k], sum[m]);
                } else {
                    mmq_few_vec_dot<type, ncg>(xr, yf[k], sum[m]);
                }
            }
            if (has_next) {
                load_y(yf[k], iu0 + iu_step + k);
            }
        }

        if constexpr (preload_expert) {
            break;
        }
        ggml_cuda_syncwarp(); // the stage is overwritten in the next iteration
    }
    cp_async_wait_all();

    ggml_cuda_pdl_lc();

    // reduce the sums over the warps as one flat array
    if (ksplit) {
        constexpr int nsum = nmt*ncg*4;
        float * sum_flat = &sum[0][0][0];

        float * buf_sum = (float *) data_mmq_few;
        __syncthreads();
        if (threadIdx.y > 0) {
#pragma unroll
            for (int i = 0; i < nsum; ++i) {
                buf_sum[((threadIdx.y - 1)*nsum + i)*warp_size + threadIdx.x] = sum_flat[i];
            }
        }
        __syncthreads();
        if (threadIdx.y > 0) {
            return;
        }
#pragma unroll
        for (int w = 0; w < nwarps - 1; ++w) {
#pragma unroll
            for (int i = 0; i < nsum; ++i) {
                sum_flat[i] += buf_sum[(w*nsum + i)*warp_size + threadIdx.x];
            }
        }
    }

    [[maybe_unused]] float scale_x = 1.0f;
    if constexpr (type == GGML_TYPE_NVFP4) {
        scale_x = (fp4 ? 1.0f : 0.5f)*(x_scale ? *x_scale : 1.0f); // 8-bit src1: halved here, as the decoder halves neither the UE4M3 scales nor the doubled E2M1 values
        if constexpr (fp4) {
            y_scale += (int64_t(sample_dst)*nchannels + channel_dst)*ncg*MMQ_FEW_NCOLS;
        }
    } else if constexpr (type == GGML_TYPE_F8_E4M3) {
        scale_x = x_scale ? *x_scale : 1.0f;
    }

    // The type of dst is a runtime value: as a template parameter it would double the number of compiled kernels.
    switch (type_dst) {
        case GGML_TYPE_F32:
            mmq_few_write_back<type, ncg, nmt, has_ids, fp4, GGML_TYPE_F32, has_gate>(
                sum, (float *) dst + offset_dst, row0, nrows_x, ncols, ncols_dst, stride_col_dst, stride_channel_dst, pair, y_scale, scale_x, glu_op, glu_limit);
            break;
        case GGML_TYPE_BF16:
            mmq_few_write_back<type, ncg, nmt, has_ids, fp4, GGML_TYPE_BF16, has_gate>(
                sum, (nv_bfloat16 *) dst + offset_dst, row0, nrows_x, ncols, ncols_dst, stride_col_dst, stride_channel_dst, pair, y_scale, scale_x, glu_op, glu_limit);
            break;
        default:
            __trap(); // the host code allows F32 and BF16 results only
    }
#else
    GGML_UNUSED_VARS(x, y_ptr, y_scale, x_scale, dst, nunits, nrows_x, ncols_dst, stride_row_x, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_dst, x_is_constant, pairs, type_dst, x_gate, glu_op, glu_limit);
    NO_DEVICE_CODE;
#endif // defined(CP_ASYNC_AVAILABLE)
}

// RDNA version with WMMA for up to 16 src1 columns. A WMMA multiplies 16x16 int8 matrices, see mma.cuh:
//   A = src1, B = src0, C = A @ B.
//   A and B: lane l holds the column resp. row l%16, the values [16k, 16k + 16) on RDNA3 and [8*(l/16), 8*(l/16) + 8) on RDNA4.
//   C: lane l holds the src1 columns 2v + l/16 (RDNA3) resp. 8*(l/16) + v (RDNA4) of the src0 row l%16.
// So the src0 scales of a row stay in the lane that decodes it, the src1 scales of the C columns come with the layout in quantize.cuh.
// The lanes decode their rows straight from global memory. A ring as in mul_mat_q_few, filled through registers without cp.async, was slower.
// A second group of 16 columns spills registers with ROCm 7.2.

static constexpr __host__ __device__ bool mmq_few_wmma_supported(const ggml_type type) {
    return type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K;
}

// the reduction over the warps
static constexpr int MMQ_FEW_WMMA_NBYTES_SHARED = (MMQ_FEW_NWARPS - 1)*8*WARP_SIZE*sizeof(float);

#if defined(AMD_WMMA_AVAILABLE)

// The A and B tiles of a lane for one WMMA, MIRRORED on RDNA3 where both half-warps hold the same data.
#if defined(AMD_WMMA_256B_AVAILABLE)
using mmq_few_tile_ab = tile<16, 4, int, DATA_LAYOUT_I_MAJOR_MIRRORED>;
#else
using mmq_few_tile_ab = tile<16, 4, int, DATA_LAYOUT_I_MAJOR>;
#endif
using mmq_few_tile_c = tile<16, 16, int, DATA_LAYOUT_J_MAJOR>;

// int32 per lane and WMMA, 4 on RDNA3 and 2 on RDNA4
static constexpr int MMQ_FEW_WMMA_NE = mmq_few_tile_ab::ne;

// The src1 fragments of a lane for one sub-block, see quantize.cuh.
struct mmq_few_wmma_y {
    int qs[2][MMQ_FEW_WMMA_NE]; // [hh] holds the values [16*hh, 16*hh + 16) of the WMMA
    int ds[8];                  // d (D4) resp. (d, sum) (DS4) of the C columns, ds[v] of C.x[v]
};

// The C registers of a lane, on RDNA3 the ones with v >= 4 hold only the columns >= 8.
template <bool half>
static constexpr int mmq_few_wmma_nv() {
    return half && MMQ_FEW_WMMA_NE == 4 ? 4 : 8;
}

// half: only the first 8 columns are used, the others are zero.
template <bool half>
static __device__ __forceinline__ mmq_few_wmma_y mmq_few_wmma_load_y(const int4 * y, const int s) {
    const int m = threadIdx.x % 16;
    const int h = threadIdx.x / 16;

    mmq_few_wmma_y yf;
    if constexpr (MMQ_FEW_WMMA_NE == 2) {
        // RDNA4: the lane holds the values [16*hh + 8*h, 16*hh + 8*h + 8) of column m.
        // The src1 quantize kernel zeroes the columns beyond ne1, a branch to skip the unused ones is more expensive than the loads.
        const int2 * y2 = (const int2 *) y;
        const int2 q0 = y2[(s*MMQ_FEW_WMMA_NCOLS + m)*4 + 0 + h];
        const int2 q1 = y2[(s*MMQ_FEW_WMMA_NCOLS + m)*4 + 2 + h];
        yf.qs[0][0] = q0.x; yf.qs[0][1] = q0.y;
        yf.qs[1][0] = q1.x; yf.qs[1][1] = q1.y;
    } else if (half && m >= MMQ_FEW_WMMA_NCOLS/2) {
        yf.qs[0][0] = 0; yf.qs[0][1] = 0; yf.qs[0][2] = 0; yf.qs[0][3] = 0;
        yf.qs[1][0] = 0; yf.qs[1][1] = 0; yf.qs[1][2] = 0; yf.qs[1][3] = 0;
    } else {
        const int4 q0 = y[(s*MMQ_FEW_WMMA_NCOLS + m)*2 + 0];
        const int4 q1 = y[(s*MMQ_FEW_WMMA_NCOLS + m)*2 + 1];
        yf.qs[0][0] = q0.x; yf.qs[0][1] = q0.y; yf.qs[0][2] = q0.z; yf.qs[0][3] = q0.w;
        yf.qs[1][0] = q1.x; yf.qs[1][1] = q1.y; yf.qs[1][2] = q1.z; yf.qs[1][3] = q1.w;
    }

    if constexpr (MMQ_FEW_WMMA_NE == 2) {
        // RDNA4: C.x[v] is the column 8*h + v
        const int4 d0 = y[8*MMQ_FEW_WMMA_NCOLS*2 + 4*s + 0 + h];
        const int4 d1 = y[8*MMQ_FEW_WMMA_NCOLS*2 + 4*s + 2 + h];
        yf.ds[0] = d0.x; yf.ds[1] = d1.x; yf.ds[2] = d0.y; yf.ds[3] = d1.y;
        yf.ds[4] = d0.z; yf.ds[5] = d1.z; yf.ds[6] = d0.w; yf.ds[7] = d1.w;
    } else {
        const int4 ds0 = y[8*MMQ_FEW_WMMA_NCOLS*2 + (s*2 + h)*2 + 0];
        const int4 ds1 = half ? make_int4(0, 0, 0, 0) : y[8*MMQ_FEW_WMMA_NCOLS*2 + (s*2 + h)*2 + 1];
        yf.ds[0] = ds0.x; yf.ds[1] = ds0.y; yf.ds[2] = ds0.z; yf.ds[3] = ds0.w;
        yf.ds[4] = ds1.x; yf.ds[5] = ds1.y; yf.ds[6] = ds1.z; yf.ds[7] = ds1.w;
    }
    return yf;
}

template <mmq_q8_1_ds_layout ds_layout>
static __device__ __forceinline__ float mmq_few_wmma_get_d(const mmq_few_wmma_y & yf, const int v) {
    if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
        return __int_as_float(yf.ds[v]);
    } else {
        return __low2float(*(const half2 *) &yf.ds[v]);
    }
}

static __device__ __forceinline__ float mmq_few_wmma_get_sum(const mmq_few_wmma_y & yf, const int v) {
    return __high2float(*(const half2 *) &yf.ds[v]);
}

// n ints at the even byte offset o of the 4 byte aligned p, with whole 4 byte loads. In the unrolled decoders o is a constant.
template <int n>
static __device__ __forceinline__ void mmq_few_wmma_get_ints_b2(const char * p, const int o, int * dst) {
    const int * w = (const int *) (p + (o & ~3));
    if (o % 4 == 0) {
#pragma unroll
        for (int i = 0; i < n; ++i) {
            dst[i] = w[i];
        }
    } else {
        int lo = w[0];
#pragma unroll
        for (int i = 0; i < n; ++i) {
            const int hi = w[i + 1];
            dst[i] = __builtin_amdgcn_alignbyte(hi, lo, 2);
            lo = hi;
        }
    }
}

static __device__ __forceinline__ void mmq_few_wmma(mmq_few_tile_c & C, const int * a, const int * b) {
    mmq_few_tile_ab A;
    mmq_few_tile_ab B;
#pragma unroll
    for (int l = 0; l < MMQ_FEW_WMMA_NE; ++l) {
        A.x[l] = a[l];
        B.x[l] = b[l];
    }
    mma(C, A, B);
}

// vec_dot: one unit of 256 values of row l%16, x points to its data, y to the src1 fragments of the unit.
// The decoders write sub-block s of the row to b[8], the int32 at index i holds the values [4i, 4i + 4).
// One WMMA uses b + 4*hh + i0, with i0 = (4 - MMQ_FEW_WMMA_NE)*(l/16) the offset of the values of the lane.

template <ggml_type type, bool half>
static __device__ __forceinline__ void mmq_few_wmma_vec_dot_q45_K(const char * x, const int4 * y, float (&sum)[8]) {
    using block_t = std::conditional_t<type == GGML_TYPE_Q4_K, block_q4_K, block_q5_K>;
    const block_t * bx = (const block_t *) __builtin_assume_aligned(x, 16);

    const int4  hdr       = *(const int4 *) bx; // dm and the 12 scale bytes
    const int   scales[3] = {hdr.y, hdr.z, hdr.w};
    const int   sc[2]     = {unpack_scales_q45_K(scales, 0), unpack_scales_q45_K(scales, 1)};
    const int   mn[2]     = {unpack_scales_q45_K(scales, 2), unpack_scales_q45_K(scales, 3)};
    const float2 dm       = __half22float2(bx->dm);

    [[maybe_unused]] int qh[8]; // Q5_K: bit s holds the high bit of sub-block s
    if constexpr (type == GGML_TYPE_Q5_K) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            qh[i] = get_int_b4(bx->qh, i);
        }
    }

    float sum_d[8] = {0.0f};
    float sum_m[8] = {0.0f};
    const int i0 = (4 - MMQ_FEW_WMMA_NE)*(threadIdx.x / 16);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int qs[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            qs[i] = get_int_b4(bx->qs + 32*j, i);
        }
#pragma unroll
        for (int s = 2*j; s < 2*j + 2; ++s) {
            int b[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                b[i] = (qs[i] >> (4*(s % 2))) & 0x0F0F0F0F;
                if constexpr (type == GGML_TYPE_Q5_K) {
                    b[i] |= ((qh[i] >> s) & 0x01010101) << 4;
                }
            }
            const int   ls = (sc[s/4] >> (8*(s % 4))) & 0xFF;
            const float m  = (mn[s/4] >> (8*(s % 4))) & 0xFF;

            const mmq_few_wmma_y yf = mmq_few_wmma_load_y<half>(y, s);
            mmq_few_tile_c C;
            mmq_few_wmma(C, yf.qs[0], b + i0 + 0);
            mmq_few_wmma(C, yf.qs[1], b + i0 + 4);
#pragma unroll
            for (int v = 0; v < mmq_few_wmma_nv<half>(); ++v) {
                sum_d[v] += mmq_few_wmma_get_d<MMQ_Q8_1_DS_LAYOUT_DS4>(yf, v) * float(C.x[v]*ls);
                sum_m[v] += m * mmq_few_wmma_get_sum(yf, v);
            }
        }
    }
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        sum[v] += dm.x*sum_d[v] - dm.y*sum_m[v];
    }
}

// Q6_K has a scale per 16 values, one WMMA per half of a sub-block.
template <bool half>
static __device__ __forceinline__ void mmq_few_wmma_vec_dot_q6_K(const char * x, const int4 * y, float (&sum)[8]) {
    const block_q6_K * bx = (const block_q6_K *) x;
    const float d = __half2float(bx->d);

    float sum_d[8] = {0.0f};
    const int i0 = (4 - MMQ_FEW_WMMA_NE)*(threadIdx.x / 16);
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        int ql[2][8]; // [ql offset 0 or 32]
        int qh[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            ql[0][i] = get_int_b2(bx->ql + 64*n,      i);
            ql[1][i] = get_int_b2(bx->ql + 64*n + 32, i);
            qh[i]    = get_int_b2(bx->qh + 32*n,      i);
        }
        const int sc[2] = {get_int_b2(bx->scales + 8*n, 0), get_int_b2(bx->scales + 8*n, 1)};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int s = 4*n + j;
            int b[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                b[i] = __vsub4(((ql[j % 2][i] >> (4*(j/2))) & 0x0F0F0F0F) | (((qh[i] >> (2*j)) & 0x03030303) << 4), 0x20202020);
            }
            const int sc_lo = (int8_t) (sc[j/2] >> (16*(j % 2) + 0)); // scale of the values [0, 16)
            const int sc_hi = (int8_t) (sc[j/2] >> (16*(j % 2) + 8)); // scale of the values [16, 32)

            const mmq_few_wmma_y yf = mmq_few_wmma_load_y<half>(y, s);
            mmq_few_tile_c C_lo;
            mmq_few_tile_c C_hi;
            mmq_few_wmma(C_lo, yf.qs[0], b + i0 + 0);
            mmq_few_wmma(C_hi, yf.qs[1], b + i0 + 4);
#pragma unroll
            for (int v = 0; v < mmq_few_wmma_nv<half>(); ++v) {
                sum_d[v] += mmq_few_wmma_get_d<MMQ_Q8_1_DS_LAYOUT_D4>(yf, v) * float(C_lo.x[v]*sc_lo + C_hi.x[v]*sc_hi);
            }
        }
    }
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        sum[v] += d*sum_d[v];
    }
}

// IQ4_NL has a block with its own scale per 32 values.
template <bool half>
static __device__ __forceinline__ void mmq_few_wmma_vec_dot_iq4_nl(const char * x, const int4 * y, float (&sum)[8]) {
    const int i0 = (4 - MMQ_FEW_WMMA_NE)*(threadIdx.x / 16);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        // a unit starts 16 byte aligned, the qs of every second block 2 bytes off a 4 byte boundary
        const char * xa = (const char *) __builtin_assume_aligned(x, 16);
        int q4[4];
        mmq_few_wmma_get_ints_b2<4>(xa, int(sizeof(block_iq4_nl))*s + 2, q4);
        int b[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int2 v = get_int_from_table_16(q4[i], kvalues_iq4nl);
            b[i + 0] = v.x;
            b[i + 4] = v.y;
        }
        const float d = __half2float(((const block_iq4_nl *) xa + s)->d);

        const mmq_few_wmma_y yf = mmq_few_wmma_load_y<half>(y, s);
        mmq_few_tile_c C;
        mmq_few_wmma(C, yf.qs[0], b + i0 + 0);
        mmq_few_wmma(C, yf.qs[1], b + i0 + 4);
#pragma unroll
        for (int v = 0; v < mmq_few_wmma_nv<half>(); ++v) {
            sum[v] += d*mmq_few_wmma_get_d<MMQ_Q8_1_DS_LAYOUT_D4>(yf, v) * float(C.x[v]);
        }
    }
}

template <ggml_type type, bool half>
static __device__ __forceinline__ void mmq_few_wmma_vec_dot(const char * x, const int4 * y, float (&sum)[8]) {
    if constexpr (type == GGML_TYPE_IQ4_NL) {
        mmq_few_wmma_vec_dot_iq4_nl<half>(x, y, sum);
    } else if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        mmq_few_wmma_vec_dot_q45_K<type, half>(x, y, sum);
    } else if constexpr (type == GGML_TYPE_Q6_K) {
        mmq_few_wmma_vec_dot_q6_K<half>(x, y, sum);
    } else {
        static_assert(type == GGML_TYPE_COUNT, "unsupported type");
    }
}

#endif // defined(AMD_WMMA_AVAILABLE)

// The warps split K in units of 256 values, a block has 16 src0 rows. half: at most 8 src1 columns.
template <ggml_type type, bool half>
__launch_bounds__(MMQ_FEW_NWARPS*WARP_SIZE, 1)
static __global__ void mul_mat_q_few_wmma(
        const char * x, const int4 * y_ptr, float * dst,
        const int nunits, const int nrows_x, const int ncols_dst, const int64_t stride_row_x, const int stride_col_dst,
        const int channel_ratio, const int64_t stride_channel_x, const int stride_channel_dst,
        const int sample_ratio, const int64_t stride_sample_x, const int stride_sample_dst) {
#if defined(AMD_WMMA_AVAILABLE)
    constexpr int nwarps    = MMQ_FEW_NWARPS;
    constexpr int warp_size = WARP_SIZE;
    constexpr int unit_size = mmq_few_unit_size(type);
    static_assert(mmq_few_wmma_supported(type), "unsupported type");

    extern __shared__ float buf_sum_mmq_few_wmma[];

    const int row0        = blockIdx.x*MMQ_FEW_NROWS;
    const int channel_dst = blockIdx.y;
    const int sample_dst  = blockIdx.z;
    const int nchannels   = gridDim.y;

    x   += int64_t(sample_dst/sample_ratio)*stride_sample_x + int64_t(channel_dst/channel_ratio)*stride_channel_x;
    dst += int64_t(sample_dst)*stride_sample_dst + int64_t(channel_dst)*stride_channel_dst;
    const int4 * GGML_CUDA_RESTRICT y = y_ptr + (int64_t(sample_dst)*nchannels + channel_dst)*nunits*MMQ_FEW_WMMA_Q8_1_INT4;

    const char * xr = x + int64_t(min(row0 + int(threadIdx.x) % 16, nrows_x - 1))*stride_row_x;

    float sum[8] = {0.0f};
    for (int iu = threadIdx.y; iu < nunits; iu += nwarps) {
        mmq_few_wmma_vec_dot<type, half>(xr + int64_t(iu)*unit_size, y + int64_t(iu)*MMQ_FEW_WMMA_Q8_1_INT4, sum);
    }

    // reduce the sums over the warps
    float * buf_sum = buf_sum_mmq_few_wmma;
    if (threadIdx.y > 0) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            buf_sum[((threadIdx.y - 1)*8 + v)*warp_size + threadIdx.x] = sum[v];
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }
#pragma unroll
    for (int w = 0; w < nwarps - 1; ++w) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            sum[v] += buf_sum[(w*8 + v)*warp_size + threadIdx.x];
        }
    }

    const int i = row0 + mmq_few_tile_c::get_j(0);
#pragma unroll
    for (int v = 0; v < mmq_few_wmma_nv<half>(); ++v) {
        const int j = mmq_few_tile_c::get_i(v);
        if (i < nrows_x && j < ncols_dst) {
            dst[int64_t(j)*stride_col_dst + i] = sum[v];
        }
    }
#else
    GGML_UNUSED_VARS(x, y_ptr, dst, nunits, nrows_x, ncols_dst, stride_row_x, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_dst);
    NO_DEVICE_CODE;
#endif // defined(AMD_WMMA_AVAILABLE)
}

// ggml_is_constant (static in ggml.c) on the tensor that a view points to
static bool mmq_few_is_constant(const ggml_tensor * src0) {
    const ggml_tensor * x_root = src0->view_src ? src0->view_src : src0;
    return x_root->buffer && ggml_backend_buffer_get_usage(x_root->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        !(x_root->flags & GGML_TENSOR_FLAG_PARAM);
}

// MUL_MAT_ID: grid y is the pairs, the kernel takes the expert from the pair and does not use the channel and sample ratios.
static bool mmq_few_single_stage_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_CUDA_MMQ_FEW_SINGLE_STAGE");
        return value == nullptr || (value[0] == '1' && value[1] == '\0');
    }();
    return enabled;
}

// Split-K few-row Q4_K mat-mul for small-M dense projections (e.g. GQA K/V).
// Each single-warp CTA reads one tile of 16 rows x units_per_split units via cp.async,
// eliminating under-utilization when gridDim.x << nsm.
static bool mmq_few_split_k_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_CUDA_MMQ_FEW_SPLIT_K");
        return value == nullptr || (value[0] == '1' && value[1] == '\0');
    }();
    return enabled;
}

template <ggml_type type, int ncg, int units_per_split>
__launch_bounds__(WARP_SIZE, 8)
static __global__ void mul_mat_q_few_split_k(
        const char * __restrict__ x, const int4 * __restrict__ y_ptr, float * __restrict__ tmp,
        const int nunits, const int nrows_x, const int ncols_dst, const int64_t stride_row_x) {
#if defined(CP_ASYNC_AVAILABLE)
    constexpr int unit_size = mmq_few_unit_size(type);
    constexpr int nrows     = MMQ_FEW_NROWS;
    constexpr int nchunks   = unit_size / 16;
    static_assert(unit_size % 16 == 0, "split-K requires 16-byte aligned weight units");
    static_assert(ncg == 2, "split-K currently targets ncg == 2");

    __shared__ __align__(16) char s_x[units_per_split * nrows * unit_size];

    const int row0 = blockIdx.x * nrows;
    const int iu0  = blockIdx.y * units_per_split;

    const unsigned int dst_smem = ggml_cuda_cvta_generic_to_shared(s_x);
    constexpr int ncopies = nrows * nchunks;
#pragma unroll
    for (int u = 0; u < units_per_split; ++u) {
        const unsigned int stage_smem = dst_smem + u * nrows * unit_size;
        const int iu = iu0 + u;
#pragma unroll
        for (int c0 = 0; c0 < ncopies; c0 += WARP_SIZE) {
            const int c  = c0 + threadIdx.x;
            if (ncopies % WARP_SIZE == 0 || c < ncopies) {
                const int i  = c / nchunks;
                const int ic = c % nchunks;
                const char * src = x + int64_t(min(row0 + i, nrows_x - 1)) * stride_row_x + int64_t(iu) * unit_size + 16 * ic;
                cp_async_cg_16<0>(stage_smem + i * unit_size + 16 * ic, src);
            }
        }
    }
    cp_async_commit_group();

    mmq_few_y_frag yf[units_per_split][ncg];
#pragma unroll
    for (int u = 0; u < units_per_split; ++u) {
        const int4 * y = y_ptr + int64_t(iu0 + u) * ncg * MMQ_FEW_Q8_1_INT4;
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            mmq_few_load_y(yf[u][c], y + c * MMQ_FEW_Q8_1_INT4);
        }
    }

    cp_async_wait_all();
    ggml_cuda_syncwarp();

    float sum[ncg][4] = {{0.0f}};
#pragma unroll
    for (int u = 0; u < units_per_split; ++u) {
        const char * base = s_x + u * nrows * unit_size;
        const char * const xr[2] = {
            base + (threadIdx.x / 4 + 0) * unit_size,
            base + (threadIdx.x / 4 + 8) * unit_size,
        };
        mmq_few_vec_dot<type, ncg>(xr, yf[u], sum);
    }

    float * out = tmp + int64_t(blockIdx.y) * ncols_dst * nrows_x;
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int i = row0 + tile<16, 8, int>::get_i(l);
            const int j = c * MMQ_FEW_NCOLS + tile<16, 8, int>::get_j(l);
            if (i < nrows_x && j < ncols_dst) {
                out[int64_t(j) * nrows_x + i] = sum[c][l];
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, y_ptr, tmp, nunits, nrows_x, ncols_dst, stride_row_x);
    NO_DEVICE_CODE;
#endif
}

static __global__ void mul_mat_q_few_split_k_reduce(
        const float * __restrict__ tmp, float * __restrict__ dst,
        const int nsplits, const int nrows_x, const int ncols_dst, const int stride_col_dst) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = nrows_x * ncols_dst;
    if (idx >= total) {
        return;
    }
    const int i = idx % nrows_x;
    const int j = idx / nrows_x;
    const int64_t plane = int64_t(nrows_x) * ncols_dst;
    float acc = 0.0f;
#pragma unroll 4
    for (int s = 0; s < nsplits; ++s) {
        acc += tmp[int64_t(s) * plane + idx];
    }
    dst[int64_t(j) * stride_col_dst + i] = acc;
}

// Q4_K mat-mul with 32-row tiles for matrices with more tiles than mul_mat_q_few can run at once (2 CUDA blocks per SM), its last wave leaves SMs idle.
// Block b takes the units of 256 values [b*n/nblocks, (b + 1)*n/nblocks) of the tiles in row order. It writes the tiles that it completes to dst,
// its last incomplete tile goes to tmp and mul_mat_q_few_even_fixup adds it. With one block per tile there is nothing to add.
static constexpr int MMQ_FEW_EVEN_NROWS   = 2*MMQ_FEW_NROWS;
static constexpr int MMQ_FEW_EVEN_NSTAGES = 2;

static constexpr __host__ __device__ int mmq_few_even_begin(const int nunits_total, const int nblocks, const int b) {
    return int(int64_t(nunits_total)*b/nblocks);
}

// the block that has unit iu
static constexpr __host__ __device__ int mmq_few_even_block(const int nunits_total, const int nblocks, const int iu) {
    return int((int64_t(iu + 1)*nblocks - 1)/nunits_total);
}

// Matrices with the same row length and src1 can share a launch, a launch has a fixed cost of about 10 us on RTX 3090. Their tiles follow each other.
struct mmq_few_mat {
    const char * x;
    float      * dst;
    int64_t      stride_row_x;
    int          stride_col_dst;
    int          nrows_x;
    int          tile0; // the first tile
};

struct mmq_few_mats {
    mmq_few_mat m[MMQ_FEW_MAX_MATS];
};

// the matrix that has the tile
template <int nmats>
static __device__ __forceinline__ mmq_few_mat mmq_few_get_mat(const mmq_few_mats & mats, const int tile) {
    mmq_few_mat ret = mats.m[0];
#pragma unroll
    for (int i = 1; i < nmats; ++i) {
        if (tile >= mats.m[i].tile0) {
            ret = mats.m[i];
        }
    }
    return ret;
}

// nmats: 1 or MMQ_FEW_MAX_MATS, unused matrices have tile0 = INT32_MAX
template <ggml_type type, int ncg, int nwarps, int nmats, bool whole = false, bool pack = false>
__launch_bounds__(nwarps*WARP_SIZE, 1)
static __global__ void mul_mat_q_few_even(
        const mmq_few_mats mats, const int4 * __restrict__ y, float * __restrict__ tmp,
        const int nunits, const int ncols_dst, const int ntiles, nv_bfloat16 * wire = nullptr) {
#if defined(CP_ASYNC_AVAILABLE)
    constexpr int unit_size    = mmq_few_unit_size(type);
    constexpr int nmt          = MMQ_FEW_EVEN_NROWS/MMQ_FEW_NROWS;
    constexpr int nrows        = MMQ_FEW_EVEN_NROWS;
    constexpr int nchunks      = unit_size/16;
    constexpr int nbytes_stage = nrows*unit_size;
    constexpr int nsum         = nmt*ncg*4;
    static_assert(unit_size % 16 == 0 && MMQ_FEW_EVEN_NSTAGES == 2, "unsupported config");

    extern __shared__ char data_mmq_few[];
    char * ring = data_mmq_few + threadIdx.y*MMQ_FEW_EVEN_NSTAGES*nbytes_stage;

    const int iu_begin = whole ? 0 : mmq_few_even_begin(ntiles*nunits, gridDim.x, blockIdx.x);
    const int iu_end   = whole ? nunits : mmq_few_even_begin(ntiles*nunits, gridDim.x, blockIdx.x + 1);

    // Whole blocks use tile-local unit indices. Split blocks can cross matrix boundaries.
    auto load_stage = [&](const int stage, const int iu) {
        const unsigned int dst_stage = ggml_cuda_cvta_generic_to_shared(ring + stage*nbytes_stage);
        const int tile_idx = whole ? int(blockIdx.x) : iu / nunits;
        const mmq_few_mat mat = mmq_few_get_mat<nmats>(mats, tile_idx);
        const int    row0 = (tile_idx - mat.tile0)*nrows;
        const char * xs   = mat.x + int64_t(whole ? iu : iu % nunits)*unit_size;
#pragma unroll
        for (int c0 = 0; c0 < nrows*nchunks; c0 += WARP_SIZE) {
            const int i  = (c0 + threadIdx.x) / nchunks;
            const int ic = (c0 + threadIdx.x) % nchunks;
            const int row = whole ? row0 + i : min(row0 + i, mat.nrows_x - 1);
            cp_async_cg_16<whole ? 64 : 0>(dst_stage + i*unit_size + 16*ic, xs + int64_t(row)*mat.stride_row_x + 16*ic);
        }
    };

    mmq_few_y_frag yf[ncg];
    auto load_y = [&](const int iu) {
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            mmq_few_load_y(yf[c], y + (int64_t(whole ? iu : iu % nunits)*ncg + c)*MMQ_FEW_Q8_1_INT4);
        }
    };

    int iu    = iu_begin + threadIdx.y;
    int stage = 0;
    if (iu < iu_end) {
        load_stage(stage, iu);
    }
    cp_async_commit_group();
    if (iu < iu_end) {
        load_y(iu);
    }

    for (int it = iu_begin / nunits; it*nunits < iu_end; ++it) {
        const int  iu_tile  = whole ? nunits : min((it + 1)*nunits, iu_end);
        const bool complete = whole || iu_tile == (it + 1)*nunits;

        float sum[nmt][ncg][4] = {{{0.0f}}};
        for (; iu < iu_tile; iu += nwarps) {
            const bool has_next = iu + nwarps < iu_end;
            if (has_next) {
                load_stage(1 - stage, iu + nwarps);
            }
            cp_async_commit_group();
            cp_async_wait_group<1>();
            ggml_cuda_syncwarp();

#pragma unroll
            for (int m = 0; m < nmt; ++m) {
                const char * xs = ring + stage*nbytes_stage + (MMQ_FEW_NROWS*m + threadIdx.x/4)*unit_size;
                const char * const xr[2] = {xs, xs + 8*unit_size};
                mmq_few_vec_dot<type, ncg>(xr, yf, sum[m]);
            }
            if (has_next) {
                load_y(iu + nwarps);
            }
            ggml_cuda_syncwarp(); // the stage is overwritten in the next iteration
            stage = 1 - stage;
        }

        // The ring still has copies in flight, so the reduction over the warps has its own shared memory.
        float * sum_flat = &sum[0][0][0];
        float * buf_sum  = (float *) (data_mmq_few + nwarps*MMQ_FEW_EVEN_NSTAGES*nbytes_stage);
        if constexpr (!whole) {
            __syncthreads();
        }
        if (threadIdx.y > 0) {
#pragma unroll
            for (int i = 0; i < nsum; ++i) {
                buf_sum[((threadIdx.y - 1)*nsum + i)*WARP_SIZE + threadIdx.x] = sum_flat[i];
            }
        }
        __syncthreads();
        if (threadIdx.y > 0) {
            continue;
        }
#pragma unroll
        for (int i = 0; i < (nwarps - 1)*nsum; ++i) {
            sum_flat[i % nsum] += buf_sum[i*WARP_SIZE + threadIdx.x];
        }

        const int tile_idx = whole ? int(blockIdx.x) : it;
        const mmq_few_mat mat = mmq_few_get_mat<nmats>(mats, tile_idx);
        const int row0 = (tile_idx - mat.tile0)*nrows;
#pragma unroll
        for (int l = 0; l < nsum; ++l) {
            const int i = l/(4*ncg)*MMQ_FEW_NROWS + tile<16, 8, int>::get_i(l % 4);
            const int j = l/4%ncg*MMQ_FEW_NCOLS   + tile<16, 8, int>::get_j(l % 4);
            if (!complete) {
                tmp[(int64_t(blockIdx.x)*ncg*MMQ_FEW_NCOLS + j)*nrows + i] = sum_flat[l];
            } else if (row0 + i < mat.nrows_x && j < ncols_dst) {
                const int64_t off = int64_t(j)*mat.stride_col_dst + row0 + i;
                mat.dst[off] = sum_flat[l];
                if constexpr (pack) {
                    wire[off] = ggml_cuda_cast<nv_bfloat16>(sum_flat[l]);
                }
            }
        }
    }
    cp_async_wait_all();
#else
    GGML_UNUSED_VARS(mats, y, tmp, nunits, ncols_dst, ntiles);
    NO_DEVICE_CODE;
#endif // defined(CP_ASYNC_AVAILABLE)
}

// One CUDA block per tile, adds the sums of the blocks before the one that completes the tile.
template <int nmats, bool pack = false>
static __global__ void mul_mat_q_few_even_fixup(
        const mmq_few_mats mats, const float * __restrict__ tmp, const int nblocks, const int nunits, const int ncols_dst, const int ncols_tmp, nv_bfloat16 * wire = nullptr) {
    constexpr int nrows = MMQ_FEW_EVEN_NROWS;
    const int nunits_total = gridDim.x*nunits;
    const int b0 = mmq_few_even_block(nunits_total, nblocks, blockIdx.x*nunits);
    const int b1 = mmq_few_even_block(nunits_total, nblocks, (blockIdx.x + 1)*nunits - 1);
    if (!pack && b0 == b1) {
        return;
    }
    const mmq_few_mat mat = mmq_few_get_mat<nmats>(mats, blockIdx.x);
    for (int idx = threadIdx.x; idx < nrows*ncols_dst; idx += blockDim.x) {
        const int i = (blockIdx.x - mat.tile0)*nrows + idx % nrows;
        if (i < mat.nrows_x) {
            float sum = 0.0f;
            for (int b = b0; b < b1; ++b) {
                sum += tmp[int64_t(b)*ncols_tmp*nrows + idx];
            }
            const int64_t off = int64_t(idx / nrows)*mat.stride_col_dst + i;
            float value = mat.dst[off];
            if (b0 != b1) {
                value += sum;
                mat.dst[off] = value;
            }
            if constexpr (pack) {
                wire[off] = ggml_cuda_cast<nv_bfloat16>(value);
            }
        }
    }
}

static int64_t mmq_few_even_ntiles(ggml_tensor * const * mms, const int nmms) {
    int64_t ntiles = 0;
    for (int i = 0; i < nmms; ++i) {
        ntiles += (mms[i]->ne[0] + MMQ_FEW_EVEN_NROWS - 1)/MMQ_FEW_EVEN_NROWS;
    }
    return ntiles;
}

// mms: MUL_MAT nodes with the same src1 and row length
template <ggml_type type, int ncg, int nwarps, int nmats>
static void launch_mul_mat_q_few_even(ggml_backend_cuda_context & ctx, ggml_tensor * const * mms, const int nmms, const int4 * src1_q,
        const int nblocks, cudaStream_t stream) {
    GGML_ASSERT(nmms <= nmats);
    const int nunits = mms[0]->src[0]->ne[0]/QK_K;
    const int ncols  = mms[0]->ne[1];
    mmq_few_mats mats = {};
    for (int i = 0; i < MMQ_FEW_MAX_MATS; ++i) {
        if (i >= nmms) {
            mats.m[i].tile0 = INT32_MAX;
            continue;
        }
        const ggml_tensor * src0 = mms[i]->src[0];
        mats.m[i] = {(const char *) src0->data, (float *) mms[i]->data, (int64_t) src0->nb[1], int(mms[i]->nb[1]/sizeof(float)), (int) src0->ne[1],
            (int) mmq_few_even_ntiles(mms, i)};
    }
    const int  ntiles = mmq_few_even_ntiles(mms, nmms);
    const bool fixup  = nblocks != ntiles;

    ggml_cuda_pool_alloc<float> tmp(ctx.pool());
    if (fixup) {
        tmp.alloc(int64_t(nblocks)*ncg*MMQ_FEW_NCOLS*MMQ_FEW_EVEN_NROWS);
    }

    constexpr int nbytes_shared = nwarps*MMQ_FEW_EVEN_NSTAGES*MMQ_FEW_EVEN_NROWS*mmq_few_unit_size(type) +
        (nwarps - 1)*ncg*MMQ_FEW_NCOLS*MMQ_FEW_EVEN_NROWS*int(sizeof(float));
    if constexpr (nmats > 1) {
        static const bool enabled = [] {
            const char * env = std::getenv("GGML_CUDA_MMQ_FEW_WHOLE");
            return !env || std::atoi(env) != 0;
        }();
        // The unclamped loads require every matrix in the group to end on a tile boundary.
        bool whole = enabled && !fixup;
        for (int i = 0; i < nmms && whole; ++i) {
            whole = mats.m[i].nrows_x % MMQ_FEW_EVEN_NROWS == 0;
        }
        if (whole) {
            CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q_few_even<type, ncg, nwarps, nmats, true>), nbytes_shared);
            mul_mat_q_few_even<type, ncg, nwarps, nmats, true><<<nblocks, dim3(WARP_SIZE, nwarps, 1), nbytes_shared, stream>>>(
                mats, src1_q, nullptr, nunits, ncols, ntiles);
            return;
        }
    }
    nv_bfloat16 * wire = nullptr;
    if constexpr (nmats == 1) {
        auto * pack = ggml_cuda_ar_pack::active;
        if (pack && pack->slot && pack->target == mms[0] && pack->stream == stream) {
            wire = static_cast<nv_bfloat16 *>(pack->slot);
            pack->written = true;
            if (!fixup) {
                CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q_few_even<type, ncg, nwarps, nmats, false, true>), nbytes_shared);
                mul_mat_q_few_even<type, ncg, nwarps, nmats, false, true><<<nblocks, dim3(WARP_SIZE, nwarps, 1), nbytes_shared, stream>>>(
                    mats, src1_q, nullptr, nunits, ncols, ntiles, wire);
                return;
            }
        }
    }
    CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q_few_even<type, ncg, nwarps, nmats>), nbytes_shared);
    mul_mat_q_few_even<type, ncg, nwarps, nmats><<<nblocks, dim3(WARP_SIZE, nwarps, 1), nbytes_shared, stream>>>(
        mats, src1_q, tmp.get(), nunits, ncols, ntiles);
    if (wire) {
        mul_mat_q_few_even_fixup<nmats, true><<<ntiles, 256, 0, stream>>>(mats, tmp.get(), nblocks, nunits, ncols, ncg*MMQ_FEW_NCOLS, wire);
    } else if (fixup) {
        mul_mat_q_few_even_fixup<nmats><<<ntiles, 256, 0, stream>>>(mats, tmp.get(), nblocks, nunits, ncols, ncg*MMQ_FEW_NCOLS);
    }
}

static bool mmq_few_even_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_CUDA_MMQ_FEW_EVEN");
        return value == nullptr || (value[0] == '1' && value[1] == '\0');
    }();
    return enabled;
}

// Tuned on RTX 3090 with Q4_K, K = 2048 to 16384 and up to 101024 rows. Returns false if mul_mat_q_few is better, never for more than one matrix.
template <int nmats>
static bool launch_mul_mat_q_few_even_q4_K(ggml_backend_cuda_context & ctx, ggml_tensor * const * mms, const int nmms, const int4 * src1_q,
        cudaStream_t stream) {
    const auto & device = ggml_cuda_info().devices[ctx.device];
    const int64_t nunits       = mms[0]->src[0]->ne[0]/QK_K;
    const int64_t ntiles       = mmq_few_even_ntiles(mms, nmms);
    const int64_t nunits_total = ntiles*nunits;
    const int     nblocks      = 2*device.nsm; // with 4 warps
    if (nmms == 1 && (device.cc != GGML_CUDA_CC_AMPERE_GA10X || ntiles <= nblocks || nunits_total > INT32_MAX || !mmq_few_even_enabled())) {
        return false;
    }
    if (ntiles <= nblocks) {
        // Whole tiles need no fixup, an even split is better if they leave most of the GPU idle.
        const bool split = ntiles < 3*device.nsm/4 && nunits_total >= nblocks;
        launch_mul_mat_q_few_even<GGML_TYPE_Q4_K, 2, 4, nmats>(ctx, mms, nmms, src1_q, split ? nblocks : ntiles, stream);
        return true;
    }
    // Whole tiles in small blocks (4 per SM), an even split is better if they leave much of the last wave empty.
    const int64_t nwave = 4*device.nsm;
    const int64_t nidle = (nwave - 1 - (ntiles - 1) % nwave)*nunits;
    if (nidle <= std::max<int64_t>(2000, nunits_total/20)) {
        launch_mul_mat_q_few_even<GGML_TYPE_Q4_K, 2, 2, nmats>(ctx, mms, nmms, src1_q, ntiles, stream);
    } else {
        launch_mul_mat_q_few_even<GGML_TYPE_Q4_K, 2, 4, nmats>(ctx, mms, nmms, src1_q, nblocks, stream);
    }
    return true;
}

template <ggml_type type, int ncg, int nmt, bool has_ids = false, bool fp4 = false, bool single_unit = false, bool has_gate = false,
          bool single_stage = false>
static void launch_mul_mat_q_few(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const int4 * src1_q, const float * y_scale, const float * x_scale, cudaStream_t stream, const int * pairs = nullptr, const int npairs_max = 0,
        const ggml_cuda_mm_fusion_args_host * fusion = nullptr) {
    GGML_TENSOR_BINARY_OP_LOCALS;

    const int nunits = ne00 / QK_K;
    constexpr int nunits_stage = single_unit ? 1 : mmq_few_nunits_stage(type, ncg, nmt, fp4);
    GGML_ASSERT(nunits % nunits_stage == 0);

    const auto & device = ggml_cuda_info().devices[ggml_cuda_get_device()];
    const bool ksplit = mmq_few_ksplit(has_ids, nunits);
    if constexpr (!single_stage && ncg == 1 && nmt == 1 &&
                  (type == GGML_TYPE_Q8_0 || (has_ids && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K)))) {
        // Each warp loads at most one stage, so it does not need a ring.
        if (device.cc == GGML_CUDA_CC_AMPERE_GA10X && nunits <= nunits_stage*(ksplit ? MMQ_FEW_NWARPS : 1) &&
                mmq_few_single_stage_enabled()) {
            launch_mul_mat_q_few<type, ncg, nmt, has_ids, fp4, single_unit, has_gate, true>(
                src0, src1, dst, src1_q, y_scale, x_scale, stream, pairs, npairs_max, fusion);
            return;
        }
    }

    constexpr int nstages   = single_stage ? 1 : mmq_few_nstages(type);
    const int warp_size     = device.warp_size;
    const int nbytes_shared = mmq_few_nbytes_shared(type, nmt, nunits_stage, nstages);
    CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q_few<type, ncg, nmt, has_ids, fp4, single_unit, has_gate, single_stage>), nbytes_shared);

    const bool x_is_constant = mmq_few_is_constant(src0) && (!has_gate || mmq_few_is_constant(fusion->gate));

    const int  nrows_blk = (ksplit ? 1 : MMQ_FEW_NWARPS)*nmt*MMQ_FEW_NROWS;
    const dim3 block_nums(((has_gate ? 2*ne01 : ne01) + nrows_blk - 1) / nrows_blk, has_ids ? npairs_max : ne12, ne13);
    const dim3 block_dims(warp_size, MMQ_FEW_NWARPS, 1);
    const ggml_cuda_kernel_launch_params params(block_nums, block_dims, nbytes_shared, stream);
    const size_t ts_dst = ggml_type_size(dst->type);
    ggml_cuda_kernel_launch(mul_mat_q_few<type, ncg, nmt, has_ids, fp4, single_unit, has_gate, single_stage>, params,
        (const char *) src0->data, src1_q, y_scale, x_scale, dst->data,
        nunits, (int) ne01, (int) ne1, (int64_t) nb01, (int) (nb1/ts_dst),
        (int) (ne12/ne02), (int64_t) nb02, (int) (nb2/ts_dst),
        (int) (ne13/ne03), (int64_t) nb03, (int) (nb3/ts_dst), x_is_constant, pairs,
        dst->type,
        has_gate ? static_cast<const char *>(fusion->gate->data) : nullptr,
        has_gate ? fusion->glu_op : GGML_GLU_OP_SWIGLU, has_gate ? fusion->glu_limit : 0.0f);
}

static int mmq_few_ncg(const int64_t ncols) {
    return (ncols + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS;
}

// With 2 column groups, 32-row tiles halve the src1 loads per src0 byte. With 3 column groups they spill registers.
// With 4-bit src1 (fp4) there are few src1 loads per unit and the 32-row tiles are slower.
static int mmq_few_nmt(const ggml_type type, const int ncg, const int64_t nrows_x, const bool fp4) {
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    return mmq_few_tall_supported(type) && !fp4 && ncg == 2 && nrows_x >= int64_t(nsm)*2*MMQ_FEW_NROWS ? 2 : 1;
}

template <ggml_type type, bool fp4>
static void launch_mul_mat_q_few_tall(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const int4 * src1_q, const float * y_scale, const float * x_scale, cudaStream_t stream) {
    if constexpr (mmq_few_tall_supported(type) && !fp4) {
        if (mmq_few_nmt(type, 2, src0->ne[1], fp4) == 2) {
            launch_mul_mat_q_few<type, 2, 2, false, fp4>(src0, src1, dst, src1_q, y_scale, x_scale, stream);
            return;
        }
    }
    launch_mul_mat_q_few<type, 2, 1, false, fp4>(src0, src1, dst, src1_q, y_scale, x_scale, stream);
}

template <ggml_type type, bool fp4 = false>
static void launch_mul_mat_q_few_switch_ncg(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const int4 * src1_q, const float * y_scale, const float * x_scale, const int * pairs, const int npairs_max, const int ncg, cudaStream_t stream) {
    if (pairs) {
        if constexpr (mmq_few_id_supported(type)) {
            if constexpr (type == GGML_TYPE_Q5_K) {
                if (src0->ne[0] == QK_K) {
                    launch_mul_mat_q_few<type, 1, 1, true, false, true>(src0, src1, dst, src1_q, y_scale, x_scale, stream, pairs, npairs_max);
                    return;
                }
            }
            launch_mul_mat_q_few<type, 1, 1, true>(src0, src1, dst, src1_q, y_scale, x_scale, stream, pairs, npairs_max);
        } else {
            GGML_ABORT("fatal error"); // see ggml_cuda_mmq_few_min_ncols
        }
        return;
    }
    switch (ncg) {
        case 1:
            if constexpr (type == GGML_TYPE_Q8_0 && !fp4) {
                if (src0->ne[0] < 8*QK_K) {
                    launch_mul_mat_q_few<type, 1, 1, false, fp4, true>(src0, src1, dst, src1_q, y_scale, x_scale, stream);
                    break;
                }
            }
            launch_mul_mat_q_few<type, 1, 1, false, fp4>(src0, src1, dst, src1_q, y_scale, x_scale, stream);
            break;
        case 2:
            launch_mul_mat_q_few_tall<type, fp4>(src0, src1, dst, src1_q, y_scale, x_scale, stream);
            break;
        case 3:
            launch_mul_mat_q_few<type, 3, 1, false, fp4>(src0, src1, dst, src1_q, y_scale, x_scale, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

template <ggml_type type, bool half>
static void launch_mul_mat_q_few_wmma(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const int4 * src1_q, cudaStream_t stream) {
    GGML_TENSOR_BINARY_OP_LOCALS;

    const int nunits = ne00 / QK_K;

    const dim3 block_nums((ne01 + MMQ_FEW_NROWS - 1) / MMQ_FEW_NROWS, ne12, ne13);
    const dim3 block_dims(WARP_SIZE, MMQ_FEW_NWARPS, 1);
    const ggml_cuda_kernel_launch_params params(block_nums, block_dims, MMQ_FEW_WMMA_NBYTES_SHARED, stream);
    ggml_cuda_kernel_launch(mul_mat_q_few_wmma<type, half>, params,
        (const char *) src0->data, src1_q, (float *) dst->data,
        nunits, (int) ne01, (int) ne1, (int64_t) nb01, (int) (nb1/sizeof(float)),
        (int) (ne12/ne02), (int64_t) nb02, (int) (nb2/sizeof(float)),
        (int) (ne13/ne03), (int64_t) nb03, (int) (nb3/sizeof(float)));
}

template <ggml_type type>
static void launch_mul_mat_q_few_wmma_switch_ncols(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const int4 * src1_q, cudaStream_t stream) {
    if (src1->ne[1] <= MMQ_FEW_WMMA_NCOLS/2) {
        launch_mul_mat_q_few_wmma<type, true>(src0, src1, dst, src1_q, stream);
    } else {
        launch_mul_mat_q_few_wmma<type, false>(src0, src1, dst, src1_q, stream);
    }
}

// Min. and max. number of src1 columns for RDNA3 and RDNA4, 0 if the type is not supported.
// Below the min. MMVQ is faster, above the max. MMQ. Q8_0 would need more than 16 columns to beat MMQ.
static int2 mmq_few_wmma_ncols_range(const ggml_type type, const int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) { // tuned on the Radeon RX 9070 XT (gfx1201)
        switch (type) {
            case GGML_TYPE_Q4_K:   return make_int2(3, 16);
            case GGML_TYPE_Q5_K:   return make_int2(3, 16);
            case GGML_TYPE_Q6_K:   return make_int2(5, 16);
            case GGML_TYPE_IQ4_NL: return make_int2(6, 16);
            default:               return make_int2(0,  0);
        }
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) { // tuned on the Radeon RX 7900 XTX (gfx1100)
        switch (type) {
            case GGML_TYPE_Q4_K:   return make_int2(2, 16);
            case GGML_TYPE_Q5_K:   return make_int2(2, 16);
            case GGML_TYPE_Q6_K:   return make_int2(5, 16);
            case GGML_TYPE_IQ4_NL: return make_int2(5, 16);
            default:               return make_int2(0,  0);
        }
    }
    switch (type) { // tuned on the Radeon 8060S (gfx1151)
        case GGML_TYPE_Q4_K:   return make_int2(3, 16);
        case GGML_TYPE_Q5_K:   return make_int2(3,  8);
        case GGML_TYPE_Q6_K:   return make_int2(6, 16);
        case GGML_TYPE_IQ4_NL: return make_int2(7, 16);
        default:               return make_int2(0,  0);
    }
}

static bool mmq_few_use_wmma(const int cc) {
    return GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc);
}

static void ggml_cuda_mul_mat_q_few_wmma(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS;

    GGML_ASSERT(ne11 <= MMQ_FEW_WMMA_NCOLS);
    GGML_ASSERT(dst->type == GGML_TYPE_F32); // the kernel writes F32 values, supports_op allows no BF16 result on AMD GPUs

    cudaStream_t stream = ctx.stream();

    const int nunits = ne00 / QK_K;

    ggml_cuda_pool_alloc<int4> src1_q(ctx.pool(), int64_t(ne12)*ne13*nunits*MMQ_FEW_WMMA_Q8_1_INT4);
    quantize_mmq_few_wmma_q8_1_cuda(src1->data, src1->type, src1_q.get(), mmq_few_ds_layout(src0->type), ne10, nb11/nb10, nb12/nb10, nb13/nb10,
        ne11, ne12, ne13, stream);

    switch (src0->type) {
        case GGML_TYPE_Q4_K:
            launch_mul_mat_q_few_wmma_switch_ncols<GGML_TYPE_Q4_K>(src0, src1, dst, src1_q.get(), stream);
            break;
        case GGML_TYPE_Q5_K:
            launch_mul_mat_q_few_wmma_switch_ncols<GGML_TYPE_Q5_K>(src0, src1, dst, src1_q.get(), stream);
            break;
        case GGML_TYPE_Q6_K:
            launch_mul_mat_q_few_wmma_switch_ncols<GGML_TYPE_Q6_K>(src0, src1, dst, src1_q.get(), stream);
            break;
        case GGML_TYPE_IQ4_NL:
            launch_mul_mat_q_few_wmma_switch_ncols<GGML_TYPE_IQ4_NL>(src0, src1, dst, src1_q.get(), stream);
            break;
        default:
            GGML_ABORT("unsupported type for few-row MMQ with WMMA");
    }
}

// NVFP4: whether src1 is 4-bit (the native FP4 MMA) or 8-bit.
// 8-bit unless 4-bit is requested (GGML_CUDA_MMQ_PREC=q4 or by the graph): few-row batches are decode batches (one or more sequences,
// draft tokens), whose precision should not depend on how many tokens are in the batch. 4-bit src1 changes the results much more.
static bool mmq_few_use_fp4(const ggml_type type, const ggml_prec prec_requested, const int cc) {
    if (type != GGML_TYPE_NVFP4) {
        return false;
    }
    return ggml_cuda_mmq_get_prec_src1(type, prec_requested == GGML_PREC_UNDEFINED ? GGML_PREC_Q8 : prec_requested, cc) == GGML_PREC_Q4;
}

void ggml_cuda_hc_norm_mm(ggml_backend_cuda_context & ctx, const ggml_tensor * mul, ggml_tensor * mm, bool post) {
    ggml_cuda_pool_alloc<int4> packed(ctx.pool(), (8192/QK_K)*MMQ_FEW_Q8_1_INT4);
    ggml_cuda_hc_norm_pack(mul, packed.get(), ctx.stream(), post);
    launch_mul_mat_q_few<GGML_TYPE_Q8_0, 1, 1>(mm->src[0], mm->src[1], mm, packed.get(), nullptr, nullptr, ctx.stream());
}

static void ggml_cuda_mul_mat_q_few_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion, bool preserve,
        ggml_tensor * const * mms = nullptr, const int nmms = 0) {
    GGML_TENSOR_BINARY_OP_LOCALS;

    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_BF16);
    GGML_ASSERT(nb00 == ggml_type_size(src0->type));
    GGML_ASSERT(nb10 == ggml_type_size(src1->type));
    GGML_ASSERT(nb0  == ggml_type_size(dst->type));
    GGML_ASSERT(ne00 % QK_K == 0);

    if (mmq_few_use_wmma(ggml_cuda_info().devices[ctx.device].cc)) {
        GGML_ASSERT(!ids && !fusion);
        ggml_cuda_mul_mat_q_few_wmma(ctx, src0, src1, dst);
        return;
    }

    const bool grouped_gate = fusion && fusion->gate;
    const ggml_tensor * x_scale = fusion ? fusion->x_scale : nullptr;
    GGML_ASSERT(!fusion || (!fusion->x_bias && !fusion->gate_bias && !fusion->gate_scale &&
        !fusion->shared_up && !fusion->shared_gate && !fusion->shared_dst));
    if (grouped_gate) {
        GGML_ASSERT(ids && !x_scale && (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K));
    } else if (fusion) {
        GGML_ASSERT(!ids && (src0->type == GGML_TYPE_NVFP4 || src0->type == GGML_TYPE_F8_E4M3));
    }
    GGML_ASSERT(!x_scale || (x_scale->type == GGML_TYPE_F32 && ggml_nelements(x_scale) == 1));
    const float * x_scale_d = x_scale ? (const float *) x_scale->data : nullptr;

    cudaStream_t stream = ctx.stream();

    const int nunits = ne00 / QK_K;
    const int ncg    = ids ? 1 : mmq_few_ncg(ne11);
    const int cc     = ggml_cuda_info().devices[ctx.device].cc;
    const bool fp4   = !ids && mmq_few_use_fp4(src0->type, fusion ? fusion->prec_src1 : ggml_prec_get_src(dst, 1), cc);

    if (src0->type == GGML_TYPE_F8_E4M3) {
        GGML_ASSERT(!ids);
        GGML_ASSERT(ne11 <= MMQ_FEW_MAX_NCG*MMQ_FEW_NCOLS);
        GGML_ASSERT(ne12 % ne02 == 0 && ne13 % ne03 == 0);

        ggml_cuda_pool_alloc<int4> src1_q(ctx.pool(), int64_t(ne12)*ne13*nunits*ncg*MMQ_FEW_F16_INT4);
        quantize_mmq_few_f16_cuda(src1->data, src1->type, src1_q.get(), ne10, nb11/nb10, nb12/nb10, nb13/nb10, ne11, ne12, ne13, stream);
        launch_mul_mat_q_few_switch_ncg<GGML_TYPE_F8_E4M3>(src0, src1, dst, src1_q.get(), nullptr, x_scale_d, nullptr, 0, ncg, stream);
        return;
    }

    if (fp4) {
        GGML_ASSERT(ne11 <= MMQ_FEW_MAX_NCG*MMQ_FEW_NCOLS);
        GGML_ASSERT(ne12 % ne02 == 0 && ne13 % ne03 == 0);

        ggml_cuda_pool_alloc<int4>  src1_q(ctx.pool(), int64_t(ne12)*ne13*nunits*ncg*MMQ_FEW_FP4_INT4);
        ggml_cuda_pool_alloc<float> y_scale(ctx.pool(), int64_t(ne12)*ne13*ncg*MMQ_FEW_NCOLS);
        quantize_mmq_few_nvfp4_cuda(src1->data, src1->type, src1_q.get(), y_scale.get(), ne10, nb11/nb10, nb12/nb10, nb13/nb10,
            ne11, ne12, ne13, stream);
        launch_mul_mat_q_few_switch_ncg<GGML_TYPE_NVFP4, true>(src0, src1, dst, src1_q.get(), y_scale.get(), x_scale_d, nullptr, 0, ncg, stream);
        return;
    }

    ggml_cuda_pool_alloc<int>  pairs(ctx.pool());
    ggml_cuda_pool_alloc<int4> src1_q_pool(ctx.pool());
    int4 * src1_q_ptr = nullptr;
    int * pair_data = nullptr;
    int npairs_max = 0;
    if (ids) {
        GGML_ASSERT(ids->type == GGML_TYPE_I32);
        GGML_ASSERT(ids->nb[0] == ggml_type_size(ids->type));
        GGML_ASSERT(ne1 == ids->ne[0] && ne13 == 1 && ne3 == 1);

        const int64_t n_expert_used = ids->ne[0];
        const int64_t n_tokens      = ids->ne[1];
        const int64_t nentries      = n_tokens*n_expert_used;
        const int64_t nused         = std::min(ne02, nentries);
        // an expert with c > 0 entries has ceil(c/MMQ_FEW_NCOLS) pairs, c <= n_tokens holds only without the hash kernel (it allows repeated ids in a token)
        npairs_max = (int) (nused + (nentries - nused)/MMQ_FEW_NCOLS);
        if (!quantize_mmq_few_id_use_hash(ne02, n_expert_used, n_tokens)) {
            npairs_max = (int) std::min<int64_t>(npairs_max, ne02*((n_tokens + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS));
        }

        const int pair_ints = npairs_max*MMQ_FEW_PAIR_INTS;
        int * route_map = nullptr;
        bool route_map_ready = false;
        bool route_map_cnt256 = false;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
        static const int route_mode = [] {
            const char * option = std::getenv("GGML_CUDA_MOE_ROUTE_MAP");
            return option ? std::atoi(option) : 0;
        }();
        static const bool expert_pack = std::getenv("GGML_CUDA_EXPERT_PACK") && std::atoi(std::getenv("GGML_CUDA_EXPERT_PACK"));
        static const bool cnt256_enabled = std::getenv("GGML_CUDA_MOE_NO_CNT256") == nullptr;
        const bool build_routes = (route_mode == 1 || route_mode == 2 || route_mode == 3 || route_mode == 4) &&
                cc == GGML_CUDA_CC_AMPERE_GA10X && ne02 <= 256 && n_tokens > 0 && nentries <= MMQ_FEW_ROUTE_MAX_ENTRIES;
        auto & cache = ctx.mmq_few_src1_cache;
        // Remapped expert-cache IDs are temporary and their writes are outside the graph.
        const auto uses_ids = [ids](const ggml_tensor * t) {
            return t && t->op == GGML_OP_MUL_MAT_ID && t->src[2] == ids;
        };
        const bool share_ok = ctx.curr_stream_no == 0 && ctx.stream_context().concurrent_events.empty() &&
                cache.dev_ptr && !preserve &&
                (uses_ids(dst) || (dst->op == GGML_OP_GLU && (uses_ids(dst->src[0]) || uses_ids(dst->src[1]))));
        const int64_t si1 = ids->nb[1] / (int64_t) sizeof(int32_t);
        const bool routes_match = cache.routes.ids == ids && cache.routes.data == ids->data &&
                cache.routes.experts == ne02 && cache.routes.n_expert_used == (int) n_expert_used &&
                cache.routes.n_tokens == (int) n_tokens && cache.routes.si1 == si1 &&
                cache.routes.npairs_max == npairs_max;
        if (build_routes && route_mode == 2 && share_ok) {
            static_assert((MMQ_FEW_ROUTE_MAX_ENTRIES*(MMQ_FEW_PAIR_INTS + 1))*sizeof(int) <= cache.ROUTE_CAPACITY);
            route_map = reinterpret_cast<int *>(cache.dev_ptr + cache.CAPACITY/sizeof(int4));
            pair_data = route_map + MMQ_FEW_ROUTE_MAX_ENTRIES;
            route_map_ready = routes_match;
            const size_t min_bytes = size_t(n_tokens - 1)*ids->nb[1] + size_t(n_expert_used)*sizeof(int32_t);
            cache.routes = {ids, ids->data, std::max(ggml_nbytes(ids), min_bytes), ne02, (int) n_expert_used, (int) n_tokens, si1, npairs_max};
        } else if (build_routes && route_mode == 3 && share_ok && routes_match &&
                ne02 == 256 && n_expert_used == 8 && n_tokens == 8 && nentries == MMQ_FEW_ROUTE_MAX_ENTRIES) {
            static_assert((MMQ_FEW_ROUTE_MAX_ENTRIES*(MMQ_FEW_PAIR_INTS + 1))*sizeof(int) <= cache.ROUTE_CAPACITY);
            route_map = reinterpret_cast<int *>(cache.dev_ptr + cache.CAPACITY/sizeof(int4));
            pair_data = route_map + MMQ_FEW_ROUTE_MAX_ENTRIES;
            route_map_ready = true;
        } else if (build_routes && route_mode == 4 && share_ok &&
                (routes_match || (cnt256_enabled && !(expert_pack && ne11 == 1 && n_expert_used == 8 && n_tokens <= 8 && ne00 == 2048) &&
                quantize_mmq_few_id_use_hash(ne02, n_expert_used, n_tokens)))) {
            static_assert((MMQ_FEW_ROUTE_MAX_ENTRIES*(MMQ_FEW_PAIR_INTS + 1))*sizeof(int) <= cache.ROUTE_CAPACITY);
            route_map = reinterpret_cast<int *>(cache.dev_ptr + cache.CAPACITY/sizeof(int4));
            pair_data = route_map + MMQ_FEW_ROUTE_MAX_ENTRIES;
            route_map_ready = routes_match;
            route_map_cnt256 = !route_map_ready;
            const size_t min_bytes = size_t(n_tokens - 1)*ids->nb[1] + size_t(n_expert_used)*sizeof(int32_t);
            cache.routes = {ids, ids->data, std::max(ggml_nbytes(ids), min_bytes), ne02, (int) n_expert_used, (int) n_tokens, si1, npairs_max};
        } else if (build_routes && route_mode == 1) {
            pairs.alloc(pair_ints + nentries);
            pair_data = pairs.get();
            route_map = pair_data + pair_ints;
        }
#endif
        if (!pair_data) {
            pairs.alloc(pair_ints);
            pair_data = pairs.get();
        }
        src1_q_pool.alloc(int64_t(npairs_max)*nunits*MMQ_FEW_Q8_1_INT4);
        src1_q_ptr = src1_q_pool.get();
        quantize_mmq_few_id_q8_1_cuda(src1->data, src1->type, (const int32_t *) ids->data, src1_q_ptr, pair_data, mmq_few_ds_layout(src0->type),
            ne00, nb11/nb10, nb12/nb10, ne11, ne02, n_expert_used, n_tokens, ids->nb[1]/sizeof(int32_t), npairs_max,
            preserve ? nullptr : dst->data, ne0, nb1/nb0, nb2/nb0, dst->type, stream, route_map, route_map_ready, route_map_cnt256);
    } else {
        GGML_ASSERT(ne11 <= MMQ_FEW_MAX_NCG*MMQ_FEW_NCOLS);
        GGML_ASSERT(ne12 % ne02 == 0 && ne13 % ne03 == 0);

        const int64_t n_int4 = int64_t(ne12)*ne13*nunits*ncg*MMQ_FEW_Q8_1_INT4;
        const size_t q_bytes = (size_t) n_int4 * sizeof(int4);
        const int ds_layout = (int) mmq_few_ds_layout(src0->type);
        const bool nvfp4_order = src0->type == GGML_TYPE_NVFP4;
        const size_t s11 = (size_t) (nb11 / nb10);
        const size_t s12 = (size_t) (nb12 / nb10);
        const size_t s13 = (size_t) (nb13 / nb10);

        auto & cache = ctx.mmq_few_src1_cache;
        if (ctx.curr_stream_no == 0 && cache.dev_ptr && q_bytes <= cache.CAPACITY) {
            src1_q_ptr = cache.dev_ptr;
            if (!cache.matches(src1, ds_layout, nvfp4_order, nunits, ncg)) {
                quantize_mmq_few_q8_1_cuda(src1->data, src1->type, src1_q_ptr, mmq_few_ds_layout(src0->type), nvfp4_order,
                    ne10, s11, s12, s13, ne11, ne12, ne13, stream);
                cache.set_key(src1, ds_layout, nvfp4_order, nunits, ncg);
            }
        } else {
            src1_q_pool.alloc(n_int4);
            src1_q_ptr = src1_q_pool.get();
            quantize_mmq_few_q8_1_cuda(src1->data, src1->type, src1_q_ptr, mmq_few_ds_layout(src0->type), nvfp4_order,
                ne10, s11, s12, s13, ne11, ne12, ne13, stream);
        }
    }

    if (grouped_gate) {
        if (src0->type == GGML_TYPE_Q4_K) {
            launch_mul_mat_q_few<GGML_TYPE_Q4_K, 1, 1, true, false, false, true>(
                src0, src1, dst, src1_q_ptr, nullptr, nullptr, stream, pair_data, npairs_max, fusion);
        } else {
            launch_mul_mat_q_few<GGML_TYPE_Q5_K, 1, 1, true, false, false, true>(
                src0, src1, dst, src1_q_ptr, nullptr, nullptr, stream, pair_data, npairs_max, fusion);
        }
        return;
    }

    if (nmms > 1) {
        launch_mul_mat_q_few_even_q4_K<MMQ_FEW_MAX_MATS>(ctx, mms, nmms, src1_q_ptr, stream);
        return;
    }

    if (!ids && !fusion && src0->type == GGML_TYPE_Q4_K && dst->type == GGML_TYPE_F32 && ncg == 2 && ne12 == 1 && ne13 == 1 &&
            launch_mul_mat_q_few_even_q4_K<1>(ctx, &dst, 1, src1_q_ptr, stream)) {
        return;
    }

    if (!ids && !fusion && src0->type == GGML_TYPE_Q4_K && dst->type == GGML_TYPE_F32 && ncg == 2 && ne12 == 1 && ne13 == 1 && ne01 <= 512 && nunits >= 8 &&
            ggml_cuda_info().devices[ggml_cuda_get_device()].cc == GGML_CUDA_CC_AMPERE_GA10X &&
            mmq_few_split_k_enabled()) {
        const int n_row_tiles = (int) ((ne01 + MMQ_FEW_NROWS - 1) / MMQ_FEW_NROWS);
        const int64_t plane = int64_t(ne01) * ne1;
        const int nsplits = nunits;
        ggml_cuda_pool_alloc<float> tmp(ctx.pool(), int64_t(nsplits) * plane);
        const dim3 grid(n_row_tiles, nsplits, 1);
        const dim3 block(WARP_SIZE, 1, 1);
        mul_mat_q_few_split_k<GGML_TYPE_Q4_K, 2, 1><<<grid, block, 0, stream>>>(
            (const char *) src0->data, src1_q_ptr, tmp.get(),
            nunits, (int) ne01, (int) ne1, (int64_t) nb01);
        const int n_threads = 256;
        const int n_blocks  = (int) ((plane + n_threads - 1) / n_threads);
        mul_mat_q_few_split_k_reduce<<<n_blocks, n_threads, 0, stream>>>(
            tmp.get(), (float *) dst->data, nsplits, (int) ne01, (int) ne1, (int) (nb1 / sizeof(float)));
        return;
    }

    switch (src0->type) {
        case GGML_TYPE_Q8_0:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_Q8_0>(src0, src1, dst, src1_q_ptr, nullptr, x_scale_d, pair_data, npairs_max, ncg, stream);
            break;
        case GGML_TYPE_Q2_K:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_Q2_K>(src0, src1, dst, src1_q_ptr, nullptr, x_scale_d, pair_data, npairs_max, ncg, stream);
            break;
        case GGML_TYPE_Q3_K:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_Q3_K>(src0, src1, dst, src1_q_ptr, nullptr, x_scale_d, pair_data, npairs_max, ncg, stream);
            break;
        case GGML_TYPE_Q4_K:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_Q4_K>(src0, src1, dst, src1_q_ptr, nullptr, x_scale_d, pair_data, npairs_max, ncg, stream);
            break;
        case GGML_TYPE_Q5_K:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_Q5_K>(src0, src1, dst, src1_q_ptr, nullptr, x_scale_d, pair_data, npairs_max, ncg, stream);
            break;
        case GGML_TYPE_Q6_K:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_Q6_K>(src0, src1, dst, src1_q_ptr, nullptr, x_scale_d, pair_data, npairs_max, ncg, stream);
            break;
        case GGML_TYPE_IQ3_S:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_IQ3_S>(src0, src1, dst, src1_q_ptr, nullptr, x_scale_d, pair_data, npairs_max, ncg, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_IQ4_NL>(src0, src1, dst, src1_q_ptr, nullptr, x_scale_d, pair_data, npairs_max, ncg, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_IQ4_XS>(src0, src1, dst, src1_q_ptr, nullptr, x_scale_d, pair_data, npairs_max, ncg, stream);
            break;
        case GGML_TYPE_MXFP4:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_MXFP4>(src0, src1, dst, src1_q_ptr, nullptr, x_scale_d, pair_data, npairs_max, ncg, stream);
            break;
        case GGML_TYPE_NVFP4:
            launch_mul_mat_q_few_switch_ncg<GGML_TYPE_NVFP4>(src0, src1, dst, src1_q_ptr, nullptr, x_scale_d, pair_data, npairs_max, ncg, stream);
            break;
        default:
            GGML_ABORT("unsupported type for few-row MMQ");
    }
}

void ggml_cuda_mul_mat_q_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
    if (ids && ggml_cuda_cached_experts(ggml_cuda_mul_mat_q_few, ctx, src0, src1, ids, dst, fusion)) {
        return;
    }
    ggml_cuda_mul_mat_q_few_impl(ctx, src0, src1, ids, dst, fusion, false);
}

bool ggml_cuda_can_group_mul_mat_q_few(const ggml_tensor * mm, const int device) {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_CUDA_MMQ_FEW_GROUP");
        return value == nullptr || (value[0] == '1' && value[1] == '\0');
    }();
    const int cc = ggml_cuda_info().devices[device].cc;
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    return enabled && cc == GGML_CUDA_CC_AMPERE_GA10X && src0->type == GGML_TYPE_Q4_K && mm->type == GGML_TYPE_F32 &&
        (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) &&
        src1->ne[1] > MMQ_FEW_NCOLS && src1->ne[1] <= 2*MMQ_FEW_NCOLS && ggml_nrows(src0) == src0->ne[1] && ggml_nrows(src1) == src1->ne[1] &&
        src0->ne[0]/QK_K*(ggml_nrows(src0) + MMQ_FEW_EVEN_NROWS) < INT32_MAX/MMQ_FEW_MAX_MATS &&
        ggml_cuda_should_use_mmq_few(src0, src1, nullptr, mm, cc);
}

int4 * ggml_cuda_mmq_few_src1_dst(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i, const ggml_tensor * src1) {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_CUDA_MMQ_FEW_PACK");
        return value == nullptr || std::atoi(value) != 0;
    }();
    auto & cache = ctx.mmq_few_src1_cache;
    if (!enabled || ctx.curr_stream_no != 0 || !cache.dev_ptr || src1->type != GGML_TYPE_F32 || !ggml_is_matrix(src1) || !ggml_is_contiguous(src1)) {
        return nullptr;
    }
    int j = i;
    while (j < cgraph->n_nodes && (ggml_is_empty(cgraph->nodes[j]) || cgraph->nodes[j]->op == GGML_OP_VIEW || cgraph->nodes[j]->op == GGML_OP_RESHAPE ||
            cgraph->nodes[j]->op == GGML_OP_PERMUTE || cgraph->nodes[j]->op == GGML_OP_TRANSPOSE)) {
        ++j;
    }
    const ggml_tensor * mm = j < cgraph->n_nodes ? cgraph->nodes[j] : nullptr;
    if (!mm || mm->op != GGML_OP_MUL_MAT || !(mm->flags & GGML_TENSOR_FLAG_COMPUTE) || mm->src[1] != src1 ||
            !ggml_cuda_can_group_mul_mat_q_few(mm, ctx.device)) {
        return nullptr;
    }
    const int nunits = src1->ne[0]/QK_K;
    const int ncg    = mmq_few_ncg(src1->ne[1]);
    if (int64_t(nunits)*ncg*MMQ_FEW_Q8_1_INT4*sizeof(int4) > cache.CAPACITY) {
        return nullptr;
    }
    cache.set_key_pending(src1, (int) mmq_few_ds_layout(GGML_TYPE_Q4_K), false, nunits, ncg);
    return cache.dev_ptr;
}

void ggml_cuda_mul_mat_q_few_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * mms, const int nmms) {
    ggml_cuda_mul_mat_q_few_impl(ctx, mms[0]->src[0], mms[0]->src[1], nullptr, mms[0], nullptr, false, mms, nmms);
}

void ggml_cuda_mul_mat_q_few_partial(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
    ggml_cuda_mul_mat_q_few_impl(ctx, src0, src1, ids, dst, fusion, true);
}

// Min. number of src1 columns (MUL_MAT_ID: tokens) for the few-row MMQ, 0 if it is not used for this type, GPU and row length.
// fp4: NVFP4 with 4-bit src1 (only when requested, see mmq_few_use_fp4).
static int mmq_few_grouped_min(const ggml_type type, const int cc, const int64_t width) {
    // Group the narrow down projection and leave the wider fused gate/up path intact.
    if (cc != GGML_CUDA_CC_AMPERE_GA10X || width > 2*QK_K ||
            (type != GGML_TYPE_Q5_K && type != GGML_TYPE_Q6_K)) {
        return 0;
    }
    return ggml_cuda_moe_grouped_min();
}

static int ggml_cuda_mmq_few_min_ncols(const ggml_type type, const int cc, const int64_t ne00, const bool has_ids, const bool fp4) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    return 0;
#endif // GGML_CUDA_FORCE_CUBLAS

    if (mmq_few_use_wmma(cc)) {
        return has_ids || !mmq_few_wmma_supported(type) || ne00 < 8*QK_K ? 0 : mmq_few_wmma_ncols_range(type, cc).x;
    }

    // NVIDIA Ampere to Blackwell
    if (!ampere_mma_available(cc) || cc >= GGML_CUDA_CC_RUBIN) {
        return 0;
    }
    // on DGX Spark the kernel needs its L2 prefetch, which is only in the DGX Spark device code
    if (cc == GGML_CUDA_CC_GB10 && ggml_cuda_highest_compiled_arch(cc) != GGML_CUDA_CC_GB10) {
        return 0;
    }
    // with fewer than 8 units of 256 values per row the warps idle, MMVQ and MMQ are better there (MUL_MAT_ID splits the rows instead)
    const bool allow_short_q8 = !has_ids && type == GGML_TYPE_Q8_0 && cc == GGML_CUDA_CC_AMPERE_GA10X && ne00 >= QK_K;
    if (mmq_few_unit_size(type) == 0 || (!has_ids && !allow_short_q8 && ne00 < 8*QK_K)) {
        return 0;
    }
    if (has_ids && !mmq_few_id_supported(type)) {
        return 0;
    }
    // NVFP4: only on Blackwell (cc 12.x), tuned on RTX 5090 and DGX Spark
    if (type == GGML_TYPE_NVFP4) {
        if (!blackwell_mma_available(cc)) {
            return 0;
        }
        if (cc == GGML_CUDA_CC_GB10) {
            return fp4 ? 8 : 9; // 8-bit src1 only gains from 9 columns
        }
        return fp4 ? 6 : 7;
    }
    // F8_E4M3: tuned on RTX 5090 and DGX Spark (Blackwell), RTX 4090 (Ada) and RTX 3090 Ti (Ampere)
    if (type == GGML_TYPE_F8_E4M3) {
        if (blackwell_mma_available(cc)) {
            return 2;
        }
        // Ada needs its own device code, as the E4M3 to FP16 conversion has a hardware instruction only from sm_89
        if (cc == GGML_CUDA_CC_ADA_LOVELACE && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_ADA_LOVELACE) {
            return 4; // equal to MMVF at 2-3 columns
        }
        if (cc == GGML_CUDA_CC_AMPERE_GA10X) {
            return 6; // slower than MMVF at 2-4 columns, equal at 5
        }
        return 0;
    }
    if (cc == GGML_CUDA_CC_GB10) { // tuned on DGX Spark GB10, also for MUL_MAT_ID
        return type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_MXFP4 ? 8 : 2;
    }
    if (has_ids) { // after MMVQ, which is faster up to its max. batch size
        if (const int grouped_min = mmq_few_grouped_min(type, cc, ne00)) {
            return grouped_min;
        }
        return get_mmvq_mmid_max_batch(type, cc) + 1;
    }
    switch (type) { // all GPUs except DGX Spark, tuned on RTX 5090 / RTX PRO 5000
        case GGML_TYPE_Q2_K:   return 3;
        case GGML_TYPE_Q3_K:   return 3;
        case GGML_TYPE_Q5_K:   return 3;
        case GGML_TYPE_MXFP4:  return 3;
        case GGML_TYPE_Q4_K:   return 4;
        case GGML_TYPE_IQ4_NL: return 4;
        case GGML_TYPE_Q6_K:   return 4;
        case GGML_TYPE_Q8_0:   return 5;
        case GGML_TYPE_IQ3_S:  return 5;
        case GGML_TYPE_IQ4_XS: return 6;
        default:               return 0;
    }
}

bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, const int cc,
        bool grouped_gate) {
    if (src0->nb[0] != ggml_type_size(src0->type) || src1->nb[0] != ggml_type_size(src1->type)) {
        return false;
    }
    const int64_t   ncols          = ids ? ids->ne[1] : src1->ne[1];
    const ggml_prec prec_requested = ggml_prec_get_src(dst, 1);
    // NVFP4: src1 precisions that MMQ does not take (e.g. F16 without GGML_CUDA_MMQ_PREC) stay with MMVQ and MMQ, like without few-row
    if (src0->type == GGML_TYPE_NVFP4 && !ggml_cuda_mmq_prec_src1_supported(prec_requested)) {
        return false;
    }
    // F8_E4M3: few-row converts src1 to F16, F32 and BF16 requests do not allow that
    if (src0->type == GGML_TYPE_F8_E4M3 && (prec_requested == GGML_PREC_F32 || prec_requested == GGML_PREC_BF16)) {
        return false;
    }
    const bool fp4       = !ids && mmq_few_use_fp4(src0->type, prec_requested, cc);
    const int  min_ncols = grouped_gate ? 2 : ggml_cuda_mmq_few_min_ncols(src0->type, cc, src0->ne[0], ids != nullptr, fp4);
    // MXFP4: on Blackwell with 4-bit MMQ src1, native W4A4 MMQ is faster than 3 column groups (17-24 columns) of W4A8 few-row MMQ
    const int  max_ncols = (!ids && src0->type == GGML_TYPE_MXFP4 && blackwell_mma_available(cc) &&
            ggml_cuda_mmq_prec_src1_supported(prec_requested) &&
            ggml_cuda_mmq_get_prec_src1(GGML_TYPE_MXFP4, prec_requested, cc) == GGML_PREC_Q4)
        ? 2*MMQ_FEW_NCOLS : MMQ_FEW_MAX_NCG*MMQ_FEW_NCOLS;
    if (min_ncols == 0 || ncols < min_ncols || ncols > max_ncols) {
        return false;
    }
    // MUL_MAT: the src1 quantizer launches ne12*ne13 CUDA blocks in z, the limit is 65535
    if (!ids && src1->ne[2]*src1->ne[3] > 65535) {
        return false;
    }
    // MUL_MAT_ID: without the hash kernel the pairs are built in shared memory with 2 ints per expert
    if (ids && !quantize_mmq_few_id_use_hash(src0->ne[2], ids->ne[0], ids->ne[1])) {
        const size_t  smpb    = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;
        const int64_t max_exp = smpb >= sizeof(int) ? (int64_t) ((smpb / sizeof(int) - 1) / 2) : 0;
        if (src0->ne[2] > max_exp) {
            return false;
        }
    }
    if (mmq_few_use_wmma(cc)) {
        if (src1->ne[1] > mmq_few_wmma_ncols_range(src0->type, cc).y || src0->ne[0] % QK_K != 0) {
            return false;
        }
        // the decoders read whole 4 byte values from 16 byte aligned units, Q6_K values 2 bytes at a time
        const int x_alignment = mmq_few_unaligned(src0->type, 1) ? 2 : 16;
        return ggml_cuda_is_aligned(src0, x_alignment) && ggml_cuda_is_aligned(src1, 16);
    }
    // the row must hold a whole number of ring stages of the launched kernel
    const int ncg          = ids ? 1 : mmq_few_ncg(ncols);
    const int nmt          = ids ? 1 : mmq_few_nmt(src0->type, ncg, src0->ne[1], fp4);
    // One Q5_K block per row occurs in the routed down projection under tensor split,
    // and short-K Q8_0 (e.g. shared expert down / GDN out) can use single-unit single-stage.
    const bool single_unit = (ids && src0->type == GGML_TYPE_Q5_K && src0->ne[0] == QK_K &&
                              mmq_few_grouped_min(src0->type, cc, src0->ne[0])) ||
                             (!ids && src0->type == GGML_TYPE_Q8_0 && src0->ne[0] < 8*QK_K && ncg == 1);
    const int nunits_stage = single_unit ? 1 : mmq_few_nunits_stage(src0->type, ncg, nmt, fp4);
    if (src0->ne[0] % (nunits_stage*QK_K) != 0) {
        return false;
    }
    // unaligned data needs the alignment of the decoder loads
    const int x_alignment = mmq_few_unaligned(src0->type, nunits_stage) ? (mmq_few_unit_size(src0->type) % 4 == 0 ? 4 : 2) : 16;
    return ggml_cuda_is_aligned(src0, x_alignment) && ggml_cuda_is_aligned(src1, 16);
}

#else // !defined(GGML_USE_MUSA)

void ggml_cuda_mul_mat_q_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_UNUSED_VARS(ctx, src0, src1, ids, dst, fusion);
    GGML_ABORT("few-row MMQ is not supported on MUSA");
}

bool ggml_cuda_can_group_mul_mat_q_few(const ggml_tensor * mm, const int device) {
    GGML_UNUSED_VARS(mm, device);
    return false;
}

int4 * ggml_cuda_mmq_few_src1_dst(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i, const ggml_tensor * src1) {
    GGML_UNUSED_VARS(ctx, cgraph, i, src1);
    return nullptr;
}

void ggml_cuda_mul_mat_q_few_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * mms, const int nmms) {
    GGML_UNUSED_VARS(ctx, mms, nmms);
    GGML_ABORT("few-row MMQ is not supported on MUSA");
}

bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, const int cc,
        bool grouped_gate) {
    GGML_UNUSED_VARS(src0, src1, ids, dst, cc, grouped_gate);
    return false;
}

#endif // !defined(GGML_USE_MUSA)
