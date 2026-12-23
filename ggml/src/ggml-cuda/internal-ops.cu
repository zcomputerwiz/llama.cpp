#include "internal-ops.cuh"
#include "top-k-mask.cuh"

#define CUDA_SAXPY_BLOCK_SIZE 256

// dst = a*x + y
static __global__ void saxpy_f32(const float * x, const float * y, float * dst, const float a, const int64_t n) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    dst[i] = a*x[i] + y[i];
}

static bool ggml_cuda_internal_saxpy_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    const ggml_tensor * y = op->src[1];

    return x != nullptr && y != nullptr &&
        x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ggml_are_same_shape(x, op) && ggml_are_same_shape(y, op) &&
        ggml_is_contiguous(x) && ggml_is_contiguous(y) && ggml_is_contiguous(op);
}

static void ggml_cuda_internal_saxpy(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * y = dst->src[1];

    float a;
    memcpy(&a, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(a));

    const int64_t n          = ggml_nelements(dst);
    const int64_t num_blocks = (n + CUDA_SAXPY_BLOCK_SIZE - 1) / CUDA_SAXPY_BLOCK_SIZE;

    saxpy_f32<<<num_blocks, CUDA_SAXPY_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) y->data, (float *) dst->data, a, n);
}

static bool ggml_cuda_internal_top_k_rows_supported(const ggml_tensor * op) {
    return op->src[0] != nullptr && op->src[0]->type == GGML_TYPE_I32 &&
        (op->type == GGML_TYPE_I32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32);
}

static __global__ void causal_mask_f16(const int32_t * pos, uint16_t * mask, int64_t nk, int32_t n_swa, int32_t has_tree) {
    const int64_t k = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (k < nk) {
        const int32_t key = pos[k];
        const int32_t q   = pos[nk + blockIdx.y];
        bool valid;
        if (key >= 0) {
            valid = key <= q && (n_swa <= 0 || q - key < n_swa);
        } else if (has_tree && key <= -2) {
            const int32_t j = -2 - key;
            const int32_t tree_mask = pos[nk + gridDim.y + blockIdx.y];
            valid = j < 32 && ((tree_mask >> j) & 1);
        } else {
            valid = false;
        }
        mask[blockIdx.y*nk + k] = valid ? 0 : 0xfc00;
    }
}

static bool causal_mask_supported(const ggml_tensor * op) {
    const auto * pos = op->src[0];
    return pos && pos->type == GGML_TYPE_I32 && ggml_is_vector(pos) && ggml_is_contiguous(pos) &&
           op->type == GGML_TYPE_F16 && ggml_is_matrix(op) && ggml_is_contiguous(op) &&
           op->ne[1] <= 65535 &&
           (pos->ne[0] == op->ne[0] + op->ne[1] || pos->ne[0] == op->ne[0] + 2*op->ne[1]);
}

static void causal_mask_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    int32_t n_swa = 0;
    int32_t has_tree = 0;
    memcpy(&n_swa, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(n_swa));
    memcpy(&has_tree, &dst->op_params[GGML_INTERNAL_OP_PARAMS + 1], sizeof(has_tree));
    const dim3 grid((dst->ne[0] + 255)/256, dst->ne[1]);
    causal_mask_f16<<<grid, 256, 0, ctx.stream()>>>(
            (const int32_t *) dst->src[0]->data, (uint16_t *) dst->data, dst->ne[0], n_swa, has_tree);
}

struct ggml_cuda_internal_op {
    const char * id;
    bool (*supported)(const ggml_tensor * op);
    void (*forward)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
};

static const ggml_cuda_internal_op ggml_cuda_internal_ops[] = {
    { "ggml_internal_causal_mask", causal_mask_supported, causal_mask_cuda },
    { "ggml_internal_saxpy", ggml_cuda_internal_saxpy_supported, ggml_cuda_internal_saxpy },
    { "ggml_internal_top_k_rows", ggml_cuda_internal_top_k_rows_supported, ggml_cuda_op_top_k_rows },
};

static const ggml_cuda_internal_op * ggml_cuda_internal_op_find(const ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    if (id == nullptr) {
        return nullptr;
    }
    for (const ggml_cuda_internal_op & iop : ggml_cuda_internal_ops) {
        if (strcmp(iop.id, id) == 0) {
            return &iop;
        }
    }
    return nullptr;
}

bool ggml_cuda_internal_op_supported(const ggml_tensor * op) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(op);
    return iop != nullptr && iop->supported(op);
}

bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(dst);
    if (iop == nullptr) {
        return false;
    }
    iop->forward(ctx, dst);
    return true;
}
