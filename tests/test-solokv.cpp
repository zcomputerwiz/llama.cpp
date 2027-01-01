#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

// Verify SoloKV multi-layer encode accumulation and dual-path absorbed attention
// (both S=1 decode and S=4 continuation prefill with IMRoPE and QSA mask)
// against an independent float64 reference matching Alexios-M/SoloKV codec.py + kernels.py.

static std::vector<double> rand_vec(std::mt19937 & rng, size_t n, double scale = 0.25) {
    std::normal_distribution<double> dist(0.0, scale);
    std::vector<double> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = dist(rng);
    }
    return v;
}

static void fill_f16(ggml_tensor * t, const std::vector<double> & src) {
    auto * dst = (ggml_fp16_t *) t->data;
    for (size_t i = 0; i < src.size(); ++i) {
        dst[i] = ggml_fp32_to_fp16((float) src[i]);
    }
}

static void fill_f32(ggml_tensor * t, const std::vector<double> & src) {
    auto * dst = (float *) t->data;
    for (size_t i = 0; i < src.size(); ++i) {
        dst[i] = (float) src[i];
    }
}

// Interleaved M-RoPE (GGML_ROPE_TYPE_IMROPE) in NeoX pair ordering for d_rot dims.
static void apply_imrope_f64(
        std::vector<double> & x,
        int n_dim,
        int n_head,
        int n_tok,
        const int32_t * pos, // [4 * n_tok]
        int n_rot,
        const int sections[4],
        double freq_base) {
    const int half = n_rot / 2;
    const int sec_t = sections[0];
    const int sec_y = sections[1];
    const int sec_x = sections[2];
    const int sec_end_y = std::min(half, sec_y * 3);
    const int sec_end_x = std::min(half, sec_x * 3);
    (void) sec_t;

    for (int t = 0; t < n_tok; ++t) {
        const int32_t pt = pos[0 * n_tok + t];
        const int32_t py = pos[1 * n_tok + t];
        const int32_t px = pos[2 * n_tok + t];

        for (int i = 0; i < half; ++i) {
            int32_t p = pt;
            if ((i % 3) == 1 && i < sec_end_y) {
                p = py;
            } else if ((i % 3) == 2 && i < sec_end_x) {
                p = px;
            }
            const double freq = std::pow(freq_base, -2.0 * i / (double) n_rot);
            const double theta = (double) p * freq;
            const double c = std::cos(theta);
            const double s = std::sin(theta);

            for (int h = 0; h < n_head; ++h) {
                const size_t base = ((size_t) t * n_head + h) * n_dim;
                const double x0 = x[base + i];
                const double x1 = x[base + i + half];
                x[base + i]        = x0 * c - x1 * s;
                x[base + i + half] = x0 * s + x1 * c;
            }
        }
    }
}

static bool run_case(int n_tokens, bool use_qsa_mask) {
    constexpr int n_layers = 2;
    constexpr int hd       = 32;
    constexpr int d_rot    = 16;
    constexpr int d_nope   = hd - d_rot;
    constexpr int g        = 2;
    constexpr int n_rep    = 2;
    constexpr int n_head   = g * n_rep;
    constexpr int r_dim    = 16;
    constexpr int d_abs    = 24;
    constexpr int n_past   = 4;
    constexpr int n_kv     = 6; // includes 2 empty/current trailing slots
    constexpr int sections[4] = { 4, 2, 2, 0 };
    constexpr double freq_base = 10000.0;
    const float kq_scale = 1.0f / std::sqrt((float) hd);

    std::mt19937 rng(42 + n_tokens * 7 + (use_qsa_mask ? 100 : 0));

    // Random SoloKV weights (matching Alexios-M/SoloKV layout before pre-scaling).
    std::vector<std::vector<double>> ek_rope(n_layers), ek_nope(n_layers), ev(n_layers);
    std::vector<std::vector<double>> dk_rope(n_layers), dk_nope(n_layers), dv(n_layers);
    std::vector<std::vector<double>> far_log_sc(n_layers);

    for (int l = 0; l < n_layers; ++l) {
        ek_rope[l]    = rand_vec(rng, r_dim * (g * d_rot), 0.2);
        ek_nope[l]    = rand_vec(rng, d_abs * (g * d_nope), 0.2);
        ev[l]         = rand_vec(rng, d_abs * (g * hd), 0.2);
        dk_rope[l]    = rand_vec(rng, (g * d_rot) * r_dim, 0.2);
        dk_nope[l]    = rand_vec(rng, (g * d_nope) * d_abs, 0.2);
        dv[l]         = rand_vec(rng, (g * hd) * d_abs, 0.2);
        far_log_sc[l] = rand_vec(rng, g, 0.4);
    }

    // Historical tokens [0..n_past) encoded additively across all layers into shared C_rope and C_abs.
    std::vector<double> c_rope_ref((size_t) n_kv * r_dim, 0.0);
    std::vector<double> c_abs_ref((size_t) n_kv * d_abs, 0.0);
    for (int l = 0; l < n_layers; ++l) {
        auto kh_pre = rand_vec(rng, (size_t) n_past * g * hd, 0.5);
        auto vh_raw = rand_vec(rng, (size_t) n_past * g * hd, 0.5);
        for (int t = 0; t < n_past; ++t) {
            for (int r = 0; r < r_dim; ++r) {
                double acc = 0.0;
                for (int h = 0; h < g; ++h) {
                    for (int d = 0; d < d_rot; ++d) {
                        acc += ek_rope[l][(size_t) r * (g * d_rot) + h * d_rot + d] *
                               kh_pre[((size_t) t * g + h) * hd + d];
                    }
                }
                c_rope_ref[(size_t) t * r_dim + r] += acc;
            }
            for (int a = 0; a < d_abs; ++a) {
                double acc = 0.0;
                for (int h = 0; h < g; ++h) {
                    for (int d = 0; d < d_nope; ++d) {
                        acc += ek_nope[l][(size_t) a * (g * d_nope) + h * d_nope + d] *
                               kh_pre[((size_t) t * g + h) * hd + d_rot + d];
                    }
                    for (int d = 0; d < hd; ++d) {
                        acc += ev[l][(size_t) a * (g * hd) + h * hd + d] *
                               vh_raw[((size_t) t * g + h) * hd + d];
                    }
                }
                c_abs_ref[(size_t) t * d_abs + a] += acc;
            }
        }
    }

    // Query and current token K/V for layer l = 1 (last attention layer).
    const int eval_l = n_layers - 1;
    auto q_pre_ref = rand_vec(rng, (size_t) n_tokens * n_head * hd, 0.5);
    auto k_pre_ref = rand_vec(rng, (size_t) n_tokens * g * hd, 0.5);
    auto v_cur_ref = rand_vec(rng, (size_t) n_tokens * g * hd, 0.5);

    std::vector<int32_t> kv_pos(4 * n_kv, 0);
    for (int c = 0; c < n_past; ++c) {
        kv_pos[0 * n_kv + c] = c + 1;
        kv_pos[1 * n_kv + c] = c + 2;
        kv_pos[2 * n_kv + c] = c + 3;
        kv_pos[3 * n_kv + c] = c + 1;
    }

    std::vector<int32_t> cur_pos(4 * n_tokens, 0);
    for (int t = 0; t < n_tokens; ++t) {
        cur_pos[0 * n_tokens + t] = n_past + t + 1;
        cur_pos[1 * n_tokens + t] = n_past + t + 2;
        cur_pos[2 * n_tokens + t] = n_past + t + 3;
        cur_pos[3 * n_tokens + t] = n_past + t + 1;
    }

    std::vector<double> hist_mask(n_kv, -std::numeric_limits<double>::infinity());
    for (int c = 0; c < n_past; ++c) {
        hist_mask[c] = 0.0;
    }
    std::vector<double> curr_mask((size_t) n_tokens * n_tokens, -std::numeric_limits<double>::infinity());
    for (int q = 0; q < n_tokens; ++q) {
        for (int k = 0; k <= q; ++k) {
            curr_mask[(size_t) q * n_tokens + k] = 0.0;
        }
    }
    std::vector<double> sel_mask((size_t) n_tokens * n_kv, 0.0);
    if (use_qsa_mask) {
        for (int q = 0; q < n_tokens; ++q) {
            sel_mask[(size_t) q * n_kv + 1] = -std::numeric_limits<double>::infinity();
        }
    }

    // Float64 reference output (direct non-absorbed formulation matching SoloKV decode_layer).
    std::vector<double> q_rot_ref = q_pre_ref;
    std::vector<double> k_rot_ref = k_pre_ref;
    apply_imrope_f64(q_rot_ref, hd, n_head, n_tokens, cur_pos.data(), d_rot, sections, freq_base);
    apply_imrope_f64(k_rot_ref, hd, g,      n_tokens, cur_pos.data(), d_rot, sections, freq_base);

    std::vector<double> k_sc(g);
    for (int h = 0; h < g; ++h) {
        k_sc[h] = std::exp(std::clamp(far_log_sc[eval_l][h], -1.5, 1.5));
    }

    // Reconstruct historical K_rot, K_nope, V from shared (c_rope_ref, c_abs_ref).
    std::vector<double> kh_rec((size_t) n_kv * g * hd, 0.0);
    std::vector<double> vh_rec((size_t) n_kv * g * hd, 0.0);
    for (int c = 0; c < n_kv; ++c) {
        for (int h = 0; h < g; ++h) {
            for (int d = 0; d < d_rot; ++d) {
                double acc = 0.0;
                for (int r = 0; r < r_dim; ++r) {
                    acc += dk_rope[eval_l][(size_t) (h * d_rot + d) * r_dim + r] * c_rope_ref[(size_t) c * r_dim + r];
                }
                kh_rec[((size_t) c * g + h) * hd + d] = acc * k_sc[h];
            }
            for (int d = 0; d < d_nope; ++d) {
                double acc = 0.0;
                for (int a = 0; a < d_abs; ++a) {
                    acc += dk_nope[eval_l][(size_t) (h * d_nope + d) * d_abs + a] * c_abs_ref[(size_t) c * d_abs + a];
                }
                kh_rec[((size_t) c * g + h) * hd + d_rot + d] = acc * k_sc[h];
            }
            for (int d = 0; d < hd; ++d) {
                double acc = 0.0;
                for (int a = 0; a < d_abs; ++a) {
                    acc += dv[eval_l][(size_t) (h * hd + d) * d_abs + a] * c_abs_ref[(size_t) c * d_abs + a];
                }
                vh_rec[((size_t) c * g + h) * hd + d] = acc;
            }
        }
    }
    apply_imrope_f64(kh_rec, hd, g, n_kv, kv_pos.data(), d_rot, sections, freq_base);

    std::vector<double> out_ref((size_t) n_tokens * n_head * hd, 0.0);
    for (int qt = 0; qt < n_tokens; ++qt) {
        for (int qh = 0; qh < n_head; ++qh) {
            const int kh = qh / n_rep;
            std::vector<double> logits(n_kv + n_tokens, -std::numeric_limits<double>::infinity());
            double max_l = -std::numeric_limits<double>::infinity();
            for (int c = 0; c < n_kv; ++c) {
                double m = hist_mask[c] + (use_qsa_mask ? sel_mask[(size_t) qt * n_kv + c] : 0.0);
                if (!std::isfinite(m)) {
                    continue;
                }
                double dot = 0.0;
                for (int d = 0; d < hd; ++d) {
                    dot += q_rot_ref[((size_t) qt * n_head + qh) * hd + d] *
                           kh_rec[((size_t) c * g + kh) * hd + d];
                }
                logits[c] = dot * kq_scale;
                max_l = std::max(max_l, logits[c]);
            }
            for (int k = 0; k < n_tokens; ++k) {
                if (!std::isfinite(curr_mask[(size_t) qt * n_tokens + k])) {
                    continue;
                }
                double dot = 0.0;
                for (int d = 0; d < hd; ++d) {
                    dot += q_rot_ref[((size_t) qt * n_head + qh) * hd + d] *
                           k_rot_ref[((size_t) k * g + kh) * hd + d];
                }
                logits[n_kv + k] = dot * kq_scale;
                max_l = std::max(max_l, logits[n_kv + k]);
            }
            double sum = 0.0;
            std::vector<double> probs(n_kv + n_tokens, 0.0);
            for (int j = 0; j < n_kv + n_tokens; ++j) {
                if (std::isfinite(logits[j])) {
                    probs[j] = std::exp(logits[j] - max_l);
                    sum += probs[j];
                }
            }
            for (int d = 0; d < hd; ++d) {
                double acc = 0.0;
                for (int c = 0; c < n_kv; ++c) {
                    acc += (probs[c] / sum) * vh_rec[((size_t) c * g + kh) * hd + d];
                }
                for (int k = 0; k < n_tokens; ++k) {
                    acc += (probs[n_kv + k] / sum) * v_cur_ref[((size_t) k * g + kh) * hd + d];
                }
                out_ref[((size_t) qt * n_head + qh) * hd + d] = acc;
            }
        }
    }

    // Build ggml graph mirroring build_attn_solokv in src/models/qwen4exp.cpp.
    struct ggml_init_params params = {
        /*.mem_size   =*/ 64 * 1024 * 1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    struct ggml_context * ctx = ggml_init(params);

    // Pre-scaled weights matching tools/solokv/convert_solokv_to_gguf.py (F16).
    std::vector<double> dk_r_scaled((size_t) (g * d_rot) * r_dim);
    for (int h = 0; h < g; ++h) {
        for (int d = 0; d < d_rot; ++d) {
            for (int r = 0; r < r_dim; ++r) {
                const size_t idx = (size_t) (h * d_rot + d) * r_dim + r;
                dk_r_scaled[idx] = dk_rope[eval_l][idx] * k_sc[h];
            }
        }
    }
    std::vector<double> dk_n_scaled((size_t) g * d_abs * d_nope);
    for (int h = 0; h < g; ++h) {
        for (int a = 0; a < d_abs; ++a) {
            for (int d = 0; d < d_nope; ++d) {
                dk_n_scaled[((size_t) h * d_abs + a) * d_nope + d] =
                        dk_nope[eval_l][(size_t) (h * d_nope + d) * d_abs + a] * (k_sc[h] * kq_scale);
            }
        }
    }

    ggml_tensor * t_dk_rope = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, r_dim, g * d_rot);
    ggml_tensor * t_dk_nope = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d_nope, d_abs, g);
    ggml_tensor * t_dv      = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d_abs, hd, g);
    fill_f16(t_dk_rope, dk_r_scaled);
    fill_f16(t_dk_nope, dk_n_scaled);
    fill_f16(t_dv,      dv[eval_l]);

    ggml_tensor * t_c_rope    = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, r_dim, n_kv);
    ggml_tensor * t_c_abs     = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, d_abs, n_kv);
    ggml_tensor * t_q_pre     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hd, n_head, n_tokens);
    ggml_tensor * t_k_pre     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hd, g, n_tokens);
    ggml_tensor * t_v_cur     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hd, g, n_tokens);
    ggml_tensor * t_kv_pos    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * n_kv);
    ggml_tensor * t_cur_pos   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * n_tokens);
    ggml_tensor * t_hist_mask = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_kv, 1, 1);
    ggml_tensor * t_curr_mask = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_tokens, 1, n_tokens);
    ggml_tensor * t_sel       = use_qsa_mask ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_kv, n_tokens) : nullptr;

    fill_f16(t_c_rope, c_rope_ref);
    fill_f16(t_c_abs,  c_abs_ref);
    fill_f32(t_q_pre,  q_pre_ref);
    fill_f32(t_k_pre,  k_pre_ref);
    fill_f32(t_v_cur,  v_cur_ref);
    std::memcpy(t_kv_pos->data,  kv_pos.data(),  kv_pos.size() * sizeof(int32_t));
    std::memcpy(t_cur_pos->data, cur_pos.data(), cur_pos.size() * sizeof(int32_t));
    fill_f32(t_hist_mask, hist_mask);
    fill_f32(t_curr_mask, curr_mask);
    if (t_sel) {
        fill_f32(t_sel, sel_mask);
    }

    int sec_arr[GGML_MROPE_SECTIONS] = { sections[0], sections[1], sections[2], sections[3] };
    ggml_tensor * q_cur = ggml_rope_multi(ctx, t_q_pre, t_cur_pos, nullptr, d_rot, sec_arr, GGML_ROPE_TYPE_IMROPE, 0, (float) freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    ggml_tensor * k_cur = ggml_rope_multi(ctx, t_k_pre, t_cur_pos, nullptr, d_rot, sec_arr, GGML_ROPE_TYPE_IMROPE, 0, (float) freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);

    auto to_g3d = [&](ggml_tensor * x, int64_t dim) -> ggml_tensor * {
        x = ggml_cont(ctx, x);
        x = ggml_reshape_4d(ctx, x, dim, n_rep, g, n_tokens);
        x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 1, 3, 2));
        return ggml_reshape_3d(ctx, x, dim, n_rep * n_tokens, g);
    };

    ggml_tensor * c_rope_f32   = ggml_cast(ctx, t_c_rope, GGML_TYPE_F32);
    ggml_tensor * k_rot_pre    = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, t_dk_rope, c_rope_f32), d_rot, g, n_kv);
    ggml_tensor * k_rot_hist   = ggml_rope_multi(ctx, k_rot_pre, t_kv_pos, nullptr, d_rot, sec_arr, GGML_ROPE_TYPE_IMROPE, 0, (float) freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    ggml_tensor * k_rot_hist_g = ggml_cont(ctx, ggml_permute(ctx, k_rot_hist, 0, 2, 1, 3));

    ggml_tensor * q_rot  = ggml_cont(ctx, ggml_view_3d(ctx, q_cur, d_rot, n_head, n_tokens, q_cur->nb[1], q_cur->nb[2], 0));
    ggml_tensor * sc_rot = ggml_scale(ctx, ggml_mul_mat(ctx, k_rot_hist_g, to_g3d(q_rot, d_rot)), kq_scale);

    ggml_tensor * q_nope  = ggml_cont(ctx, ggml_view_3d(ctx, q_cur, d_nope, n_head, n_tokens, q_cur->nb[1], q_cur->nb[2], d_rot * ggml_element_size(q_cur)));
    ggml_tensor * q_tilde = ggml_mul_mat(ctx, t_dk_nope, to_g3d(q_nope, d_nope));
    ggml_tensor * sc_abs  = ggml_mul_mat(ctx, t_c_abs, q_tilde);

    ggml_tensor * sc_hist = ggml_add(ctx, ggml_add(ctx, sc_rot, sc_abs), t_hist_mask);
    if (t_sel) {
        ggml_tensor * sel_3d  = ggml_reshape_3d(ctx, t_sel, n_kv, 1, n_tokens);
        ggml_tensor * sel_rep = ggml_reshape_3d(ctx, ggml_repeat_4d(ctx, sel_3d, n_kv, n_rep, n_tokens, 1), n_kv, n_rep * n_tokens, 1);
        sc_hist = ggml_add(ctx, sc_hist, sel_rep);
    }

    ggml_tensor * k_cur_g = ggml_cont(ctx, ggml_permute(ctx, k_cur, 0, 2, 1, 3));
    ggml_tensor * sc_curr = ggml_scale(ctx, ggml_mul_mat(ctx, k_cur_g, to_g3d(q_cur, hd)), kq_scale);
    ggml_tensor * cmask_rep = ggml_reshape_3d(ctx, ggml_repeat_4d(ctx, t_curr_mask, n_tokens, n_rep, n_tokens, 1), n_tokens, n_rep * n_tokens, 1);
    sc_curr = ggml_add(ctx, sc_curr, cmask_rep);

    ggml_tensor * sc_all = ggml_concat(ctx, sc_hist, sc_curr, 0);
    ggml_tensor * p_all  = ggml_soft_max(ctx, sc_all);
    ggml_tensor * p_hist = ggml_cont(ctx, ggml_view_3d(ctx, p_all, n_kv, n_rep * n_tokens, g, p_all->nb[1], p_all->nb[2], 0));
    ggml_tensor * p_curr = ggml_cont(ctx, ggml_view_3d(ctx, p_all, n_tokens, n_rep * n_tokens, g, p_all->nb[1], p_all->nb[2], n_kv * ggml_element_size(p_all)));

    ggml_tensor * c_abs_f32 = ggml_cast(ctx, t_c_abs, GGML_TYPE_F32);
    ggml_tensor * c_abs_t   = ggml_cont(ctx, ggml_transpose(ctx, c_abs_f32));
    ggml_tensor * c_bar     = ggml_mul_mat(ctx, c_abs_t, p_hist);
    ggml_tensor * ao_hist   = ggml_mul_mat(ctx, t_dv, c_bar);

    ggml_tensor * v_cur_t = ggml_cont(ctx, ggml_permute(ctx, t_v_cur, 1, 2, 0, 3));
    ggml_tensor * ao_curr = ggml_mul_mat(ctx, v_cur_t, p_curr);

    ggml_tensor * ao = ggml_add(ctx, ao_hist, ao_curr);
    ao = ggml_reshape_4d(ctx, ao, hd, n_rep, n_tokens, g);
    ao = ggml_cont(ctx, ggml_permute(ctx, ao, 0, 1, 3, 2));
    ggml_tensor * out = ggml_reshape_2d(ctx, ao, hd * n_head, n_tokens);

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    struct ggml_cplan cplan = ggml_graph_plan(gf, 1, nullptr);
    std::vector<uint8_t> work(cplan.work_size);
    cplan.work_data = work.empty() ? nullptr : work.data();
    ggml_status status = ggml_graph_compute(gf, &cplan);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "ggml_graph_compute failed with status %d\n", (int) status);
        ggml_free(ctx);
        return false;
    }

    const auto * out_data = (const float *) out->data;
    double max_diff = 0.0;
    for (size_t i = 0; i < out_ref.size(); ++i) {
        const double diff = std::abs((double) out_data[i] - out_ref[i]);
        if (diff > max_diff) {
            max_diff = diff;
        }
    }

    ggml_free(ctx);

    const bool ok = max_diff < 1e-3;
    printf("test-solokv (n_tokens=%d, qsa_mask=%d): max_abs_diff = %.6e [%s]\n",
            n_tokens, (int) use_qsa_mask, max_diff, ok ? "PASS" : "FAIL");
    return ok;
}

struct solokv_meta_ud {
    size_t n_devs = 2;
};

static struct ggml_backend_meta_split_state solokv_meta_split_cb(const struct ggml_tensor * t, void * userdata) {
    const size_t n_devs = ((const solokv_meta_ud *) userdata)->n_devs;
    struct ggml_backend_meta_split_state ss = {};
    ss.nr[0] = 1;
    ss.n_segments = 1;
    const char * name = t->name;

    if (std::strcmp(name, "dk_rope") == 0) {
        ss.axis = GGML_BACKEND_SPLIT_AXIS_1;
        for (size_t j = 0; j < n_devs; ++j) {
            ss.ne[j] = t->ne[1] / (int64_t) n_devs;
        }
        return ss;
    }
    if (std::strcmp(name, "dk_nope") == 0 || std::strcmp(name, "dv") == 0) {
        ss.axis = GGML_BACKEND_SPLIT_AXIS_2;
        for (size_t j = 0; j < n_devs; ++j) {
            ss.ne[j] = t->ne[2] / (int64_t) n_devs;
        }
        return ss;
    }
    if (std::strcmp(name, "q_pre") == 0 || std::strcmp(name, "k_pre") == 0 || std::strcmp(name, "v_cur") == 0) {
        ss.axis = GGML_BACKEND_SPLIT_AXIS_1;
        for (size_t j = 0; j < n_devs; ++j) {
            ss.ne[j] = t->ne[1] / (int64_t) n_devs;
        }
        return ss;
    }
    if (std::strcmp(name, "ek_rope") == 0 || std::strcmp(name, "ek_nope") == 0 || std::strcmp(name, "ev") == 0) {
        ss.axis = GGML_BACKEND_SPLIT_AXIS_0;
        for (size_t j = 0; j < n_devs; ++j) {
            ss.ne[j] = t->ne[0] / (int64_t) n_devs;
        }
        return ss;
    }

    ss.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    return ss;
}

static bool run_meta_case(int n_tokens) {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        fprintf(stderr, "no CPU backend device found\n");
        return false;
    }
    ggml_backend_dev_t devs[2] = { cpu_dev, cpu_dev };
    solokv_meta_ud ud{ 2 };
    ggml_backend_dev_t meta_dev = ggml_backend_meta_device(devs, 2, solokv_meta_split_cb, &ud);
    ggml_backend_t meta_be = ggml_backend_dev_init(meta_dev, nullptr);
    ggml_backend_buffer_type_t meta_buft = ggml_backend_dev_buffer_type(meta_dev);

    constexpr int hd     = 32;
    constexpr int d_rot  = 16;
    constexpr int d_nope = hd - d_rot;
    constexpr int g      = 2;
    constexpr int n_rep  = 2;
    constexpr int n_head = g * n_rep;
    constexpr int r_dim  = 16;
    constexpr int d_abs  = 24;
    constexpr int n_past = 4;
    constexpr int n_kv   = 6;
    constexpr double freq_base = 10000.0;
    const float kq_scale = 1.0f / std::sqrt((float) hd);

    std::mt19937 rng(999 + n_tokens * 13);
    auto v_dk_rope = rand_vec(rng, (size_t) (g * d_rot) * r_dim, 0.2);
    auto v_dk_nope = rand_vec(rng, (size_t) g * d_abs * d_nope, 0.2);
    auto v_dv      = rand_vec(rng, (size_t) g * hd * d_abs, 0.2);
    auto v_c_rope  = rand_vec(rng, (size_t) n_kv * r_dim, 0.3);
    auto v_c_abs   = rand_vec(rng, (size_t) n_kv * d_abs, 0.3);
    auto v_q_pre   = rand_vec(rng, (size_t) n_tokens * n_head * hd, 0.5);
    auto v_k_pre   = rand_vec(rng, (size_t) n_tokens * g * hd, 0.5);
    auto v_v_cur   = rand_vec(rng, (size_t) n_tokens * g * hd, 0.5);
    auto v_ek_rope = rand_vec(rng, (size_t) r_dim * (g * d_rot), 0.2);
    auto v_ek_nope = rand_vec(rng, (size_t) d_abs * (g * d_nope), 0.2);
    auto v_ev      = rand_vec(rng, (size_t) d_abs * (g * hd), 0.2);

    std::vector<int32_t> kv_pos(4 * n_kv, 0);
    for (int c = 0; c < n_past; ++c) {
        kv_pos[0 * n_kv + c] = c + 1;
        kv_pos[1 * n_kv + c] = c + 2;
        kv_pos[2 * n_kv + c] = c + 3;
        kv_pos[3 * n_kv + c] = c + 1;
    }
    std::vector<int32_t> cur_pos(4 * n_tokens, 0);
    for (int t = 0; t < n_tokens; ++t) {
        cur_pos[0 * n_tokens + t] = n_past + t + 1;
        cur_pos[1 * n_tokens + t] = n_past + t + 2;
        cur_pos[2 * n_tokens + t] = n_past + t + 3;
        cur_pos[3 * n_tokens + t] = n_past + t + 1;
    }
    std::vector<double> hist_mask(n_kv, -std::numeric_limits<double>::infinity());
    for (int c = 0; c < n_past; ++c) {
        hist_mask[c] = 0.0;
    }
    std::vector<double> curr_mask((size_t) n_tokens * n_tokens, -std::numeric_limits<double>::infinity());
    for (int q = 0; q < n_tokens; ++q) {
        for (int k = 0; k <= q; ++k) {
            curr_mask[(size_t) q * n_tokens + k] = 0.0;
        }
    }

    auto to_f16 = [](const std::vector<double> & src) {
        std::vector<ggml_fp16_t> dst(src.size());
        for (size_t i = 0; i < src.size(); ++i) {
            dst[i] = ggml_fp32_to_fp16((float) src[i]);
        }
        return dst;
    };
    auto to_f32 = [](const std::vector<double> & src) {
        std::vector<float> dst(src.size());
        for (size_t i = 0; i < src.size(); ++i) {
            dst[i] = (float) src[i];
        }
        return dst;
    };

    auto run_on_backend = [&](ggml_backend_t be, ggml_backend_buffer_type_t buft,
                              std::vector<float> & out_vec, std::vector<float> & st_r_vec, std::vector<float> & st_a_vec) {
        struct ggml_init_params wparams = { ggml_tensor_overhead() * 16, nullptr, true };
        ggml_context * wctx = ggml_init(wparams);

        ggml_tensor * t_dk_rope   = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, r_dim, g * d_rot);
        ggml_tensor * t_dk_nope   = ggml_new_tensor_3d(wctx, GGML_TYPE_F16, d_nope, d_abs, g);
        ggml_tensor * t_dv        = ggml_new_tensor_3d(wctx, GGML_TYPE_F16, d_abs, hd, g);
        ggml_tensor * t_ek_rope   = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, g * d_rot, r_dim);
        ggml_tensor * t_ek_nope   = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, g * d_nope, d_abs);
        ggml_tensor * t_ev        = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, g * hd, d_abs);
        ggml_tensor * t_c_rope    = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, r_dim, n_kv);
        ggml_tensor * t_c_abs     = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, d_abs, n_kv);
        ggml_tensor * t_q_pre     = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, hd, n_head, n_tokens);
        ggml_tensor * t_k_pre     = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, hd, g, n_tokens);
        ggml_tensor * t_v_cur     = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, hd, g, n_tokens);
        ggml_tensor * t_kv_pos    = ggml_new_tensor_1d(wctx, GGML_TYPE_I32, 4 * n_kv);
        ggml_tensor * t_cur_pos   = ggml_new_tensor_1d(wctx, GGML_TYPE_I32, 4 * n_tokens);
        ggml_tensor * t_hist_mask = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, n_kv, 1, 1);
        ggml_tensor * t_curr_mask = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, n_tokens, 1, n_tokens);
        ggml_tensor * t_idxs      = ggml_new_tensor_1d(wctx, GGML_TYPE_I64, n_tokens);

        ggml_set_name(t_dk_rope,   "dk_rope");
        ggml_set_name(t_dk_nope,   "dk_nope");
        ggml_set_name(t_dv,        "dv");
        ggml_set_name(t_ek_rope,   "ek_rope");
        ggml_set_name(t_ek_nope,   "ek_nope");
        ggml_set_name(t_ev,        "ev");
        ggml_set_name(t_c_rope,    "c_rope");
        ggml_set_name(t_c_abs,     "c_abs");
        ggml_set_name(t_q_pre,     "q_pre");
        ggml_set_name(t_k_pre,     "k_pre");
        ggml_set_name(t_v_cur,     "v_cur");
        ggml_set_name(t_kv_pos,    "kv_pos");
        ggml_set_name(t_cur_pos,   "cur_pos");
        ggml_set_name(t_hist_mask, "hist_mask");
        ggml_set_name(t_curr_mask, "curr_mask");
        ggml_set_name(t_idxs,      "idxs");

        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, buft);

        auto f_dk_rope = to_f16(v_dk_rope);
        auto f_dk_nope = to_f16(v_dk_nope);
        auto f_dv      = to_f16(v_dv);
        auto f_ek_rope = to_f16(v_ek_rope);
        auto f_ek_nope = to_f16(v_ek_nope);
        auto f_ev      = to_f16(v_ev);
        auto f_c_rope  = to_f16(v_c_rope);
        auto f_c_abs   = to_f16(v_c_abs);
        auto f_q_pre   = to_f32(v_q_pre);
        auto f_k_pre   = to_f32(v_k_pre);
        auto f_v_cur   = to_f32(v_v_cur);
        auto f_hmask   = to_f32(hist_mask);
        auto f_cmask   = to_f32(curr_mask);
        std::vector<int64_t> f_idxs(n_tokens);
        for (int t = 0; t < n_tokens; ++t) {
            f_idxs[t] = (n_past + t) % n_kv;
        }

        ggml_backend_tensor_set(t_dk_rope,   f_dk_rope.data(), 0, ggml_nbytes(t_dk_rope));
        ggml_backend_tensor_set(t_dk_nope,   f_dk_nope.data(), 0, ggml_nbytes(t_dk_nope));
        ggml_backend_tensor_set(t_dv,        f_dv.data(),      0, ggml_nbytes(t_dv));
        ggml_backend_tensor_set(t_ek_rope,   f_ek_rope.data(), 0, ggml_nbytes(t_ek_rope));
        ggml_backend_tensor_set(t_ek_nope,   f_ek_nope.data(), 0, ggml_nbytes(t_ek_nope));
        ggml_backend_tensor_set(t_ev,        f_ev.data(),      0, ggml_nbytes(t_ev));
        ggml_backend_tensor_set(t_c_rope,    f_c_rope.data(),  0, ggml_nbytes(t_c_rope));
        ggml_backend_tensor_set(t_c_abs,     f_c_abs.data(),   0, ggml_nbytes(t_c_abs));
        ggml_backend_tensor_set(t_q_pre,     f_q_pre.data(),   0, ggml_nbytes(t_q_pre));
        ggml_backend_tensor_set(t_k_pre,     f_k_pre.data(),   0, ggml_nbytes(t_k_pre));
        ggml_backend_tensor_set(t_v_cur,     f_v_cur.data(),   0, ggml_nbytes(t_v_cur));
        ggml_backend_tensor_set(t_kv_pos,    kv_pos.data(),    0, ggml_nbytes(t_kv_pos));
        ggml_backend_tensor_set(t_cur_pos,   cur_pos.data(),   0, ggml_nbytes(t_cur_pos));
        ggml_backend_tensor_set(t_hist_mask, f_hmask.data(),   0, ggml_nbytes(t_hist_mask));
        ggml_backend_tensor_set(t_curr_mask, f_cmask.data(),   0, ggml_nbytes(t_curr_mask));
        ggml_backend_tensor_set(t_idxs,      f_idxs.data(),    0, ggml_nbytes(t_idxs));

        struct ggml_init_params gparams = { ggml_tensor_overhead() * 128 + ggml_graph_overhead(), nullptr, true };
        ggml_context * gctx = ggml_init(gparams);

        // Encode branch matching build_layer_attn.
        ggml_tensor * k_rot_e  = ggml_cont(gctx, ggml_view_3d(gctx, t_k_pre, d_rot, g, n_tokens, t_k_pre->nb[1], t_k_pre->nb[2], 0));
        ggml_tensor * k_nope_e = ggml_cont(gctx, ggml_view_3d(gctx, t_k_pre, d_nope, g, n_tokens, t_k_pre->nb[1], t_k_pre->nb[2], d_rot * ggml_element_size(t_k_pre)));
        ggml_tensor * st_r = ggml_mul_mat(gctx, t_ek_rope, ggml_reshape_2d(gctx, k_rot_e, d_rot * g, n_tokens));
        ggml_tensor * st_a = ggml_add(gctx,
                ggml_mul_mat(gctx, t_ek_nope, ggml_reshape_2d(gctx, k_nope_e, d_nope * g, n_tokens)),
                ggml_mul_mat(gctx, t_ev, ggml_reshape_2d(gctx, ggml_cont(gctx, t_v_cur), hd * g, n_tokens)));

        // Attention branch matching build_attn_solokv.
        int sec_arr[GGML_MROPE_SECTIONS] = { 4, 2, 2, 0 };
        ggml_tensor * q_cur = ggml_rope_multi(gctx, t_q_pre, t_cur_pos, nullptr, d_rot, sec_arr, GGML_ROPE_TYPE_IMROPE, 0, (float) freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor * k_cur = ggml_rope_multi(gctx, t_k_pre, t_cur_pos, nullptr, d_rot, sec_arr, GGML_ROPE_TYPE_IMROPE, 0, (float) freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);

        auto to_g3d = [&](ggml_tensor * x, int64_t dim) -> ggml_tensor * {
            x = ggml_cont(gctx, x);
            x = ggml_reshape_4d(gctx, x, dim, n_rep, g, n_tokens);
            x = ggml_cont(gctx, ggml_permute(gctx, x, 0, 1, 3, 2));
            return ggml_reshape_3d(gctx, x, dim, n_rep * n_tokens, g);
        };

        ggml_tensor * c_rope_f32   = ggml_cast(gctx, t_c_rope, GGML_TYPE_F32);
        ggml_tensor * k_rot_pre    = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, t_dk_rope, c_rope_f32), d_rot, g, n_kv);
        ggml_tensor * k_rot_hist   = ggml_rope_multi(gctx, k_rot_pre, t_kv_pos, nullptr, d_rot, sec_arr, GGML_ROPE_TYPE_IMROPE, 0, (float) freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor * k_rot_hist_g = ggml_cont(gctx, ggml_permute(gctx, k_rot_hist, 0, 2, 1, 3));

        ggml_tensor * q_rot  = ggml_cont(gctx, ggml_view_3d(gctx, q_cur, d_rot, n_head, n_tokens, q_cur->nb[1], q_cur->nb[2], 0));
        ggml_tensor * sc_rot = ggml_scale(gctx, ggml_mul_mat(gctx, k_rot_hist_g, to_g3d(q_rot, d_rot)), kq_scale);

        ggml_tensor * q_nope  = ggml_cont(gctx, ggml_view_3d(gctx, q_cur, d_nope, n_head, n_tokens, q_cur->nb[1], q_cur->nb[2], d_rot * ggml_element_size(q_cur)));
        ggml_tensor * q_tilde = ggml_mul_mat(gctx, t_dk_nope, to_g3d(q_nope, d_nope));
        ggml_tensor * sc_abs  = ggml_mul_mat(gctx, t_c_abs, q_tilde);

        ggml_tensor * sc_hist = ggml_add(gctx, ggml_add(gctx, sc_rot, sc_abs), t_hist_mask);

        ggml_tensor * k_cur_g = ggml_cont(gctx, ggml_permute(gctx, k_cur, 0, 2, 1, 3));
        ggml_tensor * sc_curr = ggml_scale(gctx, ggml_mul_mat(gctx, k_cur_g, to_g3d(q_cur, hd)), kq_scale);
        ggml_tensor * cmask_rep = ggml_reshape_3d(gctx, ggml_repeat_4d(gctx, t_curr_mask, n_tokens, n_rep, n_tokens, 1), n_tokens, n_rep * n_tokens, 1);
        sc_curr = ggml_add(gctx, sc_curr, cmask_rep);

        ggml_tensor * sc_all = ggml_concat(gctx, sc_hist, sc_curr, 0);
        ggml_tensor * p_all  = ggml_soft_max(gctx, sc_all);
        ggml_tensor * p_hist = ggml_cont(gctx, ggml_view_3d(gctx, p_all, n_kv, n_rep * n_tokens, g, p_all->nb[1], p_all->nb[2], 0));
        ggml_tensor * p_curr = ggml_cont(gctx, ggml_view_3d(gctx, p_all, n_tokens, n_rep * n_tokens, g, p_all->nb[1], p_all->nb[2], n_kv * ggml_element_size(p_all)));

        ggml_tensor * c_abs_f32 = ggml_cast(gctx, t_c_abs, GGML_TYPE_F32);
        ggml_tensor * c_abs_t   = ggml_cont(gctx, ggml_transpose(gctx, c_abs_f32));
        ggml_tensor * c_bar     = ggml_mul_mat(gctx, c_abs_t, p_hist);
        ggml_tensor * ao_hist   = ggml_mul_mat(gctx, t_dv, c_bar);

        ggml_tensor * v_cur_t = ggml_cont(gctx, ggml_permute(gctx, t_v_cur, 1, 2, 0, 3));
        ggml_tensor * ao_curr = ggml_mul_mat(gctx, v_cur_t, p_curr);

        ggml_tensor * ao = ggml_add(gctx, ao_hist, ao_curr);
        ao = ggml_reshape_4d(gctx, ao, hd, n_rep, n_tokens, g);
        ao = ggml_cont(gctx, ggml_permute(gctx, ao, 0, 1, 3, 2));
        ggml_tensor * out = ggml_reshape_2d(gctx, ao, hd * n_head, n_tokens);

        ggml_tensor * c_r_tmp = ggml_dup(gctx, t_c_rope);
        ggml_tensor * c_a_tmp = ggml_dup(gctx, t_c_abs);
        ggml_tensor * wr_r = ggml_set_rows(gctx, c_r_tmp, st_r, t_idxs);
        ggml_tensor * wr_a = ggml_set_rows(gctx, c_a_tmp, st_a, t_idxs);

        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 256, false);
        ggml_build_forward_expand(gf, out);
        ggml_build_forward_expand(gf, wr_r);
        ggml_build_forward_expand(gf, wr_a);

        ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
        ggml_gallocr_alloc_graph(allocr, gf);
        ggml_status status = ggml_backend_graph_compute(be, gf);
        GGML_ASSERT(status == GGML_STATUS_SUCCESS);

        out_vec.resize(ggml_nelements(out));
        ggml_backend_tensor_get(out, out_vec.data(), 0, ggml_nbytes(out));

        std::vector<ggml_fp16_t> cr_h(ggml_nelements(c_r_tmp));
        std::vector<ggml_fp16_t> ca_h(ggml_nelements(c_a_tmp));
        ggml_backend_tensor_get(c_r_tmp, cr_h.data(), 0, ggml_nbytes(c_r_tmp));
        ggml_backend_tensor_get(c_a_tmp, ca_h.data(), 0, ggml_nbytes(c_a_tmp));
        st_r_vec.resize(cr_h.size());
        st_a_vec.resize(ca_h.size());
        for (size_t i = 0; i < cr_h.size(); ++i) {
            st_r_vec[i] = ggml_fp16_to_fp32(cr_h[i]);
        }
        for (size_t i = 0; i < ca_h.size(); ++i) {
            st_a_vec[i] = ggml_fp16_to_fp32(ca_h[i]);
        }

        ggml_gallocr_free(allocr);
        ggml_free(gctx);
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    };

    ggml_backend_t cpu_be = ggml_backend_dev_init(cpu_dev, nullptr);
    std::vector<float> ref_out, ref_r, ref_a, meta_out, meta_r, meta_a;
    run_on_backend(cpu_be, ggml_backend_dev_buffer_type(cpu_dev), ref_out, ref_r, ref_a);
    run_on_backend(meta_be, meta_buft, meta_out, meta_r, meta_a);

    ggml_backend_free(cpu_be);
    ggml_backend_free(meta_be);

    double max_diff = 0.0;
    for (size_t i = 0; i < ref_out.size(); ++i) {
        max_diff = std::max(max_diff, std::abs((double) ref_out[i] - meta_out[i]));
    }
    for (size_t i = 0; i < ref_r.size(); ++i) {
        max_diff = std::max(max_diff, std::abs((double) ref_r[i] - meta_r[i]));
    }
    for (size_t i = 0; i < ref_a.size(); ++i) {
        max_diff = std::max(max_diff, std::abs((double) ref_a[i] - meta_a[i]));
    }
    const bool ok = max_diff < 1e-4;
    printf("test-solokv-meta (n_tokens=%d, 2 devs): max_abs_diff = %.6e [%s]\n",
            n_tokens, max_diff, ok ? "PASS" : "FAIL");
    return ok;
}

// Independent reference quant/dequant matching Alexios-M/SoloKV (0=fp16, 1=fp8_e4m3fn, 2=int4_g64)
static uint8_t ref_f32_to_fp8e4m3(float x) {
    const float xc = std::min(std::max(x, -448.0f), 448.0f);
    uint32_t bits = 0;
    std::memcpy(&bits, &xc, sizeof(bits));
    const uint32_t sign = ((bits >> 31) & 1u) << 7;
    const float ax = std::fabs(xc);
    uint32_t abits = 0;
    std::memcpy(&abits, &ax, sizeof(abits));
    const int32_t f_exp = (int32_t) ((abits >> 23) & 0xFFu);
    const uint32_t f_mant = abits & 0x7FFFFFu;
    const int32_t sub_q = (int32_t) std::nearbyintf(ax * 512.0f);
    const uint32_t odd = (f_mant >> 20) & 1u;
    const uint32_t m_rounded = f_mant + 0x7FFFFu + odd;
    const int32_t carry = (int32_t) (m_rounded >> 23);
    const int32_t e_fp8 = (f_exp - 120) + carry;
    const int32_t m_fp8 = (int32_t) ((m_rounded >> 20) & 0x7u);
    int32_t norm_byte = std::max(0, std::min(0x7E, (e_fp8 << 3) | m_fp8));
    const int32_t mag = (ax < 0.015625f) ? sub_q : norm_byte;
    return (uint8_t) (sign | (uint32_t) mag);
}

static float ref_fp8e4m3_to_f32(uint8_t u) {
    const uint32_t sign = ((uint32_t) u & 0x80u) << 24;
    const uint32_t exp  = ((uint32_t) u >> 3) & 0x0Fu;
    const uint32_t mant = (uint32_t) u & 0x07u;
    if (exp == 0) {
        const float sub = (float) mant * (1.0f / 512.0f);
        return (u & 0x80u) ? -sub : sub;
    }
    const uint32_t bits = sign | ((exp + 120u) << 23) | (mant << 20);
    float res = 0.0f;
    std::memcpy(&res, &bits, sizeof(res));
    return res;
}

static std::vector<double> ref_quant_dequant(const std::vector<float> & src, int rows, int dim, int qid) {
    std::vector<double> out((size_t) rows * dim, 0.0);
    for (int r = 0; r < rows; ++r) {
        const float * row = src.data() + (size_t) r * dim;
        if (qid == 0) {
            for (int d = 0; d < dim; ++d) {
                const float v = std::min(std::max(row[d], -65504.0f), 65504.0f);
                out[(size_t) r * dim + d] = (double) ggml_fp16_to_fp32(ggml_fp32_to_fp16(v));
            }
        } else if (qid == 1) {
            float amax = 1e-8f;
            for (int d = 0; d < dim; ++d) {
                amax = std::max(amax, std::fabs(row[d]));
            }
            const float sc = ggml_fp16_to_fp32(ggml_fp32_to_fp16(amax / 448.0f));
            const float inv_s = 1.0f / std::max(sc, 1e-12f);
            for (int d = 0; d < dim; ++d) {
                out[(size_t) r * dim + d] = (double) (ref_fp8e4m3_to_f32(ref_f32_to_fp8e4m3(row[d] * inv_s)) * sc);
            }
        } else {
            for (int g = 0; g < dim / 64; ++g) {
                float amax = 1e-8f;
                for (int j = 0; j < 64; ++j) {
                    amax = std::max(amax, std::fabs(row[g * 64 + j]));
                }
                const float sc = ggml_fp16_to_fp32(ggml_fp32_to_fp16(amax / 7.0f));
                const float inv_s = 1.0f / std::max(sc, 1e-12f);
                for (int j = 0; j < 64; ++j) {
                    int32_t q = (int32_t) std::nearbyintf(row[g * 64 + j] * inv_s);
                    q = std::max(-7, std::min(7, q));
                    out[(size_t) r * dim + g * 64 + j] = (double) ((float) q * sc);
                }
            }
        }
    }
    return out;
}

static bool run_fused_case(int r_dim, int d_abs, int qid_rope, int qid_abs, int n_tokens, bool sparse) {
    constexpr int d_rot  = 32; // half=16 > sect_dims=8 to exercise IMRoPE sector wrap
    constexpr int g      = 2;
    constexpr int n_rep  = 3;
    constexpr int n_past = 5;
    constexpr int n_kv   = 8;
    constexpr int n_sel  = 4;
    constexpr int sections[4] = { 4, 2, 2, 0 };
    constexpr float freq_base = 10000.0f;
    const float kq_scale = 1.0f / std::sqrt(64.0f);
    const int n_hist = sparse ? n_sel : n_kv;
    const int32_t sec_arr[3] = { sections[0], sections[1], sections[2] };

    std::mt19937 rng(1234 + r_dim * 3 + d_abs * 5 + qid_rope * 17 + qid_abs * 29 + n_tokens * 41 + (sparse ? 7 : 0));
    auto to_f32 = [](const std::vector<double> & src) {
        std::vector<float> dst(src.size());
        for (size_t i = 0; i < src.size(); ++i) {
            dst[i] = (float) src[i];
        }
        return dst;
    };

    auto stage_r = to_f32(rand_vec(rng, (size_t) n_past * r_dim, 0.8));
    auto stage_a = to_f32(rand_vec(rng, (size_t) n_past * d_abs, 0.8));
    auto q_rot   = to_f32(rand_vec(rng, (size_t) g * n_rep * n_tokens * d_rot, 0.5));
    auto q_tilde = to_f32(rand_vec(rng, (size_t) g * n_rep * n_tokens * d_abs, 0.3));
    auto dk_rope = to_f32(rand_vec(rng, (size_t) g * d_rot * r_dim, 0.2));

    std::vector<int64_t> slots(n_past);
    for (int i = 0; i < n_past; ++i) {
        slots[i] = i;
    }

    std::vector<int32_t> kv_pos(4 * n_kv, 0);
    for (int c = 0; c < n_past; ++c) {
        kv_pos[0 * n_kv + c] = c + 1;
        kv_pos[1 * n_kv + c] = c * 2 + 3;
        kv_pos[2 * n_kv + c] = c * 3 + 5;
        kv_pos[3 * n_kv + c] = c + 1;
    }

    std::vector<int32_t> sel_cells((size_t) n_tokens * n_sel, -1);
    for (int t = 0; t < n_tokens; ++t) {
        sel_cells[(size_t) t * n_sel + 0] = 0;
        sel_cells[(size_t) t * n_sel + 1] = (t % 2 == 0) ? 2 : 3;
        sel_cells[(size_t) t * n_sel + 2] = -1; // dead/sentinel slot
        sel_cells[(size_t) t * n_sel + 3] = 4;
    }

    const ggml_solokv_layout lay = ggml_solokv_get_layout(r_dim, d_abs, qid_rope, qid_abs);
    if (lay.row_bytes % 16 != 0) {
        fprintf(stderr, "row_bytes not 16-byte aligned: %d\n", lay.row_bytes);
        return false;
    }

    // Reference dequantized KV rows
    auto cr_dq = ref_quant_dequant(stage_r, n_past, r_dim, qid_rope);
    auto ca_dq = ref_quant_dequant(stage_a, n_past, d_abs, qid_abs);

    // Reference score, softmax, pv
    std::vector<double> sc_ref((size_t) g * n_rep * n_tokens * n_hist, -std::numeric_limits<double>::infinity());
    std::vector<double> p_ref((size_t) g * n_rep * n_tokens * n_hist, 0.0);
    std::vector<double> pv_ref((size_t) g * n_rep * n_tokens * d_abs, 0.0);

    const int half = d_rot / 2;
    const int sect_dims = sec_arr[0] + sec_arr[1] + sec_arr[2];
    for (int gi = 0; gi < g; ++gi) {
        for (int tok = 0; tok < n_tokens; ++tok) {
            for (int s = 0; s < n_hist; ++s) {
                const int cell = sparse ? sel_cells[(size_t) tok * n_sel + s] : s;
                if (cell < 0 || cell >= n_past) {
                    continue;
                }
                std::vector<double> k_pre(d_rot, 0.0);
                for (int d = 0; d < d_rot; ++d) {
                    double acc = 0.0;
                    for (int i = 0; i < r_dim; ++i) {
                        acc += (double) dk_rope[((size_t) gi * d_rot + d) * r_dim + i] * cr_dq[(size_t) cell * r_dim + i];
                    }
                    k_pre[d] = acc;
                }
                std::vector<double> k_rot(d_rot, 0.0);
                const int32_t pt = kv_pos[0 * n_kv + cell];
                const int32_t py = kv_pos[1 * n_kv + cell];
                const int32_t px = kv_pos[2 * n_kv + cell];
                for (int i = 0; i < half; ++i) {
                    const int sector = i % sect_dims;
                    int32_t p = pt;
                    if ((sector % 3) == 1 && sector < 3 * sec_arr[1]) {
                        p = py;
                    } else if ((sector % 3) == 2 && sector < 3 * sec_arr[2]) {
                        p = px;
                    }
                    const double theta = (double) p * std::pow((double) freq_base, -2.0 * i / (double) d_rot);
                    const double c = std::cos(theta);
                    const double sn = std::sin(theta);
                    k_rot[i]        = k_pre[i] * c - k_pre[i + half] * sn;
                    k_rot[i + half] = k_pre[i] * sn + k_pre[i + half] * c;
                }
                for (int r = 0; r < n_rep; ++r) {
                    const int rt = tok * n_rep + r;
                    double dot_r = 0.0;
                    for (int d = 0; d < d_rot; ++d) {
                        dot_r += (double) q_rot[((size_t) gi * n_rep * n_tokens + rt) * d_rot + d] * k_rot[d];
                    }
                    double dot_a = 0.0;
                    for (int d = 0; d < d_abs; ++d) {
                        dot_a += (double) q_tilde[((size_t) gi * n_rep * n_tokens + rt) * d_abs + d] * ca_dq[(size_t) cell * d_abs + d];
                    }
                    sc_ref[((size_t) gi * n_rep * n_tokens + rt) * n_hist + s] = dot_r * kq_scale + dot_a;
                }
            }
            for (int r = 0; r < n_rep; ++r) {
                const int rt = tok * n_rep + r;
                const size_t base = ((size_t) gi * n_rep * n_tokens + rt) * n_hist;
                double max_v = -std::numeric_limits<double>::infinity();
                for (int s = 0; s < n_hist; ++s) {
                    max_v = std::max(max_v, sc_ref[base + s]);
                }
                double sum = 0.0;
                for (int s = 0; s < n_hist; ++s) {
                    if (std::isfinite(sc_ref[base + s])) {
                        p_ref[base + s] = std::exp(sc_ref[base + s] - max_v);
                        sum += p_ref[base + s];
                    }
                }
                for (int s = 0; s < n_hist; ++s) {
                    const double p = p_ref[base + s] / sum;
                    const int cell = sparse ? sel_cells[(size_t) tok * n_sel + s] : s;
                    if (p == 0.0 || cell < 0 || cell >= n_past) {
                        continue;
                    }
                    for (int d = 0; d < d_abs; ++d) {
                        pv_ref[((size_t) gi * n_rep * n_tokens + rt) * d_abs + d] += p * ca_dq[(size_t) cell * d_abs + d];
                    }
                }
            }
        }
    }

    struct ggml_init_params params = { 64 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * t_kv   = ggml_new_tensor_2d(ctx, GGML_TYPE_I8,  lay.row_bytes, n_kv);
    std::memset(t_kv->data, 0, ggml_nbytes(t_kv));
    ggml_tensor * t_sr   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, r_dim, n_past);
    ggml_tensor * t_sa   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_abs, n_past);
    ggml_tensor * t_slot = ggml_new_tensor_1d(ctx, sparse ? GGML_TYPE_I32 : GGML_TYPE_I64, n_past);
    ggml_tensor * t_qr   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_rot, n_rep * n_tokens, g);
    ggml_tensor * t_qt   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_abs, n_rep * n_tokens, g);
    ggml_tensor * t_dk   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, r_dim, d_rot, g);
    ggml_tensor * t_pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * n_kv);
    ggml_tensor * t_sel  = sparse ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_sel, n_tokens) : nullptr;
    ggml_tensor * t_hmask = sparse ? nullptr : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_kv, 1, 1);

    std::memcpy(t_sr->data,  stage_r.data(), stage_r.size() * sizeof(float));
    std::memcpy(t_sa->data,  stage_a.data(), stage_a.size() * sizeof(float));
    if (sparse) {
        std::vector<int32_t> slots32(n_past);
        for (int i = 0; i < n_past; ++i) slots32[i] = (int32_t) slots[i];
        std::memcpy(t_slot->data, slots32.data(), slots32.size() * sizeof(int32_t));
    } else {
        std::memcpy(t_slot->data, slots.data(), slots.size() * sizeof(int64_t));
    }
    std::memcpy(t_qr->data,  q_rot.data(),   q_rot.size() * sizeof(float));
    std::memcpy(t_qt->data,  q_tilde.data(), q_tilde.size() * sizeof(float));
    std::memcpy(t_dk->data,  dk_rope.data(), dk_rope.size() * sizeof(float));
    std::memcpy(t_pos->data, kv_pos.data(),  kv_pos.size() * sizeof(int32_t));
    if (t_sel) {
        std::memcpy(t_sel->data, sel_cells.data(), sel_cells.size() * sizeof(int32_t));
    }
    if (t_hmask) {
        auto * hm = (float *) t_hmask->data;
        for (int c = 0; c < n_kv; ++c) hm[c] = (c < n_past) ? 0.0f : -INFINITY;
    }

    ggml_tensor * packed = ggml_solokv_pack(ctx, t_kv, t_sr, t_sa, t_slot, qid_rope, qid_abs);
    ggml_tensor * sc     = ggml_solokv_score(ctx, packed, t_qr, t_qt, t_dk, t_pos, t_sel,
            r_dim, d_abs, qid_rope, qid_abs, n_rep, kq_scale, freq_base, sec_arr, GGML_ROPE_TYPE_IMROPE);
    if (t_hmask) {
        sc = ggml_add(ctx, sc, t_hmask);
    }
    ggml_tensor * p      = ggml_soft_max(ctx, sc);
    ggml_tensor * pv     = ggml_solokv_pv(ctx, packed, p, t_sel, d_abs, qid_abs, lay.off_ca, lay.off_cas, n_rep, n_tokens);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, pv);
    ggml_cplan cplan = ggml_graph_plan(gf, 2, nullptr);
    std::vector<uint8_t> work(cplan.work_size);
    cplan.work_data = work.empty() ? nullptr : work.data();
    ggml_status status = ggml_graph_compute(gf, &cplan);
    GGML_ASSERT(status == GGML_STATUS_SUCCESS);

    const float * pv_data = (const float *) pv->data;
    double max_diff = 0.0;
    for (size_t i = 0; i < pv_ref.size(); ++i) {
        max_diff = std::max(max_diff, std::abs((double) pv_data[i] - pv_ref[i]));
    }
    ggml_free(ctx);

    const bool ok = max_diff < 1e-5;
    printf("test-solokv-fused (r=%d, a=%d, q=%d/%d, n_tok=%d, sparse=%d): max_abs_diff = %.6e [%s]\n",
            r_dim, d_abs, qid_rope, qid_abs, n_tokens, (int) sparse, max_diff, ok ? "PASS" : "FAIL");
    return ok;
}

static bool run_fused_backend_case(int qid_rope, int qid_abs, int n_tokens, bool sparse, ggml_backend_dev_t device = nullptr, int r_dim = 64, int d_abs = 128) {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        return false;
    }
    ggml_backend_dev_t devs[2] = { cpu_dev, cpu_dev };
    solokv_meta_ud ud{ 2 };
    ggml_backend_dev_t meta_dev = device ? device : ggml_backend_meta_device(devs, 2, solokv_meta_split_cb, &ud);
    ggml_backend_t meta_be = ggml_backend_dev_init(meta_dev, nullptr);
    ggml_backend_buffer_type_t meta_buft = ggml_backend_dev_buffer_type(meta_dev);

    constexpr int hd     = 64;
    constexpr int d_rot  = 32;
    constexpr int d_nope = hd - d_rot;
    constexpr int g      = 2;
    constexpr int n_rep  = 2;
    constexpr int n_head = g * n_rep;
    constexpr int n_past = 4;
    constexpr int n_kv   = 6;
    constexpr int n_sel  = 4;
    constexpr int32_t sec_arr[3] = { 4, 2, 2 };
    constexpr float freq_base = 10000.0f;
    const float kq_scale = 1.0f / std::sqrt((float) hd);
    const ggml_solokv_layout lay = ggml_solokv_get_layout(r_dim, d_abs, qid_rope, qid_abs);

    std::mt19937 rng(7777 + qid_rope * 11 + qid_abs * 19 + n_tokens * 23 + (sparse ? 5 : 0));
    auto to_f16 = [](const std::vector<double> & src) {
        std::vector<ggml_fp16_t> dst(src.size());
        for (size_t i = 0; i < src.size(); ++i) dst[i] = ggml_fp32_to_fp16((float) src[i]);
        return dst;
    };
    auto to_f32 = [](const std::vector<double> & src) {
        std::vector<float> dst(src.size());
        for (size_t i = 0; i < src.size(); ++i) dst[i] = (float) src[i];
        return dst;
    };

    auto v_dk_rope = to_f16(rand_vec(rng, (size_t) (g * d_rot) * r_dim, 0.2));
    auto v_dk_nope = to_f16(rand_vec(rng, (size_t) g * d_abs * d_nope, 0.2));
    auto v_dv      = to_f16(rand_vec(rng, (size_t) g * hd * d_abs, 0.2));
    auto v_q_pre   = to_f32(rand_vec(rng, (size_t) n_tokens * n_head * hd, 0.5));
    auto v_sr      = to_f32(rand_vec(rng, (size_t) n_past * r_dim, 0.6));
    auto v_sa      = to_f32(rand_vec(rng, (size_t) n_past * d_abs, 0.6));
    std::vector<int64_t> slots(n_past);
    for (int i = 0; i < n_past; ++i) slots[i] = i;
    std::vector<int32_t> kv_pos(4 * n_kv, 0);
    for (int c = 0; c < n_past; ++c) {
        kv_pos[0 * n_kv + c] = c + 1;
        kv_pos[1 * n_kv + c] = c + 2;
        kv_pos[2 * n_kv + c] = c + 3;
        kv_pos[3 * n_kv + c] = c + 1;
    }
    std::vector<int32_t> sel_cells((size_t) n_tokens * n_sel, -1);
    for (int t = 0; t < n_tokens; ++t) {
        sel_cells[(size_t) t * n_sel + 0] = 0;
        sel_cells[(size_t) t * n_sel + 1] = 1;
        sel_cells[(size_t) t * n_sel + 2] = -1;
        sel_cells[(size_t) t * n_sel + 3] = 3;
    }
    std::vector<float> hmask(n_kv, -INFINITY);
    for (int c = 0; c < n_past; ++c) hmask[c] = 0.0f;

    auto run_on = [&](ggml_backend_t be, ggml_backend_buffer_type_t buft, std::vector<float> & out_vec, std::vector<int8_t> & kv_vec) {
        ggml_init_params wp = { ggml_tensor_overhead() * 16, nullptr, true };
        ggml_context * wctx = ggml_init(wp);

        ggml_tensor * t_kv      = ggml_new_tensor_2d(wctx, GGML_TYPE_I8,  lay.row_bytes, n_kv);
        ggml_tensor * t_sr      = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, r_dim, n_past);
        ggml_tensor * t_sa      = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, d_abs, n_past);
        ggml_tensor * t_slot    = ggml_new_tensor_1d(wctx, GGML_TYPE_I64, n_past);
        ggml_tensor * t_dk_rope = ggml_new_tensor_2d(wctx, GGML_TYPE_F16, r_dim, g * d_rot);
        ggml_tensor * t_dk_nope = ggml_new_tensor_3d(wctx, GGML_TYPE_F16, d_nope, d_abs, g);
        ggml_tensor * t_dv      = ggml_new_tensor_3d(wctx, GGML_TYPE_F16, d_abs, hd, g);
        ggml_tensor * t_q_pre   = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, hd, n_head, n_tokens);
        ggml_tensor * t_pos     = ggml_new_tensor_1d(wctx, GGML_TYPE_I32, 4 * n_kv);
        ggml_tensor * t_sel     = sparse ? ggml_new_tensor_2d(wctx, GGML_TYPE_I32, n_sel, n_tokens) : nullptr;
        ggml_tensor * t_hmask   = sparse ? nullptr : ggml_new_tensor_3d(wctx, GGML_TYPE_F32, n_kv, 1, 1);

        ggml_set_name(t_dk_rope, "dk_rope");
        ggml_set_name(t_dk_nope, "dk_nope");
        ggml_set_name(t_dv,      "dv");
        ggml_set_name(t_q_pre,   "q_pre");

        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, buft);
        std::vector<int8_t> zeros(ggml_nbytes(t_kv), 0);
        ggml_backend_tensor_set(t_kv,      zeros.data(),     0, ggml_nbytes(t_kv));
        ggml_backend_tensor_set(t_sr,      v_sr.data(),      0, ggml_nbytes(t_sr));
        ggml_backend_tensor_set(t_sa,      v_sa.data(),      0, ggml_nbytes(t_sa));
        ggml_backend_tensor_set(t_slot,    slots.data(),     0, ggml_nbytes(t_slot));
        ggml_backend_tensor_set(t_dk_rope, v_dk_rope.data(), 0, ggml_nbytes(t_dk_rope));
        ggml_backend_tensor_set(t_dk_nope, v_dk_nope.data(), 0, ggml_nbytes(t_dk_nope));
        ggml_backend_tensor_set(t_dv,      v_dv.data(),      0, ggml_nbytes(t_dv));
        ggml_backend_tensor_set(t_q_pre,   v_q_pre.data(),   0, ggml_nbytes(t_q_pre));
        ggml_backend_tensor_set(t_pos,     kv_pos.data(),    0, ggml_nbytes(t_pos));
        if (t_sel)   ggml_backend_tensor_set(t_sel,   sel_cells.data(), 0, ggml_nbytes(t_sel));
        if (t_hmask) ggml_backend_tensor_set(t_hmask, hmask.data(),     0, ggml_nbytes(t_hmask));

        ggml_init_params gp = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
        ggml_context * gctx = ggml_init(gp);

        auto to_g3d = [&](ggml_tensor * x, int64_t dim) -> ggml_tensor * {
            x = ggml_cont(gctx, x);
            x = ggml_reshape_4d(gctx, x, dim, n_rep, g, n_tokens);
            x = ggml_cont(gctx, ggml_permute(gctx, x, 0, 1, 3, 2));
            return ggml_reshape_3d(gctx, x, dim, n_rep * n_tokens, g);
        };

        ggml_tensor * kv_tmp = ggml_dup(gctx, t_kv);
        ggml_tensor * packed = ggml_solokv_pack(gctx, kv_tmp, t_sr, t_sa, t_slot, qid_rope, qid_abs);

        ggml_tensor * q_rot   = ggml_cont(gctx, ggml_view_3d(gctx, t_q_pre, d_rot, n_head, n_tokens, t_q_pre->nb[1], t_q_pre->nb[2], 0));
        ggml_tensor * q_nope  = ggml_cont(gctx, ggml_view_3d(gctx, t_q_pre, d_nope, n_head, n_tokens, t_q_pre->nb[1], t_q_pre->nb[2], d_rot * ggml_element_size(t_q_pre)));
        ggml_tensor * q_tilde = ggml_mul_mat(gctx, t_dk_nope, to_g3d(q_nope, d_nope));
        ggml_tensor * dk_3d   = ggml_reshape_3d(gctx, t_dk_rope, r_dim, d_rot, g);

        ggml_tensor * sc = ggml_solokv_score(gctx, packed, to_g3d(q_rot, d_rot), q_tilde, dk_3d, t_pos, t_sel,
                r_dim, d_abs, qid_rope, qid_abs, n_rep, kq_scale, freq_base, sec_arr, GGML_ROPE_TYPE_IMROPE);
        if (t_hmask) {
            sc = ggml_add(gctx, sc, t_hmask);
        }
        ggml_tensor * p       = ggml_soft_max(gctx, sc);
        ggml_tensor * c_bar   = ggml_solokv_pv(gctx, packed, p, t_sel, d_abs, qid_abs, lay.off_ca, lay.off_cas, n_rep, n_tokens);
        ggml_tensor * ao_hist = ggml_mul_mat(gctx, t_dv, c_bar);

        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 128, false);
        ggml_set_output(kv_tmp);
        ggml_set_output(ao_hist);
        ggml_build_forward_expand(gf, ao_hist);

        ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
        ggml_gallocr_alloc_graph(allocr, gf);
        ggml_status status = ggml_backend_graph_compute(be, gf);
        GGML_ASSERT(status == GGML_STATUS_SUCCESS);

        out_vec.resize(ggml_nelements(ao_hist));
        ggml_backend_tensor_get(ao_hist, out_vec.data(), 0, ggml_nbytes(ao_hist));
        kv_vec.resize(ggml_nbytes(kv_tmp));
        ggml_backend_tensor_get(kv_tmp, kv_vec.data(), 0, ggml_nbytes(kv_tmp));

        ggml_gallocr_free(allocr);
        ggml_free(gctx);
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    };

    ggml_backend_t cpu_be = ggml_backend_dev_init(cpu_dev, nullptr);
    std::vector<float> ref_out, meta_out;
    std::vector<int8_t> ref_kv, meta_kv;
    run_on(cpu_be, ggml_backend_dev_buffer_type(cpu_dev), ref_out, ref_kv);
    run_on(meta_be, meta_buft, meta_out, meta_kv);
    ggml_backend_free(cpu_be);
    ggml_backend_free(meta_be);

    double max_diff = 0.0;
    for (size_t i = 0; i < ref_out.size(); ++i) {
        const double diff = std::abs((double) ref_out[i] - meta_out[i]);
        max_diff = std::isfinite(diff) ? std::max(max_diff, diff) : INFINITY;
    }
    const bool kv_exact = (ref_kv == meta_kv);
    // Vulkan matmuls may round activations and outputs to F16.
    float peak = 0.0f;
    for (float v : ref_out) {
        peak = std::max(peak, std::abs(v));
    }
    const bool ok = (max_diff <= (device ? 0.005 * peak : 0.0)) && kv_exact;
    printf("test-solokv-fused-%s (q=%d/%d, n_tok=%d, sparse=%d): max_abs_diff = %.6e, kv_exact = %d [%s]\n",
            ggml_backend_dev_name(meta_dev), qid_rope, qid_abs, n_tokens, (int) sparse, max_diff, (int) kv_exact, ok ? "PASS" : "FAIL");
    return ok;
}

static bool run_int4_pv_case(ggml_backend_dev_t device, int n_tokens, int d_abs = 960) {
    constexpr int n_sel = 515;
    constexpr int n_kv = 521;
    constexpr int n_rep = 8;
    constexpr int n_groups = 2;
    const ggml_solokv_layout layout = ggml_solokv_get_layout(64, d_abs, 1, 2);
    std::vector<uint8_t> packed(n_kv * layout.row_bytes);
    std::vector<float> probs((size_t) n_sel * n_rep * n_tokens * n_groups);
    std::vector<int32_t> cells((size_t) n_sel * n_tokens);

    for (int c = 0; c < n_kv; ++c) {
        uint8_t * row = packed.data() + c * layout.row_bytes;
        for (int d = 0; d < d_abs / 2; ++d) {
            row[layout.off_ca + d] = (uint8_t) ((d * 13 + c * 9) % 256);
        }
        for (int g = 0; g < d_abs / 64; ++g) {
            const ggml_fp16_t scale = ggml_fp32_to_fp16((float) (1 + (c + g) % 7) / 32);
            std::memcpy(row + layout.off_cas + g * sizeof(scale), &scale, sizeof(scale));
        }
    }
    for (size_t i = 0; i < probs.size(); ++i) {
        probs[i] = (float) ((i * 13) % 11) / (n_sel * 5);
    }
    for (int t = 0; t < n_tokens; ++t) {
        for (int i = 0; i < n_sel; ++i) {
            cells[t * n_sel + i] = i % 7 == 2 ? -1 : (i + 13 * t) % n_kv;
        }
    }

    const auto run = [&](ggml_backend_dev_t dev, std::vector<float> & output) {
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        ggml_context * ctx = ggml_init({
            4 * ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false), nullptr, true
        });
        ggml_tensor * kv = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, layout.row_bytes, n_kv);
        ggml_tensor * p = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_sel, n_rep * n_tokens, n_groups);
        ggml_tensor * sel = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_sel, n_tokens);
        ggml_tensor * pv = ggml_solokv_pv(ctx, kv, p, sel, d_abs, 2, layout.off_ca, layout.off_cas, n_rep, n_tokens);
        ggml_cgraph * graph = ggml_new_graph_custom(ctx, 8, false);
        ggml_build_forward_expand(graph, pv);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(kv, packed.data(), 0, ggml_nbytes(kv));
        ggml_backend_tensor_set(p, probs.data(), 0, ggml_nbytes(p));
        ggml_backend_tensor_set(sel, cells.data(), 0, ggml_nbytes(sel));
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        output.resize(ggml_nelements(pv));
        ggml_backend_tensor_get(pv, output.data(), 0, ggml_nbytes(pv));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ggml_backend_free(backend);
    };

    std::vector<float> reference, actual;
    run(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), reference);
    run(device, actual);
    float max_diff = 0.0f;
    for (size_t i = 0; i < actual.size(); ++i) {
        const float diff = std::abs(reference[i] - actual[i]);
        max_diff = std::isfinite(diff) ? std::max(max_diff, diff) : INFINITY;
    }
    // Tiled score/PV kernels round probabilities and unpacked values to F16.
    const float tolerance = n_tokens >= 2 ? 3e-5f : 3e-6f;
    const bool ok = max_diff <= tolerance;
    printf("test-solokv-int4-pv-%s (n_tok=%d, d_abs=%d, n_sel=%d): max_abs_diff = %.6e [%s]\n",
            ggml_backend_dev_name(device), n_tokens, d_abs, n_sel, max_diff, ok ? "PASS" : "FAIL");
    return ok;
}

static bool run_int4_score_case(ggml_backend_dev_t device, int n_tokens, int d_abs = 960, int r_dim = 64) {
    constexpr int n_kv = 37;
    constexpr int n_sel = 131;
    constexpr int n_rep = 8;
    constexpr int n_groups = 2;
    constexpr int d_rot = 64;
    const ggml_solokv_layout layout = ggml_solokv_get_layout(r_dim, d_abs, 1, 2);
    const auto run = [&](ggml_backend_dev_t dev, std::vector<float> & output) {
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        ggml_context * ctx = ggml_init({
            7 * ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false), nullptr, true
        });
        ggml_tensor * kv = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, layout.row_bytes, n_kv);
        ggml_tensor * qr = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_rot, n_rep * n_tokens, n_groups);
        ggml_tensor * qt = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_abs, n_rep * n_tokens, n_groups);
        ggml_tensor * dk = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, r_dim, d_rot, n_groups);
        ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_kv);
        ggml_tensor * sel = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_sel, n_tokens);
        ggml_tensor * score = ggml_solokv_score(ctx, kv, qr, qt, dk, pos, sel,
            r_dim, d_abs, 1, 2, n_rep, 0.125f, 10000.0f, nullptr, GGML_ROPE_TYPE_NEOX);
        ggml_cgraph * graph = ggml_new_graph_custom(ctx, 8, false);
        ggml_build_forward_expand(graph, score);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

        std::vector<uint8_t> packed(n_kv * layout.row_bytes);
        std::mt19937 rng(1837);
        const ggml_fp16_t scale = ggml_fp32_to_fp16(0.025f);
        for (int c = 0; c < n_kv; ++c) {
            uint8_t * row = packed.data() + c * layout.row_bytes;
            for (int d = 0; d < r_dim; ++d) {
                row[layout.off_cr + d] = (uint8_t) (rng() % 100);
            }
            for (int d = 0; d < d_abs / 2; ++d) {
                row[layout.off_ca + d] = (uint8_t) rng();
            }
            std::memcpy(row + layout.off_crs, &scale, sizeof(scale));
            for (int g = 0; g < d_abs / 64; ++g) {
                std::memcpy(row + layout.off_cas + g * sizeof(scale), &scale, sizeof(scale));
            }
        }
        ggml_backend_tensor_set(kv, packed.data(), 0, ggml_nbytes(kv));
        for (ggml_tensor * t : { qr, qt }) {
            const auto values = rand_vec(rng, ggml_nelements(t), 0.25);
            std::vector<float> data(values.size());
            std::transform(values.begin(), values.end(), data.begin(), [](double v) { return (float) v; });
            ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
        }
        const auto weights = rand_vec(rng, ggml_nelements(dk), 0.25);
        std::vector<ggml_fp16_t> weights_f16(weights.size());
        std::transform(weights.begin(), weights.end(), weights_f16.begin(), [](double v) {
            return ggml_fp32_to_fp16((float) v);
        });
        ggml_backend_tensor_set(dk, weights_f16.data(), 0, ggml_nbytes(dk));
        std::vector<int32_t> positions(n_kv);
        for (int i = 0; i < n_kv; ++i) {
            positions[i] = 32768 + i;
        }
        std::vector<int32_t> cells(n_sel * n_tokens);
        for (int i = 0; i < n_sel * n_tokens; ++i) {
            cells[i] = (n_tokens >= 16 && i < n_sel) || i % 9 == 0 ? -1 : (i * 7) % n_kv;
        }
        ggml_backend_tensor_set(pos, positions.data(), 0, ggml_nbytes(pos));
        ggml_backend_tensor_set(sel, cells.data(), 0, ggml_nbytes(sel));
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        output.resize(ggml_nelements(score));
        ggml_backend_tensor_get(score, output.data(), 0, ggml_nbytes(score));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ggml_backend_free(backend);
    };

    std::vector<float> reference, actual;
    run(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), reference);
    run(device, actual);
    float max_diff = 0.0f;
    for (size_t i = 0; i < actual.size(); ++i) {
        if (reference[i] == -INFINITY && actual[i] == -INFINITY) {
            continue;
        }
        const float diff = std::abs(reference[i] - actual[i]);
        max_diff = std::isfinite(diff) ? std::max(max_diff, diff) : INFINITY;
    }
    const bool ok = max_diff <= 0.002f;
    printf("test-solokv-int4-score-%s (n_tok=%d, r_dim=%d, d_abs=%d): max_abs_diff = %.6e [%s]\n",
            ggml_backend_dev_name(device), n_tokens, r_dim, d_abs, max_diff, ok ? "PASS" : "FAIL");
    return ok;
}

int main() {
    ggml_backend_load_all();
    bool ok = true;
    ok &= run_case(1, false);
    ok &= run_case(1, true);
    ok &= run_case(4, false);
    ok &= run_case(4, true);
    ok &= run_meta_case(1);
    ok &= run_meta_case(4);

    // Phase 3 fused ops across all 4 tiers, dense/sparse, n_tokens 1/4
    for (bool sparse : { false, true }) {
        for (int nt : { 1, 4 }) {
            ok &= run_fused_case(64, 128, 0, 0, nt, sparse);
            ok &= run_fused_case(64, 128, 0, 1, nt, sparse);
            ok &= run_fused_case(64, 128, 1, 2, nt, sparse);
            ok &= run_fused_case(64,  64, 1, 2, nt, sparse);
        }
    }
    ok &= run_fused_backend_case(0, 0, 1, false);
    ok &= run_fused_backend_case(1, 2, 4, true);
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t device = ggml_backend_dev_get(i);
        const char * name = ggml_backend_dev_name(device);
        if (std::strncmp(name, "CUDA", 4) == 0 || std::strncmp(name, "Vulkan", 6) == 0) {
            ok &= run_fused_backend_case(0, 0, 1, false, device);
            ok &= run_fused_backend_case(1, 2, 4, true, device);
            ok &= run_fused_backend_case(1, 2, 16, true, device, 192, 1856);
        }
        if (std::strncmp(name, "CUDA", 4) == 0 || std::strncmp(name, "Vulkan", 6) == 0) {
            for (int n_tokens : { 2, 8, 16 }) {
                ok &= run_int4_score_case(device, n_tokens);
            }
            for (int d_abs : { 256, 640, 1856 }) {
                ok &= run_int4_score_case(device, 8, d_abs);
            }
            for (int n_tokens : { 2, 8, 16 }) {
                ok &= run_int4_score_case(device, n_tokens, 1856, 192);
            }
            for (int n_tokens : { 2, 4, 16 }) {
                ok &= run_int4_pv_case(device, n_tokens);
            }
            for (int d_abs : { 256, 1856 }) {
                ok &= run_int4_pv_case(device, 8, d_abs);
                ok &= run_int4_pv_case(device, 32, d_abs);
            }
        }
    }
    return ok ? 0 : 1;
}
