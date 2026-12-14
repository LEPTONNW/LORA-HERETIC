// SPDX-License-Identifier: MIT
// Included only in the sm_120a IQ prefill plugin, after the MMQ precision helpers.
#include <cuda_fp4.h>

static constexpr int iq_prefill_min_tokens = 128;
extern "C" __declspec(dllexport) int heretic_iq_prefill_min_tokens() {
    return iq_prefill_min_tokens;
}

// Decode two adjacent IQ vectors per thread. A common power of two moves the
// small weight scales into E4M3's normal range. MMQ removes it at write-back.
template<ggml_type type>
static __global__ void heretic_pack_iq(const void * __restrict__ data,
        block_nvfp4 * __restrict__ packed, float * tensor_scale, int groups) {
    static_assert(QK_K == 256 && QK_NVFP4 == 64 && QK_NVFP4_SUB == 16);
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    constexpr float gain = 256.0f;
    if (g == 0) *tensor_scale = 1.0f / gain;
    const int b = g / 16, i = (g % 16) / 2, offset = 2 * (g & 1);
    float values[16];
    float peak = 0.0f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int l = offset + j, u = 4*i + l;
        uint64_t grid;
        uint8_t signs;
        float d;
        if constexpr (type == GGML_TYPE_IQ2_S) {
            const auto & x = static_cast<const block_iq2_s *>(data)[b];
            grid = iq2s_grid[x.qs[u] | (((x.qh[i] >> (2*l)) & 3) << 8)];
            signs = x.qs[32 + u];
            d = float(x.d) * (0.5f + ((x.scales[i] >> (4*(l/2))) & 15)) * (gain/4);
        } else {
            static_assert(type == GGML_TYPE_IQ3_S);
            const auto & x = static_cast<const block_iq3_s *>(data)[b];
            const int h = x.qh[i] >> (2*l);
            grid = uint64_t(iq3s_grid[x.qs[2*u] | ((h & 1) << 8)]) |
                (uint64_t(iq3s_grid[x.qs[2*u+1] | ((h & 2) << 7)]) << 32);
            signs = x.signs[u];
            d = float(x.d) * (1 + 2*((x.scales[i/2] >> (4*(i%2))) & 15)) * gain;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float v = d * float((grid >> (8*k)) & 255);
            values[8*j+k] = (signs & (1 << k)) ? -v : v;
            peak = fmaxf(peak, fabsf(v));
        }
    }
    auto & out = packed[g / 4];
    const int sub = g % 4;
    const uint8_t code = ggml_cuda_fp32_to_ue4m3(peak / 6.0f);
    out.d[sub] = code;
    // GGML's decoder includes a factor of 1/2 for its doubled integer FP4 LUT.
    const float scale = ggml_cuda_ue4m3_to_fp32(code);
    const float inv = scale > 0 ? 0.5f / scale : 0.0f;
#pragma unroll
    for (int k = 0; k < 8; k += 2) {
        const __nv_fp4x4_e2m1 q(make_float4(values[k]*inv, values[k+8]*inv,
                                             values[k+1]*inv, values[k+9]*inv));
        out.qs[8*sub+k]   = uint8_t(q.__x);
        out.qs[8*sub+k+1] = uint8_t(q.__x >> 8);
    }
}

static bool heretic_iq_prefill(ggml_backend_cuda_context & ctx, const ggml_tensor * w,
        const ggml_tensor * a, ggml_tensor * dst) {
    if ((w->type != GGML_TYPE_IQ2_S && w->type != GGML_TYPE_IQ3_S) ||
        a->ne[1] < iq_prefill_min_tokens || !ggml_is_matrix(w) || !ggml_is_matrix(a) ||
        w->ne[0] % QK_K != 0 || !ggml_is_contiguous(w) ||
        ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
        ggml_cuda_mmq_get_prec(GGML_PREC_UNDEFINED) != GGML_PREC_Q4 ||
        !blackwell_mma_available(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) return false;

    const int64_t n = ggml_nelements(w);
    // Bound temporary storage even when a large vocabulary matrix is quantized.
    if (n <= 0 || n > 256LL * 1024 * 1024) return false;
    const int groups = int(n / QK_NVFP4_SUB);
    const size_t tail = GGML_PAD(w->ne[0], MATRIX_ROW_PADDING) - w->ne[0];
    ggml_cuda_pool_alloc<block_nvfp4> buf(ctx.pool(), (n + tail) / QK_NVFP4);
    ggml_cuda_pool_alloc<float> unit(ctx.pool(), 1);
    const cudaStream_t stream = ctx.stream();
    if (tail) {
        CUDA_CHECK(cudaMemsetAsync(buf.get() + n/QK_NVFP4, 0, tail/QK_NVFP4 * sizeof(block_nvfp4), stream));
    }
    constexpr int threads = 128;
    const int blocks = (groups + threads - 1) / threads;
    if (w->type == GGML_TYPE_IQ2_S) {
        heretic_pack_iq<GGML_TYPE_IQ2_S><<<blocks, threads, 0, stream>>>(w->data, buf.get(), unit.get(), groups);
    } else {
        heretic_pack_iq<GGML_TYPE_IQ3_S><<<blocks, threads, 0, stream>>>(w->data, buf.get(), unit.get(), groups);
    }
    CUDA_CHECK(cudaGetLastError());

    // Only descriptors are copied. The original weights remain resident for
    // short batches and MMVQ. The nested NVFP4 call cannot re-enter this path.
    ggml_tensor tmp = *w;
    tmp.type = GGML_TYPE_NVFP4;
    tmp.data = buf.get();
    tmp.nb[0] = sizeof(block_nvfp4);
    tmp.nb[1] = tmp.nb[0] * (tmp.ne[0] / QK_NVFP4);
    tmp.nb[2] = tmp.nb[3] = tmp.nb[1] * tmp.ne[1];
    ggml_tensor scale = {};
    scale.type = GGML_TYPE_F32;
    scale.data = unit.get();
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        scale.ne[i] = 1;
        scale.nb[i] = sizeof(float);
    }
    ggml_cuda_mm_fusion_args_host args = {};
    args.x_scale = &scale;
    args.prec_src1 = GGML_PREC_Q4;
    ggml_cuda_mul_mat_q(ctx, &tmp, a, nullptr, dst, &args);
    return true;
}
