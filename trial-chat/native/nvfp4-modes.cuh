// SPDX-License-Identifier: MIT
// Included in ggml-cuda.cu only for the NVFP4 precision plugin.
extern "C" __declspec(dllexport) int heretic_nvfp4_mode() {
    // The process owns one CUDA backend. A captured graph and GGML's MMQ
    // precision cache must keep the same mode for their entire lifetime.
    static const int mode = [] {
        const char * env = std::getenv("HERETIC_NVFP4_MODE");
        const std::string value = env ? env : "";
        return value == "W4A4" ? 4 : value == "W4A8" ? 8 : value == "W4A16" ? 16 : 0;
    }();
    return mode;
}

struct heretic_nvfp4_strides {
    size_t row, channel, batch;
};

// One warp owns an output element. Both routing and input broadcast stay
// on the GPU, including single-token decode. Weights stay packed in VRAM.
template<bool routed>
static __global__ void heretic_nvfp4_dot_bf16(
        const char * __restrict__ weights, const char * __restrict__ activations,
        const char * __restrict__ ids, char * __restrict__ dst,
        heretic_nvfp4_strides ws, heretic_nvfp4_strides as, heretic_nvfp4_strides ds,
        size_t id_slot, size_t id_token, int nblocks, int rows, int slots, int channels,
        int batches, int input_slots, int repeat2, int repeat3) {
    static_assert(QK_NVFP4 == 64 && QK_NVFP4_SUB == 16 && sizeof(block_nvfp4) == 36);
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;

    const int lane = threadIdx.x;
    const int sub = lane / 8;
    const int k = sub * 16 + lane % 8;
    for (int z = blockIdx.z; z < channels * batches; z += gridDim.z) {
        const int channel = z % channels;
        const int batch = z / channels;
        for (int slot = blockIdx.y; slot < slots; slot += gridDim.y) {
            // MUL_MAT_ID: gate/up broadcast a single input to all selected
            // experts, down projections read the input of the selected slot.
            const int group = routed ? *reinterpret_cast<const int32_t *>(
                ids + slot * id_slot + channel * id_token) : channel / repeat2;
            auto * out = reinterpret_cast<float *>(dst + slot * ds.row + channel * ds.channel + batch * ds.batch);
            if (routed && group < 0) {
                // GGML reserves -1 for a skipped expert.
                if (lane == 0) out[row] = 0.0f;
                continue;
            }
            const int input = routed ? slot % input_slots : slot;
            const auto * w = reinterpret_cast<const block_nvfp4 *>(
                weights + row * ws.row + group * ws.channel + (batch / repeat3) * ws.batch);
            const auto * a = reinterpret_cast<const nv_bfloat16 *>(
                activations + input * as.row + channel * as.channel + batch * as.batch);

            float sum = 0.0f;
            // The GGML FP4 table has doubled values. Its UE4M3 decoder
            // already divides by two. Each byte packs positions j and j+8.
            #pragma unroll 4
            for (int b = 0; b < nblocks; ++b) {
                const uint8_t q = w[b].qs[lane];
                const float scale = ggml_cuda_ue4m3_to_fp32(w[b].d[sub]);
                const float lo = __bfloat162float(a[b * QK_NVFP4 + k]);
                const float hi = __bfloat162float(a[b * QK_NVFP4 + k + 8]);
                sum += scale * (kvalues_mxfp4[q & 15] * lo + kvalues_mxfp4[q >> 4] * hi);
            }
            sum = warp_reduce_sum<32, true>(sum);
            if (lane == 0) out[row] = sum;
        }
    }
}

static void heretic_nvfp4_bf16(ggml_backend_cuda_context & ctx, const ggml_tensor * w,
        const ggml_tensor * a, const ggml_tensor * ids, ggml_tensor * dst) {
    GGML_ASSERT(w->ne[0] == a->ne[0] && w->ne[0] % QK_NVFP4 == 0 && w->nb[0] == sizeof(block_nvfp4));
    GGML_ASSERT(a->nb[0] == ggml_type_size(a->type) && dst->nb[0] == sizeof(float));
    GGML_ASSERT(!ids || (ids->type == GGML_TYPE_I32 && dst->ne[3] == 1));
    cudaStream_t stream = ctx.stream();
    const heretic_nvfp4_strides ws = {w->nb[1], w->nb[2], w->nb[3]};
    const heretic_nvfp4_strides ds = {dst->nb[1], dst->nb[2], dst->nb[3]};
    heretic_nvfp4_strides as = {a->nb[1], a->nb[2], a->nb[3]};
    const char * data = static_cast<const char *>(a->data);
    ggml_cuda_pool_alloc<nv_bfloat16> rounded(ctx.pool());
    if (a->type != GGML_TYPE_BF16) {
        // Round once per input, preserving any source view strides.
        rounded.alloc(ggml_nelements(a));
        if (ggml_is_contiguous(a)) {
            ggml_get_to_bf16_cuda(a->type)(data, rounded.get(), ggml_nelements(a), stream);
        } else {
            ggml_get_to_bf16_nc_cuda(a->type)(data, rounded.get(), a->ne[0], a->ne[1], a->ne[2], a->ne[3],
                as.row / a->nb[0], as.channel / a->nb[0], as.batch / a->nb[0], stream);
        }
        CUDA_CHECK(cudaGetLastError());
        data = reinterpret_cast<const char *>(rounded.get());
        as.row = a->ne[0] * sizeof(nv_bfloat16);
        as.channel = as.row * a->ne[1];
        as.batch = as.channel * a->ne[2];
    }
    constexpr int warps = 4;
    const dim3 threads(32, warps);
    const dim3 blocks((dst->ne[0] + warps - 1) / warps, std::min<int64_t>(65535, dst->ne[1]),
                      std::min<int64_t>(65535, dst->ne[2] * dst->ne[3]));
    const auto launch = [&](auto routed) {
        heretic_nvfp4_dot_bf16<decltype(routed)::value><<<blocks, threads, 0, stream>>>(
            static_cast<const char *>(w->data), data, ids ? static_cast<const char *>(ids->data) : nullptr,
            static_cast<char *>(dst->data), ws, as, ds, ids ? ids->nb[0] : 0, ids ? ids->nb[1] : 0,
            w->ne[0] / QK_NVFP4, dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3], a->ne[1],
            ids ? 1 : a->ne[2] / w->ne[2], a->ne[3] / w->ne[3]);
    };
    if (ids) launch(std::true_type{});
    else     launch(std::false_type{});
    CUDA_CHECK(cudaGetLastError());
}

// Returning true means the unscaled output was written. The caller still
// applies GGML's per-tensor, per-channel or per-expert weight scale once.
static bool heretic_nvfp4_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w = dst->src[0];
    if (w->type != GGML_TYPE_NVFP4) return false;
    const ggml_tensor * a = dst->src[1];
    const ggml_tensor * ids = dst->op == GGML_OP_MUL_MAT_ID ? dst->src[2] : nullptr;
    GGML_ASSERT((a->type == GGML_TYPE_F32 || a->type == GGML_TYPE_BF16) && dst->type == GGML_TYPE_F32);
    const int mode = heretic_nvfp4_mode();
    if (mode == 16) {
        heretic_nvfp4_bf16(ctx, w, a, ids, dst);
        return true;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_prec prec = ggml_cuda_mmq_get_prec_src1(w->type, ggml_prec_get_src(dst, 1), cc);
    if (mode == 4) {
        // MMVQ and routed few-row MMQ use Q8 even when Q4 was requested.
        // Use the full Blackwell MMQ kernel at every batch size instead.
        GGML_ASSERT(prec == GGML_PREC_Q4 && blackwell_mma_available(cc));
        ggml_cuda_mul_mat_q(ctx, w, a, ids, dst);
        return true;
    }
    GGML_ASSERT(mode == 8 && prec == GGML_PREC_Q8);
    return false;
}
