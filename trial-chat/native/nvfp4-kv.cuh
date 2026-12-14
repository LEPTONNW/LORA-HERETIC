// SPDX-License-Identifier: MIT
// b12977 GGML SET_ROWS stores a unit tensor scale. Each 64-element block has
// four E4M3 scales and 32 bytes of paired E2M1 lanes (j and j+8).
static __device__ void quantize_f32_nvfp4_block(const float * __restrict__ x, block_nvfp4 * __restrict__ y) {
    static_assert(QK_NVFP4 == 64 && QK_NVFP4_SUB == 16 && sizeof(block_nvfp4) == 36);
    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        const float * p = x + 16*sub;
        float peak = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            peak = fmaxf(peak, fabsf(p[j]));
        }
        #if defined(BLACKWELL_MMA_AVAILABLE)
        const uint8_t scale = ggml_cuda_fp32_to_ue4m3(peak / 6.0f);
        #else
        // UE4M3 decoded by GGML includes the half factor for its FP4 LUT.
        // Search the positive codes when hardware FP8 conversion is absent.
        const float target = peak / 12.0f;
        unsigned lo_code = 0, hi_code = 126;
        #pragma unroll
        for (int bit = 0; bit < 7; ++bit) {
            const unsigned mid = (lo_code + hi_code) / 2;
            if (ggml_cuda_ue4m3_to_fp32(mid) < target) lo_code = mid;
            else hi_code = mid;
        }
        const float left = target - ggml_cuda_ue4m3_to_fp32(lo_code);
        const float right = ggml_cuda_ue4m3_to_fp32(hi_code) - target;
        const uint8_t scale = (left < right || (left == right && !(lo_code & 1))) ? lo_code : hi_code;
        #endif
        y->d[sub] = scale;
        const float d = ggml_cuda_ue4m3_to_fp32(scale);
        const float inv = d > 0.0f ? 0.5f / d : 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t lo = ggml_cuda_float_to_fp4_e2m1(p[j], inv);
            const uint8_t hi = ggml_cuda_float_to_fp4_e2m1(p[j+8], inv);
            y->qs[8*sub+j] = lo | (hi << 4);
        }
    }
}
