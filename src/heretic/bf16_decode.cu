// SPDX-License-Identifier: AGPL-3.0-or-later
// A warp restores 256 contiguous BF16 bit patterns. The seven-entry table
// and sign/fraction stream are read as integers, with no denormal handling.
extern "C" __global__ void unpack_bf16(const unsigned char *src, unsigned short *dst, unsigned n,
                                      unsigned stride, unsigned short *dst1,
                                      unsigned short *dst2, unsigned short *dst3) {
    src += stride * blockIdx.y;
    if (blockIdx.y) dst = blockIdx.y == 1 ? dst1 : (blockIdx.y == 2 ? dst2 : dst3);
    const unsigned lane = threadIdx.x & 31;
    const unsigned group = (blockIdx.x * blockDim.x + threadIdx.x);
    const unsigned i = group*8;
    if (i >= n) return; // n is a multiple of 256, so all lanes agree.
    const unsigned char *sign = src+16;
    const unsigned char *codes = sign+n;
    const unsigned *offsets = (const unsigned *)(codes+n/8*3);
    const unsigned char *literal = (const unsigned char *)(offsets+n/256);
    const unsigned *words = (const unsigned *)(codes + (group*3 & ~3u));
    unsigned bits = __funnelshift_r(words[0], words[1], (group*3 & 3u)*8);
    const unsigned escapes = __popc(bits & (bits>>1) & (bits>>2) & 0x249249u);
    unsigned scan = escapes;
    #pragma unroll
    for (unsigned j=1; j<32; j*=2) {
        const unsigned before = __shfl_up_sync(0xffffffffu, scan, j);
        if (lane >= j) scan += before;
    }
    unsigned cursor = offsets[group/32] + scan - escapes;
    const unsigned t0 = *(const unsigned *)src, t1 = *(const unsigned *)(src+4);
    const unsigned mask = bits & (bits>>1) & (bits>>2) & 0x249249u;
    const unsigned long long low = *(const unsigned long long *)(sign+i);
    unsigned out[4] = {};
    #pragma unroll
    for (unsigned j=0; j<8; ++j) {
        const unsigned raw = (low >> (j*8)) & 255;
        const unsigned code = (bits >> (j*3)) & 7;
        const unsigned index = cursor + __popc(mask & ((1u << (j*3)) - 1));
        // measure() guarantees a padding byte after the last exponent.
        const unsigned exp = code == 7 ? literal[index] : (__byte_perm(t0,t1,code) & 255);
        unsigned w = (raw & 127) | ((raw & 128)<<8) | (exp<<7);
        out[j/2] |= w<<((j&1)*16);
    }
    *(uint4 *)(dst+i) = make_uint4(out[0],out[1],out[2],out[3]);
}
