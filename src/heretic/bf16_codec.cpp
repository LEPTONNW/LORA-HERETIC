// SPDX-License-Identifier: AGPL-3.0-or-later
// Immutable, in-memory BF16 tiles. No float conversions, even for NaNs.
// A tile holds N sign+fraction bytes, 3N/8 bytes of exponent codes, N/256
// little-endian escape offsets, and a variable number of literal exponents.
// A 16-byte prefix holds the seven most frequent exponents. Code 7 escapes.
#include <cstdint>
#include <cstring>

using B = uint8_t;
using U = uint32_t;
using W = uint16_t;

extern "C" __declspec(dllexport) U measure(const W *src, U n, B *table) {
    U hist[4][256] = {};
    for (U i = 0; i < n; i += 4) {
        for (U k = 0; k < 4; ++k) ++hist[k][(src[i+k] >> 7) & 255];
    }
    for (U j = 0; j < 256; ++j)
        hist[0][j] += hist[1][j] + hist[2][j] + hist[3][j];
    U escapes = n;
    for (U k = 0; k < 7; ++k) {
        U best = 0;
        for (U j = 1; j < 256; ++j)
            if (hist[0][j] > hist[0][best]) best = j;
        table[k] = B(best);
        escapes -= hist[0][best];
        hist[0][best] = 0;
    }
    // Also allows one speculative write at the end of the literal stream.
    return (16 + n + n/8*3 + n/256*4 + escapes + 16) & ~15u;
}

extern "C" __declspec(dllexport) int encode(const W *src, U n, const B *table, B *dst, U bytes) {
    B lut[256];
    std::memset(lut, 7, sizeof(lut));
    for (U k = 0; k < 7; ++k) lut[table[k]] = B(k);
    std::memset(dst, 0, 16);
    std::memcpy(dst, table, 7);
    B *sign = dst+16, *codes = sign+n, *offsets = codes+n/8*3;
    B *lit = offsets + n/256*4;
    U pos = 0;
    for (U base = 0; base < n; base += 256) {
        std::memcpy(offsets+base/64, &pos, 4);
        for (U i = base; i < base+256; i += 8) {
            U group = 0;
            for (U j = 0; j < 8; ++j) {
                const W w = src[i+j];
                const B exp = B(w >> 7);
                const U code = lut[exp];
                sign[i+j] = B((w & 127) | ((w >> 8) & 128));
                group |= code << (3*j);
                if (lit+pos >= dst+bytes) return 0;
                lit[pos] = exp;
                pos += code == 7;
            }
            *codes++ = B(group);
            *codes++ = B(group >> 8);
            *codes++ = B(group >> 16);
        }
    }
    std::memset(lit+pos, 0, size_t(dst+bytes-lit-pos));
    return 1;
}

extern "C" __declspec(dllexport) int decode(const B *src, U bytes, W *dst, U n) {
    const B *sign = src+16, *codes = sign+n, *offsets = codes+n/8*3;
    const B *lit = offsets+n/256*4;
    U pos = 0;
    for (U base = 0; base < n; base += 256) {
        U off;
        std::memcpy(&off, offsets+base/64, 4);
        if (off != pos) return 0;
        for (U i = base; i < base+256; i += 8) {
            U group = codes[0] | (U(codes[1])<<8) | (U(codes[2])<<16);
            codes += 3;
            for (U j = 0; j < 8; ++j) {
                const U code = group & 7u;
                group >>= 3;
                if (lit+pos >= src+bytes) return 0;
                const U exp = code == 7 ? lit[pos++] : src[code];
                const U b = sign[i+j];
                dst[i+j] = W(((b & 128)<<8) | (exp<<7) | (b & 127));
            }
        }
    }
    return 1;
}
