# SPDX-License-Identifier: AGPL-3.0-or-later
"""Stream packed GGML rows to CUDA. Enable each type only after a native parity check."""
from __future__ import annotations

import ctypes as C
import math
import os
from pathlib import Path
import threading

import numpy as np
import torch

# Bytes per block and byte offsets of half scales used in the parity probe.
_LAYOUT = {
    "IQ1_S": (50, 0), "IQ1_M": (56,), "IQ2_XXS": (66, 0), "IQ2_XS": (74, 0),
    "IQ2_S": (82, 0), "IQ3_XXS": (98, 0), "IQ3_S": (110, 0), "IQ4_XS": (136, 0),
    "Q2_K": (84, 80, 82), "Q4_K": (144, 0, 2), "Q6_K": (210, 208),
    "Q4_0": (18, 0), "Q5_0": (22, 0), "Q8_0": (34, 0),
}
_LOCK = threading.Lock()
_MODULES = {}
_VERIFIED = {}
_MISSING_REFERENCE = set()
_SOURCE = r"""
using U = unsigned;
using B = unsigned char;
__device__ float halfval(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ U word(const B *p) { return p[0] | (p[1]<<8); }
__device__ U nibble(U a, U i) { return (a >> (4*(i&1))) & 15; }
__device__ U parity(U a) { return a | ((__popc(a)&1)<<7); }
extern "C" __global__ void unpack(const B *data, const signed char *grid, float *out,
                                 int kind, U size, U width, U n) {
    const U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const B *b = data + (i/width)*size;
    const U x = i%width, j = x/8, g = x/32, r=x%32, v=x/4;
    const float d = halfval(word(b));
    float y;
    if (kind == IQ1_S || kind == IQ1_M) {
        U h, s; float m;
        if (kind == IQ1_S) {
            U a = word(b+34+2*g);
            h = ((a>>(3*(j%4)))&7) | ((a>>12)&8);
            s = (a>>12)&7;
            m = d;
        } else {
            h = nibble(b[32+j/2], j);
            s = (word(b+48+2*(x/64)) >> (3*((x/16)%4)))&7;
            m = halfval((b[49]>>4)|(b[51]&240)|((b[53]&240)<<4)|((b[55]&240)<<8));
        }
        U id = b[(kind==IQ1_S?2:0)+j] + ((h&7)<<8);
        y = (m*(2*s+1))*(grid[8*id+x%8]+((h&8)?-0.125f:0.125f));
    } else if (kind <= IQ3_S) {
        U id, signs;
        float scale;
        if (kind==IQ2_S || kind==IQ2_XS) {
            U a = word(b+2+2*j);
            id = kind==IQ2_S ? b[2+j]+(((b[66+g]>>(2*(j%4)))&3)<<8) : (a&511);
            signs = kind==IQ2_S ? b[34+j] : parity(a>>9);
            scale = (0.5f+nibble(b[(kind==IQ2_S?74:66)+g],j/2))*0.25f;
        } else if (kind==IQ3_S) {
            id = b[2+v]+(((b[66+g]>>(v%8))&1)<<8);
            signs = b[74+j];
            scale = 1+2*nibble(b[106+g/2],g);
        } else {
            const B *p = kind==IQ2_XXS ? b+6+8*g : b+66+4*g;
            U a = word(p) | (word(p+2)<<16);
            id = kind==IQ2_XXS ? b[2+8*g+j%4] : b[2+v];
            signs = parity((a>>(7*(j%4)))&127);
            scale = (0.5f+(a>>28))*(kind==IQ2_XXS ? 0.25f:0.5f);
        }
        const int val = grid[kind<=IQ2_S ? 8*id+x%8 : 4*id+x%4];
        y = (d*scale)*(((signs>>(x%8))&1)?-val:val);
    } else if (kind==IQ4_XS) {
        int s = nibble(b[4+g/2],g) + (((word(b+2)>>(2*g))&3)<<4);
        y = (d*(s-32))*grid[nibble(b[8+16*g+r%16],r/16)];
    } else if (kind==Q2_K) {
        U a = b[x/16], q = (b[16+(x/128)*32+r]>>(2*(g%4)))&3;
        y = (halfval(word(b+80))*(a&15))*q-halfval(word(b+82))*(a>>4);
    } else if (kind==Q4_K) {
        const B *p=b+4;
        U s=g<4 ? p[g]&63 : (p[g+4]&15)+((p[g-4]>>6)<<4);
        U m=g<4 ? p[g+4]&63 : (p[g+4]>>4)+((p[g]>>6)<<4);
        y = (d*s)*nibble(b[16+32*(g/2)+r],g)-halfval(word(b+2))*m;
    } else if (kind==Q6_K) {
        int lo=nibble(b[64*(x/128)+x%64],x/64);
        int hi=(b[128+32*(x/128)+r]>>(2*(g%4)))&3;
        int s=(signed char)b[192+x/16];
        y=(halfval(word(b+208))*s)*(lo+16*hi-32);
    } else if (kind==Q8_0) {
        y=d*(signed char)b[2+x];
    } else {
        int q=nibble(b[(kind==Q5_0?6:2)+x%16],x/16);
        y=d*(kind==Q5_0 ? q+16*int((b[2+x/8]>>(x%8))&1)-16 : q-8);
    }
    out[i]=y;
}
"""


def _ok(status, op):
    if status:
        raise RuntimeError(f"{op} returned {status}")


class RuntimeKernel:
    """NVRTC kernel loaded into the current PyTorch CUDA context."""

    def __init__(self, device, source, symbol):
        libdir = Path(torch.__file__).parent / "lib"
        rtc = C.WinDLL(str(next(libdir.glob("nvrtc64_*.dll"))))
        self.driver = C.WinDLL("nvcuda.dll")
        program = C.c_void_p()
        _ok(rtc.nvrtcCreateProgram(C.byref(program), source.encode(), b"unpack.cu",
                                   0, None, None), "NVRTC create")
        try:
            arch = "%d%d" % torch.cuda.get_device_capability(device)
            options = (C.c_char_p*2)(b"--fmad=false", ("--gpu-architecture=compute_"+arch).encode())
            status = rtc.nvrtcCompileProgram(program, len(options), options)
            size = C.c_size_t()
            if status:
                rtc.nvrtcGetProgramLogSize(program, C.byref(size))
                log = C.create_string_buffer(size.value)
                rtc.nvrtcGetProgramLog(program, log)
                raise RuntimeError(log.value.decode(errors="replace")[:400])
            _ok(rtc.nvrtcGetPTXSize(program, C.byref(size)), "NVRTC size")
            ptx = C.create_string_buffer(size.value)
            _ok(rtc.nvrtcGetPTX(program, ptx), "NVRTC PTX")
        finally:
            rtc.nvrtcDestroyProgram(C.byref(program))
        self.handle, self.fn = C.c_void_p(), C.c_void_p()
        # The first compiler call can precede the first allocation on this
        # thread. Make PyTorch's primary context current for the driver API.
        with torch.cuda.device(device):
            torch.empty(1, dtype=torch.uint8, device=device)
            _ok(self.driver.cuModuleLoadData(C.byref(self.handle), ptx), "CUDA module")
            _ok(self.driver.cuModuleGetFunction(C.byref(self.fn), self.handle, symbol), "CUDA unpack")

    def dispatch(self, device, blocks, threads, args, *, rows=1):
        pointers = (C.c_void_p*len(args))(*(C.addressof(a) for a in args))
        stream = C.c_void_p(torch.cuda.current_stream(device).cuda_stream)
        _ok(self.driver.cuLaunchKernel(self.fn, blocks, rows, 1, threads, 1, 1, 0,
                                       stream, pointers, None), "CUDA unpack launch")


class _Module(RuntimeKernel):
    def __init__(self, device):
        macros = "".join(f"#define {name} {i}\n" for i, name in enumerate(_LAYOUT))
        super().__init__(device, macros+_SOURCE, b"unpack")

    def launch(self, src, grid, name, shape):
        out = torch.empty(tuple(shape), device=src.device, dtype=torch.float32)
        n = out.numel()
        args = (C.c_void_p(src.data_ptr()), C.c_void_p(grid.data_ptr()), C.c_void_p(out.data_ptr()),
                C.c_int(tuple(_LAYOUT).index(name)), C.c_uint(_LAYOUT[name][0]),
                C.c_uint(_width(name)), C.c_uint(n))
        self.dispatch(src.device, (n+255)//256, 256, args)
        return out


def _width(name):
    return 32 if name.endswith("_0") else 256


def _probe(kind):
    size, *offsets = _LAYOUT[kind.name]
    data = np.random.default_rng(814).integers(0, 256, (512,size), dtype=np.uint8)
    scales = np.linspace(-0.91, 0.97, len(data), dtype="<f2").view(np.uint8).reshape(-1,2)
    for offset in offsets:
        data[:,offset:offset+2] = scales
    if kind.name == "IQ1_M":
        for j in range(4):
            data[:,49+2*j] &= 15
            data[:,49+2*j] |= ((scales[:,j//2] >> (4*(j%2))) & 15) << 4
    return data


def _verify(module, kind, device):
    from gguf import quants
    from .quant_repair import _unpack
    name = kind.name
    grid = np.zeros(1, dtype=np.int8)
    if name == "IQ4_XS":
        grid = np.array(quants.IQ4_NL.kvalues, np.int8)
    elif name.startswith("IQ"):
        cls = getattr(quants, name)
        cls.init_grid()
        grid = cls.grid.astype(np.int8)
    table = torch.from_numpy(grid).to(device)
    data = _probe(kind)
    shape = (len(data), _width(name))
    reference = _unpack(data, kind, shape, 1., device="cpu")
    actual = module.launch(torch.from_numpy(data).to(device), table, name, shape)
    if not torch.equal(reference, actual.cpu()):
        raise ValueError("GGML parity check failed")
    print(f"GGUF · CUDA unpack {name} · verified", flush=True)
    return table


def decode(data, kind, shape, device, *, upload=None):
    """Return FP32 like native dequantize_row, or None to use the CPU implementation."""
    name = kind.name
    if (device.type != "cuda" or os.name != "nt" or name not in _LAYOUT
            or os.environ.get("HERETIC_CUDA_UNPACK") == "0"):
        return None
    n = math.prod(shape)
    if (not 0 < n <= 0x7fffffff or n % _width(name) or data.dtype != np.uint8
            or data.nbytes != n//_width(name)*_LAYOUT[name][0] or not data.flags.c_contiguous):
        return None
    with torch.cuda.device(device):
        index = torch.cuda.current_device()
        key = index, name
        if key not in _VERIFIED:
            with _LOCK:
                if index not in _MODULES:
                    try:
                        _MODULES[index] = _Module(device)
                    except (AttributeError, StopIteration, OSError, RuntimeError) as exc:
                        print(f"GGUF · CUDA unpack unavailable · {exc}", flush=True)
                        _MODULES[index] = None
                if key not in _VERIFIED:
                    mod = _MODULES[index]
                    try:
                        _VERIFIED[key] = _verify(mod, kind, device) if mod else None
                    except ImportError as exc:
                        # Early standalone block probes can precede the host
                        # reference engine. Retry when the teacher is available.
                        if key not in _MISSING_REFERENCE:
                            _MISSING_REFERENCE.add(key)
                            print(f"GGUF · {name} CPU unpack · {exc}", flush=True)
                        return None
                    except (AttributeError, ValueError) as exc:
                        print(f"GGUF · {name} CPU unpack · {exc}", flush=True)
                        _VERIFIED[key] = None
        grid = _VERIFIED[key]
        if grid is None:
            return None
        host = torch.from_numpy(np.asarray(data))
        src = upload(host) if upload else host.to(device)
        return _MODULES[index].launch(src, grid, name, shape)
