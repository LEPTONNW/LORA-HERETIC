# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run small b12977 CUDA graphs against NumPy without loading a model."""
import ctypes as C
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from heretic.project_paths import tools_directory

P, I, N = C.c_void_p, C.c_int, C.c_size_t
F32, I32, BF16, NVFP4 = 0, 26, 30, 40


class Params(C.Structure):
    _fields_ = [("size", N), ("buffer", P), ("no_alloc", C.c_bool)]


def bind(lib, name, result, *args):
    fn = getattr(lib, name)
    fn.argtypes = list(args)
    fn.restype = result
    return fn


def example(base, backend, bits, tokens, kind, bf16=False):
    """Exercise scaled dense, broadcast gate/up, and per-slot down products."""
    routed = kind != "dense"
    slots = 2 if routed else 1
    groups = 3 if routed else 1
    inputs = slots if kind == "down" else 1
    rows, cols = 128, 256
    rng = np.random.default_rng(710 + tokens)
    lut = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
    codes = rng.integers(0, 16, (groups, rows, cols // 16, 16), dtype=np.uint8)
    exponents = rng.integers(-4, 1, codes.shape[:-1], dtype=np.int32)
    scales = (np.arange(groups, dtype=np.float32) + 1) / 8
    w = np.ldexp(lut[codes], exponents[..., None]).reshape(groups, rows, cols)
    if tokens == 9:
        scales = scales[:, None] * rng.choice(np.array([.5, 1, 2], np.float32), (groups, rows))
    w *= scales.reshape(groups, -1, 1)
    packed = np.concatenate((((exponents + 7) * 8).astype(np.uint8).reshape(groups, rows, -1, 4),
                             (codes[..., :8] | (codes[..., 8:] << 4)).reshape(groups, rows, -1, 32)), axis=-1)
    ids = np.stack([(np.arange(tokens) + slot + 1) % groups for slot in range(slots)], axis=1).astype(np.int32)
    # Each sub-block peaks at 6. All but one value are exactly representable
    # as E2M1. The probe rounds to 0.5 in FP4, 13*6/127 in Q8 and 0.6171875 in BF16.
    x = rng.choice(lut[[0, 1, 2, 3, 4, 6, 9, 10, 11, 12, 14]], (tokens, inputs, cols))
    x[..., ::16] = 6
    x[..., 1::16] = .618
    u = x.view(np.uint32)
    rounded = ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    ref = (rounded.astype(np.uint32) << 16).view(np.float32)
    if bits == 4:
        ref[..., 1::16] = .5
    elif bits == 8:
        ref = np.rint(ref * (127 / 6)) * (6 / 127)
    def reference():
        result = np.einsum("tsrc,tsc->tsr", w[ids], ref[:, np.arange(slots) % inputs])
        result[ids < 0] = 0
        return result

    expected = reference()

    ctx = bind(base, "ggml_init", P, Params)(Params(2 << 20, None, True))
    pending = []

    def tensor(dtype, values, shape=None):
        dims = shape or values.shape[::-1]
        data = np.ascontiguousarray(values)
        t = bind(base, "ggml_new_tensor", P, P, I, I, C.POINTER(C.c_int64))(
            ctx, dtype, len(dims), (C.c_int64 * len(dims))(*dims))
        assert bind(base, "ggml_nbytes", N, P)(t) == data.nbytes
        pending.append((t, data))
        return t

    buf = None
    try:
        a = tensor(NVFP4, packed, (cols, rows, groups))
        data = rounded if bf16 else x
        if tokens == 9:
            # Keep a view with padding between consecutive activation rows.
            padded = np.pad(data, ((0, 0), (0, 0), (0, 8)))
            buf_in = tensor(BF16 if bf16 else F32, padded)
            width, height = (inputs, tokens) if routed else (tokens, 1)
            stride = padded.strides[1]
            b = bind(base, "ggml_view_3d", P, P, P, C.c_int64, C.c_int64, C.c_int64, N, N, N)(
                ctx, buf_in, cols, width, height, stride, width * stride, 0)
        else:
            b = tensor(BF16 if bf16 else F32, data, (cols, inputs, tokens) if routed else (cols, tokens))
        s = tensor(F32, scales)
        if routed:
            routes = tensor(I32, ids)
            out = bind(base, "ggml_mul_mat_id_ext", P, *([P] * 6))(ctx, a, b, routes, s, None)
        else:
            out = bind(base, "ggml_mul_mat_ext", P, *([P] * 5))(ctx, a, b, s, None)
        graph = bind(base, "ggml_new_graph", P, P)(ctx)
        bind(base, "ggml_build_forward_expand", None, P, P)(graph, out)
        buf = bind(base, "ggml_backend_alloc_ctx_tensors", P, P, P)(ctx, backend)
        assert buf
        for t, values in pending:
            bind(base, "ggml_backend_tensor_set", None, P, P, N, N)(t, values.ctypes.data, 0, values.nbytes)
        actual = np.empty(expected.shape, dtype=np.float32)
        # Reuse the graph to cover capture and replay.
        maximum_error = 0.0
        for iteration in range(4):
            if routed and iteration == 3:
                ids[:] = (ids + 1) % groups
                if bits == 16:
                    ids[0, 0] = -1
                bind(base, "ggml_backend_tensor_set", None, P, P, N, N)(routes, ids.ctypes.data, 0, ids.nbytes)
                expected = reference()
            result = bind(base, "ggml_backend_graph_compute", I, P, P)(backend, graph)
            assert result == 0, result
            bind(base, "ggml_backend_tensor_get", None, P, P, N, N)(out, actual.ctypes.data, 0, actual.nbytes)
            error = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
            # Small-batch Q8 stores a half precision block scale.
            assert error < (0.0006 if bits == 8 else 0.00001), (bits, kind, tokens, bf16, error)
            maximum_error = max(maximum_error, float(error))
        return maximum_error
    finally:
        if buf:
            bind(base, "ggml_backend_buffer_free", None, P)(buf)
        bind(base, "ggml_free", None, P)(ctx)


def main(mode):
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-") or "," in os.environ["CUDA_VISIBLE_DEVICES"]:
        raise SystemExit("Set CUDA_VISIBLE_DEVICES to one GPU UUID")
    os.environ.pop("GGML_CUDA_DISABLE_GRAPHS", None)
    os.environ.update(HERETIC_NVFP4_MODE=mode, GGML_CUDA_MMQ_PREC="q4" if mode == "W4A4" else "q8",
                      GGML_CUDA_DISABLE_FUSION="1", GGML_CUDA_GRAPH_OPT="1")
    cuda = tools_directory() / "cuda-b12977"
    runtime = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin")
    with os.add_dll_directory(str(cuda)), os.add_dll_directory(str(runtime)):
        base = C.CDLL(str(cuda / "ggml-base.dll"))
        plugin = C.CDLL(str(HERE / "bin" / "ggml-cuda-nvfp4.dll"))
        bits = bind(plugin, "heretic_nvfp4_mode", I)()
        assert bits == {"W4A4": 4, "W4A8": 8, "W4A16": 16}.get(mode, 0)
        if not bits:
            print("Invalid mode rejected")
            return
        reg = bind(plugin, "ggml_backend_init", P)()
        assert reg and bind(base, "ggml_backend_reg_dev_count", N, P)(reg) == 1
        dev = bind(base, "ggml_backend_reg_dev_get", P, P, N)(reg, 0)
        backend = bind(base, "ggml_backend_dev_init", P, P, C.c_char_p)(dev, None)
        assert backend
        try:
            errors = [example(base, backend, bits, tokens, kind, bf16) for tokens in (1, 9, 33)
                      for kind in ("dense", "up", "down") for bf16 in (False, True)]
            print(f"{mode} passed {len(errors)} cases, largest relative L2 error {max(errors):.3g}")
        finally:
            bind(base, "ggml_backend_free", None, P)(backend)


if __name__ == "__main__":
    main(sys.argv[1])
