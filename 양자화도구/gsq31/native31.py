"""Native GGML candidates for XS and K mixes. All importance rows use training data only."""
import ctypes as C
import atexit
import subprocess
import sys
from functools import lru_cache

from dense31 import QUANT_TOOLS, gguf, np, os, torch
from heretic.trial_gguf import _encoder

Q = gguf.GGMLQuantizationType
ISOLATED = (Q.IQ2_XS, Q.IQ3_XXS, Q.IQ1_S, Q.IQ1_M, Q.IQ2_XXS, Q.IQ4_XS)
EXTRA = (Q.IQ2_XS, Q.IQ3_XXS, Q.Q4_K, Q.Q6_K)
if os.environ.get("HERETIC_GSQ_WIDE") == "1":
    EXTRA += (Q.IQ1_S, Q.IQ1_M, Q.IQ2_XXS, Q.Q2_K, Q.IQ4_XS)


@lru_cache
def library():
    folder = QUANT_TOOLS / "bin-b12977"
    with os.add_dll_directory(str(folder)):
        return C.CDLL(str(folder / "ggml-base.dll"))


@lru_cache
def encoder(kind):
    return _encoder(library(), Q, [kind])[0]


def importance(h):
    return h.detach().cpu().contiguous().numpy().astype(np.float32, copy=False)


@lru_cache
def worker():
    child = subprocess.Popen([sys.executable, "-m", "heretic.quant_worker"],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             creationflags=subprocess.CREATE_NO_WINDOW)
    def close():
        try:
            child.stdin.close()
            child.wait(timeout=8)
        except (OSError, subprocess.TimeoutExpired):
            child.kill()
            child.wait()
        finally:
            child.stdout.close()
    atexit.register(close)
    return child


def encode_xs(raw, rows, cols, kind, h):
    child = worker()
    child.stdin.write(f"{int(kind)} {rows} {cols}\n".encode("ascii"))
    child.stdin.write(h)
    child.stdin.write(raw)
    child.stdin.flush()
    block, size = gguf.GGML_QUANT_SIZES[kind]
    n = rows * cols // block * size
    result = child.stdout.read(n)
    if len(result) != n:
        raise RuntimeError(f"{kind.name} CPU 작업이 중단되었습니다.")
    return np.frombuffer(result, dtype=np.uint8).copy()


def candidate(w, h, kind, pack):
    raw = memoryview(w.bfloat16().cpu().contiguous().view(torch.uint8).numpy()).cast("B")
    if kind in ISOLATED:
        data = encode_xs(raw, *w.shape, kind, importance(h))
    else:
        data = encoder(kind)(raw, *w.shape, kind, 1, importance(h))
    length, size = gguf.GGML_QUANT_SIZES[kind]
    data = data.reshape(-1, size)
    values = gguf.dequantize(data, kind).reshape(tuple(w.shape))
    return (torch.from_numpy(values).to(device=w.device, dtype=torch.float32),
            torch.from_numpy(data) if pack else None, None)
