# SPDX-License-Identifier: AGPL-3.0-or-later
"""CPU GGML isolation for the XS codebooks, which initialize LLVM OpenMP."""
import ctypes
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .project_paths import QUANT_TOOLS
from .quantization import MAX_REPAIR_ROWS
from .trial_gguf import _encoder

_BATCH_ROWS = 1024
_THREADS = 12


def _encode_request(stream, pool, encode, fmt, rows, cols):
    """Process one XS request in bounded batches, preserving input row order."""
    if not (0 < rows <= max(_BATCH_ROWS, MAX_REPAIR_ROWS) and 0 < cols <= 65536 and cols % 256 == 0):
        raise ValueError(f"Invalid XS dimensions for {fmt}: {rows} x {cols}")
    weights = stream.read(cols * 4)
    if len(weights) != cols * 4:
        raise EOFError("Incomplete XS importance row")
    h = np.frombuffer(weights, dtype="<f4")
    # The parent writes the entire request before reading the reply. Writing
    # the first batch early could block both ends of the Windows pipes.
    results = []
    for start in range(0, rows, _BATCH_ROWS):
        batch = min(_BATCH_ROWS, rows - start)
        block = (batch + _THREADS - 1) // _THREADS
        jobs = []
        for offset in range(0, batch, block):
            count = min(block, batch - offset)
            raw = stream.read(count * cols * 2)
            if len(raw) != count * cols * 2:
                raise EOFError(f"Incomplete XS input at row {start + offset}")
            jobs.append(pool.submit(encode, raw, count, cols, fmt, 1, h))
        results.extend(job.result() for job in jobs)
    return results


def serve():
    sys.path.insert(0, str(QUANT_TOOLS / "llama.cpp-b12977" / "gguf-py"))
    from gguf import GGMLQuantizationType as Q

    if "torch" in sys.modules:
        raise RuntimeError("IQ codebook worker requires a separate OpenMP runtime.")
    folder = QUANT_TOOLS / "bin-b12977"
    with os.add_dll_directory(str(folder)):
        gg = ctypes.CDLL(str(folder / "ggml-base.dll"))
    encoders = {}
    stream = sys.stdin.buffer
    with ThreadPoolExecutor(max_workers=_THREADS) as pool:
        while line := stream.readline():
            kind, rows, cols = map(int, line.split())
            fmt = Q(kind)
            if fmt not in (Q.IQ1_S, Q.IQ1_M, Q.IQ2_XXS, Q.IQ2_XS, Q.IQ3_XXS, Q.IQ4_XS,
                           Q.IQ2_S, Q.IQ3_S):
                raise ValueError(f"Invalid XS type: {fmt}")
            if fmt not in encoders:
                encoders[fmt] = _encoder(gg, Q, (fmt,))[0]
            for data in _encode_request(stream, pool, encoders[fmt], fmt, rows, cols):
                sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()


if __name__ == "__main__":
    serve()
