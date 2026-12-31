# SPDX-License-Identifier: AGPL-3.0-or-later
"""Process-local, lossless BF16 transport. Never serializes weights or alters a model.

As in AmaFloat, split the sign/fraction from the exponent. Here a 3-bit index
and a literal stream replace the variable-length code, so an independent warp
can restore any 256 values. Tiles stay small even for a multi-GiB embedding.
"""
from __future__ import annotations

import ctypes as C
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import threading

import torch

_TILE = 4 * 1024**2   # elements, at most 8 MiB of BF16
_MIN = 64 * 1024     # bytes
_LOCK = threading.RLock()
_LIB = None
_DECODERS = {}


def enabled():
    return (os.name == "nt" and _LIB is not False and
            os.getenv("HERETIC_BF16_CACHE", "auto").strip().lower() not in {"0", "false", "off", "no"})


def _build(source, target):
    from setuptools._distutils.compilers.C.msvc import _get_vc_env
    try:
        from setuptools._distutils.compilers.errors import PlatformError
    except ImportError:  # setuptools 78 in the Windows distribution
        from setuptools._distutils.errors import DistutilsPlatformError as PlatformError

    try:
        env = {**os.environ, **_get_vc_env("x86_amd64")}
    except PlatformError as exc:
        raise RuntimeError(str(exc)) from exc
    compiler = shutil.which("cl.exe", path=env["path"])
    if not compiler:
        raise FileNotFoundError("MSVC x64")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        cmd = [compiler, "/nologo", "/O2", "/MD", "/EHsc", "/std:c++17", "/utf-8", "/LD",
               str(source), "/link", "/out:codec.dll"]
        result = subprocess.run(cmd, cwd=tmp, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW, timeout=90)
        if result.returncode:
            raise RuntimeError(result.stdout.decode(errors="replace")[-500:])
        try:
            (Path(tmp)/"codec.dll").rename(target)
        except FileExistsError:
            pass


def _native():
    global _LIB
    if _LIB is not None:
        return _LIB
    with _LOCK:
        if _LIB is not None:
            return _LIB
        try:
            source = Path(__file__).with_suffix(".cpp")
            name = hashlib.sha256(source.read_bytes()).hexdigest()[:20]
            target = source.parents[2]/"cache"/"bf16-native"/(name+".dll")
            if not target.is_file():
                _build(source, target)
            lib = C.CDLL(str(target))
            p, u = C.c_void_p, C.c_uint32
            lib.measure.argtypes = [p, u, p]
            lib.measure.restype = u
            lib.encode.argtypes = [p, u, p, p, u]
            lib.decode.argtypes = [p, u, p, u]
            _verify(lib)
            _LIB = lib
            print("* BF16 · lossless RAM cache · 65,536 bit patterns verified", flush=True)
        except (OSError, RuntimeError, ValueError, ImportError, AttributeError, subprocess.SubprocessError) as exc:
            _LIB = False
            print(f"* BF16 · original weights (RAM codec unavailable: {exc})", flush=True)
        return _LIB


@dataclass(frozen=True, slots=True, eq=False)
class Packed:
    data: torch.Tensor            # owned CPU uint8, never a view into a staging slot
    shape: torch.Size
    spans: tuple                  # (first element, element count, byte offset, byte count)

    @property
    def nbytes(self):
        return self.data.numel()

    @property
    def raw_nbytes(self):
        return self.numel()*2

    def numel(self):
        return self.shape.numel()

    def chunks(self):
        for start, count, offset, length in self.spans:
            if len(self.spans) == 1 and len(self.shape) == 1:
                yield 0, self
            else:
                yield start, Packed(self.data.narrow(0, offset, length), torch.Size([count]),
                                    ((0, count, 0, length),))

    def to(self, device, *, non_blocking=False):
        # The owner synchronizes at the same boundaries as for raw PyTorch copies.
        dst = torch.empty(self.shape, device=device, dtype=torch.bfloat16)
        restore_into(self, dst)
        return dst


def _encode(lib, tensor):
    tables, spans = [], []
    ptr, size, count = tensor.data_ptr(), 0, tensor.numel()
    for start in range(0, count, _TILE):
        n = min(count-start, _TILE)
        book = (C.c_ubyte * 7)()
        length = lib.measure(ptr+start*2, n, book)
        if length >= n*2*0.95:
            return tensor
        tables.append(book)
        spans.append((start, n, size, length))
        size += length
    data = torch.empty(size, device="cpu", dtype=torch.uint8)
    for (start, n, offset, length), book in zip(spans, tables, strict=True):
        if not lib.encode(ptr+start*2, n, book, data.data_ptr()+offset, length):
            raise ValueError("BF16 source changed during packing")
    return Packed(data, tensor.shape, tuple(spans))


def pack_host(tensor):
    """Return the input unchanged for trainable, non-BF16 or unprofitable weights."""
    if (not enabled() or tensor.device.type != "cpu" or tensor.dtype != torch.bfloat16
            or tensor.requires_grad or not tensor.is_contiguous() or tensor.nbytes < _MIN
            or tensor.numel() % 256):
        return tensor
    lib = _native()
    if not lib:
        return tensor
    from .memory_tiers import try_buffer
    value = try_buffer(lambda: _encode(lib, tensor))
    return value if value is not None else tensor


def transfer_bytes(item):
    return item.nbytes


def cpu_view(item):
    return item.to("cpu") if isinstance(item, Packed) else item


def _decode_host(lib, item, dst):
    for start, count, offset, length in item.spans:
        if not lib.decode(item.data.data_ptr()+offset, length, dst.data_ptr()+start*2, count):
            raise ValueError("Invalid in-memory BF16 tile")


def _launch(kernel, src, out, count, extra=()):
    targets = [C.c_void_p(t.data_ptr()) for t in extra]
    targets.extend([C.c_void_p()] * (3-len(extra)))
    kernel.dispatch(out.device, (count+1023)//1024, 128, (
        C.c_void_p(src.data_ptr()), C.c_void_p(out.data_ptr()), C.c_uint(count),
        C.c_uint(src.stride(0) if extra else 0), *targets), rows=1+len(extra))


def _verify(lib, kernel=None, device="cpu"):
    # Include every signed zero, subnormal, infinity and NaN payload. Spread
    # escapes through the entire tile, including adjacent completely raw warps.
    raw = torch.arange(65536, dtype=torch.int32, device="cpu").to(torch.int16)
    sample = torch.full((512, 512), 0x3f80, dtype=torch.int16, device="cpu")
    sample[::4] = raw.view(128, 512)
    sample[1::4, ::4] = raw[:16384].view(128, 128)
    expected = sample.view(torch.bfloat16)
    packed = _encode(lib, expected)
    if not isinstance(packed, Packed):
        raise ValueError("BF16 test tile did not compress")
    result = torch.empty_like(expected, device=device)
    if kernel is None:
        _decode_host(lib, packed, result)
    else:
        coded = packed.data.to(device)
        _launch(kernel, coded, result, result.numel())
    if not torch.equal(result.view(torch.int16).cpu(), sample):
        raise ValueError("BF16 bit parity check failed")


def _decoder(device):
    index = device.index
    if index not in _DECODERS:
        with _LOCK:
            if index not in _DECODERS:
                from .quant_cuda import RuntimeKernel
                try:
                    source = Path(__file__).with_name("bf16_decode.cu").read_text(encoding="utf-8")
                    kernel = RuntimeKernel(device, source, b"unpack_bf16")
                    _verify(_native(), kernel, device)
                    _DECODERS[index] = kernel
                    print(f"* BF16 · {device} lossless decode verified", flush=True)
                except (OSError, RuntimeError, ValueError, AttributeError, StopIteration) as exc:
                    _DECODERS[index] = None
                    print(f"* BF16 · CPU exact restore ({exc})", flush=True)
    return _DECODERS[index]


class DecodePipeline:
    """Single producer. Overlap tile N+1 DMA with tile N decode on the caller's stream."""

    def __init__(self):
        self.stream = None
        self.next = 0
        self.slots = [None, None]
        self.disabled = False

    def window(self, host, targets, slots, packed):
        """One DMA submission and one decoder grid for up to four experts."""
        if (self.disabled or not 2 <= len(targets) <= 4 or len(packed) != len(targets)
                or len(slots) != len(targets)):
            return False
        dst = targets[0]
        if (not dst.is_cuda or torch.cuda.is_current_stream_capturing()
                or any(i not in packed or len(packed[i].spans) != 1 or packed[i].numel() != dst.numel()
                       for i in slots)
                or any(t.device != dst.device or not t.is_contiguous() or t.dtype != torch.bfloat16
                       or t.numel() != dst.numel() or t.data_ptr() % 16 for t in targets)):
            return False
        kernel = _decoder(dst.device)
        if kernel is None:
            return False
        lengths = [packed[i].nbytes for i in slots]
        return self.submit(kernel, host, dst, dst.numel(), batch=(targets, slots, lengths))

    def submit(self, kernel, src, dst, count, *, batch=None):
        if self.disabled:
            return False
        consumer = torch.cuda.current_stream(dst.device)
        idx = self.next
        if self.stream is None:
            self.stream = torch.cuda.Stream(device=dst.device)
            self.uploaded = [torch.cuda.Event() for _ in self.slots]
            self.consumed = [torch.cuda.Event() for _ in self.slots]
        slot = self.slots[idx]
        length = src.numel() if batch is None else max(batch[2])
        stride = ((length+262143)//262144)*262144
        size = stride if batch is None else stride*len(batch[0])
        if slot is None or slot.numel() < size:
            try:
                with torch.cuda.stream(self.stream), torch.inference_mode(False):
                    # Grow in 256 KiB increments for pages of slightly varying size.
                    slot = torch.empty(size, device=dst.device, dtype=torch.uint8)
            except torch.OutOfMemoryError:
                self.slots.clear()
                self.disabled = True
                return False
            self.slots[idx] = slot
        self.stream.wait_event(self.consumed[idx])
        coded = slot
        extra = ()
        try:
            with torch.cuda.stream(self.stream):
                if batch is None:
                    slot[:src.numel()].copy_(src, non_blocking=True)
                else:
                    targets, slots, lengths = batch
                    coded = slot[:size].view(len(targets), stride)
                    torch.ops.heretic_qwen4.send_encoded.default(src.view(torch.uint8), coded, slots, lengths)
                    extra = targets[1:]
        finally:
            # A partially submitted window still owns the pinned source.
            self.uploaded[idx].record(self.stream)
            consumer.wait_event(self.uploaded[idx])
        # The allocator owns this storage on the DMA stream. It must also
        # wait for the kernel if a slot is resized or the owner unwinds.
        slot.record_stream(consumer)
        try:
            _launch(kernel, coded, dst, count, extra)
        finally:
            self.consumed[idx].record(consumer)
        self.next ^= 1
        return True


def restore_into(item, dest, *, staged=None, pipeline=None):
    """Enqueue packed H2D and restore on the caller's stream, including ring slots."""
    if (dest.dtype != torch.bfloat16 or not dest.is_contiguous() or dest.numel() != item.numel()
            or dest.requires_grad):
        raise ValueError("Expected contiguous destination matching the BF16 page")
    if dest.device.type == "cpu":
        _decode_host(_native(), item, dest)
        return
    if dest.device.type != "cuda":
        raise ValueError(dest.device)
    data = item.data if staged is None else staged
    if (data.dtype != torch.uint8 or data.device.type != "cpu" or not data.is_contiguous()
            or data.ndim != 1 or data.numel() < item.nbytes):
        raise ValueError("Invalid BF16 transfer slot")
    with torch.cuda.device(dest.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Restore BF16 weights before graph capture")
        kernel = _decoder(dest.device)
        if kernel is None or dest.data_ptr() % 16:
            dest.view(-1).copy_(cpu_view(item).view(-1), non_blocking=True)
            return
        out = dest.view(-1)
        for start, count, offset, length in item.spans:
            source = data.narrow(0, offset, length)
            target = out.narrow(0, start, count)
            if pipeline is not None and staged is not None and pipeline.submit(kernel, source, target, count):
                continue
            try:
                coded = source.to(dest.device, non_blocking=True)
            except torch.OutOfMemoryError:
                # The output is already allocated. Use the CPU if even a single
                # compressed tile would push the device beyond available memory.
                dest.view(-1).copy_(cpu_view(item).view(-1), non_blocking=True)
                return
            _launch(kernel, coded, target, count)
            del coded
