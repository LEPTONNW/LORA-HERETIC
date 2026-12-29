# SPDX-License-Identifier: AGPL-3.0-or-later
"""Optional Windows C++ dispatcher. No CUDA toolkit or model load at build time."""

import hashlib
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .utils import print


def _build(source, target):
    from setuptools._distutils.compilers.C.msvc import _get_vc_env
    try:
        from setuptools._distutils.compilers.errors import PlatformError
    except ImportError:  # setuptools 78 used by the Windows distribution
        from setuptools._distutils.errors import DistutilsPlatformError as PlatformError

    try:
        env = {**os.environ, **_get_vc_env("x86_amd64")}
    except PlatformError as exc:
        raise RuntimeError(str(exc)) from exc
    compiler = shutil.which("cl.exe", path=env["path"])
    if not compiler:
        raise FileNotFoundError("MSVC x64")
    torch_root = Path(torch.__file__).resolve().parent
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        cmd = [compiler, "/nologo", "/O2", "/MD", "/EHsc", "/std:c++20", "/permissive-",
               "/utf-8", "/bigobj", "/Zc:__cplusplus", "/DNOMINMAX", "/LD",
               "/I" + str(torch_root / "include"), str(source), "/link", "/OUT:dispatch.dll",
               "/LIBPATH:" + str(torch_root / "lib"), "torch_cpu.lib", "c10.lib", "torch.lib"]
        result = subprocess.run(cmd, cwd=tmp, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
        if result.returncode:
            raise RuntimeError(result.stdout.decode(errors="replace")[-1500:])
        try:
            (Path(tmp) / "dispatch.dll").rename(target)
        except FileExistsError:
            pass  # Another worker published the same build first.


@lru_cache(maxsize=1)
def dispatcher():
    source = Path(__file__).with_suffix(".cpp")
    try:
        signature = f"{torch.__version__}/{torch.version.git_version}/msvc-v1".encode()
        key = hashlib.sha256(signature + source.read_bytes()).hexdigest()[:20]
        target = source.parents[2] / "cache" / "qwen4-native" / (key + ".dll")
        if not target.is_file():
            print("* Qwen4 · preparing native BF16 expert dispatcher (MSVC)")
            _build(source, target)
        torch.ops.load_library(str(target))
        return torch.ops.heretic_qwen4.run_window.default
    except (ImportError, OSError, RuntimeError, AttributeError, subprocess.SubprocessError) as exc:
        print(f"* Qwen4 · native dispatcher unavailable, using eager BF16 ({exc})")
        return None
