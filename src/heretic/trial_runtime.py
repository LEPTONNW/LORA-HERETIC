# SPDX-License-Identifier: AGPL-3.0-or-later
"""Windows GPU selection and version-pinned CUDA runtimes for Trials and chat."""
from __future__ import annotations

import base64
import csv
import ctypes as C
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from functools import lru_cache
from importlib import metadata
from pathlib import Path, PurePosixPath
from uuid import uuid4

from .project_paths import LOCAL_RUNTIME as LOCAL, ROOT as PROJECT, tools_directory

TOOLS = tools_directory()
PREFERRED = os.environ.get("HERETIC_PREFERRED_GPU")
EXCLUDED = os.environ.get("HERETIC_EXCLUDED_GPU")
RELEASE = "https://github.com/ggml-org/llama.cpp/releases/download/b12977/"
NVIDIA = "https://developer.download.nvidia.com/compute/cuda/redist/"
TORCH_BUILD = "2.15.0+cu132"
TORCH_WHEEL = f"torch-{TORCH_BUILD}-cp311-cp311-win_amd64.whl"
SHA = {
    TORCH_WHEEL: "6a8508e286b91dfd4cd47a1063f62d8d303e7178426ffbff79f074ca822fd926",
    "llama-b12977-bin-win-cpu-x64.zip": "1c61e1b217253870cd32b1f8b066c8d9873776b30a3f26720f33468361dd78f8",
    "llama-b12977-bin-win-cuda-13.5-x64.zip": "9498ee96fc0f1864422d0d9cc82edb0d5e604e3dc1b4dc80560d356a5d623a6e",
    "llama-b12977-bin-win-cuda-12.4-x64.zip": "0a95aeee1a1289fb88b982f40885d9a404a5d924d127c8f8b75e6242a24a9591",
    "cudart-llama-bin-win-cuda-13.5-x64.zip": "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
    "cudart-llama-bin-win-cuda-12.4-x64.zip": "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
    "cuda_cudart-windows-x86_64-12.8.90-archive.zip": "4a39058fd8519444a81cfc7ae055d136f48d1a31ffa41ae255b35b2edd61e13b",
    "libcublas-windows-x86_64-12.8.4.1-archive.zip": "57a470112cec7e112c95253dde8b3c7184d795dbd92b0bde77a4cb7f8c94c8aa",
    "llama-b12977-source.zip": "67a9a937ba5b4545e480368cdd0a700cecdc61cd043b3d35ccdaf9aede3922af",
}
NATIVE = PROJECT / "trial-chat" / "native" / "bin"
IQ_PREFILL_DLL = "ggml-cuda-iq-fp4.dll"
NVFP4_DLL = "ggml-cuda-nvfp4.dll"
NVFP4_LEGACY_DLL = "ggml-cuda-nvfp4-legacy.dll"


def nvfp4_plugin(cc):
    return NVFP4_DLL if cc == "12.0" else NVFP4_LEGACY_DLL


def nvfp4_available(gpu):
    return (gpu.get("driver", 0) >= 12080 and
            (NATIVE / nvfp4_plugin(gpu.get("cc"))).is_file())


def iq_prefill_available(gpu):
    return (gpu.get("cc") == "12.0" and gpu.get("driver", 0) >= 12080
            and (NATIVE / IQ_PREFILL_DLL).is_file())


def select_gpu(lines, preferred=None):
    cards = []
    for row in csv.reader(lines, skipinitialspace=True):
        if len(row) != 4:
            continue
        uuid, name, cc, size = [field.strip() for field in row]
        if "RTX" not in name or uuid == EXCLUDED or cc not in ("7.5", "8.0", "8.6", "8.9", "12.0"):
            continue
        cards.append(dict(uuid=uuid, name=name, cc=cc, mib=int(size)))
    if not cards:
        raise RuntimeError("지원되는 RTX 장치를 확인하지 못했습니다. NVIDIA 그래픽 드라이버를 확인하세요.")
    return max(cards, key=lambda c: (c["uuid"] == preferred, c["uuid"] == PREFERRED, c["mib"]))


def device():
    smi = Path(os.environ["SystemRoot"]) / "System32" / "nvidia-smi.exe"
    try:
        result = subprocess.run([str(smi) if smi.is_file() else "nvidia-smi.exe",
                                 "--query-gpu=uuid,name,compute_cap,memory.total",
                                 "--format=csv,noheader,nounits"],
                                capture_output=True, check=True, text=True, timeout=15,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        card = select_gpu(result.stdout.splitlines(), os.environ.get("CUDA_VISIBLE_DEVICES"))
        version = C.c_int()
        driver = C.WinDLL(str(smi.parent / "nvcuda.dll"))
        if driver.cuDriverGetVersion(C.byref(version)):
            raise OSError("cuDriverGetVersion")
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("NVIDIA 디스플레이 드라이버를 확인하세요. CUDA 런타임은 드라이버가 설치된 후 준비됩니다.") from exc
    card["driver"] = version.value
    return card


def plan(cc, driver, kv):
    if driver < 12000:
        raise RuntimeError("현재 llama.cpp는 CUDA 12 이상을 지원하는 NVIDIA 드라이버가 필요합니다.")
    if driver < 12080 and (cc == "12.0" or kv == "NVFP4"):
        raise RuntimeError("Blackwell 또는 NVFP4 KV는 CUDA 12.8 이상을 지원하는 드라이버가 필요합니다.")
    # CUDA 12.4 predates sm_120. Use the project's CUDA 12.8 plugin on
    # Blackwell machines without a CUDA 13 driver.
    plugin = kv == "NVFP4" or (cc == "12.0" and driver < 13000)
    version = "13.5" if driver >= 13000 or plugin else "12.4"
    return version, plugin


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def archive(name, emit):
    expected = SHA[name]
    cached = LOCAL / "archives" / name
    for candidate in (TOOLS / name, cached):
        if candidate.is_file() and digest(candidate) == expected:
            return candidate
    if name == TORCH_WHEEL:
        url = "https://download-r2.pytorch.org/whl/cu132/" + name.replace("+", "%2B")
    elif name == "llama-b12977-source.zip":
        url = "https://codeload.github.com/ggml-org/llama.cpp/zip/1579b02545274244eb159d204218d8dfab37baf0"
    elif name.startswith(("cuda_cudart-", "libcublas-")):
        url = NVIDIA + name.split("-")[0] + "/windows-x86_64/" + name
    else:
        url = RELEASE + name
    emit("status", text=f"필수 파일 다운로드 · {name}")
    cached.parent.mkdir(parents=True, exist_ok=True)
    part = cached.with_name(f"{name}.{uuid4().hex}.part")
    with urllib.request.urlopen(url, timeout=60) as src, part.open("wb") as dst:
        if not src.url.startswith("https://"):
            raise RuntimeError("다운로드 경로가 HTTPS가 아닙니다.")
        total = int(src.headers.get("Content-Length", 0))
        while data := src.read(4 << 20):
            dst.write(data)
            emit("status", text=f"필수 파일 다운로드 · {name}", stage="download",
                 done=dst.tell(), total=total)
    if digest(part) != expected:
        raise RuntimeError(f"다운로드한 {name}의 SHA-256 불일치. 이 파일을 사용하지 않습니다.")
    part.replace(cached)
    return cached


def install(name, destination, allowed, emit):
    emit("status", text=f"CUDA 구성 파일 확인 중 · {name}")
    with zipfile.ZipFile(archive(name, emit)) as z:
        for member in z.infolist():
            if member.is_dir():
                continue
            pieces = PurePosixPath(member.filename).parts
            relative = "/".join(pieces[1:]) if name.endswith("-source.zip") else pieces[-1]
            if not allowed(relative):
                continue
            target = destination / relative
            if not target.resolve().is_relative_to(destination.resolve()):
                raise RuntimeError("압축 파일 내부 경로 오류")
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(f"{target.name}.{uuid4().hex}.part")
            with z.open(member) as source, partial.open("wb") as out:
                shutil.copyfileobj(source, out, 2 << 20)
            partial.replace(target)


def complete(root, names):
    return all((root / name).is_file() and (root / name).stat().st_size for name in names)


def trial_status(kind, **data):
    done = data.get("done", 0)
    if not done or done % (128 << 20) == 0 or done == data.get("total"):
        suffix = f" · {done >> 20} MiB" if done else ""
        print("* " + data["text"] + suffix, flush=True)


def restore_torch_dlls(dist, missing, emit):
    # Only repair this project's exact wheel. Never install a different torch
    # or overwrite an existing DLL in a user's Python installation.
    root = Path(dist.locate_file("torch/lib")).resolve()
    if (dist.version != TORCH_BUILD or sys.version_info[:2] != (3, 11)
            or sys.platform != "win32" or C.sizeof(C.c_void_p) != 8
            or root != (PROJECT / ".venv/Lib/site-packages/torch/lib").resolve()
            or not root.is_relative_to(PROJECT.resolve())):
        raise RuntimeError(f"PyTorch {dist.version} DLL이 없습니다. 이 환경에 맞는 동일 버전의 PyTorch를 복구하세요.")
    emit("status", text=f"PyTorch {dist.version} 누락 DLL {len(missing)}개 복구 준비")
    with zipfile.ZipFile(archive(TORCH_WHEEL, emit)) as wheel:
        for item in missing:
            name = item.as_posix()
            target = root / item.name
            entry = wheel.getinfo(name)
            if (name != "torch/lib/" + item.name or not name.endswith(".dll")
                    or entry.file_size != item.size or not item.hash or item.hash.mode != "sha256"):
                raise RuntimeError(f"PyTorch 설치 기록 불일치 · {name}")
            root.mkdir(parents=True, exist_ok=True)
            part = target.with_name(f"{target.name}.{uuid4().hex}.part")
            with wheel.open(entry) as source, part.open("xb") as out:
                shutil.copyfileobj(source, out, 2 << 20)
            actual = base64.urlsafe_b64encode(bytes.fromhex(digest(part))).decode().rstrip("=")
            if actual != item.hash.value:
                raise RuntimeError(f"PyTorch DLL SHA-256 불일치 · {name}")
            try:
                part.rename(target)  # Windows refuses to overwrite a concurrent repair.
            except FileExistsError:
                if digest(target) != digest(part):
                    raise


def ensure_torch(emit=trial_status, *, training=True):
    """Run before anything imports torch, including transformers and lm_eval."""
    try:
        dist = metadata.distribution("torch")
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError("Heretic 가상환경에 CUDA용 PyTorch가 설치되어 있지 않습니다.") from exc
    files = [p for p in dist.files or () if p.parent.as_posix() == "torch/lib" and p.suffix == ".dll"]
    if training:
        gpu = device()
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
        runtime = next((m for p in files if (m := re.fullmatch(r"cudart64_(\d+)\.dll", p.name))), None)
        if not runtime or not any(p.name == "torch_cuda.dll" for p in files):
            raise RuntimeError("CUDA용 PyTorch와 해당 설치 기록을 확인할 수 없습니다.")
        major = int(runtime[1])
        if gpu["driver"] // 1000 < major:
            raise RuntimeError(f"PyTorch {dist.version}에 필요한 CUDA {major}.x를 지원하도록 NVIDIA 그래픽 드라이버를 업데이트하세요.")
        emit("status", text=f"{gpu['name']} · PyTorch {dist.version} · CUDA DLL 확인 중")
    missing = []
    for item in files:
        path = Path(dist.locate_file(item))
        if not path.is_file():
            missing.append(item)
        elif item.size is not None and path.stat().st_size != item.size:
            raise RuntimeError(f"PyTorch DLL 크기가 설치 기록과 다릅니다 · {item.name}")
    if missing:
        restore_torch_dlls(dist, missing, emit)
        emit("status", text=f"PyTorch DLL {len(missing)}개 복구 완료")


def cuda12(emit):
    required = ("cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll")
    local = LOCAL / "cuda-12.8"
    for directory in (Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin"), local):
        if complete(directory, required):
            return directory
    for package, targets in (("cuda_cudart-windows-x86_64-12.8.90-archive.zip", required[:1]),
                             ("libcublas-windows-x86_64-12.8.4.1-archive.zip", required[1:])):
        if not complete(local, targets):
            install(package, local, targets.__contains__, emit)
    if not complete(local, required):
        raise RuntimeError("CUDA 12.8 런타임 구성 파일이 불완전합니다.")
    return local


@lru_cache(maxsize=4)
def provision(cc, driver, kv, emit, iq_prefill=False, nvfp4_inputs=False):
    version, plugin = plan(cc, driver, kv)
    if nvfp4_inputs:
        if iq_prefill or driver < 12080:
            raise RuntimeError("NVFP4 연산 입력 전용 CUDA 모듈에는 CUDA 12.8 이상이 필요합니다.")
        plugin = True
        version = "13.5"
    cuda = TOOLS / "cuda-b12977"
    core = ("llama.dll", "ggml-base.dll", "ggml.dll", "ggml-cuda.dll", "libomp.dll",
            "ggml-cpu-alderlake.dll", "ggml-cpu-haswell.dll")
    if version != "13.5" or not complete(cuda, core):
        cuda = LOCAL / ("b12977-cuda-" + version)
        if not complete(cuda, core):
            install(f"llama-b12977-bin-win-cuda-{version}-x64.zip", cuda,
                    lambda n: n in core or (n.startswith("ggml-cpu-") and n.endswith(".dll")), emit)
    if not complete(cuda, core):
        raise RuntimeError("llama.cpp b12977 CUDA 모듈을 준비할 수 없습니다.")

    if plugin or iq_prefill:
        module = IQ_PREFILL_DLL if iq_prefill else (
            "ggml-cuda-kv.dll" if cc == "12.0" else "ggml-cuda-kv-legacy.dll")
        if nvfp4_inputs:
            module = nvfp4_plugin(cc)
        if not (NATIVE / module).is_file():
            raise RuntimeError(f"채팅용 GPU 모듈이 없습니다. {module}")
        runtime = cuda12(emit)
    else:
        module = ""
        major = version.split(".")[0]
        needed = tuple(f"{n}64_{major}.dll" for n in ("cublas", "cublasLt", "cudart"))
        runtime = TOOLS / "runtime-b12977"
        if not complete(runtime, needed):
            runtime = LOCAL / ("runtime-" + version)
            if not complete(runtime, needed):
                install(f"cudart-llama-bin-win-cuda-{version}-x64.zip", runtime, needed.__contains__, emit)
        if not complete(runtime, needed):
            raise RuntimeError(f"CUDA {version} 런타임 구성 파일이 불완전합니다.")

    source = TOOLS / "llama.cpp-b12977"
    files = ("conversion/gemma.py", "gguf-py/gguf/__init__.py", "convert_hf_to_gguf.py")
    if not complete(source, files):
        source = LOCAL / "llama.cpp-b12977"
        if not complete(source, files):
            install("llama-b12977-source.zip", source,
                    lambda n: n.startswith(("conversion/", "gguf-py/gguf/"))
                    or n in ("convert_hf_to_gguf.py", "LICENSE"), emit)
    if not complete(source, files):
        raise RuntimeError("b12977 변환기를 찾을 수 없습니다.")
    return cuda, runtime, source, module


def configure(kv, emit, *, iq_prefill=False, nvfp4_inputs=False):
    gpu = json.loads(os.environ["HERETIC_CHAT_GPU"]) if "HERETIC_CHAT_GPU" in os.environ else device()
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
    emit("status", text=f"{gpu['name']} · CUDA 런타임 확인 중")
    if iq_prefill and not iq_prefill_available(gpu):
        raise RuntimeError("IQ FP4 프리필 모듈이나 SM 12.0 GPU를 사용할 수 없습니다. Q8을 선택하세요.")
    cuda, runtime, source, plugin = provision(gpu["cc"], gpu["driver"], kv, emit, iq_prefill, nvfp4_inputs)
    os.environ.update(HERETIC_CHAT_CUDA=str(cuda), HERETIC_CHAT_RUNTIME=str(runtime),
                      HERETIC_CHAT_SOURCE=str(source), HERETIC_CHAT_PLUGIN=plugin)
    # The parent may already have imported these paths for another KV choice.
    from . import trial_gguf
    trial_gguf.CUDA, trial_gguf.RUNTIME, trial_gguf.SOURCE = cuda, runtime, source
    print(f"[CUDA] {gpu['name']} sm_{gpu['cc']} · {runtime} · {plugin or 'ggml-cuda.dll'}", flush=True)


def check_trial(precision):
    """Fail before recycling the old study or reading the model shards."""
    if os.environ.get("HERETIC_AUTO_CUDA") != "1":
        return
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("선택한 RTX에서 PyTorch CUDA를 초기화하지 못했습니다. NVIDIA 드라이버를 확인하세요.")
    name = torch.cuda.get_device_name(0)
    if precision not in (None, "BF16"):
        from .trial_llama import libraries

        libraries()  # Cached for all subsequent setup/evaluation passes.
    trial_status("status", text=f"{precision or 'BF16'} · {name} · PyTorch CUDA {torch.version.cuda} 준비 완료")


if __name__ == "__main__":
    gpu = device()
    if sys.argv[1:] == ["--batch"]:
        if not re.fullmatch("GPU-[0-9a-fA-F-]+", gpu["uuid"]):
            raise SystemExit("Invalid NVIDIA GPU UUID")
        label = re.sub(r"[^A-Za-z0-9 ._-]", "", gpu["name"].removeprefix("NVIDIA "))
        print(gpu["uuid"] + "|" + label)
    else:
        print(json.dumps(gpu))
