# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prepare project-local Python packages, evaluation data and llama.cpp tools on Windows."""
from __future__ import annotations

import argparse
import base64
from contextlib import contextmanager
import hashlib
from importlib import metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from heretic.project_paths import QUANT_TOOLS
from heretic.trial_runtime import SHA, TORCH_BUILD, archive, complete, digest, install, trial_status

VENV = ROOT / ".venv"
PYTHON = VENV / "Scripts" / "python.exe"
CONVERTER = ("conversion/gemma.py", "gguf-py/gguf/__init__.py", "convert_hf_to_gguf.py")
ENCODER = ("ggml-base.dll", "libomp.dll")

PROMPT_SHA = "aabcea089c72588a259d882d7117f372fcdda2278982bb8c357ca1c649c090e5"
DATA = (
    ("mlabonne/harmful_behaviors", "01cead01398926d81f7c52bdb790ee8cf77ebba7",
     "text", 100, "5b3d4baa7639ef78e043efe56fab40ffdcf3a38d49251db3448b3e92f802ca2a"),
    ("jkminder/xstest-overrefusal", "57795f40d6fa5639a628b6217ec8e5ccf5f1a187",
     "prompt", 214, "114321d69f8d8026e61898a56f4816921eaddab0b92b57dbb50197ba9444537d"),
)


def prepare_prompts():
    target = ROOT / "prompts" / "combined_refusal_test.txt"
    if target.exists():
        if digest(target) != PROMPT_SHA:
            raise RuntimeError(f"Existing evaluation file differs. Preserved {target}")
        print("314 prompts already present (SHA-256 verified).")
        return

    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    prompts = []
    for repo, revision, column, count, expected in DATA:
        path = Path(hf_hub_download(
            repo, filename="data/test-00000-of-00001.parquet", repo_type="dataset",
            revision=revision, cache_dir=str(ROOT / "cache" / "hub"),
        ))
        if digest(path) != expected:
            raise RuntimeError(f"Unexpected SHA-256 for {repo} at {revision}")
        rows = pq.read_table(path, columns=[column])[column].to_pylist()
        prompts.extend(row.strip() for row in rows[:count])
    data = ("\r\n".join(prompts) + "\r\n").encode("utf-8")
    if len(prompts) != 314 or hashlib.sha256(data).hexdigest() != PROMPT_SHA:
        raise RuntimeError("Unexpected evaluation data. No prompt file written.")
    target.parent.mkdir(exist_ok=True)
    with target.open("xb") as f:
        f.write(data)
    print("Prepared 314 prompts (SHA-256 verified).")


def prepare_quantization():
    src = "llama-b12977-source.zip"
    cpu = "llama-b12977-bin-win-cpu-x64.zip"
    QUANT_TOOLS.mkdir(exist_ok=True)
    # The native build scripts also consume the exact original source archive.
    zip_path = QUANT_TOOLS / src
    if zip_path.exists():
        if digest(zip_path) != SHA[src]:
            raise RuntimeError(f"Unexpected archive. Preserved {zip_path}")
    else:
        cached = archive(src, trial_status)
        with cached.open("rb") as source, zip_path.open("xb") as dest:
            shutil.copyfileobj(source, dest)
    converter = QUANT_TOOLS / "llama.cpp-b12977"
    binaries = QUANT_TOOLS / "bin-b12977"
    install(src, converter,
            lambda n: n.startswith(("conversion/", "gguf-py/gguf/"))
            or n in ("LICENSE", "convert_hf_to_gguf.py"), trial_status)
    install(cpu, binaries,
            lambda n: n in ("ggml-base.dll", "libomp.dll") or n.startswith("LICENSE"),
            trial_status)
    if not complete(converter, CONVERTER) or not complete(binaries, ENCODER):
        raise RuntimeError("Incomplete b12977 tools")
    print("Prepared llama.cpp b12977 converters and GGML CPU encoder.")


def _installed():
    """Read package metadata only. Never import torch to check the environment."""
    import tomllib

    try:
        from packaging.requirements import Requirement
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        if metadata.version(project["name"]) != project["version"]:
            return False
        for raw in project["dependencies"]:
            req = Requirement(raw)
            if req.marker is None or req.marker.evaluate():
                if not req.specifier.contains(metadata.version(req.name), prereleases=True):
                    return False
        return _cuda_packages()
    except (ImportError, metadata.PackageNotFoundError):
        return False


def _cuda_packages():
    packages = VENV / "Lib" / "site-packages"
    return complete(packages, ("torch/lib/torch_cuda.dll",)) and any(
        complete(packages / "torchvision", (name,)) for name in ("_C_stable.pyd", "_C.pyd")
    )


def _python(*args):
    subprocess.run([str(PYTHON), "-I", "-X", "utf8", "-u", *args], cwd=ROOT, check=True)


def _make_project_link_relative():
    """Python 3.11 reads .pth with the Windows locale, even with -X utf8."""
    packages = VENV / "Lib" / "site-packages"
    link = packages / "heretic_llm.pth"
    if not link.is_file() or link.resolve() != link:
        return
    original = link.read_bytes()
    # Only normalize the one-line path generated by this project's editable install.
    # Leave custom .pth code, other projects and other packages untouched.
    if original.splitlines() != [str(ROOT / "src").encode("utf-8")]:
        return
    relative = os.path.relpath(ROOT / "src", packages).encode("ascii") + b"\n"

    def record_line(data):
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
        return b"heretic_llm.pth,sha256=" + digest + b"," + str(len(data)).encode("ascii")

    link.write_bytes(relative)
    for record in packages.glob("heretic_llm-*.dist-info/RECORD"):
        if record.resolve() != record:
            continue
        content = record.read_bytes()
        old = record_line(original)
        if old in content.splitlines():
            record.write_bytes(content.replace(old, record_line(relative), 1))
    print("[OK] Local src path / 가상환경의 프로젝트 경로를 상대 경로로 설정했습니다.", flush=True)


def _packages():
    if _installed():
        print("[OK] Python packages / 기존 가상환경 사용", flush=True)
        return
    print("[1/3] Installing dependencies / 패키지 설치 중. 첫 설치는 수 GB를 내려받을 수 있습니다.", flush=True)
    try:
        metadata.version("pip")
    except metadata.PackageNotFoundError:
        _python("-m", "ensurepip", "--upgrade")
    pip = ("-m", "pip", "--isolated", "--require-virtualenv", "--disable-pip-version-check",
           "install", "--no-input")
    _python(*pip, "--upgrade", "pip")
    if not _cuda_packages():
        _python(*pip, "--no-cache-dir", f"torch=={TORCH_BUILD}", "torchvision==0.29.2+cu132",
                "--index-url", "https://download.pytorch.org/whl/cu132")
    _python(*pip, "-e", str(ROOT))
    _make_project_link_relative()
    # Use a fresh interpreter to see newly installed package metadata and .pth files.
    _python(str(ROOT / "prepare_windows.py"), "--verify-packages")


@contextmanager
def _setup_lock():
    import msvcrt

    cache = ROOT / "cache"
    cache.mkdir(exist_ok=True)
    with (cache / "windows-setup.lock").open("a+b") as handle:
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("Setup is running in another window. 다른 창에서 설치 중입니다.") from exc
        yield


def startup():
    if VENV.resolve() != VENV or PYTHON.resolve() != PYTHON:
        raise RuntimeError(f"Use a local virtual environment in {VENV}")
    # The launcher uses -S so a broken .pth cannot prevent this repair.
    # Re-enter normally afterwards to activate site-packages and check sys.prefix.
    with _setup_lock():
        if not PYTHON.is_file():
            print(f"Creating virtual environment / 가상환경 생성 중 · {VENV}", flush=True)
            subprocess.run([sys.executable, "-I", "-m", "venv", str(VENV)], cwd=ROOT, check=True)
        _make_project_link_relative()
    _python(str(ROOT / "prepare_windows.py"), "--inside-venv")


def _inside_venv():
    if (Path(sys.prefix).resolve() != VENV or sys.prefix == sys.base_prefix
            or Path(sys.executable).resolve() != PYTHON):
        raise RuntimeError(f"Check the project environment / 가상환경을 확인하세요 · {VENV}")
    with _setup_lock():
        _packages()
        print("[2/3] Checking 314 prompts / 평가 문항 확인 중", flush=True)
        prepare_prompts()
        print("[3/3] Checking llama.cpp b12977 / 양자화 도구 확인 중", flush=True)
        if not (complete(QUANT_TOOLS / "llama.cpp-b12977", CONVERTER)
                and complete(QUANT_TOOLS / "bin-b12977", ENCODER)):
            prepare_quantization()
        print("[OK] Setup complete / 실행 준비 완료", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--only", choices=("prompts", "quantization"))
    group.add_argument("--startup", action="store_true", help="Prepare the local TUI environment")
    group.add_argument("--inside-venv", action="store_true", help=argparse.SUPPRESS)
    group.add_argument("--verify-packages", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if os.name != "nt" or sys.version_info < (3, 11):
        parser.error("Use the project's Windows Python 3.11 environment.")
    if (args.startup or args.inside_venv or args.verify_packages) and (
        sys.version_info[:2] != (3, 11) or sys.maxsize <= 2**32
        or sys.implementation.name != "cpython"
    ):
        raise RuntimeError("Python 3.11 x64 required. Python 3.11 64비트와 .venv를 확인하세요.")
    if args.startup:
        return startup()
    if args.inside_venv:
        return _inside_venv()
    if args.verify_packages:
        if not _installed():
            raise RuntimeError("Incomplete Python setup. CUDA용 PyTorch와 프로젝트 패키지를 확인하세요.")
        return
    if args.only != "quantization":
        prepare_prompts()
    if args.only != "prompts":
        prepare_quantization()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"[!] {exc}", file=sys.stderr)
        raise SystemExit(1)
