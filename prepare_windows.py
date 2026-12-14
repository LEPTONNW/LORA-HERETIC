# SPDX-License-Identifier: AGPL-3.0-or-later
"""Materialize public evaluation data and pinned llama.cpp tools on Windows."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from heretic.project_paths import QUANT_TOOLS
from heretic.trial_runtime import SHA, archive, complete, digest, install, trial_status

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
    if not complete(converter, ("conversion/gemma.py", "gguf-py/gguf/__init__.py",
                                "convert_hf_to_gguf.py")) or not complete(
            binaries, ("ggml-base.dll", "libomp.dll")):
        raise RuntimeError("Incomplete b12977 tools")
    print("Prepared llama.cpp b12977 converters and GGML CPU encoder.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("prompts", "quantization"))
    option = parser.parse_args().only
    if os.name != "nt" or sys.version_info < (3, 11):
        parser.error("Use the project's Windows Python 3.11 environment.")
    if option != "quantization":
        prepare_prompts()
    if option != "prompts":
        prepare_quantization()


if __name__ == "__main__":
    main()
