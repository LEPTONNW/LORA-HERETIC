# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a separate b12977 chat loader for tied, unit-scale NVFP4 Gemma 4 embeddings."""
import hashlib
from pathlib import Path
import zipfile

here = Path(__file__).resolve().parent
archive = here.parents[1] / "양자화도구" / "llama-b12977-source.zip"
folder = here.parent / "build" / "tied-native" / "src"
if hashlib.sha256(archive.read_bytes()).hexdigest() != "67a9a937ba5b4545e480368cdd0a700cecdc61cd043b3d35ccdaf9aede3922af":
    raise SystemExit("Unexpected llama.cpp source revision")
with zipfile.ZipFile(archive) as z:
    for info in z.infolist():
        if info.is_dir():
            continue
        relative = info.filename.split("/", 1)[1]
        path = folder / relative
        if not path.resolve().is_relative_to(folder.resolve()):
            raise ValueError(relative)
        data = z.read(info)
        if relative == "src/llama-model.cpp":
            old = b"const ggml_op op = llm_tensor_info_for(tn.tensor).op;"
            assert data.count(old) == 1
            # Match the loader's TOKEN_EMBD + TENSOR_DUPLICATED → OUTPUT rule.
            # The original pass must own the scale so its tensor count is correct.
            # The output pass may place a duplicate scale on a different device.
            data = data.replace(old, b"""const bool tied_nvfp4 = this->arch == LLM_ARCH_GEMMA4 &&
        tn.tensor == LLM_TENSOR_TOKEN_EMBD && t && t->type == GGML_TYPE_NVFP4;
    const ggml_op op = tied_nvfp4 ? GGML_OP_MUL_MAT : llm_tensor_info_for(tn.tensor).op;""")
        if not path.exists() or path.read_bytes() != data:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
