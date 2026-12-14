# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reproducible CUDA-only extension from the local pinned b12977 archive."""
import hashlib
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from heretic.project_paths import LOCAL_RUNTIME, tools_directory

ROOT = HERE.parent / "build" / "kv-native" / "src"
ZIP = tools_directory() / "llama-b12977-source.zip"
if not ZIP.is_file():
    ZIP = LOCAL_RUNTIME / "archives" / ZIP.name
if hashlib.sha256(ZIP.read_bytes()).hexdigest() != "67a9a937ba5b4545e480368cdd0a700cecdc61cd043b3d35ccdaf9aede3922af":
    raise SystemExit("Unexpected llama.cpp source revision")
with zipfile.ZipFile(ZIP) as archive:
    for item in archive.infolist():
        if item.is_dir():
            continue
        name = item.filename.split("/", 1)[1]
        path = ROOT / name
        if not path.resolve().is_relative_to(ROOT.resolve()):
            raise ValueError(name)
        data = archive.read(item)
        if name == "ggml/src/ggml-cuda/mmq.cu" and "--iq-fp4" in sys.argv:
            s = data.decode()
            marker = "void ggml_cuda_mul_mat_q(\n"
            if s.count(marker) != 1:
                raise ValueError("Unexpected b12977 MMQ entry point")
            i = s.index(marker)
            j = s.index("{", i) + 1
            kernel = (HERE / "iq-prefill.cuh").read_text(encoding="utf-8")
            hook = "\n    if (!ids && !fusion && heretic_iq_prefill(ctx, src0, src1, dst)) return;\n"
            data = (s[:i] + kernel + "\n" + s[i:j] + hook + s[j:]).encode()
        if name == "ggml/src/ggml-cuda/set-rows.cu":
            s = data.decode()
            start = s.index("} else if (dst->type == GGML_TYPE_Q4_0)")
            branch = s[start:s.index("} else if", start+1)]
            nv = branch.replace("Q4_0", "NVFP4").replace("q4_0", "nvfp4").replace("QK4_0", "QK_NVFP4")
            s = s[:start] + nv + s[start:]
            s = s.replace('#include "cpy-utils.cuh"', '#include "cpy-utils.cuh"\n'+
                          (HERE / "nvfp4-kv.cuh").read_text(encoding="utf-8"), 1)
            data = s.encode()
        if name == "ggml/src/ggml-cuda/ggml-cuda.cu":
            s = data.decode()
            i = s.index("op->type == GGML_TYPE_Q4_0", s.index("case GGML_OP_SET_ROWS:", s.index("case GGML_OP_SET_ROWS:")+1))
            data = (s[:i] + "op->type == GGML_TYPE_NVFP4 || " + s[i:]).encode()
        if name == "ggml/src/ggml-cuda/fattn.cu":
            s = data.decode()
            i = s.index("case GGML_TYPE_Q4_0:", s.index("static bool ggml_cuda_fattn_kv_type_supported"))
            data = (s[:i] + "case GGML_TYPE_NVFP4:\n        " + s[i:]).encode()
        if not path.exists() or path.read_bytes() != data:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
