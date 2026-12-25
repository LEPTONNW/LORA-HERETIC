# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pinned evaluation assets shipped with the portable layerwise project."""

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path

from .project_paths import ROOT

BUNDLE = ROOT / "resources" / "evaluation"
CLASSIFIER = "VINAY-UMRETHE/Refusal-Classifier"
REVISION = "8d60280075beb3d5dc3b416cfed14dea53dec2bb"
DATASETS = {
    "mlabonne/harmless_alpaca": "02c6a92cfcf11bb0c387334f8146d149d65b587f",
    "mlabonne/harmful_behaviors": "01cead01398926d81f7c52bdb790ee8cf77ebba7",
}


@contextmanager
def offline_model_loading():
    """Guard local model initialization inside the isolated layerwise worker."""
    from huggingface_hub import constants

    # The Hub client checks its imported flag on every request. Libraries
    # imported lazily by Transformers may also read the environment directly.
    previous = constants.HF_HUB_OFFLINE
    env = os.environ.get("HF_HUB_OFFLINE")
    try:
        os.environ["HF_HUB_OFFLINE"] = "1"
        constants.HF_HUB_OFFLINE = True
        yield
    finally:
        constants.HF_HUB_OFFLINE = previous
        if env is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = env


def _verified(repo: str, revision: str, names: tuple[str, ...]) -> Path:
    """Reject incomplete or mixed snapshots before passing a path to a loader."""
    folder = BUNDLE / repo
    path = BUNDLE / "manifest.json"
    try:
        manifest = json.loads(path.read_bytes())[repo]
        if manifest["revision"] != revision:
            raise ValueError("unexpected revision")
        for name in names:
            path = folder / name
            digest = hashlib.sha256()
            with path.open("rb") as source:
                if path.suffix in (".safetensors", ".parquet"):
                    if source.read(64).startswith(b"version https://git-lfs.github.com/spec/v1"):
                        raise RuntimeError(
                            f"Git LFS pointer found at {path}. Run git lfs install and git lfs pull "
                            "in your clone. For a ZIP with pointers, clone this branch with Git LFS."
                        )
                    source.seek(0)
                for chunk in iter(lambda: source.read(2**20), b""):
                    digest.update(chunk)
            if digest.hexdigest() != manifest["sha256"][name]:
                raise ValueError("SHA-256 mismatch")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(
            f"Bundled evaluation file missing or invalid: {path}. "
            f"Restore resources/evaluation from the same release ({repo} @ {revision})."
        ) from exc
    return folder


def classifier_folder() -> Path:
    return _verified(
        CLASSIFIER, REVISION,
        ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"),
    )


def bundled_prompts(specification, split: str, column: str) -> dict[str, list] | None:
    """Keep the original repo ID and commit in saved studies without probing the Hub."""
    repo = specification.dataset
    revision = DATASETS.get(repo)
    if (revision is None or specification.config not in (None, "default")
            or specification.commit not in (None, revision) or Path(repo).exists()):
        return None

    from datasets import ReadInstruction
    from pyarrow.parquet import read_table

    files = {key: f"data/{key}-00000-of-00001.parquet" for key in ("train", "test")}
    folder = _verified(repo, revision, tuple(files.values()))
    tables = {name: read_table(folder / file, columns=[column], use_threads=False)
              for name, file in files.items()}
    lengths = {name: len(table) for name, table in tables.items()}
    rows = []
    for part in ReadInstruction.from_spec(split).to_absolute(lengths):
        rows.extend(tables[part.splitname][column][part.from_:part.to].to_pylist())
    specification.commit = revision
    return {column: rows}
