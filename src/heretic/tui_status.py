# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read-only Optuna journal view and Windows device telemetry. No torch imports."""

from __future__ import annotations

import ctypes as C
import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import mean

import psutil

from .project_paths import CHECKPOINTS, ROOT, STAGED, active_journal
from .refusal_groups import trial_counts
from .study_lock import marker_busy


def model_label(folder: Path) -> str:
    """Identify the local model without opening weights or loading Transformers."""
    try:
        cfg = json.loads((folder / "config.json").read_bytes())
    except (OSError, ValueError):
        return "—"
    if not isinstance(cfg, dict):
        return "—"
    text = cfg.get("text_config") or cfg
    if not isinstance(text, dict):
        return "—"
    kind = cfg.get("model_type") or text.get("model_type")
    layers = text.get("num_hidden_layers")
    name = ""
    for key in ("model_id", "_name_or_path", "name_or_path"):
        value = cfg.get(key)
        if isinstance(value, str) and value.isprintable():
            name = Path(value.strip()).name
            if name and name.casefold() != "models":
                break
            name = ""

    if kind in ("qwen4_moe", "qwen4_moe_text"):
        if (layers == 40 and text.get("hidden_size") == 2048
                and text.get("num_experts") == 256 and text.get("num_experts_per_tok") == 8):
            return "Qwen4 35B A3B"
        return name or "Qwen4 MoE"
    if kind in ("gemma4", "gemma4_text"):
        if layers == 60 and not text.get("enable_moe_block"):
            it = name.lower().endswith("-it") or (not name and (folder / "chat_template.jinja").is_file())
            return "Gemma 4 31B IT" if it else "Gemma 4 31B"
        return name or "Gemma 4"
    if name:
        return name
    return kind.replace("_", " ") if isinstance(kind, str) and kind and kind.isprintable() else "—"


@dataclass
class Snapshot:
    precision: str = ""
    batch: int = 0
    total: int = 0
    complete: int = 0
    processed: int = 0
    current: int = 0
    started: float = 0
    avg: float = 0
    baseline: str = ""
    scores: list = field(default_factory=list)
    finished: bool = False
    staged: bool = False
    stage: int = 0
    preferred: int = 0
    kl_limit: float = 0.1
    details: dict = field(default_factory=dict)
    # Diagnostic summaries are separate from the original [id, count, KL] rows.
    audits: dict = field(default_factory=dict)
    baseline_audit: dict = field(default_factory=dict)
    last_review: dict = field(default_factory=dict)
    run_id: str = ""
    layer_model: str = ""
    first_started: float = 0

    @classmethod
    def read(cls, path=None):
        out = cls()
        indices, stages, plans = {}, {}, {}
        starts, ends, scores, durations = {}, {}, {}, []
        trial_id = -1
        with (path or active_journal()).open("rb") as handle:
            for line in handle:
                if not line.endswith(b"\n"):
                    break  # Optuna may still be appending this record.
                row = json.loads(line)
                op = row["op_code"]
                attrs = row.get("user_attr", {})
                if op == 2:
                    if "layer_model" in attrs:
                        out.layer_model = attrs["layer_model"]
                    for baseline in attrs.get("layer_baselines", {}).values():
                        if baseline.get("audit"):
                            out.baseline_audit = baseline["audit"]
                    for name, audit in attrs.items():
                        if name.startswith(("audit_review_", "audit_saved_", "audit_merged_")):
                            out.audits.setdefault(audit["trial"], {})[audit["role"]] = audit
                            out.last_review = {k: audit[k] for k in ("trial", "role", "file")}
                    if "settings" in attrs:
                        cfg = json.loads(attrs["settings"])
                        fmt = cfg.get("trial_format") or (
                            "NVFP4" if cfg.get("trial_nvfp4") else "Q4_K_M" if cfg.get("trial_q4") else "BF16"
                        )
                        out.precision = fmt
                        out.run_id = cfg.get("layer_run_id") or ""
                        key = "nvfp4_batch_size" if fmt == "NVFP4" else "q4_batch_size"
                        out.batch = cfg.get("batch_size", 0) if fmt == "BF16" else (
                            cfg.get("trial_batch_size") or cfg.get(key) or 0
                        )
                        out.total = cfg.get("n_trials", 0)
                        options = cfg.get("modifier", {}).get("StagedARA")
                        out.staged = options is not None
                        if out.staged:
                            out.kl_limit = options.get("kl_limit", 0.1)
                    if "preferred_trial" in attrs:
                        out.preferred = attrs["preferred_trial"]
                    if "finished" in attrs:
                        out.finished = bool(attrs["finished"])
                elif op in (4, 6):
                    if op == 4:
                        trial_id += 1
                    idx = row.get("trial_id", trial_id)
                    if row.get("datetime_start"):
                        starts[idx] = datetime.fromisoformat(row["datetime_start"]).timestamp()
                    if row.get("datetime_complete"):
                        ends[idx] = (datetime.fromisoformat(row["datetime_complete"]).timestamp(), row["state"])
                elif op == 8:
                    if "index" in attrs:
                        indices[row["trial_id"]] = attrs["index"]
                    if "stage" in attrs:
                        out.stage = attrs["stage"]
                        stages[row["trial_id"]] = out.stage
                    if "parameters" in attrs:
                        plan = attrs["parameters"]
                        if isinstance(plan, dict):
                            layers = plan.get("layers", [])
                            modes = [x.get("mode", "both") for x in layers if x.get("slot")]
                            plans[row["trial_id"]] = dict(
                                parent=plan.get("parent"), layers=len(modes),
                                attention=sum(m != "mlp" for m in modes),
                                mlp=sum(m != "attn" for m in modes),
                            )
                    if "scores" in attrs:
                        scores[row["trial_id"]] = {s["name"]: s for s in attrs["scores"]}
        out.first_started = min(starts.values(), default=0)
        out.processed = len(ends)
        for idx, (end, state) in ends.items():
            if state != 1:
                continue
            out.complete += 1
            if idx in starts and end > starts[idx]:
                durations.append(end - starts[idx])
            items = scores.get(idx, {})
            if "Refusals" in items and "KL divergence" in items:
                refusal = items["Refusals"]
                if refusal["score"].get("audit"):
                    out.audits.setdefault(indices.get(idx, idx + 1), {})["trial"] = refusal["score"]["audit"]
                if not out.baseline_audit and refusal["baseline"].get("audit"):
                    out.baseline_audit = refusal["baseline"]["audit"]
                out.baseline = refusal["baseline"]["md_display"].split(" ")[0]
                out.scores.append((indices.get(idx, idx + 1), refusal["score"]["md_display"].split(" ")[0],
                                   items["KL divergence"]["score"]["value"]))
                number = indices.get(idx, idx + 1)
                out.details[number] = dict(
                    refusals=trial_counts(refusal["score"], number),
                    stage=stages.get(idx, 0), end=end, seconds=max(0, end - starts.get(idx, end)),
                    **plans.get(idx, {}),
                )
        if out.staged:
            out.processed = out.complete
        if durations:
            out.avg = mean(durations[-5:])
        pending = starts.keys() - ends.keys()
        if pending and max(pending) == trial_id:
            idx = max(pending)
            out.current, out.started = indices.get(idx, out.processed + 1), starts[idx]
        return out


def in_use():
    return any(marker_busy(p) for d in (STAGED, CHECKPOINTS) for p in d.glob("*.jsonl.active")) or any(
        ROOT.glob(".heretic-trial-*.gguf")
    )


class Hardware:
    """Only query the UUID already selected by the layerwise launcher."""
    def __init__(self):
        self.nvml = None
        self.device = C.c_void_p()
        self.gpu = self.vram = None
        self.ram = (0, 1)
        self.cpu = None
        self._cpu_ready = False
        self.sensors = {}
        try:
            dll = C.WinDLL(str(Path(os.environ["SystemRoot"]) / "System32" / "nvml.dll"))
            if dll.nvmlInit_v2() == 0:
                self.nvml = dll
                uuid = os.environ["CUDA_VISIBLE_DEVICES"].encode("ascii")
                if dll.nvmlDeviceGetHandleByUUID(uuid, C.byref(self.device)):
                    self.close()
        except (KeyError, AttributeError, OSError):
            self.close()

    def read_vram(self):
        """Board usage on the selected UUID, shared by the TUI and expert cache."""
        if self.nvml is None:
            return None
        try:
            mem = (C.c_uint64 * 3)()
            if not self.nvml.nvmlDeviceGetMemoryInfo(self.device, mem) and 0 <= mem[2] <= mem[0] and mem[0]:
                return mem[2], mem[0]
        except (AttributeError, OSError):
            pass
        return None

    def sample(self):
        cpu = psutil.cpu_percent(interval=None)
        self.cpu = cpu if self._cpu_ready else None
        self._cpu_ready = True
        self.sensors = {}
        self.gpu = self.vram = None
        vm = psutil.virtual_memory()
        self.ram = (vm.total - vm.available, vm.total)
        if self.nvml is None:
            return
        try:
            self.vram = self.read_vram()
            util = (C.c_uint32 * 2)()
            self.gpu = None if self.nvml.nvmlDeviceGetUtilizationRates(self.device, util) else util[0]
            if self.gpu is not None:
                self.sensors["memoryBusy"] = util[1]
            # An unsupported optional sensor must not disable the other readings.
            for key, name, args, scale in (
                ("watts", "PowerUsage", (), 1000),
                ("limit", "EnforcedPowerLimit", (), 1000),
                ("temp", "Temperature", (0,), 1),
                ("mhz", "ClockInfo", (1,), 1),
                # Device-wide PCIe counters (KB/s), TX/RX from the GPU's perspective.
                ("pcieTx", "PcieThroughput", (0,), 1),
                ("pcieRx", "PcieThroughput", (1,), 1),
            ):
                try:
                    value = C.c_uint()
                    query = getattr(self.nvml, "nvmlDeviceGet" + name)
                    if query(self.device, *args, C.byref(value)) == 0:
                        self.sensors[key] = value.value / scale
                except (AttributeError, OSError):
                    continue
        except (AttributeError, OSError):
            self.close()

    def close(self):
        if self.nvml is not None:
            self.nvml.nvmlShutdown()
            self.nvml = None
