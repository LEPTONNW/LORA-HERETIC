# SPDX-License-Identifier: AGPL-3.0-or-later
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import MagicMock, patch

from heretic import quantization as q, trial_chat as chat
from heretic.quant_worker import _encode_request


class XSWorkerTests(TestCase):
    def test_repeated_repair_preserves_row_order_and_next_header(self):
        # The tied embedding grows from 384 to 768 to 1536 sampled rows.
        cols = 5376
        stride = 2 * cols
        next_header = b"16 192 5376\n"

        def encode(raw, count, width, kind, scale, h):
            self.assertEqual((len(raw), width, kind, scale), (count * stride, cols, fmt, 1))
            self.assertEqual(h.shape, (cols,))
            return b"".join(raw[i:i+2] for i in range(0,len(raw),stride))

        with ThreadPoolExecutor(max_workers=2) as pool:
            for rows,fmt in ((768,"IQ2_XS"),(1024,"IQ3_XXS"),(1025,"IQ2_XS"),
                             (1536,"IQ2_XS"),(1536,"IQ3_XXS")):
                with self.subTest(rows=rows,fmt=fmt):
                    indices = [i.to_bytes(2,"little") for i in range(rows)]
                    stream = BytesIO()
                    stream.write(bytes(cols * 4))
                    for index in indices:
                        stream.write(index * cols)
                    stream.write(next_header)
                    stream.seek(0)
                    parts = _encode_request(stream,pool,encode,fmt,rows,cols)
                    self.assertEqual(b"".join(parts),b"".join(indices))
                    self.assertEqual(stream.read(),next_header)

    def test_rejects_invalid_or_truncated_xs_payload(self):
        with ThreadPoolExecutor(max_workers=1) as pool:
            for rows,cols in ((0,256),(q.MAX_REPAIR_ROWS+1,256),(1,257)):
                with self.assertRaises(ValueError):
                    _encode_request(BytesIO(),pool,bytes,"IQ2_XS",rows,cols)
            for size in (256*4-1,256*4+256*2-1):
                with self.assertRaises(EOFError):
                    _encode_request(BytesIO(bytes(size)),pool,bytes,"IQ3_XXS",1,256)


class CancellationTests(TestCase):
    def test_idle_pipe_does_not_hold_stdin_during_native_import(self):
        # A blocking CRT read here can stall the first NumPy import on Windows.
        with ExitStack() as stack:
            read_fd, write_fd = os.pipe()
            reader = stack.enter_context(os.fdopen(read_fd, "rb", buffering=0))
            writer = stack.enter_context(os.fdopen(write_fd, "wb", buffering=0))
            stack.enter_context(patch.object(sys, "stdin", reader))
            interrupted = stack.enter_context(patch("_thread.interrupt_main"))
            first_read = threading.Event()
            original = os.read

            def tracked(fd, size):
                if fd == read_fd:
                    first_read.set()
                return original(fd, size)

            stack.enter_context(patch("os.read", tracked))
            listener = threading.Thread(target=q.listen_for_cancel, daemon=True)
            listener.start()
            try:
                self.assertFalse(first_read.wait(.25))
                writer.write(b"can")
                self.assertTrue(first_read.wait(3))
                interrupted.assert_not_called()
                writer.write(b"cel\n")
                listener.join(timeout=3)
                self.assertFalse(listener.is_alive())
                interrupted.assert_called_once_with()
            finally:
                writer.close()
                listener.join(timeout=1)


class QuantizationTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.output = self.root / "output"
        self.output.mkdir()
        self.quant = self.root / "quantization"
        self.enterContext(patch.multiple(q, ROOT=self.root, MODEL=self.root / "models",
                                         OUTPUT=self.output, QUANTIZATION=self.quant,
                                         CACHE=self.root / "cache" / "gsq31"))
        for name in q.TOKEN_FILES:
            (self.output / name).write_text("{}", encoding="utf-8")
        (self.output / "model.safetensors.index.json").write_text("{}")
        (self.output / "layerwise-ara.json").write_text('{"trial": 96}')

    def test_quality_labels_apply_once_and_leave_checkpoints_alone(self):
        from heretic import quant_resume
        for mode, suffix in (("fast", "Fast"), ("balanced", "Balance"),
                             ("high", "HQ"), ("high_plus", "Ultra")):
            expected = "Trial-096-" + suffix
            for raw in ("Trial-096", expected, "Trial-096-hq", "Trial-096-Fast-Ultra"):
                self.assertEqual(q.output_name(raw, mode), expected)
            self.assertEqual(q.output_name("수동-2.95bpw", mode), "수동-2.95bpw-" + suffix)
            self.assertEqual(len(q.output_name("모"*128, mode)), 128)
            for profile in ("IQ2_S", "IQ2_M", "IQ3_S"):
                target = q.destination(expected, profile)
                self.assertEqual(target, self.quant / profile / (expected+".gguf"))
                self.assertEqual(target.with_suffix(".gguf.json").name, expected+".gguf.json")
        with patch.object(quant_resume, "active", SimpleNamespace(state={"identity":{"name":"Old"}})):
            self.assertEqual(q.output_name("Old", "high"), "Old")
            self.assertEqual(q.output_name("", "high", repair_stem="base-Fast"), "Old")
        self.assertEqual(q.base_name("HQ-Model-HQ-v2"), "HQ-Model-HQ-v2")

    def test_export_checks_labeled_gguf_and_sidecar_before_loading(self):
        with (patch("heretic.tui_status.in_use", return_value=False),
              patch("heretic.trial_runtime.ensure_torch", side_effect=AssertionError("unexpected model setup")),
              patch.dict(os.environ)):
            for mode, label in q.QUALITY_SUFFIX.items():
                target = q.destination("Trial-096-" + label, "IQ2_S")
                target.parent.mkdir(parents=True, exist_ok=True)
                existing = target if mode in ("fast", "high") else target.with_suffix(".gguf.json")
                existing.write_bytes(b"existing")
                for name in ("Trial-096", target.stem):
                    options = {"gsq_percent": 1} if mode == "high_plus" else {}
                    if mode in q.REFINE_MODES:
                        actual = q.refine_target(q.output_name(name, mode), "IQ2_S")
                        self.assertEqual(actual, target.with_name("Trial-096-2-" + label + ".gguf"))
                        # Automatic naming does not bypass the source/receipt requirement.
                        with self.assertRaisesRegex(ValueError, "ARA"):
                            q.run("output", "IQ2_S", name, quality_mode=mode)
                        continue
                    with self.assertRaises(FileExistsError) as err:
                        q.run("output", "IQ2_S", name, quality_mode=mode, **options)
                    self.assertIn(target.name, str(err.exception))
                self.assertEqual(existing.read_bytes(), b"existing")

    def test_repair_validates_same_labeled_path_as_export(self):
        from heretic import quant_repair
        model = q.destination("demo-Fast", "IQ2_S")
        model.parent.mkdir(parents=True)
        side = model.with_suffix(".gguf.json")
        for path in (model, side):
            path.write_bytes(b"original")
        meta = {"source": "output", "profile": "IQ2_S"}
        with (patch.object(quant_repair, "_approved_pair", return_value=(model,side,meta)),
              patch.object(quant_repair, "_idle"), patch.object(q, "run", return_value=None) as export):
            with self.assertRaises(ValueError):
                quant_repair.rebuild("key","receipt","demo", save_mode="replace", quality_mode="fast")
            export.assert_not_called()
            quant_repair.rebuild("key","receipt","demo-Fast", save_mode="replace", quality_mode="high")
            self.assertEqual(export.call_args.args[2], "demo-HQ")
            self.assertEqual(export.call_args.kwargs["save_mode"], "separate")
            meta["quality_mode"] = "fast"
            quant_repair.rebuild("key","receipt","cross",save_mode="replace",quality_mode="high_plus",gsq_percent=1)
            self.assertEqual(export.call_args.kwargs["save_mode"], "separate")
            quant_repair.rebuild("key","receipt","same",save_mode="replace",quality_mode="fast")
            self.assertEqual(export.call_args.kwargs["save_mode"], "replace")
            quant_repair.rebuild("key","receipt","", save_mode="replace", quality_mode="balanced")
            self.assertRegex(export.call_args.args[2], r"^demo-R[0-9a-f]{8}-Balance$")
        self.assertEqual(model.read_bytes(), b"original")

    def test_profiles_and_name_bounds(self):
        self.assertEqual(len(q.PROFILES), 10)
        self.assertEqual(q.TARGETS["IQ2_S"], 2.75)
        self.assertEqual(q.TARGETS["IQ2_M"], 2.90)
        self.assertEqual(q.TARGETS["IQ3_S"], 3.50)
        self.assertEqual(q.TARGETS["Q4_K_M"], 4.85)
        self.assertEqual(q.destination("한글 이름", "Q4_K_M"), self.quant / "Q4" / "한글 이름.gguf")
        self.assertTrue(q.sources()[0]["name"].endswith("Trial-096"))
        for name in ("../bad", "CON", "test.gguf", "", "file:stream", "A\\B", "a."):
            with self.assertRaises(ValueError):
                q.destination(name, "Q4_K_M")

    def test_manual_bpw_accepts_only_supported_ranges_and_decimal_inputs(self):
        from heretic.quant_budget import MANUAL_LIMITS, parse_bpw

        self.assertEqual(set(MANUAL_LIMITS), set(q.RCO))
        for profile, (low, high) in MANUAL_LIMITS.items():
            for value in (low, q.TARGETS[profile], high):
                self.assertEqual(parse_bpw(profile, f"{value:.4f}"), value)
            for bad in (f"{low-.0001:.4f}", f"{high+.0001:.4f}", "9", "8.9999", "NaN",
                        "-1", "0", "5.12345", "5e0", "", "5.", "5,3", "inf"):
                with self.subTest(profile=profile, bad=bad), self.assertRaises(ValueError):
                    parse_bpw(profile, bad)
        for profile in (set(q.PROFILES) - set(q.RCO)) | {"GSQ"}:
            with self.assertRaises(ValueError):
                parse_bpw(profile, "5.00")

    def test_manual_plan_is_specific_to_requested_budget(self):
        path = self.root / "plan-IQ3_S.json"
        plan = dict(profile="IQ3_S", target=3.12, payload_bpw=3.11998,
                    plan={str(i): "IQ3_S" for i in range(411)},
                    allocator_signature=q.allocator_signature())
        path.write_text(json.dumps(plan))
        self.assertTrue(q.current_plan(path, "IQ3_S", target_bpw=3.12))
        self.assertFalse(q.current_plan(path, "IQ3_S"))
        self.assertFalse(q.current_plan(path, "IQ3_S", target_bpw=3.1201))
        for payload in (3.12001, 3.118):
            path.write_text(json.dumps(dict(plan, alternative=dict(plan, payload_bpw=payload))))
            self.assertFalse(q.current_plan(path, "IQ3_S", target_bpw=3.12))

    def test_iq2_minimum_precision_in_both_tensor_naming_schemes(self):
        from heretic.quant_budget import iq2_floors, check_iq2_plan

        for gguf in (False, True):
            floors = iq2_floors(gguf=gguf)
            self.assertEqual(list(floors.values()).count("Q5_0"), 12)
            self.assertEqual(list(floors.values()).count("IQ3_S"), 41)
            self.assertEqual(check_iq2_plan(floors, gguf=gguf), floors)
        self.assertNotIn("blk.52.attn_output.weight", iq2_floors(gguf=True))
        self.assertEqual(iq2_floors()["model.language_model.layers.56.self_attn.o_proj.weight"], "Q5_0")
        for key, fmt in (("blk.52.ffn_up.weight", "Q4_0"), ("blk.57.attn_k.weight", "IQ2_S")):
            with self.assertRaises(ValueError):
                check_iq2_plan({**iq2_floors(gguf=True), key: fmt}, gguf=True)

    @patch.dict(os.environ, HERETIC_GSQ_UNIFIED="legacy")
    def test_prior_plan_and_downgraded_alternate_are_not_reused(self):
        from heretic.quant_budget import iq2_floors

        path = self.root / "plan-IQ2_M.json"
        matrices = {**iq2_floors(), **{str(i): "IQ2_S" for i in range(358)}}
        plan = dict(profile="IQ2_M", target=2.90, payload_bpw=2.89999, plan=matrices,
                    allocator_signature=q.allocator_signature())
        path.write_text(json.dumps(plan))
        self.assertTrue(q.current_plan(path, "IQ2_M"))
        self.assertFalse(q.current_plan(path, "IQ2_S", target_bpw=2.90))
        path.write_text(json.dumps(dict(plan, target=2.75)))
        self.assertFalse(q.current_plan(path, "IQ2_M"))
        weaker = {**matrices, "model.language_model.layers.57.mlp.down_proj.weight": "IQ2_S"}
        path.write_text(json.dumps(dict(plan, alternative=dict(plan, plan=weaker))))
        self.assertFalse(q.current_plan(path, "IQ2_M"))

    def put_file(self):
        path = q.destination("model", "NVFP4")
        path.parent.mkdir(parents=True)
        path.write_bytes(b"GGUF")
        self.assertFalse(list(q.models()))
        key = q.retain_tokenizer(self.output)
        meta = dict(model="gemma4-31b", size=4, id=q.file_key(path), profile="NVFP4",
                    tokenizer=key, lookup=1024, layer_bytes=[4096] * 61)
        path.with_suffix(".gguf.json").write_text(json.dumps(meta))
        return path, meta

    def test_catalog_ignores_changed_files_and_never_opens_client_paths(self):
        path, meta = self.put_file()
        self.assertEqual(q.resolve_model(meta["id"])[0], path)
        with self.assertRaises(ValueError):
            q.resolve_model(str(path))
        path.write_bytes(b"GGUF extra")
        self.assertFalse(list(q.models()))

    def test_tokenizer_does_not_copy_model_and_is_reusable(self):
        key = q.retain_tokenizer(self.output)
        self.assertEqual(key, q.retain_tokenizer(self.output))
        self.assertEqual(set(q.TOKEN_FILES), {p.name for p in q.tokenizer_folder(key).iterdir()})
        (self.output / "config.json").write_text('{"changed":true}')
        self.assertEqual(key, q.tokenizer_hash(q.tokenizer_folder(key)))
        with self.assertRaises(ValueError):
            q.tokenizer_folder("../../other")

    def test_direct_no_adapter_and_offload_retry(self):
        path, meta = self.put_file()
        engine = chat.Engine()
        self.addCleanup(lambda: engine.gguf_guard and engine.gguf_guard.close())
        req = {"gguf": meta["id"], "trial": 0, "kv":"Q8", "context":16384, "activation":"fp4"}
        fake_tokenizer = MagicMock()
        self.enterContext(patch.dict("sys.modules", transformers=SimpleNamespace(AutoTokenizer=fake_tokenizer)))
        self.enterContext(patch("heretic.trial_runtime.ensure_torch"))
        self.enterContext(patch("heretic.trial_runtime.configure"))
        self.enterContext(patch.object(chat,"emit"))
        self.enterContext(patch.object(chat,"gpu_split",side_effect=[61,57]))
        self.enterContext(patch.object(chat,"selection",side_effect=AssertionError))
        adapter = self.enterContext(patch.object(engine, "attach_trial"))
        start = self.enterContext(patch.object(engine, "start_decoder",
                                               side_effect=[chat.DecoderMemoryError(),None]))
        engine.connect(req)
        self.assertEqual(start.call_args.args[0],path)
        self.assertEqual(start.call_args.kwargs["standalone"],"NVFP4")
        self.assertEqual(engine.gpu_layers,57)
        self.assertEqual(engine.selected,0)
        self.assertEqual(engine.activation,"fp4")
        engine.decoder = SimpleNamespace(poll=lambda: None)
        engine.connect(req)
        self.assertEqual(start.call_count,2)
        adapter.assert_not_called()


if __name__ == "__main__":
    main()
