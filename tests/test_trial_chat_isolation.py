# SPDX-License-Identifier: AGPL-3.0-or-later
"""Regression checks for the chat process boundary. No checkpoints or GPU needed."""
import ctypes
import io
import json
import os
import subprocess
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


class TrialChatIsolation(unittest.TestCase):
    def test_original_without_journal_rejects_changed_or_mixed_sources(self):
        from heretic import trial_chat as chat, original_chat as source

        info = dict(name="Qwen4", original="e"*32, layers=40, architecture="qwen4_moe")
        req = dict(trial=0, original=info["original"], context=16384, activation="bf16", kv="BF16")
        engine = chat.Engine()
        with (patch.object(source, "original_model", return_value=info),
              patch.object(chat, "selection", side_effect=AssertionError("unexpected Trial lookup")),
              patch.object(chat, "emit"), patch.object(chat.subprocess, "Popen") as child,
              patch.object(engine, "request") as rpc):
            child.return_value.poll.return_value = None
            for change in ({"trial": 62}, {"run": "c"*32}, {"gguf": "d"*32},
                           {"original": "f"*32}, {"activation": "fp4"}, {"kv": "Q4"}):
                with self.assertRaises(ValueError):
                    engine.connect({**req, **change})
            child.assert_not_called()
            engine.connect(req)
            engine.connect(req)
            child.assert_called_once()
            rpc.assert_called_once_with("load", folder=str(chat.MODEL), **req)
            self.assertEqual(engine.selected, 0)
            engine.generate(dict(thinking="low", messages=[]))
            rpc.assert_called_with("chat", trial=0, thinking="low", messages=[])

    def test_bf16_storage_mode_changes_require_a_new_decoder(self):
        from heretic import trial_chat as chat

        snapshot = SimpleNamespace(precision="BF16", run_id="a"*32, layer_model="b"*64)
        engine = chat.Engine()
        with (patch.object(chat, "selection", return_value=(snapshot, chat.MODEL, {"layers":[{}]*40})),
              patch.object(chat, "emit"), patch.object(chat.subprocess, "Popen") as child,
              patch.object(engine, "request") as rpc):
            child.return_value.poll.return_value = None
            for mode in ("Q8", "NVFP4", "BF16"):
                req = dict(trial=62, run=snapshot.run_id, context=16384, kv=mode, activation="bf16")
                engine.connect(req)
                engine.connect(req)
                rpc.assert_called_with("load", folder=str(chat.MODEL), **req)
                self.assertEqual(engine.kv, mode)
            self.assertEqual(child.call_count, 3)

    def test_original_never_reuses_live_lora_decoder(self):
        from heretic import trial_chat as chat, original_chat as source

        engine = chat.Engine()
        s = SimpleNamespace(precision="BF16", run_id="a"*32, layer_model="b"*64)
        opts = dict(context=16384, activation="bf16", kv="BF16")
        info = dict(original="c"*32, name="Qwen4", layers=40)
        trial = dict(opts, trial=62, run=s.run_id)
        with (patch.object(source, "original_model", return_value=info),
              patch.object(chat, "selection", return_value=(s, chat.MODEL, {"layers":[{}]*40})),
              patch.object(chat, "emit"), patch.object(chat.subprocess, "Popen") as child,
              patch.object(engine, "request") as rpc):
            child.return_value.poll.return_value = None
            engine.connect(trial)
            engine.connect(dict(opts, original=info["original"], trial=0))
            engine.connect(trial)
            self.assertEqual(child.call_count, 3)
            self.assertEqual([c.args[0] for c in rpc.call_args_list], ["load"]*3)
            self.assertEqual(child.return_value.stdin.close.call_count, 2)

    def test_missing_bf16_shards_are_not_offered(self):
        from heretic import original_chat as source

        with patch.object(Path, "exists", return_value=False), \
             patch.object(Path, "is_file", autospec=True, side_effect=lambda p: p.suffix!=".safetensors"), \
             patch.object(Path, "read_bytes",return_value=b'{"weight_map":{"x":"model-01.safetensors"}}'), \
             patch.object(Path, "stat", return_value=SimpleNamespace(st_size=120)), \
             patch.object(Path, "resolve", autospec=True,side_effect=lambda p:p):
            with self.assertRaisesRegex(ValueError, "Incomplete BF16"):
                source.weight_paths(Path("models"))

    def test_merged_bf16_request_uses_native_child_once(self):
        from heretic import trial_chat as chat

        snapshot = SimpleNamespace(precision="BF16", run_id="a"*32, layer_model="b"*64)
        folder = Path("output") / "Merged"
        plan = {"layers": [{} for _ in range(40)]}
        req = dict(trial=62, run=snapshot.run_id, kv="BF16", activation="bf16", context=16384)
        engine = chat.Engine()
        with (patch.object(chat, "selection", return_value=(snapshot, folder, plan)),
              patch.object(chat, "emit"), patch.object(chat.subprocess, "Popen") as child,
              patch.object(engine, "request") as rpc):
            child.return_value.poll.return_value = None
            for changes in ({"activation": "q8"}, {"kv": "FP16"}, {"context": 123}):
                with self.assertRaises(ValueError):
                    engine.connect({**req, **changes})
            child.assert_not_called()
            engine.connect(req)
            engine.connect(req)
            child.assert_called_once()
            self.assertEqual(child.call_args.args[0][-1], "heretic.trial_chat_bf16")
            rpc.assert_called_once_with("load", folder=str(folder), **req)
            self.assertEqual(engine.selected, 62)

    def test_bf16_export_must_match_completed_trial(self):
        from heretic import history_export, trial_chat_bf16 as native

        snapshot = SimpleNamespace(run_id="a"*32, layer_model="b"*64)
        plan = {"layers": [{"slot": 1}]}
        saved = (Path("output") / "Merged", plan)
        with (patch.object(history_export, "selected_trial", return_value=({"parameters": plan},)),
              patch.object(native, "can_replay", return_value=False) as replay,
              patch.object(native, "exports") as catalog):
            for matches in ([], [saved, saved], [(saved[0], {"layers": [{"slot": 2}]})]):
                catalog.return_value = {62: matches}
                with self.assertRaises(ValueError):
                    native.resolve(Path("journal"), snapshot, 62)
            catalog.return_value = {62: [saved]}
            self.assertEqual(native.resolve(Path("journal"), snapshot, 62), saved)
            replay.return_value = True
            self.assertEqual(native.resolve(Path("journal"), snapshot, 61), (native.MODEL, plan))
            self.assertEqual(native.resolve(Path("journal"), snapshot, 62), saved)

    def test_bf16_live_lora_switch_reuses_only_original_base(self):
        from heretic import trial_chat as chat

        snapshot = SimpleNamespace(precision="BF16", run_id="a"*32, layer_model="b"*64)
        plan = {"layers": [{} for _ in range(40)]}
        req = dict(run=snapshot.run_id, kv="BF16", activation="bf16", context=16384)
        engine = chat.Engine()
        with (patch.object(chat, "selection", return_value=(snapshot, chat.MODEL, plan)) as select,
              patch.object(chat, "emit"), patch.object(chat.subprocess, "Popen") as child,
              patch.object(engine, "request") as rpc):
            child.return_value.poll.return_value = None
            for number in (22, 43, 43):
                engine.connect(dict(req, trial=number))
            child.assert_called_once()
            self.assertEqual(rpc.call_count, 2)
            rpc.assert_called_with("adapter", trial=43, run=snapshot.run_id)
            self.assertEqual(engine.selected, 43)
            merged = Path("output") / "Merged"
            select.return_value = snapshot, merged, plan
            engine.connect(dict(req, trial=62))
            self.assertEqual(child.call_count, 2)
            rpc.assert_called_with("load", folder=str(merged), trial=62, **req)

    def test_bf16_adapter_change_clears_old_targets_and_kv(self):
        from heretic import history_export, trial_chat_bf16 as native

        decoder = native.BF16Decoder()
        decoder.base_run = "a"*32
        attn, mlp = Mock(), Mock()
        net = Mock()
        net.get_submodule.side_effect = {"attn":attn, "mlp":mlp}.__getitem__
        decoder.runtime = SimpleNamespace(net=net, store=SimpleNamespace(signature="b"*64),
                                          device="mock", names={id(attn):"attn.weight", id(mlp):"mlp.weight"})
        with (patch.object(native, "staged_journal", return_value=Path("journal")),
              patch.object(native.chat, "emit"), patch.object(native, "_lora_hook"),
              patch.object(history_export, "selected_trial", return_value=({"parameters":{}}, None, 50, None)),
              patch.object(history_export, "factors", side_effect=[
                  {"attn.weight":1, "mlp.weight":2}, {"attn.weight":3}])):
            decoder.attach(dict(run=decoder.base_run, trial=22))
            decoder.cache = decoder.logits = object()
            decoder.attach(dict(run=decoder.base_run, trial=1))
            self.assertIsNone(decoder.cache)
            self.assertIsNone(decoder.logits)
            self.assertEqual(decoder.selected, 1)
            self.assertEqual(len(decoder.hooks), 1)
            mlp.register_forward_hook.return_value.remove.assert_called_once()
            attn.register_forward_hook.return_value.remove.assert_called_once()
            decoder.close()
            self.assertEqual(decoder.hooks, [])

    def test_decoder_imports_without_torch(self):
        src = Path(__file__).resolve().parents[1] / "src"
        check = """
import ctypes, os, sys
from heretic import trial_chat, trial_llama
assert "torch" not in sys.modules
if os.name == "nt":
    loaded = ctypes.WinDLL("kernel32").GetModuleHandleW
    loaded.argtypes, loaded.restype = (ctypes.c_wchar_p,), ctypes.c_void_p
    assert not loaded("libiomp5md.dll")
"""
        subprocess.run([sys.executable, "-c", check], check=True, timeout=30,
                       env={**os.environ, "PYTHONPATH": str(src)})

    def test_ready_is_private_and_done_ends_each_request(self):
        from heretic import trial_chat as chat

        events = [
            dict(type="status", text="loading"), dict(type="ready"),
            dict(type="delta", text="hello"), dict(type="done", trial=96),
            dict(type="error", text="invalid adapter"),
        ]
        engine = chat.Engine()
        engine.decoder = SimpleNamespace(
            stdin=io.BytesIO(),
            stdout=io.BytesIO(b"".join((json.dumps(e)+"\n").encode() for e in events)),
        )
        output = io.BytesIO()
        with patch.object(chat, "pipe", output, create=True):
            engine.request("load")
            self.assertEqual(json.loads(output.getvalue()), events[0])
            engine.request("generate", trial=96)
            self.assertEqual([json.loads(x) for x in output.getvalue().splitlines()],
                             [events[0], events[2], events[3]])
            with self.assertRaisesRegex(RuntimeError, "invalid adapter"):
                engine.request("adapter")

    def test_gpu_first_and_host_budget(self):
        from heretic import trial_chat as chat

        gb = chat.GIB
        costs = [gb // 4] * 60 + [gb]
        host = (10 * gb, 64 * gb)
        full = chat.fit_layers(costs, 3 * gb, (0, 24 * gb), host, (90, 90))
        self.assertEqual(full, 61)
        used = (12 * gb, 24 * gb)
        partial = chat.fit_layers(costs, 3 * gb, used, host, (90, 90))
        self.assertEqual(partial, 30)
        safe = chat.fit_layers(costs, 3 * gb, used, host, (85, 85), chat.smaller_split(partial))
        self.assertLess(safe, partial)
        with self.assertRaisesRegex(RuntimeError, "RAM이 부족"):
            chat.fit_layers(costs, 3 * gb, used, (55 * gb, 64 * gb), (90, 90))
        exhausted = (22 * gb, 24 * gb)
        self.assertEqual(chat.fit_layers(costs, 3 * gb, exhausted, host, (90, 90)), 0)
        with self.assertRaisesRegex(RuntimeError, "RAM이 부족"):
            chat.fit_layers(costs, 3 * gb, exhausted, (44 * gb, 64 * gb), (90, 90))
        while safe > 0:
            smaller = chat.smaller_split(safe)
            self.assertLess(smaller, safe)
            safe = smaller
        with self.assertRaisesRegex(RuntimeError, "메모리 할당"):
            chat.smaller_split(safe)

    def test_retry_reuses_verified_base_for_weights_and_kv(self):
        from heretic import trial_chat as chat

        engine = chat.Engine()
        sizes = [chat.GIB // 4] * 61
        base = ("same.gguf", {}, sizes, 5)
        session = SimpleNamespace(run_id="run", precision="NVFP4")
        modules = {"transformers": SimpleNamespace(AutoTokenizer=Mock()),
                   "heretic.layer_stream": SimpleNamespace(Checkpoint=Mock())}
        with (patch.dict(sys.modules, modules), patch.object(chat, "emit"),
              patch.object(chat, "base_file", return_value=nullcontext(base)) as make,
              patch.object(chat, "gpu_split", side_effect=[61, 57, 53]) as split,
              patch.object(engine, "start_decoder",
                           side_effect=[chat.DecoderMemoryError("weights"), None, None]) as start,
              patch.object(engine, "attach_trial",
                           side_effect=[chat.DecoderMemoryError("KV"), None]) as attach):
            engine.load(session, "digest", {"trial": 96}, {})
        make.assert_called_once()
        self.assertEqual([c.args[2] for c in split.call_args_list], [None, 57, 53])
        self.assertEqual([c.args[0] for c in start.call_args_list], ["same.gguf"] * 3)
        self.assertEqual(attach.call_count, 2)
        self.assertEqual(engine.identity, ("run", "digest"))
        self.assertEqual(engine.gpu_layers, 53)

    def test_only_retry_oom_before_streaming(self):
        from heretic import trial_chat as chat

        error = dict(type="error", oom=True, text="out of memory")
        engine = chat.Engine()
        for events, expected in (([error], chat.DecoderMemoryError),
                                 ([dict(type="delta", text="x"), error], RuntimeError)):
            engine.decoder = SimpleNamespace(
                stdin=io.BytesIO(),
                stdout=io.BytesIO(b"".join((json.dumps(e)+"\n").encode() for e in events)),
            )
            with patch.object(chat, "emit"), self.assertRaises(expected):
                engine.request("generate", trial=96)

    def test_prefill_reconnects_same_trial_once(self):
        from heretic import trial_chat as chat

        engine = chat.Engine()
        engine.gpu_layers = 61
        req = {"trial": 96}
        with (patch.object(chat, "emit"), patch.object(engine, "connect") as reconnect,
              patch.object(engine, "prompt", return_value=([1, 2, 3], 256)),
              patch.object(engine, "generate_ids", side_effect=[chat.DecoderMemoryError(), None]) as generate):
            engine.generate(req)
        reconnect.assert_called_once_with(req, 57)
        self.assertEqual([item.args for item in generate.call_args_list], [([1, 2, 3], 256)] * 2)

    def stream_pieces(self, tokens, budget):
        from heretic import trial_chat as chat

        pieces = {1: b"\xec", 2: b"\x82\xac", 3: "고".encode(), 4: "답".encode()}

        def to_piece(vocab, token, buf, capacity, shift, special):
            data = pieces[token]
            ctypes.memmove(buf, data, len(data))
            return len(data)

        decoder = chat.Decoder()
        decoder.ctx = decoder.vocab = None
        decoder.begin, decoder.end = 8, 9
        decoder.config = {"eos_token_id": [0]}
        decoder.gpu_layers, decoder.selected = 61, 96
        decoder.lib = SimpleNamespace(
            llama_sampler_sample=Mock(side_effect=tokens),
            llama_vocab_is_eog=lambda *_: False, llama_token_to_piece=to_piece,
        )
        decoder.decode = lambda batch, ids, pos: pos + len(ids)
        events = []
        with patch.object(chat, "emit", lambda kind, **data: events.append((kind, data))):
            decoder.stream(None, None, 0, budget)
        self.assertEqual(events[-1][0], "done")
        return [event for kind, event in events if kind == "delta"]

    def test_model_thought_and_answer_are_separate_even_at_budget(self):
        for tokens, budget, expected in (
                ([1, 2, 3, 9, 4, 0], 20, "사고"),
                ([1, 2, 3, 3, 4, 0], 3, "사고"),
                ([1, 3, 4, 0], 1, ""),
                ([4, 0], 0, "")):
            with self.subTest(budget=budget):
                events = self.stream_pieces(tokens, budget)
                self.assertEqual("".join(e["reasoning"] for e in events), expected)
                self.assertEqual("".join(e["text"] for e in events), "답")
                self.assertFalse(events[-1]["thinking"])
                self.assertEqual(events[-1]["answers"], 1)

    def test_answer_pattern_distinguishes_identifiers_from_formatting(self):
        from heretic.trial_chat import answer_loop

        self.assertEqual(answer_loop([4] + [1, 2]*8, [b"ok"] + [b".", b"can"]*8), (1, 2))
        self.assertEqual(answer_loop([1]*16, [b".can"]*16), (0, 1))
        self.assertIsNone(answer_loop([1]*15, [b".can"]*15))
        for data in [b"    ", b"---|", b"0x00, ", b"123, "]:
            self.assertIsNone(answer_loop([1]*64, [data]*64))

    def test_answer_replay_preserves_thought_and_valid_code_once(self):
        from heretic import trial_chat as chat

        pieces = {1: b"think", 2: b"code = ", 3: b".can", 4: b"42", 5: b".next"}

        def to_piece(vocab, token, buf, capacity, shift, special):
            ctypes.memmove(buf, pieces[token], len(pieces[token]))
            return len(pieces[token])

        for tail, expected, reason in (([4, 0], "code = 42", "stop"),
                                       ([5]*16, "code = ", "repetition"),
                                       ([0], "code = ", "repetition")):
            decoder = chat.Decoder()
            decoder.ctx = decoder.vocab = None
            decoder.begin, decoder.end = 8, 9
            decoder.config = {"eos_token_id": [0]}
            decoder.gpu_layers, decoder.selected = 61, 96
            logits = [0.] * 10
            decoder.lib = SimpleNamespace(
                llama_sampler_sample=Mock(side_effect=[1, 9, 2]+[3]*16+tail),
                llama_vocab_is_eog=lambda *_: False, llama_token_to_piece=to_piece,
                llama_get_logits_ith=lambda *_: logits, llama_vocab_n_tokens=lambda *_: 10,
            )
            decoder.decode = lambda batch, ids, pos: pos + len(ids)
            decoder.prefill = Mock(return_value=4)
            events = []
            with patch.object(chat, "emit", lambda kind, **data: events.append((kind, data))):
                decoder.stream(None, None, 1, 8, prompt=[7])
            decoder.prefill.assert_called_once_with(None, [7, 1, 9, 2], 8)
            self.assertEqual(logits[3], -float("inf"))
            answer = ""
            for kind, event in events:
                if kind == "loop":
                    answer = event["prefix"]
                elif kind == "delta":
                    answer += event["text"]
            self.assertEqual(answer, expected)
            self.assertEqual(events[-1][1]["reason"], reason)

    def test_multiple_loops_count_as_one_affected_request(self):
        from heretic import trial_chat as chat

        engine = chat.Engine()
        engine.identity = ("gguf", "example")
        stream = [dict(type="loop"), dict(type="loop", channel="answer", retry=True),
                  dict(type="loop", channel="answer", retry=False), dict(type="done")]
        engine.decoder = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(
            b"".join((json.dumps(e)+"\n").encode() for e in stream)))
        with patch("heretic.quantization.record_loop", return_value=1) as record, patch.object(chat, "emit"):
            engine.request("generate")
        record.assert_called_once_with("example", engine.activation)

    def test_cache_sizes_and_valid_settings(self):
        from heretic.trial_chat_context import CACHES, CONTEXTS, kv_sizes, options

        self.assertEqual([v // 1024 for v in CONTEXTS], [16, 32, 64, 128, 160, 256])
        self.assertEqual(set(CACHES), {"Q4", "NVFP4", "Q8", "FP16"})
        layers = (["sliding_attention"] * 5 + ["full_attention"]) * 10
        for width in CONTEXTS:
            for name, block in (("Q4", 18), ("NVFP4", 18), ("Q8", 34), ("FP16", 64)):
                self.assertEqual(options(dict(context=width, kv=name)), (width, name))
                sizes = kv_sizes(layers, width, CACHES[name])
                self.assertEqual(len(sizes), 61)
                self.assertEqual(sum(sizes), (50 * 4096 * 1280 + 10 * 2048 * width) * 2 * block // 32)
        for bad in (dict(context=48000), dict(kv="INT8"), dict(kv="INT4")):
            with self.assertRaises(ValueError):
                options(bad)

    def test_gpu_selection_and_driver_compatibility(self):
        from unittest.mock import patch
        from heretic import trial_runtime as rt

        cards = [
            "GPU-excluded, NVIDIA GeForce RTX 3080, 8.6, 10240",
            "GPU-other, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 12.0, 98304",
            "GPU-preferred, NVIDIA GeForce RTX 5090 Laptop GPU, 12.0, 24463",
        ]
        with patch.multiple(rt, EXCLUDED=None, PREFERRED=None):
            self.assertEqual(rt.select_gpu(cards)["uuid"], "GPU-other")
            self.assertEqual(rt.select_gpu(cards, "GPU-preferred")["uuid"], "GPU-preferred")
        with patch.multiple(rt, EXCLUDED="GPU-excluded", PREFERRED="GPU-preferred"):
            self.assertEqual(rt.select_gpu(cards)["uuid"], rt.PREFERRED)
            self.assertEqual(rt.select_gpu(cards[:2])["uuid"], "GPU-other")
            with self.assertRaises(RuntimeError):
                rt.select_gpu(cards[:1])
        for model, cc in [("2060", "7.5"), ("A6000", "8.6"), ("4000 Ada", "8.9"),
                          ("5090", "12.0"), ("PRO 6000 Blackwell", "12.0")]:
            self.assertEqual(rt.select_gpu([f"GPU-test, NVIDIA RTX {model}, {cc}, 8192"])["cc"], cc)
            self.assertEqual(rt.plan(cc, 13040, "Q8"), ("13.5", False))
            self.assertEqual(rt.plan(cc, 12080, "NVFP4"), ("13.5", True))
        self.assertEqual(rt.plan("7.5", 12040, "Q4"), ("12.4", False))
        self.assertEqual(rt.plan("12.0", 12080, "FP16"), ("13.5", True))
        with self.assertRaises(RuntimeError):
            rt.plan("7.5", 12040, "NVFP4")
        with self.assertRaises(RuntimeError):
            rt.plan("8.6", 11080, "Q8")

    def test_trial_preflight_selects_only_required_engines(self):
        from heretic import trial_llama, trial_runtime as rt

        torch = Mock()
        torch.cuda.is_available.return_value = True
        with (patch.dict(os.environ, HERETIC_AUTO_CUDA="1"), patch.dict(sys.modules, torch=torch),
              patch.object(trial_llama, "libraries") as engine, patch.object(rt, "trial_status")):
            for precision in ("BF16", None):
                rt.check_trial(precision)
            engine.assert_not_called()
            for precision in ("Q8_0", "Q6_K", "NVFP4", "Q4_K_M"):
                rt.check_trial(precision)
            self.assertEqual(engine.call_count, 4)
            torch.cuda.is_available.return_value = False
            with self.assertRaises(RuntimeError):
                rt.check_trial("Q6_K")
            self.assertEqual(engine.call_count, 4)

    def test_driver_and_missing_torch_dll_checks(self):
        from heretic import trial_runtime as rt

        dll = rt.metadata.PackagePath("torch/lib/cudart64_13.dll")
        backend = rt.metadata.PackagePath("torch/lib/torch_cuda.dll")
        backend.size = dll.size = None
        dist = SimpleNamespace(files=[dll, backend], version=rt.TORCH_BUILD,
                               locate_file=lambda p: Path(p.name))
        card = dict(uuid="GPU-test", name="RTX", driver=12080)
        emit = Mock()
        with (patch.dict(os.environ), patch.object(rt.metadata, "distribution", return_value=dist),
              patch.object(rt, "device", return_value=card),
              patch.object(rt, "restore_torch_dlls") as restore,
              patch.object(Path, "is_file", side_effect=[False, True, True, True])):
            with self.assertRaisesRegex(RuntimeError, "드라이버"):
                rt.ensure_torch(emit)
            restore.assert_not_called()
            card["driver"] = 13040
            rt.ensure_torch(emit)
            restore.assert_called_once_with(dist, [dll], emit)
            rt.ensure_torch(emit)
            self.assertEqual(restore.call_count, 1)

    @unittest.skipUnless(os.name == "nt" and sys.version_info[:2] == (3, 11), "Windows wheel")
    def test_repair_verifies_wheel_entry_before_publish(self):
        from heretic import trial_runtime as rt

        body = b"simulated DLL data"
        dll = rt.metadata.PackagePath("torch/lib/cudart64_13.dll")
        dll.size = len(body)
        dll.hash = rt.metadata.FileHash("sha256=wrong")
        root = rt.PROJECT / ".venv/Lib/site-packages/torch/lib"
        dist = SimpleNamespace(version=rt.TORCH_BUILD, locate_file=lambda _: root)
        wheel = io.BytesIO()
        with rt.zipfile.ZipFile(wheel, "w") as z:
            z.writestr(dll.as_posix(), body)
        # Keep both the simulated wheel and extracted DLL in memory.
        saved = io.BytesIO()
        saved.close = lambda: None
        def handle(mode):
            if mode == "xb":
                saved.seek(0)
                saved.truncate()
                return saved
            return io.BytesIO(saved.getvalue())
        with (patch.object(rt, "archive", return_value=wheel),
              patch.object(Path, "open", side_effect=handle), patch.object(Path, "mkdir"),
              patch.object(Path, "rename") as publish):
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                rt.restore_torch_dlls(dist, [dll], Mock())
            publish.assert_not_called()
            digest = rt.base64.urlsafe_b64encode(rt.hashlib.sha256(body).digest()).decode().rstrip("=")
            dll.hash = rt.metadata.FileHash("sha256=" + digest)
            rt.restore_torch_dlls(dist, [dll], Mock())
            publish.assert_called_once_with(root.resolve() / dll.name)

    def test_rollup_and_summary_stream_do_not_end_the_answer(self):
        from heretic import trial_chat as chat

        class Tokens:
            def apply_chat_template(self, messages, **options):
                return "\n".join(m["content"] for m in messages)

            def encode(self, text, **options):
                return list(text)

            def decode(self, ids, **options):
                return "".join(ids)

        messages = [dict(role="user", content="가"*33000), dict(role="assistant", content="나"),
                    dict(role="user", content="최근 질문"), dict(role="assistant", content="최근 답"),
                    dict(role="user", content="다음 질문")]
        calls, events = [], []
        def summarize(ids, limit):
            self.assertLess(len(ids)+limit, 16384)
            calls.append("".join(ids))
            return f"요약 {len(calls)}"

        ids, budget = chat.prepare_chat(Tokens(), messages, "medium", 16384, summarize,
                                        lambda kind, **kw: events.append((kind, kw)))
        self.assertGreaterEqual(len(calls), 3)
        self.assertIn("요약 1", calls[1])
        self.assertEqual(events[-1][0], "compacted")
        self.assertEqual(events[-1][1]["cut"], 2)
        self.assertIn("최근 질문\n최근 답\n다음 질문", "".join(ids))
        self.assertEqual(budget, 1024)
        self.assertEqual(len(messages[0]["content"]), 33000)
        with self.assertRaises(ValueError):
            chat.prepare_chat(Tokens(), messages[:1], "off", 16384, summarize, Mock())

        engine = chat.Engine()
        native = [dict(type="delta", text="요약", answers=1), dict(type="done", trial=96),
                  dict(type="delta", text="답변", answers=1), dict(type="done", trial=96)]
        engine.decoder = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(
            b"".join((json.dumps(e)+"\n").encode() for e in native)))
        with patch.object(chat, "emit") as output:
            self.assertEqual(engine.request("generate", summarize=True), "요약")
            output.assert_not_called()
            engine.request("generate")
            self.assertEqual([e.args[0] for e in output.call_args_list], ["delta", "done"])
            self.assertEqual(output.call_args_list[0].kwargs["text"], "답변")


if __name__ == "__main__":
    unittest.main()
