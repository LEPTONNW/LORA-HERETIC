# SPDX-License-Identifier: AGPL-3.0-or-later
"""Standalone CUDA smoke test with random BF16 weights and synthetic token IDs only."""

import gc
import os
import sys
import traceback
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / ".venv" / "qwen4-bf16")]
os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from safetensors.torch import save_file
from transformers import AutoModelForImageTextToText, BatchEncoding, Qwen4MoeConfig

from heretic.config import LayerWeightCacheSettings
from heretic.layer_capture import layerwise_logits, scan_layers
from heretic.layer_stream import Checkpoint, LayerStream
from heretic.model import Model
from heretic.modifiers.ara import ARA, Parameters, Settings
from heretic.modifiers.layerwise_ara import _training_io, _weights
from heretic.plugin import Context


def make_reference(path):
    cfg = Qwen4MoeConfig(
        text_config=dict(
            hidden_size=64, num_hidden_layers=4, layer_types=["linear_attention"] * 3 + ["full_attention"],
            vocab_size=320, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32,
            shared_expert_intermediate_size=48, hc_count=4, hc_lowrank=16,
            linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
            num_attention_heads=4, num_key_value_heads=2, head_dim=32,
            indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=32, indexer_compress_ratio=4,
            ngram_vocab_size_base=128, ple_embed_dim=64, ple_layer_ids=[2], heads_per_ngram=2,
            ngram_size=3, split_ngram_parts=4, make_ngram_vocab_size_divisible_by=32,
            pad_token_id=0, eos_token_id=1, bos_token_id=2, max_position_embeddings=2048,
            rope_parameters=dict(
                rope_theta=10000, rope_type="default", mrope_section=[1, 1, 2],
                partial_rotary_factor=0.25, mrope_interleaved=True,
            ),
        ),
        vision_config=dict(
            depth=1, hidden_size=32, intermediate_size=64, out_hidden_size=64, num_heads=4,
            num_position_embeddings=16, deepstack_visual_indexes=[],
        ),
        tie_word_embeddings=False,
    )
    ref = AutoModelForImageTextToText.from_config(cfg, dtype=torch.bfloat16, experts_implementation="eager")
    ref.eval().requires_grad_(False)
    ref.config.save_pretrained(path)
    weights = dict(ref.state_dict())
    ple = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    for i, w in enumerate(weights.pop(ple + ".weight").chunk(4, dim=0)):
        weights[f"{ple}.shard_{i}.weight"] = w.clone()
    save_file(weights, path / "model.safetensors")
    return ref


@torch.no_grad()
def check_routes(directory, config):
    # 256 experts, top-8 per token. Use small widths but the real packing and router shape.
    from copy import deepcopy
    from unittest.mock import patch

    from heretic.layer_cache import LayerWeightCache
    from heretic.layer_stream import Entry
    from heretic.qwen4_experts import ExpertPool, PagedExperts
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextExperts

    config = deepcopy(config)
    config.num_experts = 256
    config.num_experts_per_tok = 8
    original = Qwen4MoeTextExperts(config).eval().bfloat16().cuda()
    entries = {}
    for name, p in original.named_parameters():
        p.normal_(0, 0.05)
        path = directory / (name + ".bin")
        with path.open("xb") as f:
            f.write(bytes(192))
            f.write(p.cpu().view(torch.uint8).numpy())
        entries["test." + name] = Entry(path, 192, p.nbytes, tuple(p.shape), "BF16")
    cache = LayerWeightCache(torch.device("cuda:0"), bytearray(), LayerWeightCacheSettings(
        vram_limit_mib=64, ram_limit_mib=64, vram_target_percent=96,
    ))
    pool = ExpertPool(cache)
    pages = PagedExperts(original, entries, "test", pool)
    cache.block_reserve = pages.page_bytes * 256
    pool.configure([pages])
    transfers = pool.transfers
    assert transfers.stream != torch.cuda.current_stream(cache.device)
    assert transfers.slots in (2, 3, 4, 6, 8, 12)
    assert transfers.host.is_pinned() and transfers.host.nbytes == transfers.slots * pages.page_bytes
    pool.gpu_slots = pool.ram_slots = 16

    def compare(indices):
        x = torch.randn(len(indices), config.hidden_size, device="cuda", dtype=torch.bfloat16)
        scale = torch.randn(indices.shape, device="cuda").softmax(-1).bfloat16()
        pool.reset_stats()
        cache.file_bytes = 0
        indices = indices.cuda()
        expected = original(x, indices, scale)
        actual = pages(x, indices, scale)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert pool.active == indices[indices < config.num_experts].unique().numel()
        assert pool.on_gpu + pool.on_host + pool.from_file == pool.active
        assert cache.file_bytes == pool.from_file * pages.page_bytes
        expected_async = 0 if cache.safe_mode or pool.transfers is None else pool.on_host + pool.from_file
        assert pool.async_pages == expected_async
        if pool.dispatch is not None and not cache.safe_mode:
            assert pool.native_pages == pool.active
        assert all(not p.is_pinned() for p in cache.ram.values())

    distinct = torch.arange(64).view(8, 8)
    compare(distinct)
    assert pool.from_file == 64 and pool.transfer_bytes == pages.page_bytes * 64
    assert len(cache.gpu) == len(cache.ram) == 16
    compare(distinct)
    assert (pool.on_gpu, pool.on_host, pool.from_file) == (16, 16, 32)
    if pool.schedule is not None:
        assert pool.schedule.hits == 16 and pool.schedule.misses == 112
        if pool.schedule.hot is not None:
            assert pool.schedule.hot.pages_run == 16
            assert pool.schedule.cold is not None and pool.schedule.cold.pages_run > 0
            assert pool.schedule.ordered is not None and pool.schedule.ordered.replays == 2
            compare(distinct % 16)  # Exactly four tokens per expert.
            masked = distinct.clone()
            masked[:, -1] = 256
            before = pool.schedule.ordered.replays
            compare(masked)
            assert pool.schedule.ordered.replays == before
        for _ in range(5):
            compare(torch.rand(8, 24).topk(8, dim=1).indices)
    compare(distinct + 192)
    assert pool.from_file == 64
    overlap = torch.stack([torch.roll(distinct[0], i) for i in range(8)])
    compare(overlap)
    assert pool.on_gpu == 8 and pool.transfer_bytes == 0
    with pages.reuse():
        compare(distinct + 192)
        compare(distinct + 192)
        assert pool.on_gpu == 64 and pool.transfer_bytes == 0
    assert pages.local is None
    compare(torch.arange(256).view(32, 8))
    assert pool.active == 256
    old_slots = {page.data_ptr() for page in cache.gpu.values()}
    for _ in range(33):
        compare(overlap + 192)
    assert pool.on_gpu == 8
    assert {page.data_ptr() for page in cache.gpu.values()} == old_slots
    compare(distinct)
    compare(distinct + 192)
    # A cold GPU hit immediately precedes a new hot row. Prefetch must not
    # replace the hit before its GEMMs, even with a non-default consumer.
    pages.bind(entries)
    compute = torch.cuda.Stream(device=cache.device)
    compute.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(compute):
        compare(distinct)
        pages.cold = [pages.pages[15]]
        pages.tier[15] = 1
        pages.tier[16] = 2
        compare(distinct)
        assert pages.pages[15] in cache.gpu
        compare(distinct + 16)
        assert pages.pages[16] in cache.gpu and pages.pages[15] not in cache.gpu
        if pool.schedule is not None and pool.schedule.peer is not None:
            # Protect a hit in the other lane while replacing cold victims.
            # Mix reused, cold and independently masked routes in both orders.
            schedule = pool.schedule
            previous = schedule.reused
            for shift in (0, 1, 4, 15, 16, 55, 112, 0):
                inputs = []
                for lane in (0, 1):
                    ids = (distinct + shift + lane * 7).cuda()
                    if shift == 4 and lane == 1:
                        ids[3:, -1] = 256
                    x = torch.randn(8, config.hidden_size, device="cuda", dtype=torch.bfloat16)
                    scales = torch.randn(8, 8, device="cuda").softmax(-1).bfloat16()
                    inputs.append((x, ids, scales, torch.zeros_like(x)))
                results = schedule.execute_pair(pages, *inputs)
                for args, result in zip(inputs, results, strict=True):
                    expected = original(*args[:3])
                    assert torch.equal(expected.view(torch.int16), result.view(torch.int16))
            assert schedule.reused > previous
            print("PASS paired eviction, shared and masked experts on a non-default stream")
    torch.cuda.current_stream().wait_stream(compute)
    assert pool.transfers is transfers
    print("PASS pinned ring, async copies, cache replacement and non-default compute stream")
    if pool.dispatch is not None:
        from heretic.qwen4_staging import TripleTransfers

        assert isinstance(transfers, TripleTransfers) and transfers.workers == 2
        assert transfers.staged > 0 and transfers.submissions > 0
        # Invalidate a previously resident row without refreshing the mask.
        # The native route must repair the stale hit and load the actual row.
        pages.bind(entries)
        compare(distinct)
        pages.resident_mask()
        cache.gpu.pop(pages.pages[0])
        compare(distinct)
        with patch("heretic.qwen4_staging._stage", side_effect=OSError("staging fault")):
            try:
                compare(distinct)
                raise AssertionError("worker failure lost")
            except OSError as exc:
                assert str(exc) == "staging fault"
        compare(distinct)
        pages.bind(entries)
        with patch("heretic.qwen4_staging._Window.flush", side_effect=RuntimeError("DMA fault")):
            try:
                compare(distinct)
                raise AssertionError("failed submission published pages")
            except RuntimeError as exc:
                assert str(exc) == "DMA fault"
        assert not cache.gpu
        compare(distinct)
        print("PASS triple buffer, stale mask, copy worker failure and uncommitted page rollback")
    # Simulate external pressure. Dense weights must remain untouched.
    fixed = (entries["test.down_proj"], torch.bfloat16)
    cache.gpu[fixed] = torch.zeros(1, device=cache.device)
    with patch.object(cache, "vram_room", return_value=-1):
        pool.begin_pass(16)
    assert list(cache.gpu) == [fixed]
    cache.gpu.pop(fixed)
    pages.bind(entries)
    assert not cache.gpu and not cache.ram
    with (patch("heretic.qwen4_experts._ExpertTransfers", side_effect=MemoryError),
          patch("heretic.qwen4_experts.TripleTransfers", side_effect=MemoryError)):
        other = ExpertPool(cache)
        other.configure([pages])
        assert other.transfers is None
    assert cache.recover("mock OOM")
    assert cache.safe_mode and cache.config.vram_target_percent == cache.config.ram_target_percent == 85
    compare(distinct)
    assert pool.from_file == 64 and not cache.gpu and not cache.ram
    print("PASS top-8 of 256: 64 distinct, 8 shared, changed routes, dense prefill, tier cache and safe mode")


def smoke(directory):
    path = directory / "mock-input"
    torch.manual_seed(21)
    ref = make_reference(path)
    check_routes(directory, ref.config.get_text_config())
    settings = NS(
        seed=123, model=str(path), batch_size=2, study_checkpoint_dir=path, offload_outputs_to_cpu=True,
        layer_weight_cache=LayerWeightCacheSettings(
            qwen4_vram_target_percent=96, vram_limit_mib=0, ram_limit_mib=0,
        ),
    )
    model = Model.__new__(Model)
    model.settings = settings
    model.qwen4_stream = True
    stream = LayerStream(AutoModelForImageTextToText, settings)
    assert stream.cache.config.vram_target_percent == 96
    assert settings.layer_weight_cache.vram_target_percent == stream.cache.config.ram_target_percent == 90
    assert stream.cache.block_reserve == 256 * 2**20
    model.layer_stream = stream
    model.model = stream.net
    model.dtype = stream.dtype
    ids = torch.tensor([
        [0, 0, 2, 11, 17, 4, 16, 27, 3], [2, 41, 32, 1, 6, 4, 16, 7, 3], [2, 4, 13, 17, 24, 2, 6, 7, 11],
    ])

    def encode(index):
        x = ids[list(index)]
        return BatchEncoding(dict(input_ids=x, attention_mask=x.ne(0).long()))

    model.encode_prompts = encode
    ref.to(stream.device)
    data = encode(range(2)).to(stream.device)
    options = dict(do_sample=False, max_new_tokens=3, pad_token_id=0, output_logits=True, return_dict_in_generate=True)
    expected = ref.generate(**data, **options)
    actual = stream.net.generate(**data, **options)
    assert torch.equal(expected.sequences, actual.sequences)
    for a, b in zip(expected.logits, actual.logits, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    logits = layerwise_logits(model, list(range(3)))
    torch.testing.assert_close(expected.logits[0].cpu(), logits[:2], rtol=0, atol=0)

    model.apply_lora(4)
    assert len(stream.projections) == 8
    snapshots = {}

    def fit(i, pairs):
        for key in ("attn.o_proj", "mlp.down_proj"):
            x, y = pairs[key][0]
            assert x.shape[0] == 3 and x.ndim == 2 and y.shape == (3, 64)
        solver = ARA(
            heretic_settings=settings,
            settings=Settings(lora_rank=4, n_optimization_steps=1, max_iter=2, history_size=1),
        )
        solver.good_module_io = {i: _training_io(pairs, 0, 2)}
        solver.bad_module_io = {i: _training_io(pairs, 2, 3)}
        # Exaggerate the loss on tiny random tensors to make the update visible in BF16.
        solver.modify_model(Context(settings, model), Parameters(i, i + 1, 0.7, 0.2, 0.99, 1))
        snapshots[i] = {k: w.detach().cpu().clone() for k, w in _weights(model, i).items()}

    cal = NS(calibration_batch_size=2, activation_ram_mib=1)
    scan_layers(model, list(range(3)), cal, path, set(range(4)), fit)
    assert len(snapshots) == 4
    with torch.no_grad():
        for i, weights in snapshots.items():
            for key, p in _weights(model, i).items():
                assert torch.isfinite(weights[key]).all()
                if key.endswith(".B"):
                    assert torch.count_nonzero(weights[key]).item()
                p.copy_(weights[key])
    adapted = model.model.generate(**data, do_sample=False, max_new_tokens=2, pad_token_id=0)
    assert adapted.shape[1] == 11
    if stream.expert_pool.dispatch is not None:
        stream.cache.config = stream.cache.config.model_copy(update={"ram_limit_mib": 2})
        stream.expert_pool.configure(stream.paged_experts, stream.paged_lookups,
                                     batch_size=2, top_k=stream.decode_top_k)
        assert stream.expert_pool.schedule is not None
    if stream.expert_pool.schedule is not None:
        from heretic.qwen4_pipeline import generate_pair

        schedule = stream.expert_pool.schedule
        assert schedule.peer is not None
        short = encode([2, 0])
        short = {key: value[:, 2:].contiguous().cuda() for key, value in short.items()}

        def a():
            return model.model.generate(**data, **options)

        def b():
            return model.model.generate(**short, **dict(options, max_new_tokens=5))

        expected_pair = a(), b()
        paired = generate_pair(stream, a, b, rows=2)
        assert not schedule.disabled and schedule.pairs == 8 and schedule.reused
        assert stream.expert_pool.pipeline is None and all(not g.depth for g in stream.layers)
        for original, partner in zip(expected_pair, paired, strict=True):
            assert torch.equal(original.sequences, partner.sequences)
            for left, right in zip(original.logits, partner.logits, strict=True):
                assert torch.equal(left.view(torch.int16), right.view(torch.int16))
        print("PASS paired generation with LoRA, different prefix lengths and early finish:", schedule.report())

        settings.max_response_length = 4
        model.tokenizer = NS(pad_token_id=0, batch_decode=lambda x, **kw: x.cpu().tolist())
        prompts = [0, 1, 2, 0, 2]
        stream.expert_pool.pair_disabled = True
        serial = model.get_responses_batched(prompts)
        stream.expert_pool.pair_disabled = False
        before = schedule.pairs
        with torch.inference_mode():
            assert model.get_responses_batched(prompts) == serial
        assert schedule.pairs > before and not stream.expert_pool.pair_disabled
        print("PASS ordered response batches, independent final partial batch")
        from unittest.mock import patch
        with (patch.object(schedule, "execute_pair", side_effect=torch.cuda.OutOfMemoryError("mock")),
              patch.object(stream.cache, "recover", return_value=True) as recover):
            assert model.get_responses_batched(prompts) == serial
            recover.assert_called_once()
        assert stream.expert_pool.pair_disabled and stream.expert_pool.pipeline is None
        assert not stream.expert_pool.prefill_floor and all(not g.depth for g in stream.layers)
        print("PASS dual KV OOM retries both batches, identical outputs and all leases released")

    merged = directory / "out"
    stream.save_merged(merged, 300000, precision="BF16", text_entries=None)
    saved = Checkpoint(merged)
    assert saved.entries.keys() == stream.store.entries.keys()
    entries = {n: e for n, e in saved.entries.items() if n.startswith("model.language_model.") or n == "lm_head.weight"}
    with stream.text_weights(entries), model.model.disable_adapter():
        lm = layerwise_logits(model, list(range(3)))
        assert torch.isfinite(lm).all() and not torch.equal(logits, lm)
    with model.model.disable_adapter():
        torch.testing.assert_close(logits, layerwise_logits(model, list(range(3))), rtol=0, atol=0)
    assert all(g.depth == 0 for g in stream.layers)
    # Re-run the complete tiny decoder with host caching + asynchronous H2D.
    cached = settings.layer_weight_cache.model_copy(update={"ram_limit_mib": 2})
    restored = LayerStream(AutoModelForImageTextToText, NS(**{
        **vars(settings), "model": str(merged), "layer_weight_cache": cached,
    }))
    reloaded = restored.net.generate(**data, **options)
    assert restored.expert_pool.async_pages > 0
    assert all(layer.pool is restored.expert_pool for layer in restored.paged_experts)
    torch.testing.assert_close(lm[:2], reloaded.logits[0].cpu(), rtol=0, atol=0)
    schedule = restored.expert_pool.schedule
    if schedule is not None:
        assert not schedule.disabled and schedule.checked and schedule.shared > 0
        print("PASS overlap:", schedule.report())
        # Force a disagreement in a synthetic first-use check. The original
        # result must be returned immediately and all future overlap disabled.
        schedule.checked.clear()
        original_reduce = schedule.reduce

        def corrupt(output, *args):
            original_reduce(output, *args)
            output.add_(1)

        schedule.reduce = corrupt
        fallback = restored.net.generate(**data, **options)
        assert schedule.disabled
        assert torch.equal(reloaded.sequences, fallback.sequences)
        for a, b in zip(reloaded.logits, fallback.logits, strict=True):
            assert torch.equal(a.view(torch.int8), b.view(torch.int8))
        print("PASS forced mismatched result rejected, serial fallback bitwise identical")
    for instance in (stream, restored):
        for lookup in instance.paged_lookups:
            lookup.maps.clear()
    print("PASS Qwen4 BF16 generation, paged PLE, KL logits, ARA, export and reload")


if __name__ == "__main__":
    with TemporaryDirectory(prefix="heretic-qwen4-mock-") as td:
        try:
            smoke(Path(td))
        except Exception as ex:
            traceback.clear_frames(ex.__traceback__)
            raise
        finally:
            gc.collect()
