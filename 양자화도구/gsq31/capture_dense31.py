from dense31 import *
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextConfig,Gemma4TextDecoderLayer,Gemma4TextRotaryEmbedding,Gemma4RMSNorm,KVSharingDict
from tokenizers import Tokenizer
from quality_data31 import (LENGTH, BASE_TRAIN_WINDOWS, TRAIN_WINDOWS, DEV_WINDOWS,
                            SAMPLES, DEV_SAMPLES, ESC_CAN_DIALOGUE, SEED, calibration)


def _batch(tokenizer, dev_set, *, fixed_samples=None):
    data = calibration(tokenizer, dev_set, fixed_samples=fixed_samples)
    return tuple(torch.tensor(x, dtype=torch.long) for x in zip(*data))


@torch.inference_mode()
def main():
    start = time.monotonic()
    tokenizer = Tokenizer.from_file(str(cfg/'tokenizer.json'))
    fixed_samples = {}
    extra = {}
    if TRAIN_WINDOWS == 1024:
        from heretic.quant_calibration import build, SENSITIVITY, FAST_MIX, fast_samples
        from heretic.quant_policy import FAST_VERSION, FIRST_ADAPTIVE, adaptive, compare_fast
        (tokens, pos, seg), info = build(cfg, "high", recipe=FAST_MIX if adaptive() else SENSITIVITY)
        if tokens.shape != (TRAIN_WINDOWS, LENGTH) or info["tokens"] != 1048576:
            raise ValueError("Incomplete sensitivity calibration.")
        train = tuple(torch.from_numpy(a).long() for a in (tokens, seg, pos))
        extra.update(recipe=info["recipe"], windows=info["windows"],
                     token_sha256=info["sha256"], samples_per_window=SAMPLES//TRAIN_WINDOWS)
        if adaptive():
            fixed_samples = fast_samples(seg)
            extra.update(fast_version=FAST_VERSION if compare_fast() else FIRST_ADAPTIVE,
                         context_windows=info["context_windows"],
                         chat_windows=info["chat_windows"], importance_mass_floor=.95)
            print(f"GSQ · Fast · 한국어 {info['windows']['kor_Hang']} · 코드 {info['windows']['code']} · "
                  f"대화 {len(fixed_samples)}/{TRAIN_WINDOWS}구간", flush=True)
    else:
        train = _batch(tokenizer, False, fixed_samples=fixed_samples)
    validation = _batch(tokenizer, True)
    ids, segments, positions = [torch.cat(pair) for pair in zip(train, validation)]
    rng = torch.Generator().manual_seed(SEED)
    keep = []
    for n, samples, fixed in ((TRAIN_WINDOWS, SAMPLES, fixed_samples), (DEV_WINDOWS, DEV_SAMPLES, {})):
        if TRAIN_WINDOWS == 1024 and n == DEV_WINDOWS:
            # Keep the original held-out token positions independent of training size.
            rng.manual_seed(SEED)
            for _ in range(BASE_TRAIN_WINDOWS):
                torch.randperm(LENGTH, generator=rng)
        assert samples % n == 0
        for window in range(n):
            if window in fixed:
                # Skip the RNG draw so development samples stay reproducible.
                keep.append(torch.tensor(fixed[window], dtype=torch.long))
            else:
                keep.append(torch.randperm(LENGTH, generator=rng)[:samples//n].sort().values)
    if TRAIN_WINDOWS != 1024 and BASE_TRAIN_WINDOWS in fixed_samples:
        turns = len(ESC_CAN_DIALOGUE)
        extra["esc_can"] = dict(turns=turns, samples_per_answer=len(fixed_samples[BASE_TRAIN_WINDOWS]) // turns)
    save_file({'train':train[0], 'validation':validation[0],
               'segments':segments, 'positions':positions,
               'keep':torch.cat([v+i*LENGTH for i,v in enumerate(keep)])},
              work/'calibration_ids.safetensors')
    selected = [idx.to(dev) for idx in keep]
    tc = Gemma4TextConfig(**json.loads((cfg/'config.json').read_bytes())['text_config'])
    if LENGTH > tc.sliding_window or tc.num_kv_shared_layers:
        raise ValueError("Expected independent Gemma 4 31B layers with a 1024+ sliding window")
    tc._attn_implementation = 'eager'
    rope = Gemma4TextRotaryEmbedding(tc, device=dev)
    # Hold the residual stream on the host, processing one window and one layer at a time.
    x = read(pre+'embed_tokens.weight','cpu')[ids]
    x.mul_(torch.tensor(tc.hidden_size**0.5, dtype=bf))
    causal = torch.ones((LENGTH,LENGTH), device=dev, dtype=torch.bool).triu(1)
    masks, angles = [], []
    contexts = {}
    for i, (row, pos) in enumerate(zip(segments, positions)):
        key = (row.numpy().tobytes(), pos.numpy().tobytes())
        if key in contexts:
            masks.append(masks[contexts[key]])
            angles.append(angles[contexts[key]])
            continue
        contexts[key] = i
        row, pos = row.to(dev), pos[None].to(dev)
        blocked = causal | (row[:,None] != row[None,:])
        masks.append(torch.zeros_like(blocked, dtype=bf).masked_fill_(blocked,torch.finfo(bf).min)[None,None])
        angles.append({kind:rope(masks[-1],pos,kind) for kind in set(tc.layer_types)})
    positions = positions.to(dev)
    print(f"GSQ · {train[0].numel()} train + {validation[0].numel()} dev · {SAMPLES} + {DEV_SAMPLES} sampled", flush=True)
    for layer in range(tc.num_hidden_layers+1):
        out = {}
        moments = {}
        residual = torch.zeros(2, device=dev, dtype=torch.float64)

        def collect(group, values):
            values = values.flatten(0,1)
            if group not in out:
                out[group] = torch.empty((SAMPLES+DEV_SAMPLES, values.shape[1]), dtype=bf)
                moments[group] = torch.zeros(values.shape[1], device=dev)
            out[group][offset:offset+len(selected[window])].copy_(values.index_select(0,selected[window]))
            if window < TRAIN_WINDOWS:
                moments[group].add_(values.float().square().mean(0)/TRAIN_WINDOWS)

        def hook(group):
            def save(module, args):
                collect(group,args[0])
            return save

        head = layer == tc.num_hidden_layers
        if head:
            block = Gemma4RMSNorm(tc.hidden_size, eps=tc.rms_norm_eps).to(dev,bf)
            block.weight.copy_(read(pre+'norm.weight'))
        else:
            with torch.device('meta'):
                block = Gemma4TextDecoderLayer(tc, layer)
            block.load_state_dict(layerweights(layer,dev),strict=True,assign=True)
            for mod,tag in ((block.self_attn.q_proj,'attn_in'),(block.self_attn.o_proj,'attn_out'),
                            (block.mlp.gate_proj,'mlp_in'),(block.mlp.down_proj,'mlp_out')):
                mod.register_forward_pre_hook(hook(tag))
            del mod
        block.eval()
        offset = 0
        for window in range(len(x)):
            v = x[window:window+1].to(dev)
            if head:
                collect('head', block(v))
            else:
                y = block(v,position_embeddings=angles[window][tc.layer_types[layer]],
                          attention_mask=masks[window],position_ids=positions[window:window+1],
                          shared_kv_states=KVSharingDict(None))
                if window < TRAIN_WINDOWS:
                    residual[0] += (y.float()-v.float()).square().mean()/TRAIN_WINDOWS
                    residual[1] += y.float().square().mean()/TRAIN_WINDOWS
                x[window:window+1].copy_(y)
            offset += len(selected[window])
            if TRAIN_WINDOWS == 1024 and (window+1) % 256 == 0:
                print(f"GSQ · calibration {layer+1}/61 · {window+1}/{TRAIN_WINDOWS} windows", flush=True)
        del block
        if len(out) != (1 if head else 4) or offset != SAMPLES+DEV_SAMPLES:
            raise ValueError(f"Incomplete activation capture at layer {layer}")
        for group, moment in moments.items():
            if not torch.isfinite(moment).all() or not torch.isfinite(out[group]).all():
                raise ValueError(f"Nonfinite activation at layer {layer} {group}")
            out[group+'_ms'] = moment.cpu()
        if not head:
            out['residual_ms'] = residual[:1].cpu().clone()
            out['output_ms'] = residual[1:].cpu().clone()
        path = work/'head.safetensors' if head else capture_name(layer)
        partial = path.with_suffix('.partial')
        save_file(out,partial)
        partial.replace(path)
        del out
        print(f"GSQ · calibration {layer+1}/61 · {time.monotonic()-start:.0f}s",flush=True)
    savejson(work/'capture.json',dict(schema=2,input=cfg.name,signature=store.signature,layers=60,
             train_tokens=train[0].numel(), validation_tokens=validation[0].numel(),
             sequence_length=LENGTH,sampled_train=SAMPLES,sampled_validation=DEV_SAMPLES,
             seed=SEED,seconds=time.monotonic()-start, **extra))


if __name__ == '__main__':
    main()
