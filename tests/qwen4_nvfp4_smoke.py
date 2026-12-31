# SPDX-License-Identifier: AGPL-3.0-or-later
"""Standalone CPU integration test. Reads only Qwen4 config and tokenizer assets from models."""
import json
import os
from pathlib import Path
import shutil
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HF_HUB_OFFLINE"] = "1"
from heretic.qwen4_runtime import activate

activate()
import torch
from safetensors.torch import save_file
from heretic import quant_resume
from heretic.layer_stream import Checkpoint
from heretic.qwen4_pack import BASE, PLE
from heretic.qwen4_nvfp4 import _bundle, _publish, _json, copy_compat, RECIPE
from heretic.project_paths import MODEL
from transformers import AutoConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextModel, Qwen4MoeVisionModel


def simulate(folder):
    torch.manual_seed(50)
    cfg = json.loads((MODEL/'config.json').read_bytes())
    t = cfg['text_config']
    t.update(num_hidden_layers=4,layer_types=t['layer_types'][:4],vocab_size=248320,hidden_size=128,
             hc_lowrank=32, num_attention_heads=2, num_key_value_heads=1, head_dim=64,
             linear_num_key_heads=2,linear_num_value_heads=4,linear_key_head_dim=32,
             linear_value_head_dim=32,num_experts=4,num_experts_per_tok=2,
             moe_intermediate_size=64,shared_expert_intermediate_size=64,
             ngram_vocab_size_base=127,split_ngram_parts=2,ple_embed_dim=128,heads_per_ngram=2,
             bos_token_id=1,eos_token_id=2)
    t['rope_parameters']['mrope_section']=[3,3,2]
    cfg['vision_config'].update(depth=1,hidden_size=64,out_hidden_size=128,num_heads=4,intermediate_size=128)
    _json(folder/'config.json',cfg)
    copy_compat(MODEL,folder)
    for asset in ['processor_config.json','preprocessor_config.json','video_preprocessor_config.json']:
        shutil.copyfile(MODEL/asset, folder/asset)
    cf=AutoConfig.from_pretrained(folder,local_files_only=True)
    m=Qwen4MoeTextModel._from_config(cf.text_config,dtype=torch.bfloat16,experts_implementation='eager').eval()
    vis=Qwen4MoeVisionModel._from_config(cf.vision_config,dtype=torch.bfloat16).eval()
    state={BASE+'.'+k:v for k,v in m.state_dict().items()}
    state.update({'model.visual.'+k:v for k,v in vis.state_dict().items()})
    for i,part in enumerate(state.pop(PLE+'.weight').chunk(2)):
        state[PLE+f'.shard_{i}.weight']=part.clone()
    for k in ['lm_head','mtp.fc_embedding','mtp.fc_hidden']:
        state[k+'.weight']=torch.randn(248320 if k=='lm_head' else 128,128,dtype=torch.bfloat16)
    for k,v in list(state.items()):
        for a,b in [(BASE+'.layers.3.','mtp.layers.0.'),(BASE+'.hyper_connection_mixer.','mtp.hyper_connection_mixer.')]:
            if k.startswith(a):
                state[k.replace(a,b)]=v.clone()
    for k in ['mtp.pre_fc_norm_embedding.weight','mtp.pre_fc_norm_hidden.weight']:
        state[k]=torch.ones(128,dtype=torch.bfloat16)
    save_file(state,folder/'model.safetensors')
    ids = torch.randint(0,256,(4,16))
    store=Checkpoint(folder)
    job=quant_resume.Job('a'*32,['models','NVFP4','Mini-NVFP4'])
    job.bind('models','NVFP4','Mini-NVFP4',store.signature,'mock',job.folder,RECIPE,None)
    from unittest.mock import patch
    from heretic.qwen4_nvfp4 import _seal
    def stop_after_first(*args):
        _seal(*args)
        raise KeyboardInterrupt
    try:
        with patch('heretic.qwen4_nvfp4._seal',stop_after_first):
            _bundle(store,cfg,job,folder,'Mini-NVFP4',torch.device('cpu'),ids)
    except KeyboardInterrupt:
        pass
    job=quant_resume.Job(job.key)
    assert len(job.state['activation_scales'])==4 and len(job.state['completed_files'])==1
    with patch('heretic.qwen4_pack.table_scale',side_effect=AssertionError), patch('heretic.qwen4_calibration.forward_layer',side_effect=AssertionError):
        _bundle(store,cfg,job,folder,'Mini-NVFP4',torch.device('cpu'),ids)
    _publish(job,folder)
    _publish(job,folder)
    from heretic.qwen4_gguf import converter
    from safetensors import safe_open
    gguf,text,_ = converter()
    reader=gguf.GGUFReader(str(folder/'Mini-NVFP4.gguf'))
    gg={k.name:k for k in reader.tensors}
    out=folder/'Mini-NVFP4'
    idx=json.loads((out/'model.safetensors.index.json').read_bytes())['weight_map']
    key=BASE+'.layers.0.mlp.experts.0.gate_proj'
    with safe_open(out/idx[key+'.weight'], framework='pt') as src:
        block=text._nvfp4_pack(src.get_tensor(key+'.weight'),src.get_tensor(key+'.weight_scale'))[0]
        assert block.tobytes()==gg['blk.0.ffn_gate_exps.weight'].data[0].tobytes()
        assert src.get_tensor(key+'.input_scale').item()==gg['blk.0.ffn_gate_exps.input_scale'].data[0]
    for k in ['mtp.layers.0.mlp.experts.gate_up_proj',BASE+'.layers.0.mlp.shared_expert.down_proj.weight']:
        with safe_open(out/idx[k], framework='pt') as src:
            assert torch.equal(src.get_tensor(k),state[k])
    del gg, reader
    print('ok', job.state['completed_files']['Mini-NVFP4.gguf'])


if __name__ == "__main__":
    from unittest.mock import patch
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td).resolve()
        with patch.object(quant_resume, "HOME", folder/"scratch"):
            simulate(folder)
