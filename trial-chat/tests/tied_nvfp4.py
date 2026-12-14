# SPDX-License-Identifier: AGPL-3.0-or-later
"""CPU-only integration test. Build a synthetic two-layer Gemma 4 and decode two IDs."""

import ctypes as c,sys,os,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from heretic import trial_llama as ll,trial_gguf as gg
from heretic.project_paths import QUANT_TOOLS,ROOT
import numpy as np
sys.path.insert(0,str(QUANT_TOOLS/'llama.cpp-b12977'/'gguf-py'))
import gguf
Q=gguf.GGMLQuantizationType
folder=QUANT_TOOLS/'cuda-b12977'
with os.add_dll_directory(str(folder)):
    base = c.CDLL(str(folder/'ggml-base.dll'))
    backend=c.CDLL(str(folder/'ggml.dll'))
    lib=c.CDLL(str(ROOT/'trial-chat'/'native'/'bin'/'llama-tied.dll'))
    cpu=c.CDLL(str(folder/'ggml-cpu-haswell.dll'))
    registry=ll._bind(cpu,'ggml_backend_init',ll.P)()
    ll._bind(backend,'ggml_backend_register',None,ll.P)(registry)
    ll._bind(lib,'llama_backend_init',None)()
    ll._bind(lib,'llama_model_default_params',ll._ModelParams)
    ll._bind(lib,'llama_model_load_from_file_ptr',ll.P,ll.P,ll._ModelParams)
    ll._bind(lib,'llama_model_free',None,ll.P)
    ll._bind(lib,'llama_context_default_params',ll._ContextParams)
    ll._bind(lib,'llama_init_from_model',ll.P,ll.P,ll._ContextParams)
    ll._bind(lib,'llama_free',None,ll.P)
    ll._bind(lib,'llama_batch_get_one',ll._Batch,ll.IP,ll.I)
    ll._bind(lib,'llama_decode',ll.I,ll.P,ll._Batch)
    ll._bind(lib,'llama_get_logits',c.POINTER(c.c_float),ll.P)
def fixture(f):
    w=gguf.GGUFWriter(None,'gemma4')
    w.add_name('Heretic Unit Test')
    w.add_tokenizer_model('none')
    for name,n in {
        'block_count':2, 'context_length':512,'embedding_length':128,'feed_forward_length':256,
        'attention.head_count':2, 'attention.head_count_kv':2,'attention.key_length':64,
        'attention.value_length':64,'attention.sliding_window':256,'attention.key_length_swa':64,
        'attention.value_length_swa':64,'rope.dimension_count':64,'rope.dimension_count_swa':64,
        'embedding_length_per_layer_input':0,'vocab_size':256
    }.items():w.add_uint32('gemma4.'+name,n)
    w.add_float32('gemma4.attention.layer_norm_rms_epsilon',1e-6)
    w.add_array('gemma4.attention.sliding_window_pattern',[True,False])
    w.add_float32('gemma4.final_logit_softcapping',30.)
    w.add_tensor("rope_freqs.weight",np.ones(32,np.float32))
    w.add_tensor("output_norm.weight",np.ones(128,np.float32))
    rng = np.random.default_rng(314)
    enc=gg._encoder(base,Q,[Q.NVFP4])[0]
    def mat(name,m,n):
        a=rng.normal(0,.03,(m,n)).astype(np.float32)
        raw=(a.view(np.uint32)>>16).astype(np.uint16).tobytes()
        data=enc(raw,m,n,Q.NVFP4,1).reshape(m,-1)
        w.add_tensor(name+'.weight',data,raw_dtype=Q.NVFP4)
        w.add_tensor(name+'.scale',np.ones(1,np.float32))
    mat('token_embd',256,128)
    for i in range(2):
        p=f'blk.{i}.'
        for key in ('attn_norm','post_attention_norm','post_ffw_norm','ffn_norm','attn_k_norm','attn_q_norm'):
            w.add_tensor(p+key+'.weight',np.ones(64 if key in ('attn_k_norm','attn_q_norm') else 128,np.float32))
        for key in ('attn_q','attn_k','attn_v','attn_output'):mat(p+key,128,128)
        for key in ('ffn_gate','ffn_up'):mat(p+key,256,128)
        mat(p+'ffn_down',128,256)
    from gguf.gguf_writer import WriterState
    gg._attach(w,f,WriterState)
    w.write_ti_data_to_file()
    w.write_padding(f,f.tell())
    for info in w.tensors[0].values():
        f.write(info.tensor)
        w.write_padding(f,info.nbytes)
    f.flush()
with tempfile.TemporaryFile('w+b') as f:
    fixture(f)
    with ll.loaded_model(lib,f,0) as model:
        print('NVFP4 loaded',flush=True)
        p=lib.llama_context_default_params()
        p.n_ctx=128;p.n_batch=128;p.n_ubatch=128;p.n_threads=2;p.n_threads_batch=2
        ctx=lib.llama_init_from_model(model,p)
        assert ctx
        ids=(ll.I*2)(5,7)
        assert lib.llama_decode(ctx,lib.llama_batch_get_one(ids,2))==0
        logits=np.ctypeslib.as_array(lib.llama_get_logits(ctx),shape=(256,))
        print('NVFP4 CPU logits',logits[:5],flush=True)
        assert np.isfinite(logits).all() and logits.std()>0
        lib.llama_free(ctx)
