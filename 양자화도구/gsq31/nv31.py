from dense31 import *
import ctypes as c
from functools import lru_cache
P=c.c_void_p
def ok(r):
    if r!=0:raise RuntimeError('CUDA error '+str(r))
@lru_cache(None)
def nvrtc():
    torch.cuda.init()
    drv=c.WinDLL('nvcuda.dll')
    torch.empty(1,device=dev)
    dlls=list((Path(torch.__file__).parent/'lib').glob('nvrtc64_*.dll'))
    if len(dlls)!=1:raise RuntimeError('PyTorch NVRTC DLL을 확인하세요.')
    nv=c.CDLL(str(dlls[0]))
    arch='sm_%d%d'%torch.cuda.get_device_capability(0)
    code=(root/'gsq31.cu').read_bytes()
    path=work/('gsq-'+arch+'-'+hashlib.sha256(code).hexdigest()[:16]+'.cubin')
    if not path.is_file():
        obj=P()
        ok(nv.nvrtcCreateProgram(c.byref(obj),code,b'gsq31.cu',0,None,None))
        flags=[('--gpu-architecture='+arch).encode(),b'--std=c++17',b'--use_fast_math']
        ret=nv.nvrtcCompileProgram(obj,len(flags),(c.c_char_p*len(flags))(*flags))
        n=c.c_size_t()
        ok(nv.nvrtcGetProgramLogSize(obj,c.byref(n)))
        buf=c.create_string_buffer(n.value)
        ok(nv.nvrtcGetProgramLog(obj,buf))
        if ret:print(buf.value.decode())
        ok(ret)
        ok(nv.nvrtcGetCUBINSize(obj,c.byref(n)))
        buf=c.create_string_buffer(n.value)
        ok(nv.nvrtcGetCUBIN(obj,buf))
        tmp=path.with_suffix('.tmp')
        tmp.write_bytes(buf.raw)
        tmp.replace(path)
        ok(nv.nvrtcDestroyProgram(c.byref(obj)))
    mod=P()
    ok(drv.cuModuleLoadData(c.byref(mod),path.read_bytes()))
    return drv,mod
@lru_cache(None)
def func(name):
    drv,mod=nvrtc()
    ptr=P()
    ok(drv.cuModuleGetFunction(c.byref(ptr),mod,name.encode('ascii')))
    return ptr
def call(name,threads,*args):
    drv,_=nvrtc()
    values=[P(t.data_ptr()) if isinstance(t,torch.Tensor) else (c.c_float(t) if isinstance(t,float) else c.c_int(t)) for t in args]
    params=(P*len(values))(*[c.addressof(v) for v in values])
    ok(drv.cuLaunchKernel(func(name),(threads+127)//128,1,1,128,1,1,0,P(torch.cuda.current_stream().cuda_stream),params,None))
@lru_cache(None)
def tables(bits):
    cls=gguf.quants.IQ2_S if bits==2 else gguf.quants.IQ3_S
    cls.init_grid()
    grid=torch.tensor(cls.grid.reshape(cls.grid_shape),device=dev,dtype=torch.float32)/(8 if bits==2 else 1)
    ns,dim=cls.grid_shape
    keys=torch.tensor(cls.grid_map,device=dev,dtype=torch.float32)/(8 if bits==2 else 1)
    ids=torch.arange(len(keys)**dim,device=dev)
    rnd=keys[torch.stack([(ids//(len(keys)**i))%len(keys) for i in range(dim)],1)]
    dist=rnd.square().sum(1,keepdim=True)+grid.square().sum(1).view(1,-1)-2*(rnd@grid.T)
    lut=dist.topk(24,dim=1,largest=False,sorted=True).indices.int().contiguous()
    return grid.contiguous(),lut
def initial(w,h,bits):
    assert w.dtype==h.dtype==torch.float32 and w.is_contiguous() and h.is_contiguous()
    n=w.numel()
    assert w.shape[1]%256==0 and h.numel()==w.shape[1]
    base=torch.empty_like(w);delta=torch.empty_like(w)
    group=8 if bits==2 else 4
    codes=torch.empty((n//group,2),device=dev,dtype=torch.int32)
    sc=torch.empty(n//256,device=dev)
    sub=torch.empty((n//256,16 if bits==2 else 8),device=dev,dtype=torch.uint8)
    grid,lut=tables(bits)
    call('init'+str(bits),n//8,w,h,w.shape[1],grid,lut,base,delta,codes,sc,sub,n//256)
    return base,delta,codes,sc,sub
