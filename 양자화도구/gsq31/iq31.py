from nv31 import *
from quality_data31 import SAMPLES, SAMPLES_PER_WINDOW, DEV_SAMPLES, GSQ_STEPS, SEED
if SAMPLES == 4096 and SAMPLES_PER_WINDOW == 4:
    # Aggregate 16 consecutive windows per RCO loss bin. Both passes use all
    # 4,096 activation samples without multiplying the optimizer's memory by 16.
    SAMPLES_PER_WINDOW = 64
from native31 import EXTRA, candidate
from heretic.quant_policy import channel_weights, compare_fast
Q=gguf.GGMLQuantizationType
def imp_x(a,g):
    x=a[g].float()
    h=channel_weights(a[g+'_ms'])
    if len(x) != SAMPLES + DEV_SAMPLES:
        raise ValueError('Incompatible GSQ activation cache')
    z=x[:SAMPLES]
    # Normalize the sample Hessian to the second moments measured over the full set.
    z=(z*(h/z.square().mean(0).clamp_min(1.e-14)).sqrt()).to(bf).contiguous()
    return x.to(bf),h.contiguous(),z
def loss(q,w,z,h):
    e=q-w
    return 0.84*(e.to(bf)@z.T).float().square().mean(1)+0.16*(e.square()*h).sum(1)
def byteshift(c,n,width):
    c=c.to(torch.int32).reshape(-1,n)
    shift=torch.arange(n,device=dev,dtype=torch.int32)*width
    return (c<<shift).sum(1,dtype=torch.int32).to(torch.uint8)
def iqbytes(bits,codes,sc,sub,prob):
    blocks=sc.numel()
    selected=torch.where(prob>0.5,codes[:,1],codes[:,0])
    lo=selected.byte().view(blocks,-1)
    if bits==2:
        signs=(selected>>10).byte().view(blocks,32)
        high=byteshift((selected>>8)&3,4,2).view(blocks,8)
        parts=[lo,signs,high]
    else:
        signs=byteshift(selected>>10,2,4).view(blocks,32)
        high=byteshift((selected>>8)&1,8,1).view(blocks,8)
        parts=[lo,high,signs]
    scales=byteshift(sub,2,4).view(blocks,-1)
    return torch.cat([sc.half().view(torch.uint8).view(blocks,2),*parts,scales],1)
def iq(w,h,z,bits,steps=GSQ_STEPS,pack=True):
    base,delta,codes,sc,sub=initial(w,h,bits)
    n=codes.shape[0]
    logit=torch.empty(n,device=dev)
    prob=torch.empty_like(logit)
    q=torch.empty_like(w)
    grad=base
    for step in range(steps+1):
        temp=float(1.15*(0.20/1.15)**(step/max(steps-1,1)))
        lr=float(3.85/(max(.45,temp))*(1.-0.55*step/steps))
        u=torch.rand(n,device=dev)
        call('step'+str(bits),n,w,base,delta,h,grad,u,logit,prob,q,n,w.shape[1],step,steps,temp,lr)
        if step<steps:
            e=(q-w).to(bf)
            grad=(((e@z.T)@z).float()/len(z)).contiguous()
    # Optimize FP16 super-block scales, then guard each row with its original loss.
    den=(q.square()*h).view(-1,256).sum(1).clamp_min(1.e-28)
    num=(q*w*h).view(-1,256).sum(1)
    refit=(sc*(num/den).clamp(.90,1.10)).half().float()
    q=(q.view(-1,256)*(refit/sc).unsqueeze(1)).view_as(w)
    l0=loss(base,w,z,h)
    l1=loss(q,w,z,h)
    use=l1<l0
    q=torch.where(use[:,None],q,base)
    packed=None
    if pack:
        sc=torch.where(use[:,None],refit.view(len(w),-1),sc.view(len(w),-1)).flatten()
        prob=(prob.view(len(w),-1)*use[:,None]).flatten()
        packed=iqbytes(bits,codes,sc,sub,prob)
    stats=torch.stack([l0.sum(),torch.minimum(l0,l1).sum(),use.float().sum(),prob.sum()])
    return q,packed,stats
def linear(w,bits,pack=True):
    x=w.view(-1,32)
    maxidx=x.abs().argmax(dim=1,keepdim=True)
    mx=x.gather(1,maxidx)
    if bits==8:
        d=mx.abs()/127
        y=x/d.clamp_min(1e-30)
        c=(y.sign()*(y.abs()+0.5).floor()).clamp(-127,127)
    else:
        mid=1<<(bits-1)
        d=mx/(-mid)
        c=torch.where(d==0,0,(x/d+0.5).floor().clamp(-mid,mid-1))
    q=(d.half().float()*c).view_as(w)
    data=None
    if pack:
        ds=d.half().view(torch.uint8)
        if bits==8:
            data=torch.cat([ds,c.to(torch.int8).view(torch.uint8)],1)
        else:
            code=(c+mid).byte()
            low=(code[:,:16]&15)|((code[:,16:]&15)<<4)
            if bits==4:data=torch.cat([ds,low],1)
            else:data=torch.cat([ds,byteshift(code>>4,8,1).view(-1,4),low],1)
    return q,data
def unpack_check(raw,expected,kind):
    small=raw[:min(4096,len(raw))].cpu().numpy()
    actual=gguf.dequantize(small,kind).reshape(-1)
    ref=expected.flatten()[:actual.size].cpu().numpy()
    assert np.allclose(actual,ref,rtol=2e-6,atol=1e-8),(kind,float(abs(actual-ref).max()))
def get_act(i):
    return load_file(capture_name(i) if i<60 else work/'head.safetensors',device=dev)
def slot(k):
    return 'head' if k==pre+'embed_tokens.weight' else group(k)
def sample_w(k,rows=192):
    r=hdr[k]
    assert r['dtype']=='BF16' and len(r['shape'])==2
    height,cols=r['shape']
    seeds=np.random.default_rng(int(hashlib.sha256(k.encode()).hexdigest()[:8],16))
    # Contiguous runs, stratified across the full output dimension.
    span=rows//8
    chunks=[]
    entry=store.entries[k]
    with entry.reader() as f:
        for j in range(8):
            i=int(seeds.integers(j*height//8,(j+1)*height//8-span+1))
            f.seek(entry.offset+i*cols*2)
            v=bytearray(span*cols*2)
            assert f.readinto(v)==len(v)
            chunks.append(torch.frombuffer(v,dtype=bf).reshape(span,cols))
    return torch.cat(chunks).to(dev).float()
def cand(w,h,z,kind,pack=True,steps=GSQ_STEPS,*,validation=None):
    if kind in EXTRA:return candidate(w,h,kind,pack)
    if kind in (Q.IQ2_S,Q.IQ3_S):
        custom=iq(w,h,z,2 if kind==Q.IQ2_S else 3,steps=steps,pack=pack)
        if validation is not None and compare_fast():
            from heretic.quant_fast import compete
            return compete(w,h,z,validation,kind,custom,pack=pack)
        return custom
    q,b=linear(w,{Q.Q4_0:4,Q.Q5_0:5,Q.Q8_0:8}[kind],pack)
    return q,b,None
types=[Q.IQ2_S,Q.IQ3_S,Q.Q4_0,Q.Q5_0,Q.Q8_0,*EXTRA]
def sensitive(k,w,ax,check=False):
    x,h,z=ax
    y=(x@w.to(bf).T).float()
    denom=y.square().mean(1).clamp_min(1e-20)
    scale=denom[:SAMPLES].mean().clamp_min(1e-14)
    # Per-token clipping prevents a single activation outlier from dominating.
    record={}
    sketch=[]
    for qt in types:
        q,packed,stats=cand(w,h,z,qt,pack=check,validation=x[SAMPLES:])
        if check:unpack_check(packed,q,qt)
        err=(x@(q-w).to(bf).T).float()
        mse=err.square().mean(1)
        err_norm=(mse/(denom+.025*scale)).clamp(max=4)
        tr=err_norm[:SAMPLES].mean()
        val=err_norm[SAMPLES:].mean()
        assert torch.isfinite(tr) and torch.isfinite(val)
        record[qt.name]={'train':float(tr),'validation':float(val),'nmse':float(mse[:SAMPLES].mean()/scale)}
        if stats is not None:record[qt.name]['gsq_loss_ratio']=float(stats[1]/stats[0].clamp_min(1e-26))
        if stats is not None and len(stats)>4:
            record[qt.name]['native_rows']=int(stats[4])
        sketch.append((err_norm[:SAMPLES].view(-1,SAMPLES_PER_WINDOW).mean(1)).cpu().tolist())
    n=math.prod(hdr[k]['shape'])
    return dict(name=k,n=n,rows=len(w),types=record,train_batches=sketch)
@torch.inference_mode()
def scan():
    t0=time.monotonic()
    run=[]
    for i in range(61):
        cached=work/f'sensitivity-{i:02}.json'
        if cached.is_file():
            group_records=json.loads(cached.read_bytes())
            if group_records and all(r["layer"]==i for r in group_records):
                run.extend(group_records)
                print(f'GSQ · sensitivity cache {len(run)}/411',flush=True)
                continue
        torch.manual_seed(SEED+i)
        t=time.monotonic()
        a=get_act(i)
        names=[k for k in paths(i).values() if k.endswith('_proj.weight')] if i<60 else [pre+'embed_tokens.weight']
        xs={g:imp_x(a,g) for g in set(slot(k) for k in names)}
        if i<60:
            rel=float((a['residual_ms']/a['output_ms'].clamp_min(1.e-14)).sqrt().clamp(0.12,1.5))
        else:rel=2.
        records=[]
        for k in names:
            w=sample_w(k,384 if i==60 else 192)
            rec=sensitive(k,w,xs[slot(k)],i in (0,5,60))
            rec.update(layer=i,branch=slot(k),influence=rel)
            records.append(rec)
        torch.cuda.synchronize()
        run+=records
        savejson(work/f'sensitivity-{i:02}.json',records)
        print(f'sensitivity {i}/60: {len(run)}/411 in {time.monotonic()-t:.2f}s elapsed {time.monotonic()-t0:.1f}s VRAM {torch.cuda.max_memory_allocated()/2**30:.2f} GiB',flush=True)
    if len(run)!=411 or len({r['name'] for r in run})!=411:
        raise ValueError('Incomplete sensitivity records')
    savejson(work/'sensitivity.json',run)
    print('SCAN OK',flush=True)
if __name__=='__main__':scan()
