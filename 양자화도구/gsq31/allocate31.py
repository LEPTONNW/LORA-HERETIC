"""Calibrated mixed-precision GSQ-RCO assignment for Gemma 4 31B.
Optimize a nonlinear projection reconstruction proxy under a hard GGUF byte budget.
"""
from dense31 import *
from heretic.quant_budget import check_iq2_plan, iq2_floors
from heretic.quantization import allocator_signature
from heretic.quant_search import transport
from quality_data31 import RCO_STEPS, SEED
import collections
torch.set_num_threads(1)
R=json.loads((work/'sensitivity.json').read_bytes())
names=[s['name'] for s in R]
n=np.array([s['n'] for s in R],dtype=np.int64)
nt=sum(math.prod(v['shape']) for k,v in hdr.items() if k.startswith(pre))+256
assert len(set(names))==411 and nt==30697345596 and n.sum()==30696013824
assert names[-1]==pre+'embed_tokens.weight'
fixed=int(4*(nt-n.sum()))
def solve(qt, target, *, drift=None, plan_dir=None, search=None):
    # In-depth searches are ephemeral. Never overwrite the Fast/repair plans.
    rows = search["records"] if search is not None else R
    if [row["name"] for row in rows] != names:
        raise ValueError("Sensitivity rows are out of order")
    advanced = search is not None
    steps = search["steps"] if advanced else RCO_STEPS
    from iq31 import types
    all_types = [t.name for t in types]
    original = ['IQ2_S','IQ3_S','Q4_0','Q5_0','Q8_0']
    T = {
        'IQ2_XS': ['IQ2_XS', *original],
        'IQ2_S': original,
        'IQ2_S_M': original,
        'IQ3_XS': ['IQ3_XXS','IQ3_S','Q4_0','Q5_0','Q8_0'],
        'IQ3_S': original,
        'Q4_K_M': ['Q4_K','Q6_K'],
    }[qt]
    torch.manual_seed(SEED + (search['round_no'] if advanced else 0))
    sizes=np.array([gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[k]] for k in T])
    cost=(n[:,None]//sizes[:,0])*sizes[:,1]
    unit=int(np.gcd.reduce((cost-cost[:,:1]).flatten()))
    inc=(cost-cost[:,:1])//unit
    idxs=np.arange(len(R))
    tc=torch.tensor(cost,dtype=torch.float64)/1.e7
    batches=torch.tensor([[s['train_batches'][all_types.index(q)] for q in T] for s in rows],dtype=torch.float64)
    avg=torch.tensor([[s['types'][q]['nmse'] for q in T] for s in rows],dtype=torch.float64)
    scale=torch.tensor([(s['n']/44040192)**0.70 * (0.55+0.45*min(1.5,s['influence'])) for s in rows],dtype=torch.float64)
    scale[-1]*=2
    # Balance the layer residual impact and observed reconstruction errors across input groups.
    D=(.70*batches+.30*avg.clamp(max=.5)[:,:,None])*scale[:,None,None]*100
    development=torch.tensor([[s['types'][q]['validation'] for q in T] for s in rows],dtype=torch.float64)
    if not torch.isfinite(development).all() or not torch.isfinite(D).all():
        raise ValueError("Nonfinite sensitivity estimate")
    # The final answer set is never used by this optimizer.
    generalization=(development-batches.mean(2)).clamp_min(0)
    risk=(development+.30*generalization)*scale[:,None]*100
    D=.55*D+.45*risk[:,:,None]
    if advanced:
        D = D * torch.tensor(search["weights"], dtype=D.dtype)[:, None, None]
    which=torch.tensor([s['layer'] for s in rows])
    def objective(decision):
        group=(D*decision.unsqueeze(2)).sum(1)
        per_layer=group.new_zeros((61,group.shape[-1])).index_add(0,which,group)
        total=per_layer.sum(dim=0)
        cumulative=per_layer[:60].cumsum(0)
        return (total.mean()+.065*total.std(unbiased=False)+.018*per_layer.square().sum(0).mean()
                +.045*cumulative.mean())
    # A tied embedding is shared with the output head. Keep at least Q5_0.
    low=cost[:,0].sum()+fixed
    cap=int((target*nt/8-low)//unit)
    B=(low+cap*unit-fixed)/1.e7
    allow=np.ones_like(inc,dtype=bool)
    allow[-1,:] = [q in ('Q5_0','Q8_0','Q6_K') for q in T]
    if qt == 'IQ2_S_M':
        floors = iq2_floors()
        if not floors.keys() <= set(names):
            raise ValueError("Missing Gemma 4 projection in the IQ2_S_M sensitivity table.")
        for i, name in enumerate(names):
            if name in floors:
                allow[i, :T.index(floors[name])] = False
        print(f"RCO · {qt} · {target:g} bpw · 52–59층 최소 정밀도 보호 "
              f"({len(floors)}개 행렬)", flush=True)
    # Mandatory precision floors do not consume any DP states.
    required=inc[idxs,allow.argmax(axis=1)]
    cap-=int(required.sum())
    if cap < 0:
        raise ValueError(f"{qt} minimum precision exceeds the {target} bpw budget.")
    inc-=required[:,None]
    allowed=torch.tensor(allow)
    def dp(values):
        # Hard budget multiple-choice knapsack, in exact native GGML block bytes.
        v=values.detach().numpy()
        back=np.empty((len(R),cap+1),np.uint8)
        prev=np.full(cap+1,np.inf)
        prev[0]=0
        for i in idxs:
            cur=prev+v[i,0] if allow[i,0] else np.full_like(prev,np.inf)
            back[i].fill(0)
            for j in range(1,len(T)):
                d=inc[i,j]
                if not allow[i,j] or d>cap:continue
                new=prev[:cap+1-d]+v[i,j]
                mask=new<cur[d:]
                np.minimum(new,cur[d:],out=cur[d:])
                np.copyto(back[i,d:],j,where=mask)
            prev=cur
        exact=np.flatnonzero(np.isfinite(prev))[-1]
        p=exact
        result=np.zeros(len(R),np.int64)
        for i in idxs[::-1]:
            j=back[i,p];result[i]=j;p-=inc[i,j]
        assert p==0 and allow[idxs,result].all()
        return result
    def proj(x):
        lo=-200;hi=200
        # Wide proxy ranges can put the cost root outside the Fast bracket.
        if advanced:
            for _ in range(24):
                left = (x+tc*lo).masked_fill(~allowed,-1e10).softmax(1)
                right = (x+tc*hi).masked_fill(~allowed,-1e10).softmax(1)
                if float((left*tc).sum()) <= B+1e-8 and float((right*tc).sum()) >= B-1e-8:
                    break
                lo *= 2
                hi *= 2
            else:
                raise ValueError("Could not bracket the requested byte budget")
        for _ in range(50):
            mid=(lo+hi)/2
            cur=((x+tc*mid).masked_fill(~allowed,-1e10)).softmax(1)
            if float((cur*tc).sum())>B:hi=mid
            else:lo=mid
        return (x+tc*mid).masked_fill(~allowed,-1e10)
    def hard(arr):
        return torch.nn.functional.one_hot(torch.from_numpy(arr),len(T)).double()
    picked=dp(D.mean(2))
    # Every subsequent pass uses the same largest reachable byte count.
    achieved=8*(fixed+int(cost[idxs,picked].sum()))/nt
    if not 0 <= target-achieved < .001:
        raise ValueError(f"{qt} · {target:g} bpw 예산에서 가능한 가장 가까운 값은 "
                         f"{achieved:.6f} bpw입니다. 목표를 조정하세요.")
    best=float(objective(hard(picked)))
    initial=best
    best_y=picked.copy()
    origin = "initial_dp"
    logits=proj(-D.mean(2)*3.0)
    history=[]
    # Project the relaxed gradient onto the cost tangent, then retract after Adam scaling.
    avg1=avg2=0.
    novel, novel_loss = None, float("inf")
    for i in range(steps):
        if advanced and i and search["expired"]():
            break
        temp=.075**(i/(steps-1))
        logit=logits.detach().requires_grad_(True)
        g=-torch.log(-torch.rand_like(logit).clamp_min(1.e-15).log())
        pert=(logit+g)/temp if advanced else logit+temp*g
        soft=pert.softmax(1) if advanced else (pert/max(.42,temp)).softmax(1)
        # Exact knapsack on checkpoints. Keep all candidates within the same
        # byte ceiling while using relaxed updates in between checkpoints.
        checkpoint=advanced or (i+1)%6==0 or i==steps-1
        if checkpoint:
            choice=dp(-pert)
            x=hard(choice)+soft-soft.detach()
        else:
            x=soft
        l=objective(x)
        l.backward()
        if checkpoint and l.item()<best:
            best=l.item();best_y=choice.copy()
            origin = "projected_step"
        if advanced and l.item()<novel_loss and not np.array_equal(choice,picked):
            novel, novel_loss = choice.copy(), l.item()
        p=logits.softmax(1)
        normal=p*(tc-(p*tc).sum(1,keepdim=True))
        def tangent(x):return x-normal*((x*normal).sum()/normal.square().sum().clamp_min(1e-16))
        tg=tangent(logit.grad)
        avg1=.85*avg1+.15*tg
        avg2=.97*avg2+.03*tg.square()
        logits=proj(logits-(.55-.38*i/(steps-1))*tangent(avg1/(avg2.sqrt()+1e-7)))
        if advanced:
            # Transport Adam's first moment to the new budget tangent (RCO, A.5).
            avg1 = transport(avg1, logits, tc)
        if checkpoint:
            history.append(round(l.item(),6))
        if (i+1)%30==0:
            print(f"RCO · {qt} · {i+1}/{steps} · {best:.5f}",flush=True)
    # Further exact-budget discrete improvement of the coupled reconstruction objective.
    for _ in range(8):
        if advanced and search["expired"]():
            break
        x=hard(best_y).requires_grad_(True)
        objective(x).backward()
        y=dp(x.grad)
        test=float(objective(hard(y)))
        if test>=best-1e-7:break
        best_y=y;best=test
        origin = "dp_refinement"
    def describe(choice):
        assignment={k:T[v] for k,v in zip(names,choice)}
        if qt == 'IQ2_S_M':
            check_iq2_plan(assignment)
        size=int(fixed+cost[idxs,choice].sum())
        actual=8*size/nt
        if actual != achieved or not allow[idxs,choice].all():
            raise ValueError(f'{qt} cannot meet target {target} bpw. Got {actual}.')
        counts=collections.Counter(assignment.values())
        weights={k:int(n[choice==j].sum()) for j,k in enumerate(T)}
        weighted=float((development.numpy()[idxs,choice]*n).sum()/n.sum())
        return dict(profile=qt,target=target,payload_bpw=actual,bytes=size,stored_elements=nt,
                    fixed_f32_bytes=fixed,unit_bytes=unit,quantized_matrices=len(R),
                    counts=dict(counts),elements=weights,plan=assignment,
                    validation_weighted_relative_mse=weighted,
                    objective=float(objective(hard(choice))))

    if advanced:
        return dict(initial=dict(describe(picked), origin="initial_dp"),
                    best=dict(describe(best_y), origin=origin),
                    checkpoint=(dict(describe(novel), origin="projected_step")
                                if novel is not None else None),
                    steps=len(history), objectives=history)
    data=describe(best_y)
    data.update(allocator_signature=allocator_signature(),
                objective_before=initial,objective_after=best,objectives=history,
                rco_steps=RCO_STEPS,rco='Projected Adam, exact DP, development error, cumulative residual proxy')
    # At equal storage cost, challenge the usual assignment by putting more
    # weight on large MLP errors and layers where the previous stream drift grew.
    focus=torch.tensor([1.8 if '.mlp.' in name else 1. for name in names],dtype=torch.float64)
    if drift:
        for i,r in enumerate(rows):
            focus[i]*=1.+min(1.,max(0.,drift.get(r['layer'],0.)))
    alternate=dp(risk*focus[:,None])
    if np.array_equal(alternate,best_y):
        alternate=dp(D.mean(2))
    if not np.array_equal(alternate,best_y):
        data["alternative"]=describe(alternate)
    savejson((plan_dir or work)/f'plan-{qt}.json',data)
    print(f"RCO · {qt} · {data['payload_bpw']:.6f} bpw · {data['counts']} · "
          f"objective {initial:.5f} → {best:.5f} · {1+int('alternative' in data)} plan(s)",flush=True)
    return data
