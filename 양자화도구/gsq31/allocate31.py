"""Calibrated mixed-precision GSQ-RCO assignment for Gemma 4 31B.
Optimize a nonlinear projection reconstruction proxy under a hard GGUF byte budget.
"""
from dense31 import *
from heretic.quant_budget import check_iq2_plan, iq2_floors, WIDE_ORDER, wide_grid, check_wide_plan
from heretic.quantization import allocator_signature
from heretic import quant_gemma as gemma
from heretic.quant_rco import retract, sample, update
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
    if not wide_grid(qt, R) or not gemma.enabled(qt, target):
        return _solve(qt, target, drift=drift, plan_dir=plan_dir, search=search)
    if search is not None:
        return _solve(qt, target, search=search, head=search["embedding_type"],
                      protected=search["projection_floors"])
    candidates = []
    for head in gemma.HEADS:
        print(f"RCO · {qt} · Fast · tied embedding {head}", flush=True)
        protected = candidates[0]["projection_floors"] if candidates else None
        candidates.append(_solve(qt, target, drift=drift, head=head, protected=protected))
    first, second = candidates
    if first["bytes"] != second["bytes"]:
        raise ValueError("Embedding candidates have different payloads")
    first["alternative"] = second
    savejson((plan_dir or work)/f'plan-{qt}.json', first)
    return first


def _solve(qt, target, *, drift=None, plan_dir=None, search=None, head=None, protected=None):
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
    wide = wide_grid(qt, rows)
    if wide:
        T = list(WIDE_ORDER)
    torch.manual_seed(SEED + (search['round_no'] if advanced else 0))
    sizes=np.array([gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[k]] for k in T])
    cost=(n[:,None]//sizes[:,0])*sizes[:,1]
    if head:
        if head not in gemma.HEADS or not wide:
            raise ValueError("Invalid Fast embedding policy")
        head_bytes = {}
        for fmt in gemma.HEADS:
            block, size = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[fmt]]
            head_bytes[fmt] = int(n[-1] // block * size)
        if protected is None:
            from heretic.quant_guard import precision_floors
            # Rank the same O/Down upgrades as the previous Q8_0 reference.
            mask = np.ones_like(cost, dtype=bool)
            mask[-1, :-1] = False
            if qt == "IQ2_S_M":
                for key, fmt in iq2_floors(wide=True).items():
                    mask[names.index(key), :T.index(fmt)] = False
            limit = int(target*nt/8) - fixed
            dynamic = precision_floors(rows, T, cost, mask, limit)
            protected = gemma.protect(qt, names, cost, head_bytes.values(), dynamic, limit)
            if gemma.adaptive():
                from heretic.quant_groups import partition
                edited = set()
                if "cfg" in globals():
                    _, context = partition(rows, cfg, globals().get("pair_info"))
                    edited.update(context["edited"])
                ranked = gemma.rebalance(qt, rows, cost, protected, edited)
                protected = gemma.protect(qt, names, cost, head_bytes.values(), ranked, limit)
        # The fixed head has one legal slot and its own GGML byte cost.
        # Do not use a decoder format's proxy as a Q3_K embedding estimate.
        cost[-1, :] = head_bytes[head]
    unit=int(np.gcd.reduce((cost-cost[:,:1]).flatten()))
    inc=(cost-cost[:,:1])//unit
    idxs=np.arange(len(R))
    tc=torch.tensor(cost,dtype=torch.float64)/1.e7
    batches=torch.tensor([[s['train_batches'][all_types.index(q)] for q in T] for s in rows],dtype=torch.float64)
    avg=torch.tensor([[s['types'][q]['nmse'] for q in T] for s in rows],dtype=torch.float64)
    scale=torch.tensor([(s['n']/44040192)**0.70 * (0.55+0.45*min(1.5,s['influence'])) for s in rows],dtype=torch.float64)
    scale[-1]*=2
    if head:
        scale[-1] = 0
    # Balance the layer residual impact and observed reconstruction errors across input groups.
    D=(.70*batches+.30*avg.clamp(max=.5)[:,:,None])*scale[:,None,None]*100
    development=torch.tensor([[s['types'][q]['validation'] for q in T] for s in rows],dtype=torch.float64)
    if not torch.isfinite(development).all() or not torch.isfinite(D).all():
        raise ValueError("Nonfinite sensitivity estimate")
    # The final answer set is never used by this optimizer.
    generalization=(development-batches.mean(2)).clamp_min(0)
    risk=(development+.30*generalization)*scale[:,None]*100
    D=.55*D+.45*risk[:,:,None]
    if head:
        development[-1] = 0
        if drift:
            D *= torch.tensor([1.+min(1.,max(0.,drift.get(r["layer"],0.))) for r in rows],
                              dtype=D.dtype)[:,None,None]
    if advanced:
        D = D * torch.tensor(search["weights"], dtype=D.dtype)[:, None, None]
    which=torch.tensor([s['layer'] for s in rows])
    groups = search.get("groups") if advanced else None
    # Independent error streams prevent a large MLP residual from steering
    # an attention update. Actual model KL couples them in the later stage.
    if groups:
        labels = [groups[k] for k in names]
        tags = list(dict.fromkeys(labels))
        ids = np.array([tags.index(label) for label in labels])
        which = which + 61*torch.from_numpy(ids)
    else:
        tags, ids = ["all"], np.zeros(len(names),dtype=np.int64)

    def losses_by_group(decision):
        group=(D*decision.unsqueeze(2)).sum(1)
        per_layer=group.new_zeros((61*len(tags),group.shape[-1])).index_add(0,which,group)
        per_layer=per_layer.view(len(tags),61,-1)
        total=per_layer.sum(dim=1)
        cumulative=per_layer[:,:60].cumsum(1)
        return (total.mean(1)+.065*total.std(dim=1,unbiased=False)
                +.018*per_layer.square().sum(1).mean(1)+.045*cumulative.mean((1,2)))

    def objective(decision):
        return losses_by_group(decision).sum()
    # Include fixed metadata tensors and the tied embedding in the payload.
    low=cost[:,0].sum()+fixed
    cap=int((target*nt/8-low)//unit)
    B=(low+cap*unit-fixed)/1.e7
    allow=np.ones_like(inc,dtype=bool)
    allow[-1,:] = [q == 'Q8_0' if wide else q in ('Q5_0','Q8_0','Q6_K') for q in T]
    if qt == 'IQ2_S_M':
        floors = iq2_floors(wide=wide)
        if not floors.keys() <= set(names):
            raise ValueError("Missing Gemma 4 projection in the IQ2_S_M sensitivity table.")
        for i, name in enumerate(names):
            if name in floors:
                allow[i, :T.index(floors[name])] = False
        print(f"RCO · {qt} · {target:g} bpw · 52–59층 최소 정밀도 보호 "
              f"({len(floors)}개 행렬)", flush=True)
    if head:
        floors = protected
        from heretic import quant_depth
        depth_grid = quant_depth.depth_grid(qt, floors)
        if not depth_grid:
            allow[:-1, :T.index(gemma.MINIMUM[qt])] = False
        for i, name in enumerate(names):
            if name in floors:
                allow[i, :T.index(floors[name])] = False
    elif wide or (advanced and "projection_floors" in search):
        floors = search.get("projection_floors") if advanced else None
        if floors is None:
            from heretic.quant_guard import precision_floors
            floors = precision_floors(rows, T, cost, allow, int(target*nt/8)-fixed)
            if advanced:
                search["projection_floors"] = floors
        for i, name in enumerate(names):
            if name in floors:
                allow[i, :T.index(floors[name])] = False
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
    def hard(arr):
        return torch.nn.functional.one_hot(torch.from_numpy(arr),len(T)).double()
    depth_target = search.get("depth_target") if advanced else None
    if depth_target is not None:
        if not head or not depth_grid or steps or groups:
            raise ValueError("Invalid depth proposal")
        picked = dp(quant_depth.costs(rows, depth_target, cost, D))
    else:
        picked=dp(D.mean(2))
    if head and advanced and not search["round_no"]:
        seed = search["seed_plan"]
        if seed[names[-1]] != head:
            raise ValueError("The winning Fast embedding changed")
        choice = np.array([T.index(seed[k]) for k in names[:-1]] + [len(T)-1])
        if (not allow[idxs,choice].all()
                or cost[idxs,choice].sum() != cost[idxs,picked].sum()):
            raise ValueError("Invalid winning Fast layout")
        picked = choice
    # Every subsequent pass uses the same largest reachable byte count.
    achieved=8*(fixed+int(cost[idxs,picked].sum()))/nt
    if not 0 <= target-achieved < .001:
        raise ValueError(f"{qt} · {target:g} bpw 예산에서 가능한 가장 가까운 값은 "
                         f"{achieved:.6f} bpw입니다. 목표를 조정하세요.")
    best_values = losses_by_group(hard(picked)).numpy()
    initial = best = float(best_values.sum())
    best_y=picked.copy()
    origin = initial_origin = "fast_winner" if head and advanced and not search["round_no"] else "initial_dp"

    def improve(choice, values, stage, tolerance=0.):
        nonlocal best, origin
        better = values < best_values - tolerance
        if not better.any():
            return False
        rows = better[ids]
        best_y[rows] = choice[rows]
        best_values[better] = values[better]
        best, origin = float(best_values.sum()), stage
        return True

    B = float(cost[idxs,picked].sum()) / 1.e7
    grouped = None
    if groups:
        from heretic.quant_groups import GroupDP
        # The global sensitivity DP is a feasible allocation of every byte,
        # including the tied embedding. Freeze its subtotals for this round.
        grouped = GroupDP(labels, cost, seed=picked, allowed=allow)
        dp = grouped
        logits = grouped.retract(-D.mean(2)*3.)
        print("RCO · group MiB · " + " · ".join(
            f"{k} {v/2**20:.2f}" for k,v in grouped.targets.items()), flush=True)
    else:
        logits = retract(-D.mean(2)*3., tc, B, allowed)
    moments = (torch.zeros_like(logits), torch.zeros_like(logits))
    history = []
    novel, novel_loss = None, float("inf")
    samples = search.get("samples", 2) if advanced else 1
    draw_limit = search.get("draw_limit") if advanced and grouped else None
    draws_by_step, variation = [], 0.
    if draw_limit:
        from heretic.quant_sampling import disagreement, grouped_samples, proxy_count
    rng = torch.Generator().manual_seed(SEED + (search["round_no"] if advanced else 0))
    for i in range(steps):
        if advanced and i and search["expired"]():
            break
        phase = i / max(1, steps-1)
        leaf = logits.detach().requires_grad_(True)
        losses = []
        if draw_limit:
            samples = proxy_count(grouped, draw_limit, samples, variation)
            choices, decisions = grouped_samples(leaf, .01**phase, grouped, rng, samples)
            variation = disagreement(choices)
            draws_by_step.append(samples)
            pairs = zip(choices, decisions.unbind(), strict=True)
            gradients = []
        else:
            pairs = (sample(leaf, .01**phase, dp, rng) for _ in range(samples))
        for choice, x in pairs:
            components = losses_by_group(x)
            loss = components.sum()
            if draw_limit:
                gradients.append(loss)
            else:
                (loss/samples).backward()
            score = float(loss.detach())
            losses.append(score)
            improve(choice, components.detach().numpy(), "projected_step")
            if advanced and score < novel_loss and not np.array_equal(choice,picked):
                novel, novel_loss = choice.copy(), score
        if draw_limit:
            torch.stack(gradients).mean().backward()
            if i == 0 or draws_by_step[-2] != samples:
                print(f"RCO · {qt} · {i+1}/{steps} · Gumbel {samples}/{draw_limit} · "
                      f"DP disagreement {variation:.1%}", flush=True)
        if grouped:
            logits, moments = grouped.update(logits, leaf.grad, moments, i+1, .55-.38*phase)
        else:
            logits, moments = update(logits, leaf.grad, moments, tc, B, allowed, i+1, .55-.38*phase)
        history.append(round(sum(losses)/samples, 6))
        if (i+1)%30==0:
            print(f"RCO · {qt} · {i+1}/{steps} · {best:.5f}",flush=True)
    final = dp(-logits.log_softmax(1))
    improved = improve(final, losses_by_group(hard(final)).numpy(), "final_log_prob_dp")
    if not improved and not np.array_equal(final,picked):
        novel = final
    # Refine each incumbent with its own exact-budget DP.
    for _ in range(0 if depth_target is not None else 8):
        if advanced and search["expired"]():
            break
        x=hard(best_y).requires_grad_(True)
        objective(x).backward()
        y=dp(x.grad)
        if not improve(y, losses_by_group(hard(y)).numpy(), "dp_refinement", 1e-7):
            break
    def describe(choice):
        assignment={k:T[v] for k,v in zip(names,choice)}
        if head:
            assignment[names[-1]] = head
            gemma.validate(qt, assignment, head=head, floors=floors)
        elif wide:
            check_wide_plan(assignment)
        if qt == 'IQ2_S_M':
            check_iq2_plan(assignment, wide=wide)
        size=int(fixed+cost[idxs,choice].sum())
        actual=8*size/nt
        if actual != achieved or not allow[idxs,choice].all():
            raise ValueError(f'{qt} cannot meet target {target} bpw. Got {actual}.')
        counts=collections.Counter(assignment.values())
        weights={k:int(n[choice==j].sum()) for j,k in enumerate(T)}
        weighted=float((development.numpy()[idxs,choice]*n).sum()/n.sum())
        details = dict(group_budgets=grouped.report(labels,n,choice)) if grouped else {}
        if wide:
            details.update(iq_formats=T, projection_floors=floors)
        if head:
            weights[T[-1]] -= int(n[-1])
            weights[head] = weights.get(head, 0) + int(n[-1])
            weighted = float((development.numpy()[idxs,choice]*n).sum()/n[:-1].sum())
            details.update(embedding_policy=gemma.policy(), embedding_type=head,
                           iq_formats=list(T if depth_grid else gemma.grid(qt)), proxy_scope="decoder",
                           matrix_bytes=dict(zip(names, cost[idxs,choice].tolist())))
        return dict(profile=qt,target=target,payload_bpw=actual,bytes=size,stored_elements=nt,
                    fixed_f32_bytes=fixed,unit_bytes=unit,quantized_matrices=len(R),
                    counts=dict(counts),elements=weights,plan=assignment,
                    validation_weighted_relative_mse=weighted,
                    objective=float(objective(hard(choice))), **details)

    if advanced:
        # Never import the single-budget development layout into a grouped round.
        extra = {}
        if grouped and not search["round_no"]:
            extra["development"] = describe(dp(risk))
        if draw_limit:
            extra.update(draws_by_step=draws_by_step, draw_limit=draw_limit)
        return dict(initial=dict(describe(picked), origin=initial_origin),
                    best=dict(describe(best_y), origin=origin),
                    checkpoint=(dict(describe(novel), origin="projected_step")
                                if novel is not None else None),
                    steps=len(history), objectives=history, samples=samples,
                    dp_draws=sum(draws_by_step) if draw_limit else samples*len(history),
                    final=describe(final), **extra)
    data=describe(best_y)
    data.update(allocator_signature=allocator_signature(),
                objective_before=initial,objective_after=best,objectives=history,
                rco_steps=RCO_STEPS,rco='Projected Adam, exact DP, development error, cumulative residual proxy')
    if head:
        print(f"RCO · {qt} · {head} · {data['payload_bpw']:.6f} bpw · {data['counts']}", flush=True)
        return data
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
