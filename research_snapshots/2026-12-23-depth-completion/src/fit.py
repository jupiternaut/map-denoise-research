from solver import *
from metric import errors
import csv
from collections import Counter,defaultdict
def bundle(scans):
    data_all=defaultdict(list)
    for s in scans:
        d=data(s,O); l=np.load(O/f'truth/{s}.npz'); valid=l['valid']
        assert np.array_equal(d['xy'],l['xy'])
        for k,r in dict(x=d['x'],z=d['z'],xy=d['xy'],scene=np.full(len(valid),s),sm=l['single_max'],pm=l['ps_max'],
                        ref=l['zref'],e=errors(l,d['z'])).items():data_all[k].append(r[valid])
    return dict(names=d['names'],cols=d['cols'],**{k:np.concatenate(r) for k,r in data_all.items()})
def makepairs(d,stage):
    tags0=tags(d)
    no=d['e'].min(1)>1
    tags0['none_correct']=no
    tags0['none_near']=d['e'].min(1)>5
    tags0['single_zero']=d['sm']==0
    tags0['seven_zero']=d['pm']==0
    wrong=d['e'][:,4]>1
    # Match exact exposure state, old emptiness, texture, true availability and seven-light zero status.
    # Occlusion and free-space conflict are retained as independent flags for auditing.
    cols=['over','under','white','black','weak','empty','none_correct','seven_zero']
    signature=np.stack([tags0[k] for k in cols],1).astype(int)@(2**np.arange(len(cols)))
    used={}
    rng=np.random.default_rng(890)
    pairs=[]
    for sig in sorted(set(signature[wrong])):
        ids=np.flatnonzero(wrong&(signature==sig))
        pool=[rng.permutation(ids[d['scene'][ids]==s]).tolist() for s in np.unique(d['scene'][ids])]
        while True:
            pool.sort(key=len,reverse=True)
            if len(pool)<2 or not len(pool[1]):break
            i=pool[0].pop();j=pool[1].pop()
            pairs.append([i,j]);used[i]=used[j]=len(pairs)
    pairs=np.array(pairs)
    assert np.unique(pairs).size==pairs.size
    for a,b in pairs:
        assert d['scene'][a]!=d['scene'][b] and signature[a]==signature[b]
    head=['scan','x','y','reference_mm','hit_mm','hit_error']+list(tags0)
    def line(i):
        return [d['scene'][i],*d['xy'][i],d['ref'][i],d['z'][i,4] or '',d['e'][i,4] if d['z'][i,4]>0 else '']+[int(v[i]) for v in tags0.values()]
    with open(stage+'_book.csv','x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['pair','signature']+head)
        for i in np.flatnonzero(wrong):w.writerow([used.get(i,''),int(signature[i])]+line(i))
    with open(stage+'_pairs.csv','x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['pair','signature']+[p+'_'+k for p in ('a','b') for k in head])
        for k,(i,j) in enumerate(pairs,1):w.writerow([k,int(signature[i])]+line(i)+line(j))
    t0=tags0
    summ={}
    for k,m in dict(all=wrong,seven=t0['seven_zero'],empty7=t0['seven_zero']&t0['empty'],over7=t0['seven_zero']&t0['empty']&t0['over'],under7=t0['seven_zero']&t0['empty']&t0['under']).items():
        summ[k]=dict(wrong=int((m&wrong).sum()),pairs=int(m[pairs[:,0]].sum()),unpaired=int((m&wrong).sum()-m[pairs].sum()))
    print(now(),stage,summ,flush=True)
    return pairs,summ
def train(d,pairs):
    x=T(d['x']);z=T(d['z']);mask=z>0
    mu=x[mask].mean(0);sd=x[mask].std(0).clamp_min(.12)
    X=((x-mu)/sd).clamp(-6,6)
    e=T(d['e'].astype('f'))
    cat=t.where(e<=1,0,t.where(e>5,2,1)).long()
    anyok=(e.min(1).values<=1).float()
    target=T((d['ref'][:,None]-d['z']).clip(-3,3).astype('f'))
    rare=np.flatnonzero((d['pm']==0)|(d['sm']==0))
    rarepairs=np.flatnonzero(d['pm'][pairs[:,0]]==0)
    blankpairs=np.flatnonzero(d['z'][pairs[:,0],4]==0)
    if not len(blankpairs):blankpairs=rarepairs
    result={};steps=800
    for arm in ARMS:
        n=119 if arm=='regular' else X.shape[-1]
        weights=[]
        for seed in SEEDS:
            rng=np.random.default_rng(seed)
            t.manual_seed(seed)
            model=SetModel(n).cuda()
            opt=t.optim.AdamW(model.parameters(),lr=.0027,weight_decay=.01)
            sched=t.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00027)
            examples=np.column_stack([rng.integers(0,len(x),(steps,192)),rng.choice(rare,(steps,64))])
            if arm=='match':
                # 192 common examples. Replace 48 ordinary and 16 rare draws by 32 matched pairs.
                indices=np.column_stack([rng.integers(0,len(pairs),(steps,24)),rng.choice(rarepairs,(steps,4)),rng.choice(blankpairs,(steps,4))])
                examples=np.column_stack([examples[:,:144],examples[:,192:240],pairs[indices].reshape(steps,64)])
            ids=T(examples)
            for k in range(steps):
                ix=ids[k];valid=mask[ix]
                r,cov=model(X[ix,:,:n],valid)
                ce=F.cross_entropy(r[:,:,:3].transpose(1,2),cat[ix],reduction='none')
                offset=F.smooth_l1_loss(r[:,:,3],target[ix],reduction='none',beta=.5)
                loss=(((ce+.5*(e[ix]<=4)*offset)*valid).sum(1)/valid.sum(1).clamp_min(1)).mean()
                loss=loss+.22*F.binary_cross_entropy_with_logits(cov,anyok[ix])
                opt.zero_grad(set_to_none=True);loss.backward()
                t.nn.utils.clip_grad_norm_(model.parameters(),4.)
                opt.step();sched.step()
            assert t.isfinite(loss)
            print(now(),arm,seed,round(float(loss),5),flush=True)
            weights.append(model.cpu().state_dict())
        result[arm]=dict(mu=mu[:n].cpu(),sd=sd[:n].cpu(),states=weights)
    return result
def run(stage):
    training,cal=STAGES[stage]
    assert set(training).isdisjoint(cal)
    if stage=='bridge':assert not set(training+cal)&set(REPLAY)
    d=bundle(training)
    pairs,summ=makepairs(d,stage)
    state=train(d,pairs)
    dc=bundle(cal)
    for a in ARMS:
        state[a]['mu']=state[a]['mu'].cuda();state[a]['sd']=state[a]['sd'].cuda()
        pred=proposal(dc,state[a])
        e=[]
        for s in cal:
            l=np.load(O/f'truth/{s}.npz');valid=l['valid']
            z=np.zeros((len(valid),1));z[valid,0]=pred['raw'][dc['scene']==s]
            e.append(errors(l,z)[valid,0])
        state[a]['cal']=calibrate(dc,pred,np.concatenate(e))
        state[a]['mu']=state[a]['mu'].cpu();state[a]['sd']=state[a]['sd'].cpu()
    with open(stage+'.pt','xb') as fd:t.save(state,fd)
    write(stage+'.json',dict(stage=stage,trained=training,calibration=cal,rows=len(d['x']),calrows=len(dc['x']),pairing=summ,
       seeds=SEEDS,steps=800,model=sha(stage+'.pt'),cal={k:v['cal'] for k,v in state.items()},device=t.cuda.get_device_name(0),
       peak=t.cuda.max_memory_allocated(),time=now(),inputs={str(f):sha(f) for s in training+cal for f in [O/f'bank/{s}.npz',O/f'truth/{s}.npz',Path(f'optics/{s}.npz')]},
       source={p:sha(p) for p in ['solver.py','fit.py','optics.py','metric.py','learn.py','model.pt']}))
    print('done',stage,now(),flush=True)
if __name__=='__main__':
    print(now(),t.cuda.get_device_name(0),t.__version__)
    for stage in sys.argv[1:]:run(stage)
