"""Per-candidate shared weights, no pixel coordinates, camera ids, scene ids or ground truth in model inputs."""
import math,sys,os,hashlib,json,csv,time,copy
from collections import Counter
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import torch as t
from torch import nn
from torch.nn import functional as F
def now():return datetime.now(timezone.utc).isoformat()
def sha(f):
    with open(f,'rb') as fh:return hashlib.file_digest(fh,'sha256').hexdigest()
def read(f):return json.loads(Path(f).read_bytes())
def write(f,v):
    with open(f,'x') as fh:json.dump(v,fh,ensure_ascii=False,indent=1,allow_nan=False)
A=[3,4,5,6,40,65,83,105,110,114]
B=[21,55,63,69,106,122]
C=[97,118]
TEST=[11,48,62,77,93,102,74,84]
SEEDS=[17,221,991]
ARMS=['preview','plain','rote','hard','review']
assert len(set(A+B+C+TEST))==26
dev='cuda'
t.backends.cuda.matmul.allow_tf32=False
t.backends.cudnn.allow_tf32=False
t.use_deterministic_algorithms(True)
def tensor(a):return t.as_tensor(a,device=dev)
def net(n):return nn.Sequential(nn.Linear(n,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,3)).to(dev)
def batchfit(m,X,Z,err,target,batches,lr):
    opt=t.optim.AdamW(m.parameters(),lr=lr,weight_decay=.008)
    sched=t.optim.lr_scheduler.CosineAnnealingLR(opt,len(batches),eta_min=lr/6.)
    batch=tensor(batches)
    for i in range(len(batches)):
        ix=batch[i]
        good=(Z[ix]>0).float()
        n=good.sum(1).clamp_min(1.)
        r=m(X[ix])
        loss=F.binary_cross_entropy_with_logits(r[:,:,0],(err[ix]<=1.).float(),reduction='none')
        loss+=.7*F.binary_cross_entropy_with_logits(r[:,:,1],(err[ix]>5.).float(),reduction='none')
        loss+=.45*(err[ix]<=4.)*F.smooth_l1_loss(r[:,:,2],target[ix],beta=.5,reduction='none')
        final=((good*loss).sum(1)/n).mean()
        opt.zero_grad(set_to_none=True)
        final.backward()
        opt.step()
        sched.step()
    assert t.isfinite(final)
    return float(final)
@t.no_grad()
def predict(ms,X,Z,names):
    # three seeds vote on probability of success, gross error and signed depth update
    r=t.stack([t.cat([m(x) for x in X.split(2048)]) for m in ms])
    h=names.index('hit')
    def decision(prob,delta):
        p,b=prob.unbind(-1)
        u=(p-.65*b).masked_fill(Z<=0,-10.)
        peak,k=u.max(1)
        id=t.arange(len(X),device=dev)
        k=t.where((Z[:,h]>0)&(peak<u[:,h]+.04),h,k)
        ok=(Z[:,h]>0)|((p[id,k]>=.36)&(b[id,k]<=.24))
        shift=delta[id,k].clamp(-1,1)*.8
        z=t.where(ok,(Z[id,k]+shift).clamp(457,758),0.)
        return z,k,p[id,k],b[id,k]
    ps=r[:,:,:,:2].sigmoid()
    delta=r[:,:,:,2]
    z,k,p,b=decision(ps.mean(0),delta.mean(0))
    seeds=[decision(a,d)[0] for a,d in zip(ps,delta)]
    return [a.cpu().numpy() for a in (z,k,p,b,t.stack(seeds,1))]
def training():
    from metric import errors
    fields=['xy','z','x','ref','single','ps','err','scene']
    data={k:[] for k in fields}
    hashes={}
    for s in A+B+C:
        path=f'bank/{s}.npz'
        truth=f'truth/{s}.npz'
        q=np.load(path)
        l=np.load(truth)
        names=q['names'].tolist();cols=q['columns'].tolist()
        assert names[4]=='hit' and np.array_equal(q['xy'],l['xy'])
        values=[q['xy'],q['z'],q['x'],l['zref'],l['single_max'],l['ps_max'],errors(l,q['z']),np.full(len(q['xy']),s)]
        for a,b in zip(fields,values):data[a].append(b[l['valid']])
        hashes.update({f:sha(f) for f in (path,truth)})
    xy,z,x,ref,single,ps,err,sid=[np.concatenate(data[k]) for k in fields]
    def remeasure(z):
        e=[]
        for s in A+B+C:
            l=np.load(f'truth/{s}.npz')
            pred=np.zeros((len(l['valid']),z.shape[1]))
            pred[l['valid']]=z[sid==s]
            e.append(errors(l,pred)[l['valid']])
        return np.concatenate(e)
    aa,bb,cc=[np.isin(sid,q) for q in (A,B,C)]
    zeros=(single==0)|(ps==0)
    stage1=np.flatnonzero(aa)
    normal=np.flatnonzero(aa|bb)
    print(now(),'split',[(int(q.sum()),int((zeros&q).sum())) for q in [aa,bb,cc]],flush=True)
    X=tensor(x);Z=tensor(z)
    xs=X[tensor(aa)&(Z>0).any(1)]
    mu=xs.flatten(0,1).mean(0)
    sd=xs.flatten(0,1).std(0).clamp_min(.12)
    X=((X-mu)/sd).clamp(-6.,6.)
    E=tensor(err.astype('f'));tar=tensor((ref[:,None]-z).clip(-3,3).astype('f'))
    def draw(rng,pool,steps,size):
        hs=pool[zeros[pool]]
        return np.concatenate([rng.choice(pool,(steps,size*3//4)),rng.choice(hs,(steps,size//4))],1)
    models={a:[] for a in ARMS}
    for seed in SEEDS:
        t.manual_seed(seed)
        m=net(len(cols))
        rng=np.random.default_rng(seed)
        loss=batchfit(m,X,Z,E,tar,draw(rng,stage1,550,256),.0025)
        models['preview'].append(m)
        print(now(),'preview',seed,loss,flush=True)
    zp,kp,pp,bp,_=predict(models['preview'],X,Z,names)
    ep=remeasure(zp[:,None])[:,0]
    mistakes=(ep>1)
    roots=aa&mistakes
    mine=bb&mistakes
    # Error signatures use only development labels and observed geometric evidence.
    defs=['tex','clip','votes','modes','normal','brightness','contrast']
    desc=x[:,names.index('photo'),[cols.index(k) for k in defs]]
    data_stats=desc[aa]
    d=(desc-data_stats.mean(0))/np.maximum(data_stats.std(0),.1)
    def tag(i):
        band=('both' if ps[i]==single[i]==0 else 'single' if single[i]==0 else 'seven' if ps[i]==0 else 'positive')
        if zp[i]==0:why='abstain'
        elif err[i].min()>5:why='no_near_layer'
        elif ep[i]<=5:why='local_bias'
        elif desc[i,1]>=2:why='clipping'
        elif desc[i,0]<4:why='weak_texture'
        elif x[i,kp[i],cols.index('mocc')]>x[i,kp[i],cols.index('mdirect')]:why='occlusion'
        elif x[i,kp[i],cols.index('mfree')]>x[i,kp[i],cols.index('mdirect')]:why='free_conflict'
        else:why='competing_layer'
        return band+'/'+why
    kinds=np.array([tag(i) if mistakes[i] and not cc[i] else '-' for i in range(len(z))])
    # One-to-one matching. Generate fresh tasks in other real scans, no pixel duplication.
    pairs=[]
    rng=np.random.default_rng(662)
    for tagname in sorted(set(kinds[roots])):
        old=np.flatnonzero(roots&(kinds==tagname))
        new=np.flatnonzero(mine&(kinds==tagname))
        rng.shuffle(new)
        for j in new:
            if not len(old):break
            dist=np.linalg.norm(d[old]-d[j],axis=1)
            loc=dist.argmin()
            pairs.append([int(old[loc]),int(j),float(dist[loc])])
            old=np.delete(old,loc)
    r1,r2=np.array(pairs)[:,:2].astype(int).T
    assert len(set(r1))==len(set(r2))==len(r1) and (sid[r1]!=sid[r2]).all()
    assert np.array_equal(kinds[r1],kinds[r2]) and np.array_equal(zeros[r1],zeros[r2])
    print(now(),'paired',len(r1),int(zeros[r1].sum()),Counter(kinds[r1].tolist()),flush=True)
    def row(i):
        return [int(sid[i]),*xy[i],kinds[i],int(single[i]),int(ps[i]),ref[i],z[i,4] or '',err[i,4] if z[i,4]>0 else '',zp[i] or '',ep[i] if zp[i]>0 else '',names[kp[i]] if zp[i]>0 else '',err[i].min(),*desc[i]]
    head=['scan','x','y','signature','single_max','seven_max','reference_mm','hit_mm','hit_error','preview_mm','preview_error','candidate','best_candidate_error']+defs
    with open('mistakes.csv','x',newline='',encoding='utf-8-sig') as out:
        w=csv.writer(out);w.writerow(['set','pair']+head)
        pairid={i:k for k,(a,b,_) in enumerate(pairs,1) for i in (a,b)}
        for i in np.flatnonzero(roots|mine):w.writerow(['A' if aa[i] else 'B',pairid.get(i,''),*row(i)])
    with open('variants.csv','x',newline='',encoding='utf-8-sig') as out:
        w=csv.writer(out);w.writerow(['pair','distance']+['root_'+k for k in head]+['variant_'+k for k in head])
        for k,(i,j,dist) in enumerate(pairs,1):w.writerow([k,dist,*row(i),*row(j)])
    # All continuations see exactly the same first half of each batch.
    # The second half of rote/review is aligned pair by pair, including zero status.
    for a,pool in [('plain',normal),('rote',r1),('hard',np.flatnonzero(mine)),('review',r2)]:
        for seed,initial in zip(SEEDS,models['preview']):
            m=copy.deepcopy(initial)
            rng=np.random.default_rng(seed+194)
            batches=np.concatenate([draw(rng,normal,350,128),draw(rng,pool,350,128)],1)
            loss=batchfit(m,X,Z,E,tar,batches,.0011)
            models[a].append(m)
            print(now(),a,seed,loss,flush=True)
    pred=np.stack([predict(models[a],X,Z,names)[0] for a in ARMS],1)
    zn=np.column_stack([z[:,4],pred])
    en=remeasure(zn)
    checks={}
    def cases(mask):
        return dict(n=int(mask.sum()),single=int((mask&(single==0)).sum()),seven=int((mask&(ps==0)).sum()),both=int((mask&(single==0)&(ps==0)).sum()))
    for name,mask in [('A',aa),('B',bb),('C',cc),('parents',np.isin(np.arange(len(z)),r1)),('variants',np.isin(np.arange(len(z)),r2))]:
        checks[name]=dict(cases=cases(mask))
        for tag,g in [('all',mask),('single',mask&(single==0)),('seven',mask&(ps==0)),('both',mask&(ps==0)&(single==0))]:
            checks[name][tag]={method:[int((e<=1).sum()),int(((e>5)&(zz>0)).sum()),int((zz<=0).sum())] for method,e,zz in zip(['hit']+ARMS,en[g].T,zn[g].T)}
        print(name,checks[name],flush=True)
    states={a:[m.cpu().state_dict() for m in models[a]] for a in ARMS}
    with open('model.pt','xb') as fd:t.save(dict(states=states,mean=mu.cpu(),sd=sd.cpu(),names=names,columns=cols),fd)
    write('learning.json',dict(end=now(),device=t.cuda.get_device_name(0),peak=t.cuda.max_memory_allocated(),version=str(t.__version__),
        splits=dict(A=A,B=B,C=C,test=TEST),seeds=SEEDS,checks=checks,wrongA=cases(roots),wrongB=cases(mine),
        pairs=Counter(kinds[r1].tolist()),inputs=hashes,files={f:sha(f) for f in ['learn.py','model.pt','variants.csv','mistakes.csv','bank.py','truth.py','metric.py']}))
def test():
    def block(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            name=os.fsdecode(args[0]).lower()
            if any(st in name for st in ('truth/','mistakes','variants','refs.json','score','audit','.mat','.ply','evaluation_only','/real/')):raise PermissionError(name)
    sys.addaudithook(block)
    frozen=read('frozen.json')
    assert all(sha(f)==h for f,h in frozen['files'].items())
    ck=t.load('model.pt',map_location=dev,weights_only=True)
    models={}
    for a in ARMS:
        models[a]=[]
        for w in ck['states'][a]:
            m=net(len(ck['columns']));m.load_state_dict(w);models[a].append(m.eval())
    outputs={}
    for s in TEST:
        f=f'bank/{s}.npz'
        outputs[f]=sha(f)
        q=np.load(f)
        assert ck['names']==q['names'].tolist() and ck['columns']==q['columns'].tolist()
        assert np.array_equal(q['xy'],read(f'grid/{s}.json'))
        X=((tensor(q['x'])-ck['mean'])/ck['sd']).clamp(-6.,6.)
        Z=tensor(q['z'])
        results=[predict(models[a],X,Z,ck['names']) for a in ARMS]
        final,choice,prob,bad,seeds=[np.stack(v,axis=1) for v in zip(*results)]
        name=f'pred/{s}.npz'
        with open(name,'xb') as fd:np.savez_compressed(fd,xy=q['xy'],z=np.column_stack([q['z'],final]),names=ck['names']+ARMS,choice=choice,prob=prob,bad=bad,seeds=seeds)
        outputs[name]=sha(name)
        print(now(),'predicted',s,len(X),flush=True)
    assert all(sha(f)==h for f,h in frozen['files'].items())
    write('sealed.json',dict(time=now(),device=t.cuda.get_device_name(0),frozen=sha('frozen.json'),outputs=outputs))
if __name__=='__main__':
    print(now(),t.cuda.get_device_name(0),t.__version__,sys.argv[1])
    if sys.argv[1]=='train':training()
    if sys.argv[1]=='exam':test()
