"""Input-only inference. Development labels are used by fit.py and grade.py exclusively."""
from pathlib import Path
import torch as t
from torch import nn
from torch.nn import functional as F
import numpy as np,json,os,sys,hashlib
from datetime import datetime,timezone
import learn
O=Path(os.environ['O'])
OLD=learn.A+learn.B
REPLAY=learn.TEST
SEEDS=learn.SEEDS
STAGES={'bridge':(OLD,learn.C),'main':(OLD+[48,93,102],learn.C+[11,62,77,74,84])}
ARMS=['regular','info','match']
def now():return datetime.now(timezone.utc).isoformat()
def sha(f):
    with open(f,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def read(f):return json.loads(Path(f).read_bytes())
def write(f,v):
    with open(f,'x') as h:json.dump(v,h,indent=1,ensure_ascii=False,allow_nan=False)
def T(a):return t.as_tensor(a,device='cuda')
def data(s,root):
    a=np.load(root/f'bank/{s}.npz')
    o=np.load(f'optics/{s}.npz')
    assert np.array_equal(a['xy'],o['xy'])
    names=a['names'].tolist(); cols=a['columns'].tolist()+o['columns'].tolist()
    assert names[4]=='hit' and len(names)==19 and len(cols)==138
    return dict(z=a['z'],x=np.concatenate([a['x'],o['extra']],2),names=names,cols=cols,xy=a['xy'],s=s)
def tags(d):
    z=d['z'];x=d['x'];col=d['cols']
    q=lambda a:x[:,9,col.index(a)]
    over=q('over');under=q('under')
    empty=z[:,4]==0
    idx=np.arange(len(z))
    k=np.where(empty,9,4)
    occl=x[idx,k,col.index('mocc')]>=3
    conflict=x[idx,k,col.index('mfree')]>=3
    return dict(empty=empty,over=over>=2,under=under>=2,white=over>=6,black=under>=6,weak=q('tex')<4,
        occlusion=occl,free=conflict,low_signal=(x[:,:,col.index('logI')].max(1)<.095))
class SetModel(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.local=nn.Sequential(nn.Linear(n,96),nn.SiLU(),nn.Linear(96,48),nn.SiLU())
        self.pool=nn.Sequential(nn.Linear(96,24),nn.SiLU())
        self.cover=nn.Linear(24,1)
        self.head=nn.Sequential(nn.Linear(72,48),nn.SiLU(),nn.Linear(48,4))
    def forward(self,x,m):
        h=self.local(x)
        mu=(h*m[:,:,None]).sum(1)/m.sum(1,keepdim=True).clamp_min(1)
        top=h.masked_fill(~m[:,:,None],-1.e3).amax(1)
        g=self.pool(t.cat([mu,top],1))
        c=self.cover(g)[:,0]
        r=self.head(t.cat([h,g[:,None].expand(-1,x.shape[1],-1)],2))
        return r,c
@t.no_grad()
def legacy(d,ck,method):
    Z=T(d['z']);X=T(d['x'][:,:,:119])
    assert d['names']==ck['names'] and d['cols'][:119]==ck['columns']
    X=((X-ck['mean'])/ck['sd']).clamp(-6.,6.)
    models=[]
    for w in ck['states'][method]:
        m=learn.net(119);m.load_state_dict(w);models.append(m.eval())
    z,k,p,b,_=learn.predict(models,X,Z,d['names'])
    r=t.stack([t.cat([m(x) for x in X.split(2048)]) for m in models])
    row=t.arange(len(z),device='cuda')
    delta=r[:,:,:,2].mean(0)[row,T(k)].clamp(-1,1)*.8
    raw=(Z[row,T(k)]+delta).clamp(457,758).cpu().numpy()
    assert np.allclose(z[z>0],raw[z>0],rtol=0,atol=1.e-7)
    return dict(z=z,raw=raw,k=k,p=p,b=b,rank=p-.65*b)
@t.no_grad()
def proposal(d,ck):
    n=len(ck['mu'])
    x=((T(d['x'][:,:,:n])-ck['mu'])/ck['sd']).clamp(-6,6)
    z=T(d['z'])
    mask=z>0; ii=t.arange(len(z),device='cuda')
    out=[];coverage=[]
    for weights in ck['states']:
        m=SetModel(n).cuda();m.load_state_dict(weights);m.eval()
        rr,cc=zip(*(m(u,v) for u,v in zip(x.split(2048),mask.split(2048))))
        out.append(t.cat(rr));coverage.append(t.cat(cc).sigmoid())
    cover=t.stack(coverage).mean(0)
    r=t.stack(out)
    prob=r[:,:,:,:3].softmax(-1)
    p,mid,b=prob.mean(0).unbind(-1)
    util=(p-.65*b).masked_fill(~mask,-10)
    top,k=util.max(1)
    k=t.where(mask[:,4]&(top<util[:,4]+.04),4,k)
    probgood=p[ii,k]
    probbig=b[ii,k]
    delta=.8*r[:,:,:,3].mean(0)[ii,k].clamp(-1,1)
    raw=(z[ii,k]+delta).clamp(457,758)
    accept=mask[:,4]|((probgood>=.36)&(probbig<=.24))
    chosen=t.where(accept,raw,0.)
    gap=util[ii,k]-util.masked_fill((z-z[ii,k,None]).abs()<=3,-1.).amax(1)
    uncert=prob[:,ii,k,0].std(0)
    return {a:v.cpu().numpy() for a,v in dict(z=chosen,raw=raw,k=k,p=probgood,b=probbig,coverage=cover,
        gap=gap,std=uncert,rank=probgood-.65*probbig).items()}
def evidence(d,a):
    x=d['x'];ii=np.arange(len(x))
    q=lambda k:x[ii,a['k'],d['cols'].index(k)]
    empty=d['z'][:,4]==0
    fisher=np.expm1(q('logI'))
    weak=(q('tex')<4)
    clip=(q('over')>=2)|(q('under')>=2)
    # A local identifiability screen for previously empty rays only
    reject=(q('usableRef')<2)|(q('usable')<2)|(q('neff')<1.5)|(fisher<.04)
    return empty,weak,clip,reject,fisher
def bins(d,a):
    empty,weak,clip,reject,fisher=evidence(d,a)
    s=a['p']-1.2*a['b']-.2*(1-a['coverage'])-.3*a['std']+.04*np.clip(a['gap'],0,1)
    bucket=np.digitize(s,[-.5,-.1,.15,.35,.55,.72,.87])
    group=empty.astype(int)*8+bucket
    leaf=group*8+clip.astype(int)*4+weak.astype(int)*2+reject.astype(int)
    return group,leaf
def calibrate(d,a,err):
    # Dirichlet posterior for three disjoint outcomes after offset and selection.
    g,l=bins(d,a)
    cat=np.where(err<=1,0,np.where(err>5,2,1))
    def table(k,n):return np.bincount(k*3+cat,minlength=n*3).reshape(n,3).astype(float)
    parent=table(g,16);child=table(l,128)
    prior=(parent+1)/(parent.sum(1,keepdims=True)+3)
    # leave out this leaf when constructing its empirical prior
    other=np.repeat(parent,8,0)-child
    prior=(other+1)/(other.sum(1,keepdims=True)+3)
    post=(child+12*prior)/(child.sum(1,keepdims=True)+12)
    return dict(frequencies=child.tolist(),posterior=post.tolist(),n=len(g))
def policy(d,a,cal):
    g,l=bins(d,a)
    empty,weak,clip,reject,info=evidence(d,a)
    p,mid,b=np.array(cal['posterior'])[l].T
    # Reward 1 for a hit; loss .1 for a small miss, 2 for a gross error, zero for no write.
    risk=p-.1*mid-2*b
    prefer=risk+.0001*a['rank']-3*reject
    accept=~empty|((risk>0)&~reject)
    return dict(z=np.where(accept,a['raw'],0.),rank=prefer,raw=a['raw'],k=a['k'],p=p,b=b,risk=risk,blocked=reject,info=info)
def forward(d,state,old):
    methods={a:legacy(d,old,a) for a in ['plain','review']}
    for arm in ARMS:
        ck=state[arm]
        pred=proposal(d,ck)
        methods[arm]=pred
        key=dict(regular='regularRisk',info='infoRisk',match='risk')[arm]
        methods[key]=policy(d,pred,ck['cal'])
    return methods
def savepred(d,methods,f):
    fam=list(methods)
    z=np.column_stack([d['z']]+[methods[a]['z'] for a in fam])
    assert np.isfinite(z).all() and not ((z[:,4]>0)&(z[:,-1]==0)).any()
    aux={k:np.stack([methods[a][k] for a in fam],1) for k in ['raw','rank','p','b','k']}
    with open(f,'xb') as file:
        np.savez_compressed(file,names=d['names']+fam,z=z,xy=d['xy'],fam=fam,
           blocked=methods['risk']['blocked'],info=methods['risk']['info'],coverage=methods['match']['coverage'],
           **aux,**tags(d))
