"""One fixed, label-free CUDA pass on existing multiview depth maps and images."""
from pathlib import Path
import hashlib, json, os, sys, time
import numpy as np
import torch as t
import torch.nn.functional as F
from datetime import datetime,timezone
def utc():return datetime.now(timezone.utc).isoformat()
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(f):return json.loads(Path(f).read_bytes())
def write(f,d):
    with open(f,'x') as fd:json.dump(d,fd,allow_nan=False,ensure_ascii=False)
def block(event,args):
    if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
        name=os.fsdecode(args[0]).lower()
        if any(st in name for st in ('score','audit','mask','plane_check','.ply','.mat','/references/','evaluation_only')):
            raise PermissionError(name)
assert t.cuda.is_available()
t.set_grad_enabled(False)
dev=t.device('cuda:0')
t.backends.cuda.matmul.allow_tf32=False
t.backends.cudnn.allow_tf32=False
print(utc(),t.cuda.get_device_name(0),t.__version__)
L=Path(sys.argv[1]).resolve()
sys.addaudithook(block)
h0=read(L/'seal.json')['sha256']
for f in ['predictions.json','cameras.json','calibration.json','stereo.json']:
    assert sha(L/f)==h0[f]
rows=read(L/'predictions.json')['rows']
names=sorted(set(r['scene'] for r in rows))
cams=read(L/'cameras.json')
views=[int(v) for v in sorted(cams,key=int)]
assert views[0]==1 and len(views)==25
def tensor(a,kind=t.float64):
    return t.as_tensor(a,dtype=kind,device=dev)
P=tensor([cams[str(i)]['P'] for i in views])
inv=t.linalg.inv(P[0,:,:3])
C=-inv@P[0,:,3]
st={(a['scene'],a['view']):a for a in read(L/'stereo.json')['records']}
cal={(a['scene'],a['view']):a for a in read(L/'calibration.json')['records']}
def load(folder,s,v):
    f=L/folder/f'scan{s}'/f'v{v:02}.npy'
    h={'ps':cal[s,v]['hashes']['ps'],'joint':st[s,v]['sha256'],'photos':st[s,v]['input_sha']}[folder]
    assert sha(f)==h
    return np.load(f)
def clip(z):return z.clamp(457,758)
def optional(x):return float(x) if x>0 else None
def run(s):
    prev=[r for r in rows if r['scene']==s]
    xy=tensor([r['pixel_xy'] for r in prev],t.long)
    rays=t.cat((xy.double(),t.ones_like(xy[:,0:1])),1)@inv.T
    dep=tensor(np.stack([load('ps',s,v) for v in views[1:]]))
    z0=tensor([r['z']['full3'] or 0 for r in prev])
    ok=z0>0
    A=P[1:,:,:3]@rays.T
    B=(P[1:,:,:3]@C+P[1:,:,3])[:,:,None]
    U,V,Z=(A*clip(z0)[None,None,:]+B).unbind(1)
    i=(U/Z+.5).floor().long();j=(V/Z+.5).floor().long()
    def gather(x,y):
        return dep[t.arange(24,device=dev)[:,None,None],y.clamp(0,599),x.clamp(0,799)]*((x>=0)&(y>=0)&(x<800)&(y<600))
    D=gather(i[...,None],j[...,None])[...,0]
    floorD=D.clamp_min(1.e-8)
    rel=(Z-D)/floorD
    yes=(D>0)&(rel.abs()<=.01)&ok
    assert t.equal(yes.sum(0),tensor([r['diagnostics']['selected_votes'] for r in prev],t.long))
    wt=t.exp(-.5*(rel/.005)**2)
    def root(e,g,valid):
        w=wt*valid
        den=(w*g*g).sum(0)
        delta=-(w*g*e).sum(0)/den.clamp_min(1.e-15)
        good=(valid.sum(0)>=3)&(den>1.e-12)
        return t.where(good,delta,0.),good
    shift,_=root(rel,A[:,2]/floorD,yes)
    def surface(r):
        axis=t.arange(-r,r+1,device=dev)
        a,b=[v.flatten() for v in t.meshgrid(axis,axis,indexing='ij')]
        X=t.stack([t.ones_like(a),a,b],1).double()
        X[:,1:]/=r
        Dn=gather(i[...,None]+a,j[...,None]+b)
        use=yes[...,None]&((Dn-D[...,None]).abs()<=.01*D[...,None])&(Dn>0)
        n=use.sum(-1)
        G=X.T@(X*use[...,None])
        val=t.linalg.eigvalsh(G)[...,0]
        valid=(n>=.6*len(a))&(val>=.05*n)
        safe=t.where(valid[...,None,None],G,t.eye(3,device=dev,dtype=t.float64))
        beta=t.linalg.solve(safe,((use/Dn.clamp_min(1.e-8))@X).unsqueeze(-1)).squeeze(-1)
        a0,ax,ay=beta.unbind(-1)
        e=a0*Z+(ax*(U-i*Z)+ay*(V-j*Z))/r-1.
        g=a0*A[:,2]+(ax*(A[:,0]-i*A[:,2])+ay*(A[:,1]-j*A[:,2]))/r
        return root(e,g,valid)
    d1,c1=surface(1)
    d2,c2=surface(2)
    keep=c1&c2&(d1*d2>0)&((d1-d2).abs()<=.5)
    def upd(d):return t.where(ok,clip(z0+d.clamp(-1,1)),0.)
    fields=t.stack([z0,upd(shift),upd(d1),upd(d2),upd(t.where(keep,.5*(d1+d2),0.))],1).cpu().tolist()
    print(utc(),s,len(prev),'consensus',int(keep.sum()),flush=True)
    return [dict(scene=s,query=r['query'],pixel_xy=r['pixel_xy'],z={a:optional(b) for a,b in zip(['old','center','plane3','plane5','agree'],v)}) for r,v in zip(prev,fields)]
start=utc()
res=[r for s in names for r in run(s)]
assert len(res)==len(set((r['scene'],r['query']) for r in res))==3819
write('affine.json',dict(start=start,finish=utc(),device=t.cuda.get_device_name(),peak_bytes=t.cuda.max_memory_allocated(),old_sha=h0['predictions.json'],rows=res))
write('affine_seal.json',{f:sha(f) for f in ['affine.py','affine.json','ADDENDUM.md']})
print('sealed',utc(),sha('affine_seal.json'))
