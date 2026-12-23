"""CUDA optical evidence only. Does not read labels, any masks or correctness."""
import torch as t,torch.nn.functional as F
import numpy as np,os,json,sys,hashlib
from pathlib import Path
from datetime import datetime,timezone
def now():return datetime.now(timezone.utc).isoformat()
def read(f):return json.loads(Path(f).read_bytes())
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def block(event,args):
    if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
        s=os.fsdecode(args[0]).lower()
        if any(k in s for k in ('.ply','.mat','truth/','refs.json','scores.json','results.json','/real/','mistakes.csv','variants.csv')):raise PermissionError(s)
sys.addaudithook(block)
O,L,H=[Path(os.environ[k]) for k in ('O','L','F')]
H=H/'holdout'
past=[3,4,5,6,40,55,65,69,83,97,105,106,110,114,21,63,118,122,11,48,62,77,93,102,74,84]
device='cuda'
t.set_grad_enabled(False)
t.backends.cuda.matmul.allow_tf32=False
def T(q,dtype=t.float64):return t.as_tensor(q,device=device,dtype=dtype)
cameras=read(L/'cameras.json')
views=sorted(map(int,cameras));assert len(views)==25
P=T([cameras[str(k)]['P'] for k in views])
C=-t.linalg.solve(P[0,:,:3],P[0,:,3])
inv=t.linalg.inv(P[0,:,:3])
M=P[1:,:,:3];D=(M@C+P[1:,:,3])[:,:,None,None]
def run(s):
    base=O if s in past else Path('.')
    src=(L if s in past[:14] else H if s in past[14:18] else O/'exam' if s in past else Path('exam'))
    assert read(src/'cameras.json')==cameras
    q=np.load(base/f'bank/{s}.npz')
    assert len(q['names'])==19 and str(q['names'][4])=='hit'
    xy=T(q['xy'],t.long);z=T(q['z']);x,y=xy.T
    file=lambda key,v:src/key/f'scan{s}'/f'v{v:02}.npy'
    pics=[];dm=[]
    hashes={(a['scene'],a['view']):a['input_sha'] for a in read(src/'stereo.json')['records']}
    ps={(a['scene'],a['view']):a['hashes']['ps'] for a in read(src/'calibration.json')['records']}
    for v in views:
        f=file('photos',v);g=file('ps',v)
        assert sha(f)==hashes[s,v] and sha(g)==ps[s,v]
        pics.append(np.load(f));dm.append(np.load(g))
    a=T(np.stack(pics),t.float32);ref=a[0,:,y,x].T;depth=T(np.stack(dm[1:]),t.float32)
    ray=t.cat([xy,t.ones_like(x[:,None])],1).double()@inv.T
    A=M@ray.T
    def blockinfo(lo,hi):
        b=z[lo:hi]
        refi=ref[lo:hi].T[None,:,:,None]
        refok=(refi>10)&(refi<245)
        def proj(d):
            u,v,h=(A[:,:,lo:hi,None]*(b+d)[None,None]+D).unbind(1)
            u=(u/h).float();v=(v/h).float()
            coord=t.stack([u/399.5-1,v/299.5-1],-1)
            live=(u>=1)&(v>=1)&(u<799)&(v<599)&(h>0)
            return F.grid_sample(a[1:],coord,align_corners=True),coord,live,h.float()
        I,uv,live,h=proj(0.)
        zmap=F.grid_sample(depth[:,None],uv,mode='nearest',align_corners=True)[:,0]
        occ=(zmap>0)&(zmap<h*.99)&live
        vis=live&~occ
        def avg(w):return w.sum(1)/w.ne(0).sum(1).clamp_min(1)
        L,_,gl,_=proj(-.5);R,_,gr,_=proj(.5)
        use=refok&(I>10)&(I<245)&(L>10)&(L<245)&(R>10)&(R<245)
        m=use.sum(1).clamp_min(1)
        hit=vis&gl&gr&(use.sum(1)>=2)
        diff=(I-refi)
        drift=(diff*use).sum(1)/m
        robust=1./(1.+((diff-.75*drift[:,None])/10)**2)
        weight=robust*use*hit[:,None]
        # Finite difference of irradiance in gray/mm. Profile out per-view additive bias.
        grad=(R-L).clamp(-64.,64.)
        mean=(grad*weight).sum(1)/weight.sum(1).clamp_min(1.e-6)
        curv=((grad-mean[:,None])/6).square()
        info=(weight*curv).sum(1)
        direct=(weight*(grad/6).square()).sum(1)
        mass=weight.sum(1)/7.
        fisher=info.sum(0)
        neff=fisher.square()/info.square().sum(0).clamp_min(1.e-9)
        def dose(d):
            j,_,l,_=proj(d)
            ok=refok&(j>10)&(j<245)
            return ((ok*vis[:,None]*l[:,None])/(1+((j-refi)/10)**2)).sum((0,1))/7.
        sim=(weight.sum(1)/7).sum(0)
        center=(((refok&(I>10)&(I<245))*vis[:,None])/(1+(diff/10)**2)).sum((0,1))/7.
        minus=dose(-3);plus=dose(3)
        sep=t.where((b[:,:,None]-b[:,None,:]).abs()>4,center[:,None,:],0.).amax(2)
        feats=dict(logI=t.log1p(fisher),rawI=t.log1p(direct.sum(0)),neff=neff,
          informative=(info>.02).sum(0),visible=vis.sum(0),occluded=occ.sum(0),usable=hit.sum(0),
          cleanmass=sim,signal=center,curvature=center-.5*(minus+plus),side=plus-minus,
          margin=center-sep,competitor=sep,noise=(1./t.sqrt(fisher+.01)).clamp_max(10),
          saturated=(((I>=245)&live[:,None]).sum((0,1))/7.),dark=(((I<=10)&live[:,None]).sum((0,1))/7.))
        for key,val in [('over',(refi>=245).sum(1)[0]),('under',(refi<=10).sum(1)[0]),('usableRef',refok.sum(1)[0])]:
            feats[key]=val.expand_as(b)
        out=t.stack(list(feats.values()),2).float()
        return t.where((b>0)[...,None],out,0.),list(feats)
    blocks=[blockinfo(i,min(i+384,len(z))) for i in range(0,len(z),384)]
    out=t.cat([r[0] for r in blocks])
    assert t.isfinite(out).all()
    p=Path(f'optics/{s}.npz')
    with p.open('xb') as f:np.savez(f,xy=q['xy'],extra=out.cpu().numpy(),columns=blocks[0][1],ref=ref.cpu().numpy().astype('u1'))
    print(now(),s,len(z),sha(p),int(t.cuda.max_memory_allocated()),flush=True)
if __name__=='__main__':
    print(now(),t.cuda.get_device_name(0),t.__version__)
    Path('optics').mkdir(exist_ok=True)
    scans=past if sys.argv[1]=='dev' else read('exam/exam_scenes.json')
    if sys.argv[1]!='dev':assert set(scans).isdisjoint(past)
    for s in scans:
        if not Path(f'optics/{s}.npz').exists():run(s)
    print('finished',now())
