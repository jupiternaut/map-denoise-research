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
        if any(st in name for st in ('score','audit','mask','plane_check','silhouettes','refs.json','outcomes','eval.','.ply','.mat','/references/','evaluation_only')):
            raise PermissionError(name)
assert t.cuda.is_available()
t.set_grad_enabled(False)
dev=t.device('cuda:0')
t.backends.cuda.matmul.allow_tf32=False
t.backends.cudnn.allow_tf32=False
print(utc(),t.cuda.get_device_name(0),t.__version__)
OLD,GV,SINGLE=[Path(a).resolve() for a in sys.argv[1:4]]
NEW=Path('holdout').resolve()
tests=[21,63,118,122]
sys.addaudithook(block)
def ix(f):return {(r['scene'],r['query']):r for r in read(f)['rows']}
history=ix(OLD/'predictions.json')
check=ix(GV/'affine.json')
assert sha(OLD/'predictions.json')==read(OLD/'seal.json')['sha256']['predictions.json']
assert sha(GV/'affine.json')==read(GV/'affine_seal.json')['affine.json']
assert len(history)==3819
assert read(NEW/'cameras.json')==read(OLD/'cameras.json')
L=OLD
cams=read(L/'cameras.json')
views=[int(v) for v in sorted(cams,key=int)]
assert views[0]==1 and len(views)==25
def tensor(a,kind=t.float64):
    return t.as_tensor(a,dtype=kind,device=dev)
P=tensor([cams[str(i)]['P'] for i in views])
inv=t.linalg.inv(P[0,:,:3])
C=-inv@P[0,:,3]
def input_set():
    global st,cal,single
    st={(a['scene'],a['view']):a for a in read(L/'stereo.json')['records']}
    cal={(a['scene'],a['view']):a for a in read(L/'calibration.json')['records']}
    single={(a['scene'],a['view']):a for a in read(DIR/'maps.json')['rows'] if a['folder']=='depths'}
def one(s,v):
    f=DIR/'depths'/f'scan{s}'/f'v{v:02}.npy'
    assert sha(f)==single[s,v]['sha256']
    return np.load(f)
def load(folder,s,v):
    f=L/folder/f'scan{s}'/f'v{v:02}.npy'
    h={'ps':cal[s,v]['hashes']['ps'],'joint':st[s,v]['sha256'],'photos':st[s,v]['input_sha']}[folder]
    assert sha(f)==h
    return np.load(f)
def clip(z):return z.clamp(457,758)
def optional(x):return float(x) if x>0 else None
def run(s):
    prev=([history[k] for k in history if k[0]==s] if s not in tests else
          [dict(scene=s,query=q,pixel_xy=[180+20*(q%23),160+20*(q//23)]) for q in range(345)])
    for v in views:
        item=load('photos',s,v)
        assert item.shape==(7,600,800)
        assert len(st[s,v]['partners'])==3 and not 1 in st[s,v]['partners']
    xy=tensor([r['pixel_xy'] for r in prev],t.long)
    x,y=xy.T
    rays=t.cat((xy.double(),t.ones_like(x[:,None])),1)@inv.T
    n=len(prev)
    A=P[1:,:,:3]@rays.T
    B=(P[1:,:,:3]@C+P[1:,:,3])[:,:,None]
    dep=tensor(np.stack([load('ps',s,v) for v in views[1:]]),t.float32).reshape(24,-1)
    single_d=tensor(np.stack([one(s,v) for v in views[1:]]),t.float32).reshape(24,-1)
    def normals(v):
        f=L/'normal'/f'scan{s}'/f'v{v:02}.npy'
        assert sha(f)==cal[s,v]['hashes']['normal']
        return np.load(f)
    nr=tensor(normals(1))[:,y,x]/126.
    ns=tensor(np.stack([normals(v) for v in views[1:]]),t.int8).reshape(24,4,-1)
    def find(l,r):
        zz=tensor(457.+np.arange(l,r,dtype=float)/20.)
        ans=[]
        for a in range(0,n,20):
            b=min(n,a+20)
            def project(i):return A[:,i,a:b,None]*zz+B[:,i,:,None]
            z=project(2)
            u=(project(0)/z+.5).floor().long()
            v=(project(1)/z+.5).floor().long()
            valid=(z>0)&(u>=0)&(v>=0)&(u<800)&(v<600)
            flat=(v*800+u).clamp(0,479999).flatten(1)
            d=dep.gather(1,flat).reshape(z.shape).double()
            rel=(z-d).abs()/d.clamp_min(1.e-7)
            yes=valid&(d>0)&(rel<=.01)
            count=yes.sum(0)
            kernel=t.exp(-.5*(rel/.005)**2)*valid
            s1=single_d.gather(1,flat).reshape(z.shape).double()
            r1=(z-s1).abs()/s1.clamp_min(1e-7)
            n1=((r1<=.01)&valid&(s1>0)).sum(0)
            single_q=(t.exp(-.5*(r1/.005)**2)*valid).sum(0)
            val,idx=single_q.masked_fill(n1<3,-1.).max(1)
            dense=t.where(val>0,zz[idx],0.)
            def comp(k):
                return ns[:,k].gather(1,flat).reshape(z.shape).double()/126.*nr[k,a:b,None]
            cos=(comp(0)+comp(1)+comp(2)).clamp(-1.,1.)
            score=(kernel*(1.-.5*comp(3)*(1.-t.exp(-(1.-cos)/.12)))).sum(0)
            score.masked_fill_(count<3,-1.)
            best,j=score.max(1)
            ans.append(t.stack((t.where(best>0,zz[j],0.),best,t.where(best>0,count.gather(1,j[:,None])[:,0],0),dense),1))
        return t.cat(ans)
    scan=find(0,6021)
    z0,votes,dense=scan[:,0],scan[:,2],scan[:,3]
    dep=dep.reshape(24,600,800).double()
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
    assert t.equal(yes.sum(0).double(),votes)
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
    agree=upd(t.where(keep,.5*(d1+d2),0.))
    arms=dict(dense=dense,full=z0,plane5=upd(d2),agree=agree)
    if s not in tests:
        for key,kk in [('dense','dense3'),('full','full3')]:
            expected=tensor([r['z'][kk] or 0 for r in prev])
            assert (arms[key]-expected).abs().max()<1.e-7,(s,key,(arms[key]-expected).abs().max().item())
        for key in ['plane5','agree']:
            expected=tensor([check[s,r['query']]['z'][key] or 0 for r in prev])
            assert (arms[key]-expected).abs().max()<1.e-7,(s,key)
    ref=load('ps',s,1)
    samples=reproject(dep,ref)
    traces=[]
    for start in range(0,n,20):
        stop=min(start+20,n)
        traces.append(first_hit(samples,dep,A[:, :, start:stop],B,xy[start:stop],agree[start:stop],votes[start:stop]))
    more=t.cat(traces,0)
    arms.update(hit=more[:,0],noT=more[:,1],fill=t.where(agree>0,agree,more[:,0]))
    fields=t.stack(list(arms.values()),1).cpu().tolist()
    out=[]
    for row,vals,diag in zip(prev,fields,t.cat([votes[:,None],more[:,2:]],1).cpu().tolist()):
        out.append(dict(scene=s,query=row['query'],pixel_xy=row['pixel_xy'],z={a:optional(b) for a,b in zip(arms,vals)},
            diag=dict(zip(['votes','peak_depth','direct','free','occ','local_views','support','tau','T','p','modes','updated'],diag))))
    print(utc(),s,len(out),'known' if s not in tests else 'new',flush=True)
    return out
def reproject(depth,ref):
    # One front sample per source and destination pixel. Sample depth is in reference z.
    pix=t.arange(480000,device=dev)
    uv=t.stack((pix%800,pix//800,t.ones_like(pix)),0).double()
    layers=[tensor(ref).reshape(-1)]
    for i in range(24):
        d=depth[i].reshape(1,-1)
        H=P[i+1]
        xyz=t.linalg.inv(H[:,:3])@(uv*d-H[:,3,None])
        a,b,c=P[0,:,:3]@xyz+P[0,:,3,None]
        x=(a/c+.5).floor().long();y=(b/c+.5).floor().long()
        valid=(x>=0)&(x<800)&(y>=0)&(y<600)&(d[0]>0)&(c>=440)&(c<=780)
        flat=(800*y+x).clamp(0,479999)
        dst=t.full_like(c,1.e4)
        dst.scatter_reduce_(0,flat,t.where(valid,c,1.e4),reduce='amin',include_self=True)
        layers.append(t.where(dst<1.e4,dst,0.))
    return t.stack(layers,0)
def first_hit(maps,dep,A,B,xy,base,votes):
    n=len(xy)
    device=base.device
    a=t.arange(-18,19,device=device)
    dx,dy=[v.flatten() for v in t.meshgrid(a,a,indexing='ij')]
    dx=dx.double();dy=dy.double()
    rr=dx**2+dy**2
    weight=t.exp(-.5*rr/8**2)*(rr<=18**2)
    pos=xy[:,0]+800*xy[:,1]
    d=maps[:,(pos[:,None]+(dx+dy*800).long()).flatten()].view(25,n,-1).permute(1,0,2)
    usable=(d>0)&(weight>0)
    dd=d.clamp_min(1.)
    # Smooth per-view normalized histograms, in mm. Floating point results are frozen.
    def hist(spatial):
        hist=t.zeros((n,25,351),dtype=t.float64,device=device)
        hist.scatter_add_(2,(d.round().long()-430).clamp(0,350),spatial*usable)
        hist=F.avg_pool1d(hist,7,1,3)*7
        return (hist/(hist+18.)).sum(1)
    h=hist(weight)+hist(weight*(rr<=36))
    grid=t.arange(430.,781.,device=device,dtype=t.float64)
    h=h*((grid>=457)&(grid<=758))
    seeds=[base]
    nonempty=[base>0]
    for _ in range(4):
        v,j=h.max(1)
        seeds.append(grid[j])
        nonempty.append(v>.20)
        h=h*((grid-grid[j,None]).abs()>7)
    seed=t.stack(seeds,1)
    has=t.stack(nonempty,1)
    # Fit inverse depth surfaces by IRLS. The scale balances intercept and slope units.
    z=seed.clamp(457,758)
    X=t.stack([t.ones_like(dx),dx/8,dy/8],1)
    beta=t.zeros((n,5,3),device=device,dtype=t.float64)
    inv_d=1/dd
    for bandwidth in (9.,5.,3.5,2.5):
        dz=(beta@X.T)[:,:,None,:]
        residual=(z[:,:,None,None]**2)*(1/z[:,:,None,None]-inv_d[:,None])-dz
        k=(1-(residual/bandwidth).square()).clamp_min(0.).square()
        wk=k*usable[:,None]*weight
        wk=wk/(1.+wk.sum(-1,keepdim=True)/50)
        G=X.T@(wk.sum(2)[...,None]*X)
        rhs=((wk*inv_d[:,None]).sum(2)@X)
        rhs=((wk.sum(2)@X)*z[...,None]-rhs*z[...,None]**2)
        reg=t.diag(tensor([.001,.12,.12]))
        beta=t.linalg.solve(G+reg,rhs.unsqueeze(-1)).squeeze(-1)
    fitted=1/(1/z-beta[...,0]/z.square()).clamp_min(1.e-6)
    # Cap motion from the anchored candidate and retain dense, directly observed surfaces.
    anchor=(seed[:,0]>0)
    fitted[:,0]=t.where((votes>=6)|(fitted[:,0]-base).abs().gt(4),base,fitted[:,0])
    fitted[:,0]=t.where(anchor,fitted[:,0],0.)
    # Evidence of a surface must come from more than one location and more than one view.
    model=(beta@X.T)[:,:,None,:]
    err=(z[:,:,None,None]**2)*(1/z[:,:,None,None]-inv_d[:,None])-model
    inlier=(err.abs()<=1.75)&usable[:,None]
    cover=(inlier*weight).sum(-1)
    near=(inlier*(rr<=7**2)).sum(-1)
    vlocal=(cover[:,:,1:]>=4).sum(2)
    spatial=(cover/(cover+10.)).sum(2)
    nearCount=near.sum(2)
    lmass=(inlier*weight).sum(2)
    mx=(lmass@dx)/lmass.sum(-1).clamp_min(1.)
    my=(lmass@dy)/lmass.sum(-1).clamp_min(1.)
    bias=t.sqrt(mx**2+my**2)
    spread=t.linalg.eigvalsh(G)[:,:,0]/G[:,:,0,0].clamp_min(1.)
    # Direct geometric witnesses. Unknown or occluded views cast no negative vote.
    u,v,c=(A[:,:,:,None]*fitted[None,None]+B[:,:,:,None]).unbind(1)
    x=(u/c+.5).floor().long();y=(v/c+.5).floor().long()
    obs=dep.reshape(24,-1).gather(1,(y*800+x).clamp(0,479999).reshape(24,-1)).view(24,n,5)
    good=(obs>0)&(x>=0)&(x<800)&(y>=0)&(y<600)&(c>0)
    r=(c-obs)/obs.clamp_min(1.)
    direct=((r.abs()<=.01)&good).sum(0)
    free=((r<-.01)&good).sum(0)
    occ=((r>.01)&good).sum(0)
    conf=(t.exp(-.5*(r/.005)**2)*good).sum(0)
    canfit=(vlocal>=3)&(bias<6.)&(spread>.07)&((nearCount>=6)|(spatial>=4.))&((fitted-seed).abs()<=6)
    canfit[:,0]=anchor
    canfit=canfit&has&(fitted>=457.)&(fitted<=758.)
    # No spatial extrapolation is allowed to move the anchored layer outside the search interval.
    fitted[:,0]=t.where(canfit[:,0],fitted[:,0],base)
    canfit[:,0]=anchor
    penalty=t.exp(-.75*free/(direct+spatial*.6+1))
    evidence=(.42*conf+.34*spatial*t.exp(-bias/9.)+.2*t.log1p(nearCount.double()/12))*penalty
    evidence[:,0]+=anchor*.35
    tau=t.where(canfit,evidence.clamp(0.,8.),0.)
    # Merge repeated modes, keeping the anchored estimate for the same surface.
    dup=anchor[:,None]&((fitted-base[:,None]).abs()<=5)
    dup[:,0]=False
    tau=t.where(dup,0.,tau)
    close=(fitted[:,:,None]-fitted[:,None,:]).abs()<=5.
    better=(tau[:,None,:]>tau[:,:,None])|((tau[:,None,:]==tau[:,:,None])&t.ones((5,5),device=device).tril(-1).bool())
    tau=t.where((close&better).any(2),0.,tau)
    # First-hit probabilities for a nonhomogeneous ray process on distinct modes.
    before=(fitted[:,None,:]<fitted[:,:,None])
    tr=t.exp(-(tau[:,None,:]*before).sum(-1))
    alpha=-t.expm1(-tau)
    prob=tr*alpha
    assert (prob.sum(1)<=1.000001).all()
    def choose(value):
        best,k=value.max(1)
        ii=t.arange(n,device=device)
        win=fitted[ii,k]
        # Preserve an existing estimate on ambiguous changes. Allow new surfaces only with enough mass.
        allow=(best>=.58)&((~anchor)|(k==0)|((best>=.72)&(best>value[:,0]+.15)))
        return t.where(allow,win,base),k,ii
    out,k,ii=choose(prob)
    no,_,_=choose(alpha)
    diag=[out,no]+[item[ii,k] for item in (fitted,direct,free,occ,vlocal,spatial,tau,tr,prob)]+[(tau>0).sum(1),out!=base]
    return t.stack(diag,1)

if __name__=='__main__':
    start=utc()
    frozen=read('lock.json')
    assert all(sha(f)==h for f,h in frozen.items())
    allrows=[]
    inputs={}
    for L,DIR,names in [(OLD,SINGLE,sorted({k[0] for k in history})),(NEW,NEW,tests)]:
        input_set()
        for f in [L/'cameras.json',L/'stereo.json',L/'calibration.json',DIR/'maps.json']:
            inputs[str(f)]=sha(f)
        for sid in names:
            allrows+=run(sid)
    assert len(allrows)==5199 and len({(r['scene'],r['query']) for r in allrows})==5199
    assert all(sha(f)==h for f,h in frozen.items())
    write('predictions.json',dict(start=start,end=utc(),device=t.cuda.get_device_name(0),peak=t.cuda.max_memory_allocated(),torch=t.__version__,inputs=inputs,rows=allrows))
    write('seal.json',{f:sha(f) for f in ['lock.json','predict.py','predictions.json','PLAN.md']})
    print('sealed',utc(),sha('seal.json'))
