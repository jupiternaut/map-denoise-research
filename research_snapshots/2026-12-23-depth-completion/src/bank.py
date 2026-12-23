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
OLD,SINGLE,BASE=[Path(os.environ[k]).resolve() for k in ('L','V','F')]
OLD4=BASE/'holdout'
DEV=[3,4,5,6,40,55,65,69,83,97,105,106,110,114,21,63,118,122]
sys.addaudithook(block)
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
    prev=read(f'grid/{s}.json')
    images=[]
    for v in views:
        item=load('photos',s,v)
        images.append(item)
        assert item.shape==(7,600,800)
        assert len(st[s,v]['partners'])==3 and not 1 in st[s,v]['partners']
    xy=tensor(prev,t.long)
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
            low,idx=score.masked_fill(count<1,-1.).max(1)
            loose=t.where(low>0,zz[idx],0.)
            score.masked_fill_(count<3,-1.)
            best,j=score.max(1)
            ans.append(t.stack((t.where(best>0,zz[j],0.),best,t.where(best>0,count.gather(1,j[:,None])[:,0],0),dense,loose),1))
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
    ref=load('ps',s,1)
    samples=reproject(dep,ref)
    traces=[]
    for start in range(0,n,20):
        stop=min(start+20,n)
        traces.append(first_hit(samples,dep,A[:, :, start:stop],B,xy[start:stop],agree[start:stop],votes[start:stop]))
    more=t.cat(traces,0)
    assert more.shape[1]==58
    arms.update(hit=more[:,0],noT=more[:,1],fill=t.where(agree>0,agree,more[:,0]))
    # Extra search uses no laser information. Multi-illumination matching on the original ray.
    J=tensor(np.stack(images),t.float32)
    Y=J[0,:,y,x].T
    K=J[1:].contiguous()
    # texture and exposure of the reference
    pair=t.arange(-3,4,device=dev)
    dx,dy=[q.flatten() for q in t.meshgrid(pair,pair,indexing='ij')]
    patch=J[0,:,y[:,None]+dy,x[:,None]+dx]
    tex=patch.std(2).mean(0)
    def photo(Ap,refI,z):
        u,v,c=(Ap[:,:,:,None]*z[None,None]+B[:,:,:,None]).unbind(1)
        u=(u/c).float()
        v=(v/c).float()
        good=(u>=0)&(v>=0)&(u<=799)&(v<=599)
        pt=t.stack((u/399.5-1,v/299.5-1),-1)
        val=F.grid_sample(K,pt,mode='bilinear',align_corners=True)
        dif=val-refI.T[None,:,:,None]
        gain=dif.mean(1)
        err=(dif-gain[:,None]).abs().mean(1)+.36*gain.abs()
        ix=(v.round().long()*800+u.round().long()).clamp(0,479999)
        obs=dep.reshape(24,-1).gather(1,ix.flatten(1)).reshape(ix.shape)
        vis=(obs<=0)|(obs>=c-5.)
        sim=t.exp(-err/6.)*good
        return t.stack([sim.sum(0),(sim*vis).sum(0),(sim**2*vis).sum(0),good.sum(0),((err<5)&good&vis).sum(0)],2)
    def alt(l,r):
        span=t.arange(457.,758.1,.5,device=dev,dtype=t.float64)
        a=photo(A[:,:,l:r],Y[l:r],span.expand(r-l,-1))
        value=a[:,:,1]+.5*a[:,:,2]+.15*a[:,:,0]
        z1=span[value.argmax(1)]
        z2=span[value.masked_fill((span-z1[:,None]).abs()<5.,-1.).argmax(1)]
        return t.stack([z1,z2],1)
    altz=t.cat([alt(i,min(i+64,n)) for i in range(0,n,64)])
    # One forward-facing candidate per family and up to five inverse-depth fits
    rz=tensor(ref)[y,x]
    arms.update(one=scan[:,4],ref=rz,photo=altz[:,0],photo2=altz[:,1])
    for j in range(5):arms['fit'+str(j)]=more[:,13+j]
    # Patch evidence from nine nearer source cameras without requiring a depth-map vote.
    closeviews=[2,11,10,12,13,3,14,9,15]
    ci=[views.index(v) for v in closeviews]
    R=P[ci]
    Q=J[ci]
    # A small cross and four diagonal neighbours, warped as a fronto-parallel patch
    offsets=tensor([[0,0],[2,0],[-2,0],[0,2],[0,-2],[1,1],[-1,1],[1,-1],[-1,-1]],t.long)
    nearJ=J[0,:,y[:,None]+offsets[:,1],x[:,None]+offsets[:,0]]
    def patchmatch(l,r,depth):
        uv=xy[l:r,None]+offsets
        ray=t.cat([uv,t.ones_like(uv[:,:,:1])],-1).double()@inv.T
        M=t.einsum('vab,nmb->vanm',R[:,:,:3],ray)
        N=(R[:,:,:3]@C+R[:,:,3])[:,:,None,None,None]
        u,v,c=(M[:,:,:,:,None]*depth[None,None,:,None,:]+N).unbind(1)
        u=(u/c).float();v=(v/c).float()
        ok=((u>=0)&(u<=799)&(v>=0)&(v<=599)).all(2)
        g=t.stack([u/399.5-1,v/299.5-1],-1)
        a=F.grid_sample(Q,g.flatten(1,2),mode='bilinear',align_corners=True).reshape(len(ci),7,r-l,len(offsets),-1)
        b=nearJ[None,:,l:r,:,None]
        dif=(a-b).clamp(-80,80)
        raw=dif.abs().mean((1,3))
        centered=(dif-dif.mean(3,keepdim=True)).abs().mean((1,3))
        illum=(dif-dif.mean((1,3),keepdim=True)).abs().mean((1,3))
        score=t.exp(-.12*centered-.058*illum-.016*raw)*ok
        norm=score/(score.amax(-1,keepdim=True)+.15)
        pc=score*norm.square()
        accum=pc.sum(0)
        close=pc[:5].sum(0)
        return t.stack((accum,close,score.sum(0),pc.amax(0),(score>.4).sum(0)),2)
    def sweep(l,r):
        span=t.arange(457.,758.1,1.,device=dev,dtype=t.float64)
        a=patchmatch(l,r,span.expand(r-l,-1))
        allv,near=a[:,:,0],a[:,:,1]
        def peak(v):
            p=v.argmax(1)
            rows=t.arange(len(p),device=dev)
            left=v[rows,(p-1).clamp_min(0)]
            right=v[rows,(p+1).clamp_max(len(span)-1)]
            delta=.5*(right-left)/(2*v[rows,p]-left-right).clamp_min(.001)
            return clip(span[p]+delta.clamp(-.5,.5))
        one=peak(allv)
        two=peak(allv.masked_fill((span-one[:,None]).abs()<4.,-1.))
        return t.stack([one,two,peak(near)],1),a
    sweeps=[sweep(i,min(i+48,n)) for i in range(0,n,48)]
    patchz=t.cat([r[0] for r in sweeps])
    curve=t.cat([r[1] for r in sweeps])
    arms.update(patch=patchz[:,0],patch2=patchz[:,1],patchNear=patchz[:,2])
    z=t.stack(list(arms.values()),1)
    good=(z>=457)&(z<=758)
    z=t.where(good,z,0.)
    u,v,c=(A[:,:,:,None]*z[None,None]+B[:,:,:,None]).unbind(1)
    i=(u/c+.5).floor().long()
    j=(v/c+.5).floor().long()
    valid=(i>=0)&(j>=0)&(i<800)&(j<600)&(c>0)
    idx=(j*800+i).clamp(0,479999).reshape(24,-1)
    feat={}
    for ix,key in enumerate(['patchmass','nearpatch','patchsum','patchpeak','patchcount']):
        a=curve[:,:,ix]
        pos=(z.round().long()-457).clamp(0,301)
        q=a.gather(1,pos)
        feat[key]=q
        feat[key+'gap']=q-a.amax(1,keepdim=True)
        feat[key+'slope']=a.gather(1,(pos+1).clamp_max(301))-a.gather(1,(pos-1).clamp_min(0))
        feat[key+'prom']=q-.5*(a.gather(1,(pos+3).clamp_max(301))+a.gather(1,(pos-3).clamp_min(0)))

    def geom(dm,p):
        d=dm.reshape(24,-1).gather(1,idx).reshape_as(c)
        rel=(c-d)/d.clamp_min(1)
        ok=(d>0)&valid
        vote=ok&(rel.abs()<=.01)
        wt=t.exp(-.5*(rel/.005)**2)*ok
        for k,q in [('direct',vote),('occ',ok&(rel>.01)),('free',ok&(rel<-.01)),('mass',wt),('close',ok&((c-d).abs()<=1.))]:
            feat[p+k]=q.sum(0)
        feat[p+'shift']=((wt*(d-c)).sum(0)/wt.sum(0).clamp_min(.01)).clamp(-6.,6.)
    geom(dep,'m')
    geom(single_d,'s')
    for h,key in enumerate(arms):
        a=z[:,h,None]
        feat['dif_'+key]=t.where(a>0,(z-a).clamp(-12.,12.),15.)
        feat['near_'+key]=t.exp(-.5*((z-a)/1.5)**2)
    for d in [-1.,0.,1.]:
        ev=photo(A,Y,z+d)
        for ix,tag in enumerate(('all','vis','strong','coverage','ok')):
            feat['illum'+str(int(d))+tag]=ev[:,:,ix]
    for ix,tag in enumerate(('local','mass','central','bias','spread','fit','T','alpha')):
        local=more[:,18+ix*5:23+ix*5]
        dist=(z[:,:,None]-more[:,None,13:18]).abs()
        dis,k=dist.min(2)
        feat['fit'+tag]=t.where(dis<=5,local.gather(1,k),0.)
    for q,key in zip([tex,Y.mean(1),Y.std(1),((Y<=10)|(Y>=245)).sum(1),nr[3],votes,more[:,11]],['tex','brightness','contrast','clip','normal','votes','modes']):
        feat[key]=q[:,None].expand_as(z)
    for h,key in enumerate(arms):
        feat['is_'+key]=(t.arange(z.shape[1],device=dev)[None,:]==h).expand_as(z)
    X=t.stack(list(feat.values()),2).float()
    X=t.where(good[...,None],X,0.)
    assert t.isfinite(X).all() and t.isfinite(z).all()
    f=Path(f'bank/{s}.npz')
    with f.open('xb') as fd:np.savez(fd,xy=xy.cpu().numpy(),z=z.cpu().numpy(),x=X.cpu().numpy(),names=list(arms),columns=list(feat))
    print(utc(),s,n,X.shape,sha(f),t.cuda.max_memory_allocated(),flush=True)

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
    # Compact output for the secondary learner, one block per evidence field
    return t.cat([t.stack(diag,1),t.where(has,fitted,0.),vlocal,spatial,nearCount,bias,spread,canfit,tr,alpha],1)

if __name__=='__main__':
    Path('bank').mkdir(exist_ok=True)
    selection=sys.argv[1:]
    if selection==['dev']:selection=DEV
    if selection==['exam']:selection=read('exam/exam_scenes.json')
    for s in map(int,selection):
        L,DIR=(OLD,SINGLE) if s in DEV[:14] else ((OLD4,OLD4) if s in DEV else (Path('exam'),Path('exam')))
        assert read(L/'cameras.json')==cams
        input_set()
        if not Path(f'bank/{s}.npz').exists():run(s)
    print('finished',utc())
