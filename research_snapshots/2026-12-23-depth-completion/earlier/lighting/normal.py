import sys, json, hashlib, time, os
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
R=Path(sys.argv[1]).resolve()
PREV=R/'surface-20261222T185154Z-UtFTAP'
RUNS=('dual-track-20261015T061530Z/geometry/revision_1','completion-transfer-20261016T041050Z','f1b-confirm-20261024T220000Z')
OLD=[9,17,25,33,41,49]
ADD=[2,3,4,5,6,7,8,10,11,12,13,14,15,16,21,29,37,45]
VIEWS=sorted(OLD+ADD)
BASE=list(range(3,9))
EXT=[40,55,65,69,83,97,105,106,110,114]
def utc():return datetime.now(timezone.utc).isoformat()
def read(f): return json.loads(Path(f).read_bytes())
def write(f,d):
    with Path(f).open("x") as fp: json.dump(d,fp,ensure_ascii=False,allow_nan=False,indent=1)
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def plan(sid):
    p=R/RUNS[(sid-3)//2]
    x=read(p/'PLAN.json')
    return (x['variants']['delta0'] if 'variants' in x else x)['scenes'][str(sid)]
def block(event,args):
    if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
        q=os.fsdecode(args[0]).lower()
        if any(x in q for x in ('.ply','/references/','/evaluation_only/','.mat','scores.json','verify.json','geometry_check.json','results.json','data.json')):
            raise PermissionError(q)

LAST=R/'views-20261222T191042Z-xaJVtV'
def viewpath(root,s,v):
    return Path(root)/f'scan{s}'/f'v{v:02d}.npy'
def loadframes(s,v):
    return np.load(viewpath('photos',s,v),mmap_mode='r')

import concurrent.futures,multiprocessing
from scipy.ndimage import uniform_filter
sys.addaudithook(block)
cameras=read('cameras.json')
Y,X=np.mgrid[0:600,0:800].astype(np.float32)

def unit(m):
    return m/np.maximum(np.sqrt((m*m).sum(axis=0)),1e-7)

def local(d,fx,fy,x,y):
    # Smoothed depths to estimate a prior normal only. Keep depth discontinuities masked.
    valid=(d>0).astype('f')
    frac=uniform_filter(valid,5,mode='constant')
    mean=uniform_filter(d,5,mode='constant')/np.maximum(frac,.01)
    zy,zx=np.gradient(mean)
    good=(d>0)&(frac>.90)&(abs(mean-d)<1.7)&(zx*zx+zy*zy<3.24)
    good[:4]=False;good[-4:]=False;good[:,:4]=False;good[:,-4:]=False
    gx=fx*zx/np.maximum(mean,1.)
    gy=fy*zy/np.maximum(mean,1.)
    n=unit(np.stack([gx,gy,-1.-x*gx-y*gy]))
    good&=n[2]<-.36
    n[:,~good]=np.array([[0],[0],[-1]],'f')
    return n,good

def calibrate(I,n,good):
    # Self-calibrate 7 effective light patterns per pose from observed geometry.
    # Unknown albedo is eliminated via alternating per-pixel scale and regularized least squares.
    yy,xx=np.where(good & (I.min(0)>=10)&(I.max(0)<=246)&(n[2]<-.6)&((X+11*Y)%7==0))
    if len(yy)<140:return None,dict(training=len(yy),reason='insufficient samples')
    N=n[:,yy,xx].T.astype(float)
    A=I[:,yy,xx].T.astype(float)
    A/=A.mean(1,keepdims=True)
    test=np.arange(len(A))%5==0
    a=A[~test];m=N[~test]
    rho=1./np.maximum(.3,-m[:,2])
    init=np.zeros((3,7));init[2]=-np.mean(a,axis=0)
    w=np.ones(len(a))
    for j in range(7):
        B=m*rho[:,None]
        pen=.001*w.sum()
        L=np.linalg.solve((B.T*w)@B+pen*np.eye(3),(B.T*w)@a+pen*init)
        pred=m@L
        rho=np.clip((pred*a).sum(1)/np.maximum(1e-7,(pred**2).sum(1)),.3,3.)
        err=np.sqrt(np.mean((a-rho[:,None]*pred)**2,1))
        w=np.minimum(1.,.08/np.maximum(err,1e-5))
    sing=np.linalg.svd(L,compute_uv=False)
    # Use a weak, frontal prior for the internal check on held-out geometric normals.
    obs=A[test]
    lam=.002*sing[0]**2
    prior=np.tile([0.,0.,-1.],(len(obs),1))
    test_n=unit(np.linalg.solve(L@L.T+lam*np.eye(3),L@obs.T+lam*prior.T))
    ang=np.degrees(np.arccos(np.clip((test_n.T*N[test]).sum(1),-1.,1.)))
    meta=dict(training=len(m),check_n=len(ang),singular_values=sing.tolist(),
              median_deg_to_held_geom=float(np.median(ang)),effective_matrix=L.tolist())
    if sing[1]/sing[0]<.012:
        meta['reason']='unresolved light variation'
        return None,meta
    return L.astype('f'),meta

def photometric(I,n,good,L):
    # Solve g=albedo*normal, grouping pixels by nonsaturated exposures. The ridge
    # term anchors the unobservable direction to local geometry (or the optic axis).
    h,w=good.shape
    ps=n.copy()
    conf=np.zeros((h,w),np.float32)
    if L is None:return ps,conf
    code=np.zeros((h,w),np.uint8)
    for i in range(7):
        code|=(((I[i]>6)&(I[i]<250)).astype('u1')<<i)
    for mask in np.unique(code):
        ids=[i for i in range(7) if int(mask)&(1<<i)]
        if len(ids)<4:continue
        y,x=np.where(code==mask)
        B=L[:,ids]
        sv=np.linalg.svd(B,compute_uv=False)
        if sv[1]/max(sv[0],.001)<.012:continue
        obs=I[:,y,x][ids,:].astype('f')
        obs/=np.maximum(1.,obs.mean(axis=0,keepdims=True))
        pri=n[:,y,x]
        prior=pri/np.maximum(.45,(B.T@pri).mean(0))
        lam=np.float32(.002*sv[0]**2)
        vec=np.linalg.solve(B@B.T+lam*np.eye(3,dtype='f'),B@obs+lam*prior)
        err=np.sqrt(((B.T@vec-obs)**2).mean(0))
        vec=unit(vec)
        c=np.clip(1.-err/.18,0,1)*(len(ids)/7.)*np.minimum(1.,sv[1]/sv[0]/.07)
        c[(vec[2]>-.3)|((vec*pri).sum(0)<.5)]=0.
        c*=np.where(good[y,x],1.,.65)
        ps[:,y,x]=unit(pri*(1.-c)+vec*c)
        conf[y,x]=c
    return ps,conf

def constrained(d,n,reliable,x,y,fx,fy):
    # Local tangent-plane projection at each sample. No depth is created in an empty pixel.
    dot=n[0]*x+n[1]*y+n[2]
    nx=n[0]/(fx*np.minimum(dot,-.20))
    ny=n[1]/(fy*np.minimum(dot,-.20))
    total=np.zeros_like(d);weights=np.zeros_like(d)
    for dx,dy in [(1,0),(-1,0),(0,1),(0,-1),(2,0),(-2,0),(0,2),(0,-2),(1,1),(1,-1),(-1,1),(-1,-1)]:
        z=np.roll(d,(-dy,-dx),(0,1))
        delta=z*(1.+dx*nx+dy*ny)-d
        w=np.maximum(0.,1.-(delta/2.5)**2)**2
        total+=w*delta
        weights+=w
    ok=(d>0)&reliable&(dot<-.3)&(weights>=3.)
    ok[:2]=False;ok[-2:]=False;ok[:,:2]=False;ok[:,-2:]=False
    out=d+np.where(ok,total/(2.5+weights),0.)
    assert np.isfinite(out).all() and np.array_equal(out>0,d>0)
    return out.astype('f')

def job(task):
    s,v=task
    path=viewpath('normal',s,v); path.parent.mkdir(exist_ok=True,parents=True)
    meta=path.with_suffix('.json')
    if meta.exists():return read(meta)
    cam=cameras[str(v)];K=np.array(cam['K'],dtype='f')
    fx,fy=K[0,0],K[1,1]
    x=(X-K[0,2])/fx;y=(Y-K[1,2])/fy
    I=loadframes(s,v)
    d=np.load(viewpath('joint',s,v))
    n,good=local(d,fx,fy,x,y)
    L,cal=calibrate(I,n,good)
    ps,c=photometric(I,n,good,L)
    geo=constrained(d,n,good,x,y,fx,fy)
    joint=constrained(d,ps,good|(c>.20),x,y,fx,fy)
    for folder,val in [('geo',geo),('ps',joint)]:
        out=viewpath(folder,s,v);out.parent.mkdir(exist_ok=True,parents=True)
        np.save(out,val)
    # Record camera-facing normals in the common world frame with confidence.
    world=(np.array(cam['Q'],dtype='f').T@ps.reshape(3,-1)).reshape(3,600,800)
    z=np.concatenate((world,c[None]),axis=0)
    np.save(path,np.round(126*z).clip(-126,126).astype('i1'))
    record=dict(scene=s,view=v,geometry_valid=int(good.sum()),usable_ps=int((c>.20).sum()),
        ps_at_depth=int(((c>.20)&(d>0)).sum()),calibration=cal,
        hashes={name:sha(viewpath(name,s,v)) for name in ['geo','ps','normal']})
    write(meta,record)
    return record
def main():
    records=[]
    start=utc()
    with concurrent.futures.ProcessPoolExecutor(3,mp_context=multiprocessing.get_context('fork')) as pool:
        for sid in BASE+EXT:
            for _ in range(900):
                if all(viewpath('joint',sid,v).with_suffix('.json').exists() for v in [1]+VIEWS):break
                time.sleep(1)
            r=list(pool.map(job,[(sid,v) for v in [1]+VIEWS]))
            print(utc(),sid,'normal fits',sum('reason' not in a['calibration'] for a in r),
                  'median usable fraction',float(np.median([a['usable_ps'] for a in r]))/480000,flush=True)
            records+=r
    write('calibration.json',dict(start=start,end=utc(),records=records))
if __name__=='__main__':main()
