import sys, json, hashlib, platform, time
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import scipy

ROOT = Path(sys.argv[1]).resolve()
SOURCES = ('dual-track-20261015T061530Z/geometry/revision_1',
           'completion-transfer-20261016T041050Z', 'f1b-confirm-20261024T220000Z')
def read(p):
    return json.loads(p.read_bytes())

def write(p, data):
    with Path(p).open('x') as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=1)
        f.write('\n')

def utc():
    return datetime.now(timezone.utc).isoformat()

def digest(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def scene_map(p):
    plan = read(p/'PLAN.json')
    return plan['variants']['delta0']['scenes'] if 'variants' in plan else plan['scenes']


import os,importlib.util
from PIL import Image
from collections import Counter
from scipy.ndimage import map_coordinates, gaussian_filter
from scipy.special import expit
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

def guard(event,args):
    if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
        f=os.fsdecode(args[0]).lower()
        if any(x in f for x in ('/references/','/evaluation/', '/evaluator_only/', '.ply','.mat','scores.json','verify.json','geometry_check.json','data.json','results.json')):
            raise PermissionError(f)
sys.addaudithook(guard)
def load_code(name,file):
    spec=importlib.util.spec_from_file_location(name,file)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

def load_observations(s,manifest):
    names=[s['reference']]+s['source_names']
    w=Path(s['workspace'])
    def source(f):
        ck=digest(f)
        if str(f) in manifest: assert manifest[str(f)]==ck
        else: manifest[str(f)]=ck
        return f
    images=[np.asarray(Image.open(source(w/'images'/n)),float) for n in names]
    cameras=[s['cameras'][n] for n in names]
    P=[np.asarray(c['P']) for c in cameras]
    get=lambda n,t:legacy.depth(source(w/'stereo/depth_maps'/(n+'.'+t+'.bin')))
    dm=[get(n,'photometric') for n in names]
    geo=get(names[0],'geometric')
    cs=[(np.array(c['R']),np.array(c['center']),np.array(c['K_half']),d) for c,d in zip(cameras[1:],dm[1:])]
    assert all(v.shape==(600,800) for v in images+dm+[geo])
    return P,images,cs,geo,dm[0]

legacy_path=ROOT/'ray-bayes-20261222T105126Z-QzTHrX'/'predict.py'
legacy=load_code("legacy",legacy_path)

# Reciprocal-depth plane d(x,y)=360000/z-600, expressed in mm near z=600.
# A plane in these coordinates induces a homography between cameras.
def fit_planes(off,depths,wd,kind,seed):
    ans=[]
    rng=np.random.default_rng(seed)
    valid=(depths>=457.) & (depths<=758.) & np.isfinite(depths)
    dd=depths[valid].astype(float)
    xy=off[valid].astype(float)
    wt=wd[valid]
    width=1.4 if kind=='geo' else 2.0
    if len(dd)<7: return ans
    for which in range(2):
        if len(dd)<7 or wt.sum()<2: break
        A=np.c_[xy,np.ones(len(dd))]
        obs=360000/dd-600.
        js=rng.choice(len(dd),(144,3),p=wt/wt.sum(),replace=True)
        js=js[np.abs(np.linalg.det(A[js]))>5]
        if not len(js): break
        fits=np.linalg.solve(A[js],obs[js][...,None])[...,0]
        fits=fits[(np.linalg.norm(fits[:,:2],axis=1)<2.6)&(fits[:,2]>-131.)&(fits[:,2]<193.)]
        if not len(fits): break
        err=np.abs(fits@A.T-obs)
        loss=np.maximum(1.-(err/(2*width))**2,0.)**2
        b=fits[np.argmax(loss@wt)]
        for _ in range(4):
            rr=(A@b-obs)/width
            rw=wt*np.maximum(0.,1-(rr/2.0)**2)**2
            if (rw>0).sum()<5: break
            G=(A.T*rw)@A+np.diag([.5,.5,1e-7])
            b=np.linalg.solve(G,A.T@(rw*obs))
        distance=np.abs(A@b-obs)
        sel=distance<1.6*width
        if sel.sum()<6: break
        z=360000./(600.+b[2])
        near=xy[sel]
        radius=np.linalg.norm(near,axis=1)
        dev=distance[sel]
        eff=wt[sel]*np.exp(-.5*(dev/width)**2)
        # Extrapolation on only one side of a hole is less reliable.
        centroid=np.average(near,axis=0,weights=eff)
        offset=np.linalg.norm(centroid)/max(1.,np.average(radius,weights=eff))
        density=(1.-np.exp(-eff.sum()/12.))
        reach=np.exp(-.5*(radius.min()/11.)**2)
        precision=np.exp(-.5*(np.average(dev,weights=eff)/width)**2)
        reliability=1. if kind=='geo' else .78
        strength=reliability*density*reach*precision*(1.-.40*offset)
        if 457<=z<=758 and np.linalg.norm(b[:2])<=2.6:
            ans.append(dict(z=float(z),slopes=b[:2].tolist(),kind=kind,
                            confidence=float(strength),sigma=1.35 if kind=='geo' else 2.,
                            supports=int(sel.sum()),nearest_px=float(radius.min())))
        rest=distance>=2.2*width
        xy,dd,wt=xy[rest],dd[rest],wt[rest]
    return ans

def neighbourhood(x,y,im,geo,ph,step,seed):
    e=np.arange(-24,25,step)
    dx,dy=np.meshgrid(e,e)
    rr=dx*dx+dy*dy
    ok=(rr>0)&(rr<=24**2)
    off=np.c_[dx[ok],dy[ok]]
    yy,xx=y+off[:,1],x+off[:,0]
    cd=im[yy,xx]-im[y,x]
    w=np.exp(-rr[ok]/(2*12.**2))*(.18+.82*np.exp(-.5*(cd/32.)**2))
    planes=[]
    counts=dict(possible=len(xx))
    for j,(kind,d) in enumerate([('geo',geo),('photo',ph)]):
        values=d[yy,xx]
        counts[kind]=int(((values>=457.)&(values<=758.)).sum())
        planes+=fit_planes(off,values,w,kind,seed+31*j)
    return planes,counts

def offsets(radius,step):
    u=np.arange(-radius,radius+1,step)
    dx,dy=np.meshgrid(u,u)
    return np.c_[dx.ravel(),dy.ravel()]
PATCH=np.vstack((offsets(3,1),offsets(6,2)))
def construct(x,y,P,images,cs,C,inv):
    uv=np.array([x,y])+PATCH
    rays=np.c_[uv,np.ones(len(uv))]@inv.T
    ref=images[0][uv[:,1],uv[:,0]].reshape(2,-1)
    rmu=ref.mean(axis=1)
    r0=ref-rmu[:,None]
    rvar=np.mean(r0*r0,axis=1)
    cameras=[(rays@M[:,:3].T,C@M[:,:3].T+M[:,3],image,c[-1])
              for M,image,c in zip(P[1:],images[1:],cs)]
    def features(z,slopes):
        z=np.asarray(z)
        dep=360000./(360000./z[:,None]+slopes@PATCH.T)
        photos=[]
        depths=[]
        for lin,bias,image,D in cameras:
            # Center ray has offset [0,0] at index 24. Other rays use the candidate slope.
            Z=dep*lin[None,:,2]+bias[2]
            u=(dep*lin[None,:,0]+bias[0])/Z
            v=(dep*lin[None,:,1]+bias[1])/Z
            center_z=Z[:,24]
            d=map_coordinates(D,[v[:,24],u[:,24]],order=0,mode='constant',cval=0.,prefilter=False)
            good=(d>0)&(center_z>0)
            residual=np.where(good,(d-center_z)/np.maximum(d,1e-5),np.inf)
            visibility=np.where(good,.62+.38*expit((residual+.012)/.005),1.)
            depths.append(np.exp(-.5*(residual/.006)**2))
            q=map_coordinates(image,[v,u],order=1,mode='constant',cval=np.nan,prefilter=False).reshape(len(z),2,-1)
            mu=q.mean(axis=-1)
            q-=mu[:,:,None]
            var=(q*q).mean(axis=-1)
            corr=(q*r0).mean(axis=-1)/np.sqrt((rvar+1.5**2)*(var+1.5**2))
            # Grey-level offsets are tolerated, particularly in high-contrast patches.
            color=np.exp(-.5*((mu-rmu)/48.)**2)
            score=np.maximum(corr,0.)*(.60+.40*color)
            valid=(Z>0).all(axis=1)&np.isfinite(score).all(axis=1)
            photos.append(np.where(valid,(.55*score[:,0]+.45*score[:,1])*visibility,0.))
        f=np.sort(np.stack(photos,axis=1),axis=1)[:,::-1]
        d=np.sort(np.stack(depths,axis=1),axis=1)[:,::-1]
        return f@np.array([.48,.38,.14,0.,0.,0.]),.72*d[:,0]+.28*d[:,1],f
    return features,np.sqrt(rvar).tolist()

def continuity(z,planes):
    if not planes: return np.zeros(len(z))
    return np.max([a['confidence']*np.exp(-.5*((z-a['z'])/a['sigma'])**2) for a in planes],axis=0)

def combine(F,C,V,arm):
    if arm=='no_photo': return (.38*C+.10*V)/.48
    if arm=='no_neighbour': return (.52*F+.10*V)/.62
    return .52*F+.38*C+.10*V

def infer_surface(features,base,planes,arm='surface'):
    z0,b0,F0,V0,D0=base
    zz=[]; bb=[]
    if arm=='no_neighbour': planes=[]
    for p in planes:
        local=p['z']+np.arange(-20,21)/4
        zlocal=local[(local>=457.)&(local<=758.)]
        zz.extend(zlocal)
        bb.extend([p['slopes']]*len(zlocal))
    if zz:
        F1,V1,D1=features(np.array(zz),np.array(bb))
        z,b,F,V,D=np.r_[z0,zz],np.vstack((b0,bb)),np.r_[F0,F1],np.r_[V0,V1],np.vstack((D0,D1))
    else:
        z,b,F,V,D=base
    C=continuity(z,planes)
    val=combine(F,C,V,arm)
    i=int(val.argmax())
    competitors=val[np.abs(z-z[i])>=4.]
    other=float(competitors.max(initial=0.))
    # Re-evaluate the actual warp for the proposed parabolic sub-grid maximum.
    def evaluate(a):
        q=np.atleast_1d(a)
        f,v,d=features(q,np.tile(b[i],(len(q),1)))
        c=continuity(q,planes)
        return combine(f,c,v,arm),f,c,v,d
    grid=np.clip(z[i]+np.arange(-4,5)/10.,457.,758.)
    q=evaluate(grid)[0]
    j=int(q.argmax()); a=float(grid[j])
    if 0<j<len(q)-1 and 457.<a<758.:
        l,m,r=q[j-1:j+2]
        h=l-2.*m+r
        if h < -1e-10:
            refined=float(np.clip(a+.1*np.clip(.5*(l-r)/h,-.5,.5),457.,758.))
            if evaluate(refined)[0][0]>q[j]:
                a=refined
    s,f,c,v,d=evaluate(a)
    margin=float(s[0]-other)
    log_odds=12.*(float(s[0])-.50)-2.*max(0.,.06-margin)
    return dict(z=a,accepted=bool(log_odds>=0),surface_score=float(expit(log_odds)),
                score=float(s[0]),margin=margin,photo=float(f[0]),continuity=float(c[0]),
                depth=float(v[0]),sorted_view_photo=d[0].tolist(),slopes=b[i].tolist())

def predict_one(row,P,images,cs,geo,ph):
    x,y=row['pixel_xy']
    inv=np.linalg.inv(P[0][:,:3])
    C=-inv@P[0][:,3]
    ray=inv@np.r_[x,y,1.]
    zz=457.+np.arange(6021)/20.
    old=legacy.infer(row['scene'],dict(row,objects=row['candidates']),cs,C,ray,zz,list(map(str,range(6))),[])
    z={k:old['z'][k] for k in ('ray2','ray3','bayes')}
    z['ref_photo']=float(ph[y,x]) if 457.<=ph[y,x]<=758. else None
    features,std=construct(x,y,P,images,cs,C,inv)
    grid=zz[::10]
    slopes=np.zeros((len(grid),2))
    base=(grid,slopes,*features(grid,slopes))
    diagnostics={}
    for step,arm in [(1,'surface'),(2,'step2'),(4,'step4')]:
        planes,count=neighbourhood(x,y,images[0],geo,ph,step,101+row['scene']*100000+x*100+y)
        res=infer_surface(features,base,planes)
        diagnostics[arm]=dict(planes=planes,count=count,decision=res)
        z[arm]=res['z'] if res['accepted'] else None
        if step==1:
            z['open']=res['z']
            for name in ['no_photo','no_neighbour']:
                ab=infer_surface(features,base,planes,name)
                diagnostics[name]=dict(decision=ab)
                z[name]=ab['z'] if ab['accepted'] else None
    return dict(scene=row['scene'],query=row['query'],pixel_xy=row['pixel_xy'],
                group=row['group'],z=z,texture_std=std,diagnostics=diagnostics)
def main():
    start=utc()
    pop=read(Path('population.json'))
    assert all(digest(p)==h for p,h in pop['hashes'].items())
    out={'original':[],'extra':[]}
    for pd in SOURCES:
        for ss,s in scene_map(ROOT/pd).items():
            obs=load_observations(s,pop['hashes'])
            for row in pop['rows']:
                if row['scene']!=int(ss): continue
                res=predict_one(row,*obs)
                out[row['group']].append(res)
            print(utc(),ss,{k:len(v) for k,v in out.items()},flush=True)
    assert len(out['original'])==114 and len(out['extra'])==255
    for k,f in [('original','predictions.json'),('extra','extra_predictions.json')]:
        write(f,dict(rows=out[k],started_utc=start,finished_utc=utc(),host=platform.node(),
                     python=sys.version,numpy=np.__version__,scipy=scipy.__version__))
    files=['PROTOCOL.md','prepare.py','population.json','predict.py','score.py','predictions.json','extra_predictions.json']
    write('seal.json',dict(utc=utc(),sha256={f:digest(f) for f in files}))
    print('sealed',digest('seal.json'))
if __name__=='__main__':
    main()
