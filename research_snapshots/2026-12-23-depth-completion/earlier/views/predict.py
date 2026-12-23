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

import concurrent.futures, multiprocessing
CAMS={int(k):{y:np.array(a[y],float) for y in ('K','P','C','Q')} for k,a in read('cameras.json').items()}
P0=CAMS[1]['P'];INV=np.linalg.inv(P0[:,:3]);CTR=-INV@P0[:,3]
GRID=457.+np.arange(6021)/20.
def ray(xy):return INV@np.r_[xy,1.]
def old_depth(path):
    with path.open('rb') as f:
        assert f.read(10)==b'800&600&1&'
        return np.fromfile(f,dtype='<f4').reshape(600,800)
def maps(s):
    def source(name,i):
        return np.load(Path(name)/f'scan{s}'/f'v{i:02d}.npy',mmap_mode='r')
    thin=[(i,source('thin',i)) for i in OLD]
    dense=[(i,source('depths',i)) for i in OLD+ADD]
    if s in EXT: return None,thin,dense
    sc=plan(s)
    legacy=[(i,old_depth(Path(sc['workspace'])/'stereo/depth_maps'/(f'rect_{i:03d}_3_r5000.png.photometric.bin'))) for i in OLD]
    return legacy,thin,dense
def residuals(xyz,views):
    out=np.full((len(views),len(xyz)),np.inf,dtype=float)
    for j,(v,d) in enumerate(views):
        cam=CAMS[v]
        y=(xyz-cam['C'])@cam['Q'].T
        a=y@cam['K'].T
        u,w=np.floor(a[:,:2]/a[:,2:]+.5).astype(int).T
        ok=(u>=0)&(u<800)&(w>=0)&(w<600)&(y[:,2]>0)
        obs=d[w[ok],u[ok]].astype(float)
        out[j,ok]=np.where(obs>0.,np.abs(y[ok,2]-obs)/np.maximum(obs,1e-10),np.inf)
    return out.T
def history():
    return read(PREV/'predictions.json')['rows']+read(PREV/'extra_predictions.json')['rows']

from scipy.ndimage import map_coordinates
from scipy.special import expit
sys.addaudithook(block)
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
        return f[:,:3]@np.array([.48,.38,.14]),.72*d[:,0]+.28*d[:,1],f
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

def ray_pick(err,xyz,arms,prefix):
    support=(err<=.01).sum(axis=1)
    quality=np.exp(-.5*(err/.005)**2).sum(axis=1)
    for need in (2,3):
        subset=np.flatnonzero(support>=need)
        arms[prefix+str(need)]=float(GRID[subset[np.argmax(quality[subset])]]) if len(subset) else None

def scene(s):
    legacy,thin,dense=maps(s)
    if s in BASE:
        tasks=[r for r in history() if r['scene']==s]
        combo=legacy+dense[6:]
        photos=[np.load(Path('images')/f'scan{s}'/f'v{i:02d}.npy').astype(float) for i in [1]+OLD+ADD]
        poses=[CAMS[v]['P'] for v in [1]+OLD+ADD]
    else:
        tasks=[dict(query=n,pixel_xy=[x,y]) for n,(x,y) in enumerate(( (x,y) for y in range(160,441,20) for x in range(180,621,20) ))]
    rows=[]
    for r in tasks:
        xy=r['pixel_xy']
        xyz=CTR+GRID[:,None]*ray(xy)
        d=residuals(xyz,dense)
        arms={}
        ray_pick(residuals(xyz,thin),xyz,arms,'thin')
        ray_pick(d,xyz,arms,'dense')
        extra={}
        if s in BASE:
            o=residuals(xyz,legacy)
            ray_pick(o,xyz,arms,'old')
            assert arms['old2']==r['z']['ray2'] and arms['old3']==r['z']['ray3'],(s,xy)
            ray_pick(np.c_[o,d[:,6:]],xyz,arms,'aug')
            arms['fallback']=arms['old3'] if arms['old3'] is not None else arms['aug3']
            for k in ['surface','bayes','open','no_photo','ref_photo']:
                arms['old_'+k]=r['z'][k]
            # Reuse the frozen reference-neighbour planes from the observation-only stage.
            features,std=construct(*xy,poses,photos,combo,CTR,INV)
            z=GRID[::10];slopes=np.zeros((len(z),2))
            base=(z,slopes,*features(z,slopes))
            fit=infer_surface(features,base,r['diagnostics']['surface']['planes'])
            arms['aug_surface']=fit['z'] if fit['accepted'] else None
            extra=dict(surface_fit=fit,texture_std=std)
        rows.append(dict(scene=s,query=r['query'],pixel_xy=xy,z=arms,**extra))
    print(utc(),s,len(rows),'done',flush=True)
    return rows
def main():
    start=utc()
    info=read('maps.json')['rows']
    assert len(info)==480 and all(sha(m['file'])==m['sha256'] for m in info)
    inputs={}
    for f in [PREV/'predictions.json',PREV/'extra_predictions.json']:
        inputs[str(f)]=sha(f)
        assert inputs[str(f)]==read(PREV/'seal.json')['sha256'][f.name]
    for s in BASE+EXT:
        path=Path('images')/f'scan{s}'
        inputs[str(path/'info.json')]=sha(path/'info.json')
        meta=read(path/'info.json')
        assert len(meta)==25
        for k,item in meta.items():
            assert sha(path/f'v{int(k):02d}.npy')==item['gray_sha']
        if s in BASE:
            sc=plan(s)
            for n in sc['source_names']:
                f=Path(sc['workspace'])/'stereo/depth_maps'/(n+'.photometric.bin')
                inputs[str(f)]=sha(f)
                assert inputs[str(f)]==read(PREV/'population.json')['hashes'][str(f)]
    with concurrent.futures.ProcessPoolExecutor(4,mp_context=multiprocessing.get_context('fork')) as ex:
        rows=[r for group in ex.map(scene,BASE+EXT) for r in group]
    assert len(rows)==3819 and len(set((r['scene'],r['query']) for r in rows))==3819
    write('predictions.json',dict(rows=rows,inputs=inputs,started=start,finished=utc(),primary='aug3'))
    files=['PROTOCOL.md','cameras.json','images.py','depth.py','maps.json','predict.py','predictions.json','score.py','validate.py','real/SampleSet.json','real/Rectified.json','source40.json']
    write('seal.json',dict(utc=utc(),sha256={f:sha(f) for f in files}))
    print('seal',sha('seal.json'))
if __name__=='__main__': main()
