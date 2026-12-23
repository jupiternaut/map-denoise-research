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

import concurrent.futures, multiprocessing
CAMS={int(k):{y:np.array(a[y],float) for y in ('K','P','C','Q')} for k,a in read('cameras.json').items()}
P0=CAMS[1]['P'];INV=np.linalg.inv(P0[:,:3]);CTR=-INV@P0[:,3]
GRID=457.+np.arange(6021)/20.
def ray(xy):return INV@np.r_[xy,1.]

def arrays(name,s,views=VIEWS):
    return {v:np.load(viewpath(name,s,v),mmap_mode='r') for v in views}
def project(xyz,v):
    cam=CAMS[v]
    a=(xyz-cam["C"])@cam["Q"].T
    p=a@cam['K'].T
    u,w=np.floor(p[:,:2]/p[:,2:]+.5).astype(int).T
    ok=(u>=0)&(u<800)&(w>=0)&(w<600)&(a[:,2]>0)
    return u,w,a[:,2],ok

sys.addaudithook(block)
def metrics(z,depth):
    resid=np.abs(depth-z)/np.maximum(depth,1e-7)
    return (depth>0)&(resid<=.01),np.exp(-.5*(resid/.005)**2)
def hypotheses(xy,ds,norms):
    x,y=xy
    rn=norms[1][:,y,x].astype(float)/126.
    xyz=CTR+GRID[:,None]*ray(xy)
    names=['light','geo','ps','full']
    votes=np.zeros((len(GRID),3),np.int16)
    sums=np.zeros((len(GRID),4))
    for v in OLD+ADD:
        u,w,z,ok=project(xyz,v)
        sel=np.flatnonzero(ok)
        if not len(sel):continue
        a=w[sel];b=u[sel]
        obs=np.stack([d[v][a,b] for d in ds],axis=1).astype(float)
        count,quality=metrics(z[sel,None],obs)
        votes[sel]+=count
        sums[sel,:3]+=quality
        weigh=1.
        if rn[3]>.0:
            sn=norms[v][:,a,b].T.astype(float)/126.
            cos=np.clip(sn[:,:3]@rn[:3],-1.,1.)
            weigh=1.-.5*rn[3]*sn[:,3]*(1.-np.exp(-(1.-cos)/.12))
        sums[sel,3]+=weigh*quality[:,2]
    result={};diag={}
    for k,name in enumerate(names):
        for need in ([2,3] if k==3 else [3]):
            valid=np.flatnonzero(votes[:,min(k,2)]>=need)
            idx=valid[sums[valid,k].argmax()] if len(valid) else None
            label=name+str(need)
            result[label]=None if idx is None else float(GRID[idx])
            if name=='full' and need==3:
                diag['selected_votes']=0 if idx is None else int(votes[idx,2])
    diag['reference_normal_weight']=float(rn[3])
    return result,diag
def scene(s):
    imgs=loadframes(s,1)
    ds=[arrays(n,s) for n in ('joint','geo','ps')]
    normals=arrays('normal',s,[1]+VIEWS)
    out=[]
    for old in TASKS[s]:
        x,y=old['pixel_xy']
        z,diag=hypotheses((x,y),ds,normals)
        a=old['z']
        z['dense3']=a['dense3'];z['dense2']=a['dense2']
        z['fallback']=a['dense3'] if a['dense3'] is not None else z['full3']
        if s in BASE:
            for k in ['aug3','aug_surface']:z[k]=a[k]
        patch=imgs[:,y-3:y+4,x-3:x+4]
        center=imgs[:,y,x]
        diag.update(patch_mean=patch.mean((1,2)).tolist(),patch_std=patch.std((1,2)).tolist(),
            center=center.tolist(),useful_lights=int(((center>6)&(center<250)).sum()))
        out.append(dict(scene=s,query=old['query'],pixel_xy=[x,y],z=z,diagnostics=diag))
    print(utc(),'predicted',s,len(out),flush=True)
    return out
if __name__=='__main__':
    start=utc()
    assert sha(LAST/'predictions.json')==read(LAST/'seal.json')['sha256']['predictions.json']
    data=read(LAST/'predictions.json')['rows']
    TASKS={s:[r for r in data if r['scene']==s] for s in BASE+EXT}
    stereo=read('stereo.json')['records']
    cal=read('calibration.json')['records']
    assert len(stereo)==len(cal)==400
    for m,c in zip(stereo,cal):
        s,v=m['scene'],m['view']
        assert c['scene']==s and c['view']==v
        assert sha(viewpath('joint',s,v))==m['sha256']
        assert sha(viewpath('photos',s,v))==m['input_sha']
        assert all(sha(viewpath(n,s,v))==h for n,h in c['hashes'].items())
    with concurrent.futures.ProcessPoolExecutor(4,mp_context=multiprocessing.get_context('fork')) as ex:
        rows=[r for group in ex.map(scene,BASE+EXT) for r in group]
    assert len(rows)==3819 and len({(r['scene'],r['query']) for r in rows})==3819
    write('predictions.json',dict(rows=rows,started=start,finished=utc(),primary='full3',
          old_predictions_sha256=sha(LAST/'predictions.json')))
    files=['PROTOCOL.md','cameras.json','light_inputs.py','stereo.py','stereo.json','normal.py','calibration.json',
           'predict.py','predictions.json','score.py','validate.py']+[f'photos/scan{s}/all.json' for s in BASE+EXT]
    write('seal.json',dict(utc=utc(),sha256={f:sha(f) for f in files}))
    print('sealed',sha('seal.json'))
