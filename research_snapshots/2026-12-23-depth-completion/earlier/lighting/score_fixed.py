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
from scipy.spatial import cKDTree
from collections import Counter
def vertices(f):
    with f.open('rb') as fp:
        while True:
            line=fp.readline().strip()
            if line.startswith(b'element vertex'): n=int(line.split()[-1])
            if line==b'end_header':break
        assert f.stat().st_size-fp.tell()==27*n
        return np.fromfile(fp,dtype=[('pos','<f4',(3,)),('rest','u1',(15,))],count=n)['pos'].astype(float)
def grade(x):
    return 'missing' if x is None else 'good' if x<=1. else 'mid' if x<=5. else 'bad'

def scene(s):
    f=Path(REFS[s]['path'])
    assert sha(f)==REFS[s]['sha256']
    tree=cKDTree(vertices(f))
    ds=[arrays(n,s) for n in ('joint','geo','ps')]
    out=[]
    for row in PRED[s]:
        k=s,row['query']
        old=BEFORE[k]
        assert old['pixel_xy']==row['pixel_xy']
        r=ray(row['pixel_xy'])
        good=tree.query(CTR+GRID[:,None]*r,distance_upper_bound=1.0000001)[0]<=1.
        assert int(good.sum())==old['good_grid_count']
        xyz=CTR+GRID[good,None]*r
        votes=np.zeros((3,len(xyz),24),bool)
        for i,v in enumerate(VIEWS):
            u,w,z,ok=project(xyz,v)
            for j,d in enumerate(ds):
                m=d[v][w[ok],u[ok]].astype(float)
                votes[j,ok,i]=(m>0)&(abs(z[ok]-m)<=.01*m)
        counts=votes.sum(2)
        peak=counts.max(axis=1,initial=0)
        witness=[v for v,t in zip(VIEWS,votes[0,counts[0].argmax()]) if t] if peak[0] else []
        dist={a:None if z is None else float(tree.query(CTR+z*r)[0]) for a,z in row['z'].items()}
        labels={a:grade(d) for a,d in dist.items()}
        for a in set(labels)&set(old['bins'])-{'fallback'}:  # fallback uses a different policy this round
            assert labels[a]==old['bins'][a]
        hit=s in BASE and old['old_zero'] and old['max_new_at_good']==0
        out.append(dict(scene=s,query=k[1],pixel_xy=row['pixel_xy'],target80=bool(hit),
                original111=bool(s in BASE and old['old_zero']),good_grid_count=int(good.sum()),
                max_dense_at_good=old['max_dense_at_good'],max_aug_at_good=old['max_aug_at_good'],
                max_joint_at_good=int(peak[0]),max_geo_at_good=int(peak[1]),max_ps_at_good=int(peak[2]),
                new_support_views=witness,distance_mm=dist,bins=labels))
    print(utc(),s,len(out),flush=True)
    return out
def main():
    global BEFORE,REFS,PRED
    assert all(sha(f)==h for f,h in read("seal.json")['sha256'].items())
    start=utc()
    hist=read(LAST/'scores.json')
    BEFORE={(r['scene'],r['query']):r for r in hist['rows']}
    REFS={r['scene']:r for r in hist['references']}
    pred=read('predictions.json')['rows']
    PRED={s:[r for r in pred if r['scene']==s] for s in BASE+EXT}
    with concurrent.futures.ProcessPoolExecutor(3,mp_context=multiprocessing.get_context('fork')) as pool:
        scores=[r for group in pool.map(scene,BASE+EXT) for r in group]
    groups={'80':[r for r in scores if r['target80']],'111':[r for r in scores if r['original111']],
            '369':[r for r in scores if r['scene'] in BASE],'3450':[r for r in scores if r['scene'] in EXT]}
    assert [len(g) for g in groups.values()]==[80,111,369,3450]
    write('scores.json',dict(rows=scores,references=hist['references'],previous_hash=sha(LAST/'scores.json'),
                            started=start,finished=utc(),seal_sha256=sha('seal.json')))
    for name,g in groups.items():
        print(name, {n:[sum(r[f'max_{n}_at_good']>=i for r in g) for i in [1,2,3]] for n in ['dense','joint','geo','ps']})
        print({a:[sum(r['bins'][a]==b for r in g) for b in ['good','mid','bad','missing']] for a in g[0]['bins']})
if __name__=='__main__':main()
