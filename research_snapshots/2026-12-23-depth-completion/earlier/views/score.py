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
    legacy,thin,dense=maps(s)
    if s in BASE:
        f,=(R/RUNS[(s-3)//2]/'references').glob(f'**/stl{s:03d}_total.ply')
    else:
        f,=(R.parent/'datasets').glob(f'*confirmation*/evaluation_only/scan{s}/stl{s:03d}_total.ply')
    tree=cKDTree(vertices(f))
    meta=dict(scene=s,path=str(f),sha256=sha(f),points=tree.n)
    scores=[]
    for r in PRED[s]:
        xy=r['pixel_xy']
        b=ray(xy)
        # Evaluate every valid grid depth. No votes across alternative depths are added.
        line=CTR+GRID[:,None]*b
        good=tree.query(line,distance_upper_bound=1.00000001,workers=1)[0]<=1.
        pos=line[good]
        def votes(src):
            return (residuals(pos,src)<=.01).sum(axis=1)
        d=(residuals(pos,dense)<=.01)
        more=d[:,6:]
        new=more.sum(axis=1)
        a=votes(thin)
        orig=votes(legacy) if s in BASE else a
        best=lambda x:int(x.max(initial=0))
        reachable=bool(good.any())
        dist={k:(None if z is None else float(tree.query(CTR+z*b)[0])) for k,z in r['z'].items()}
        chosen=r['z']['aug3' if s in BASE else 'dense3']
        at_pred=None
        if chosen is not None:
            pt=CTR+chosen*b
            use=(legacy+dense[6:]) if s in BASE else dense
            mask=residuals(np.array([pt]),use)[0]<=.01
            at_pred=[i for supported,(i,_) in zip(mask,use) if supported]
            assert len(at_pred)>=3
        scores.append(dict(scene=s,query=r['query'],pixel_xy=xy,distance_mm=dist,bins={k:grade(v) for k,v in dist.items()},
                       good_grid_count=int(good.sum()),old_zero=reachable and best(orig)==0,
                       thin_zero=reachable and best(a)==0,max_new_at_good=best(new),max_old_at_good=best(orig),
                       max_dense_at_good=best(d.sum(axis=1)),max_thin_at_good=best(a),
                       max_aug_at_good=best(new+orig) if s in BASE else None,
                       new_ids_best=[i for i,q in zip(ADD,more[new.argmax()]) if q] if len(pos) else [],
                       support_at_primary=at_pred))
    print(utc(),s,len(scores),flush=True)
    return scores,meta
def main():
    assert all(sha(f)==v for f,v in read("seal.json")["sha256"].items())
    start=utc()
    global PRED
    items=read('predictions.json')['rows']
    PRED={s:[r for r in items if r['scene']==s] for s in BASE+EXT}
    with concurrent.futures.ProcessPoolExecutor(3,mp_context=multiprocessing.get_context('fork')) as ex:
        results=list(ex.map(scene,BASE+EXT))
    rows=[r for group,_ in results for r in group]
    hist={(r['scene'],r['query']):r for f in ('scores.json','extra_scores.json') for r in read(PREV/f)['rows']}
    for r in rows:
        if r['scene'] not in BASE:continue
        old=hist[r['scene'],r['query']]
        assert r['good_grid_count']==old['good_grid_count'] and r['max_old_at_good']==old['max_votes_at_correct_grid']
        for k,j in [('old2','ray2'),('old3','ray3'),('old_surface','surface'),('old_bayes','bayes')]:
            assert r['bins'][k]==old['bins'][j]
    zeros=[r for r in rows if r['scene'] in BASE and r['old_zero']]
    assert len(zeros)==111
    write('scores.json',dict(rows=rows,references=[m for _,m in results],start=start,finish=utc(),seal_sha256=sha('seal.json')))
    for label,g in [('111',zeros),('369',rows[:369]),('extra',rows[369:]),('extra_zero',[r for r in rows[369:] if r['thin_zero']])]:
        print(label,len(g),'new',dict(Counter(r['max_new_at_good'] for r in g)))
        print({a:dict(Counter(r['bins'][a] for r in g)) for a in g[0]['bins']})
if __name__=='__main__': main()
