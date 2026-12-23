"""Reference-only scoring, deliberately separate from the CUDA prediction program."""
from pathlib import Path
import json,sys,hashlib,concurrent.futures as cf,multiprocessing as mp,math
import numpy as np
from scipy.spatial import cKDTree
from scipy.io import loadmat
from datetime import datetime,timezone
def now():return datetime.now(timezone.utc).isoformat()
def read(f):return json.loads(Path(f).read_bytes())
def sha(f):
    with open(f,'rb') as fd:return hashlib.file_digest(fd,'sha256').hexdigest()
def save(f,d):
    with open(f,'x') as fd:json.dump(d,fd,indent=1,allow_nan=False)
def ix(f):return {(r['scene'],r['query']):r for r in read(f)['rows']}
L,DIR=[Path(a) for a in sys.argv[1:3]]
T=Path('holdout')
for lock in ['lock.json','seal.json','eval_lock.json']:
    assert all(sha(f)==h for f,h in read(lock).items())
old=ix(L/'scores.json')
new=ix('predictions.json')
cameras={int(i):np.array(r['P']) for i,r in read(L/'cameras.json').items()}
P=cameras[1]
C=-np.linalg.solve(P[:,:3],P[:,3])
views=[v for v in sorted(cameras) if v!=1]
grid=457+np.arange(6021)/20.
H=read(T/'refs.json')
test=[m['scene'] for m in H]
assert test==[21,63,118,122]
files=read(L/'scores.json')['references']
for f in files:
    meta=next(i for i in read(L/'mask_audit.json')['sources'] if i['scene']==f['scene'])
    f.update(plane=meta['plane'],mask=meta['mask'],mask_sha256=meta['sha256'])
polygons={int(i):[p] for n in [6,10] for i,p in read(f'silhouettes{n}.json').items()}
polygons.update({int(i):p for i,p in read('silhouettes4.json').items()})
def inset(s,x,y):
    best=-1e5
    for ring in polygons[s]:
        dist=1e6
        inside=False
        for (a,b),(c,d) in zip(ring,ring[1:]+ring[:1]):
            if (b>y)!=(d>y) and x<a+(y-b)*(c-a)/(d-b):inside=not inside
            r=max(0,min(1,((x-a)*(c-a)+(y-b)*(d-b))/((c-a)**2+(d-b)**2)))
            dist=min(dist,math.hypot(x-a-r*(c-a),y-b-r*(d-b)))
        best=max(best,dist if inside else -dist)
    return best
def support(pts,depths):
    ct=np.zeros(len(pts),int)
    if not len(ct):return ct
    for i,d in zip(views,depths):
        Q=cameras[i]
        p=pts@Q[:,:3].T+Q[:,3]
        u,v=np.floor(p[:,:2]/p[:,2:]+.5).astype(int).T
        ok=(u>=0)&(v>=0)&(u<800)&(v<600)&(p[:,2]>0)
        val=d[v[ok],u[ok]].astype(float)
        ct[ok]+=(val>0)&(abs(p[ok,2]-val)<=.01*val)
    return ct
def scene(f):
    s=f['scene']
    assert sha(f['path'])==f['sha256'] and sha(f['mask'])==f['mask_sha256']
    if f.get('plane_sha256'):assert sha(f['plane'])==f['plane_sha256']
    with open(f['path'],'rb') as fd:
        while True:
            line=fd.readline().strip()
            if line.startswith(b'element vertex'):n=int(line.split()[-1])
            if line==b'end_header':break
            assert line
        assert Path(f['path']).stat().st_size-fd.tell()==n*27
        pts=np.fromfile(fd,dtype=[('x','<f4',3),('r','u1',15)])['x'].astype(float)
    view=pts@P[:,:3].T+P[:,3]
    zs=view[:,2].copy()
    assert zs.min()>0.
    pixels=np.ascontiguousarray(view[:,:2]/zs[:,None]);del view
    tree=cKDTree(pts,leafsize=36,balanced_tree=False)
    uvtree=cKDTree(pixels,leafsize=32,balanced_tree=False)
    plane=loadmat(f['plane'])['P'].flatten() if f['plane'] else None
    layer=np.ones(len(pts),bool) if plane is None else (pts@plane[:3]+plane[3]>0)
    mask=loadmat(f['mask']);box=mask['BB'][0];res=mask['Res'].item();M=mask['ObsMask']
    def observed(xx):
        i=np.floor((xx-box)/res+.5).astype(int)
        inside=(i>=0).all(1)&(i<np.array(M.shape)).all(1)
        inside[inside]=M[tuple(i[inside].T)].astype(bool)
        return inside
    single=T if s in test else DIR
    depths=[np.load(single/f'depths/scan{s}/v{v:02}.npy',mmap_mode='r') for v in views]
    multi=[np.load((T if s in test else L)/f'ps/scan{s}/v{v:02}.npy',mmap_mode='r') for v in views]
    def front(u,radius):
        idx=np.asarray(uvtree.query_ball_point(u,radius),dtype=int)
        if not len(idx):return None,None,'no_sample'
        idx=idx[np.argsort(zs[idx])]
        for group in np.split(idx,np.flatnonzero(np.diff(zs[idx])>2.)+1):
            if len(group)<3:continue
            d=np.linalg.norm(pixels[group]-u,axis=1)
            if d.min()>.9:continue
            cdf=np.cumsum(np.exp(-.5*(d/.6)**2))
            center=group[np.searchsorted(cdf,cdf[-1]*.5)]
            if not layer[center]:return None,None,'support_plane'
            if not observed(pts[[center]])[0]:return None,None,'outside_observed'
            group=group[layer[group]&observed(pts[group])]
            return group,float(zs[center]),'ok'
        return None,None,'thin_or_edge'
    out=[]
    for k,r in new.items():
        if k[0]!=s:continue
        u=np.array(r['pixel_xy'])
        dvec=np.linalg.solve(P[:,:3],np.r_[u,1.])
        margin=inset(s,*u)
        edge=k==(3,1231)
        role='uncertain' if edge or abs(margin)<3. else ('object' if margin>=3 else 'background')
        gridxyz=C+grid[:,None]*dvec
        good=tree.query(gridxyz,distance_upper_bound=1.00000001)[0]<=1.
        counts=support(gridxyz[good],depths)
        if s not in test:
            assert r['pixel_xy']==old[k]['pixel_xy'] and int(good.sum())==old[k]['good_grid_count']
            assert int(counts.max(initial=0))==old[k]['max_dense_at_good']
        zv=r['z']
        outkeys=[key for key in zv if zv[key] is not None]
        outz=np.array([zv[key] for key in outkeys])
        xyz=C+outz[:,None]*dvec
        def distances(dd):
            return {name:float(dd[outkeys.index(name)]) if name in outkeys else None for name in zv}
        raw=distances(tree.query(xyz)[0])
        if s not in test:
            for a,b in [('full','full3'),('dense','dense3')]:
                if raw[a] is not None:assert abs(raw[a]-old[k]['distance_mm'][b])<1.e-6
        result=dict(scene=s,query=k[1],xy=r['pixel_xy'],group='new' if s in test else 'base' if s<9 else 'ext',
                    target=bool(k in old and old[k]['target80']),z=zv,diag=r['diag'],raw=raw,
                    oldgrid=int(good.sum()),single_max=int(counts.max(initial=0)),margin=margin,role=role,
                    plane=bool(f['plane']),label=None,front=None,strict=None,nearest=None,frontgrid=0,zero=None,
                    ps_support=None,axial=None,loose=None,tight=None)
        for rad,tag in [(1.5,'strict'),(1.,'tight'),(2.,'loose')]:
            ids,zc,code=front(u,rad)
            if tag=='strict':result.update(label=code,front=zc)
            if ids is None:continue
            local=cKDTree(pts[ids])
            d=local.query(xyz)[0]
            axial=abs(outz-zc)
            result[tag]=distances(np.maximum(d,axial))
            if tag=='strict':
                take=abs(grid-zc)<=1.
                gg=gridxyz[take]
                tube=gg[local.query(gg)[0]<=1.]
                result.update(nearest=distances(d),axial=distances(axial),frontgrid=len(tube),
                  zero=bool(len(tube)>0 and support(tube,depths).max(initial=0)==0),
                  ps_support=int(support(tube,multi).max(initial=0)))
        out.append(result)
    print(now(),s,len(out),'scored',flush=True)
    return out
if __name__=='__main__':
    start=now()
    with cf.ProcessPoolExecutor(3,mp_context=mp.get_context('fork')) as ex:
        data=sum(ex.map(scene,files+H),[])
    assert len(data)==len(new)==5199 and sum(r['target'] for r in data)==80
    save('scores.json',dict(start=start,finish=now(),seal=sha('seal.json'),eval_lock=sha('eval_lock.json'),rows=data))
    print(now(),'done',len(data))
