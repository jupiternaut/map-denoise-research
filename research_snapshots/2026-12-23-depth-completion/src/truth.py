"""Compute high-confidence first-surface labels on a fixed optical grid.
Use truth.py dev for development only, truth.py exam only after sealing predictions.
The only cross-checks with historical outcomes are on the development set.
"""
from pathlib import Path
import json,sys,hashlib,concurrent.futures as cf,multiprocessing as mp,os
from collections import Counter
import numpy as np
from metric import errors
from scipy.spatial import cKDTree
from scipy.io import loadmat
from datetime import datetime,timezone
def now():return datetime.now(timezone.utc).isoformat()
def read(f):return json.loads(Path(f).read_bytes())
def sha(f):
    with open(f,'rb') as fd:return hashlib.file_digest(fd,'sha256').hexdigest()

assert len(sys.argv)==2 and sys.argv[1] in ('dev','exam')
mode=sys.argv[1]
L,DIR,F=map(Path,(os.environ['L'],os.environ['V'],os.environ['F']))
T=F/'holdout' if mode=='dev' else Path('exam')
assert read(T/'cameras.json')==read(L/'cameras.json')
cameras={int(i):np.array(r['P']) for i,r in read(L/'cameras.json').items()}
P=cameras[1]
C=-np.linalg.solve(P[:,:3],P[:,3])
views=[v for v in sorted(cameras) if v!=1]
grid=457+np.arange(6021)/20.
H=read(T/'refs.json')
test=[m['scene'] for m in H]

assert len(views)==24
if mode=='dev':
    assert sorted(test)==[21,63,118,122]
    masks=read(L/'mask_audit.json')['sources']
    files=[q for q in read(L/'scores.json')['references'] if q['scene'] not in (7,8)]
    assert len(files)==14
    for f in files:
        meta=next(i for i in masks if i['scene']==f['scene'])
        f.update(plane=meta['plane'],mask=meta['mask'],mask_sha256=meta['sha256'])
    files+=H
    historic=read(F/'scores.json')['rows']
else:
    assert not set(test)&{3,4,5,6,7,8,21,40,55,63,65,69,83,97,105,106,110,114,118,122}
    files=H
assert len(set(f['scene'] for f in files))==len(files)
assert all(f['plane'] and f['mask'] for f in files)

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

    def per_grid(xy):
        k=len(xy)
        assert xy.shape==(k,2)
        lab=dict(xy=xy,center=C,rays=np.zeros((k,3)),
                 offsets=np.zeros(k+1,np.int64),zref=np.full(k,np.nan),
                 tight=np.full(k,np.nan),loose=np.full(k,np.nan),
                 reason=np.full(k,'unknown',dtype='<U32'),frontgrid=np.zeros(k,int),
                 single_max=np.full(k,-1,int),ps_max=np.full(k,-1,int))
        groups=[]; queries=[]; counts=[]
        for i,u in enumerate(xy):
            group,zc,code=front(u,1.5)
            if code!='ok':
                lab['reason'][i]=code;continue
            if len(group)<3:
                lab['reason'][i]='few_observed';continue
            for radius,key in ((1.,'tight'),(2.,'loose')):
                gid,z,other=front(u,radius)
                if other=='ok' and len(gid)>=3:lab[key][i]=z
            if not any(abs(zc-lab[key][i])<=.5 for key in ('tight','loose')):
                lab['reason'][i]='unstable_radius';continue
            dvec=np.linalg.solve(P[:,:3],np.r_[u,1.])
            gg=C+grid[abs(grid-zc)<=1.,None]*dvec
            verts=pts[group]
            tube=gg[cKDTree(verts).query(gg)[0]<=1.]
            if not len(tube):
                lab['reason'][i]='unreachable';continue
            lab['rays'][i]=dvec
            lab['zref'][i]=zc
            lab['reason'][i]='ok'
            lab['frontgrid'][i]=len(tube)
            lab['offsets'][i+1]=len(verts)
            groups.append(verts)
            queries.append(tube)
            counts.append(len(tube))
        lab['offsets']=np.cumsum(lab['offsets'])
        valid=lab['valid']=lab['reason']=='ok'
        lab['points']=np.concatenate(groups) if groups else np.empty((0,3))
        if groups:
            all_tubes=np.concatenate(queries)
            first=np.r_[0,np.cumsum(counts)[:-1]]
            for target,inputs in (('single_max',depths),('ps_max',multi)):
                lab[target][valid]=np.maximum.reduceat(support(all_tubes,inputs),first)
        assert np.array_equal(valid,np.diff(lab['offsets'])>=3)
        assert np.array_equal(valid,lab['frontgrid']>0)
        assert np.array_equal(valid,np.isfinite(lab['zref']))
        for key in ('single_max','ps_max'):
            assert np.array_equal(valid,lab[key]>=0) and (lab[key]<=24).all()
        return lab
    checked=0
    if mode=='dev':
        # Match all usable previous strict labels and prior depths to 1e-7 mm.
        rows=[r for r in historic if r['scene']==s and r['strict'] is not None]
        if rows:
            legacy=per_grid(np.array([r['xy'] for r in rows]))
            methods=list(rows[0]['z'])
            z=np.array([[r['z'][key] or 0. for key in methods] for r in rows])
            e=errors(legacy,z)
            for j in np.flatnonzero(legacy['valid']):
                r=rows[j]
                assert abs(legacy['zref'][j]-r['front'])<=1.e-8
                assert legacy['frontgrid'][j]==r['frontgrid']
                assert bool(legacy['single_max'][j]==0)==r['zero']
                assert legacy['ps_max'][j]==r['ps_support']
                for h,key in enumerate(methods):
                    ref=r['strict'][key]
                    if ref is None:assert np.isinf(e[j,h])
                    else:assert abs(e[j,h]-ref)<1.e-7
                checked+=1
    src=Path('grid')/f'{s}.json'
    xy=np.asarray(read(src),int).reshape(-1,2)
    assert len(np.unique(xy,axis=0))==len(xy)
    lab=per_grid(xy)
    valid=lab['valid']
    dest=Path('truth')/f'{s}.npz'
    with open(dest,'xb') as out:
        np.savez(out,**lab)
    report=dict(scene=s,all=len(xy),valid=int(valid.sum()),single_zero=int((lab['single_max']==0).sum()),
                ps_zero=int((lab['ps_max']==0).sum()),both_zero=int(((lab['single_max']==0)&(lab['ps_max']==0)).sum()),
                checked=checked,counts=dict(Counter(lab['reason'].tolist())),grid_sha=sha(src),output_sha=sha(dest),
                plane_sha=sha(f['plane']),mask_sha=sha(f['mask']),ply_sha=sha(f['path']))
    print(now(),{k:v for k,v in report.items() if not k.endswith('_sha')},flush=True)
    return report
if __name__=='__main__':
    Path('truth').mkdir(exist_ok=True)
    start=now()
    print(start,'starting',mode,'metric.py',sha('metric.py'),'truth.py',sha('truth.py'))
    with cf.ProcessPoolExecutor(2,mp_context=mp.get_context('fork')) as ex:
        results=list(ex.map(scene,files))
    totals={k:sum(r[k] for r in results) for k in ('all','valid','single_zero','ps_zero','both_zero','checked')}
    if mode=='dev':assert totals['checked']>0
    with open(Path('truth')/(mode+'.json'),'x') as out:
        json.dump(dict(mode=mode,start=start,finish=now(),totals=totals,results=results,
                       truth_sha=sha('truth.py'),metric_sha=sha('metric.py')),out,indent=2,allow_nan=False)
    print(now(),mode,'done',totals)

