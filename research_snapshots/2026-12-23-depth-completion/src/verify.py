"""Post-seal independent recheck. No import of truth.py, metric.py or the scorer."""
from pathlib import Path
from datetime import datetime,timezone
from scipy.spatial import cKDTree
from scipy.io import loadmat
import json,hashlib
import numpy as np
def now():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    with open(p,'rb') as fh:return hashlib.file_digest(fh,'sha256').hexdigest()
if not __debug__:raise RuntimeError('Run without -O to keep checks enabled')
assert Path('sealed.json').is_file() and Path('truth/exam.json').is_file()
frozen=read('frozen.json');sealed=read('sealed.json');labels=read('truth/exam.json')
assert sealed['frozen']==sha('frozen.json')
assert datetime.fromisoformat(sealed['time'])<=datetime.fromisoformat(labels['start'])
for records in (frozen['files'],sealed['outputs']):
    for p,h in records.items():assert sha(p)==h,p
refs={f['scene']:f for f in read('exam/refs.json')}
T={m['scene']:m for m in labels['results']}
assert set(refs)==set(frozen['test'])==set(T)
cameras=read('exam/cameras.json')
views=sorted(map(int,cameras))
assert len(views)==25 and views[0]==1
cams=np.stack([cameras[str(k)]['P'] for k in views])
M=np.vstack((cams[0],[0.,0.,0.,1.]))
inv=np.linalg.inv(M)
seed=465029
def unproject(u,z):
    z=np.asarray(z).reshape(-1)
    xyz=np.column_stack((z*u[0],z*u[1],z,np.ones(len(z))))@inv.T
    return xyz[:,:3]
def exact_selection(f,xy):
    for k in ['path','mask','plane']:assert sha(f[k])==f[('' if k=='path' else k+'_')+'sha256']
    with open(f['path'],'rb') as fp:
        while True:
            line=fp.readline()
            assert len(line)
            if line.strip()==b'end_header':break
        pts=np.fromfile(fp,dtype=np.dtype({'names':['coord'],'formats':[('f4',3)],'offsets':[0],'itemsize':27}))['coord'].astype('d')
    plane=loadmat(f['plane'])['P'].flatten()
    mask=loadmat(f['mask'])
    mat=mask['ObsMask']
    screen=pts@M[:3,:3].T+M[:3,3]
    pix=screen[:,:2]/screen[:,2:]
    # Invert the original search: assign each vertex to its nearest audit query.
    # Retain all 2px neighbors even if the sampling grid has overlapping disks.
    hit=[];key=[];dist=[]
    tree=cKDTree(xy)
    for lo in range(0,len(pix),125000):
        chunk=pix[lo:lo+125000]
        d0,_=tree.query(chunk,distance_upper_bound=2.00000001)
        near=np.flatnonzero(np.isfinite(d0))
        if not len(near):continue
        sub=chunk[near]
        neighbors=tree.sparse_distance_matrix(cKDTree(sub),2.00000001,output_type='coo_matrix')
        hit.append(lo+near[neighbors.col]);key.append(neighbors.row);dist.append(neighbors.data)
    hit=np.concatenate(hit);key=np.concatenate(key);dist=np.concatenate(dist)
    z=screen[hit,2];pts=pts[hit].copy()
    idx=np.floor((pts-mask['BB'][0])/mask['Res'].item()+.5).astype('i8')
    obs=((idx>=0)&(idx<mat.shape)).all(1)
    obs[obs]=mat[tuple(idx[obs].T)]>0
    obs&=(pts@plane[:3]>-plane[-1])
    def front(j,r):
        use=np.flatnonzero((key==j)&(dist<=r))
        use=use[np.argsort(z[use])]
        breaks=np.r_[0,np.where(np.diff(z[use])>2.)[0]+1,len(use)]
        for a,b in zip(breaks[:-1],breaks[1:]):
            ids=use[a:b]
            if b-a<3 or min(dist[ids])>.9:continue
            w=np.exp(-dist[ids]**2/.72)
            pick=ids[np.flatnonzero(np.cumsum(w)>=w.sum()/2)[0]]
            keep=ids[obs[ids]]
            if not obs[pick] or len(keep)<3:break
            return z[pick],pts[keep]
        return np.inf,None
    out=[]
    for j in range(len(xy)):
        ref,v=front(j,1.5)
        assert v is not None
        assert min(abs(ref-front(j,r)[0]) for r in [1.,2.])<=.5
        out.append((ref,v))
    return out
def votes(xyz,depths):
    proj=np.einsum('ijk,nk->inj',cams[1:],np.column_stack([xyz,np.ones(len(xyz))]))
    uv=(proj[:,:,:2]/proj[:,:,2:]+.5)//1.
    u,v=uv.astype(int).transpose(2,0,1)
    inside=(u>=0)&(v>=0)&(u<800)&(v<600)&(proj[:,:,2]>0)
    d=depths[np.arange(24)[:,None],v.clip(0,599),u.clip(0,799)].astype(float)
    support=inside&(d>0)&(np.abs(proj[:,:,2]/np.maximum(d,1e-20)-1)<=.01)
    return int(support.sum(0).max())
def analyze(s):
    src=f'truth/{s}.npz'
    assert sha(src)==T[s]['output_sha']
    pred=f'pred/{s}.npz'
    assert sha(pred)==sealed['outputs'][pred]
    with np.load(src,allow_pickle=False) as fp:t=dict(fp)
    with np.load(pred,allow_pickle=False) as fp:
        xy=fp['xy'];names=fp['names'].astype(str).tolist();z=fp['z'].astype('d')
    assert np.array_equal(t['xy'],xy) and np.array_equal(xy,read(f'grid/{s}.json'))
    assert 'hit' in names[:19] and len(names)==len(set(names)) and len(names)>=19
    assert np.isfinite(z).all() and (z>=0).all() and z.shape==(len(xy),len(names))
    valid=t['valid'].astype(bool)
    single=t['single_max']==0
    seven=t['ps_max']==0
    assert np.array_equal(valid,t['reason']=='ok') and not ((single|seven)&~valid).any()
    errors=np.full_like(z,np.inf)
    for i in np.flatnonzero(valid):
        a,b=t['offsets'][i:i+2]
        verts=t['points'][a:b];ref=t['zref'][i]
        assert len(verts)>=3
        world=unproject(xy[i],z[i])
        # Independent Euclidean metric via spatial tree for all rows and methods.
        errors[i]=np.maximum(cKDTree(verts).query(world)[0],np.abs(z[i]-ref))
    assert np.isfinite(errors[valid]).all()
    errors[z==0]=np.inf
    empty7=seven&(z[:,names.index('hit')]==0)
    oracle7=seven&np.any(errors[:,:19]<=1.,axis=1)
    # Stratify on zero status. Supplement with a random sample from each new subgroup.
    rng=np.random.default_rng(seed+s)
    ids=[]
    for k in range(4):
        pool=np.flatnonzero(valid&(single==(k%2==1))&(seven==(k//2==1)))
        ids.extend(rng.choice(pool,min(36,len(pool)),replace=False).tolist())
    for g in [empty7,oracle7]:
        pool=np.flatnonzero(g)
        ids.extend(rng.choice(pool,min(24,len(pool)),replace=False).tolist())
    ids=list(dict.fromkeys(ids))
    maps=[np.stack([np.load(f'exam/{folder}/scan{s}/v{v:02}.npy') for v in views[1:]]) for folder in ['depths','ps']]
    refgrid=np.arange(9140,15161)/20.
    audit=[]
    if ids:
        raw=exact_selection(refs[s],xy[ids])
        assert len(raw)==len(ids)
        for i,(r,q) in zip(ids,raw):
            a,b=t['offsets'][i:i+2];verts=t['points'][a:b]
            assert abs(r-t['zref'][i])<1e-8 and len(q)==len(verts)
            assert cKDTree(verts).query(q)[0].max()<1e-8
            screen=unproject(xy[i],refgrid)
            gridok=(np.abs(refgrid-r)<=1)&(cKDTree(q).query(screen)[0]<=1.)
            assert gridok.sum()==t['frontgrid'][i] and gridok.any()
            single_max,ps_max=[votes(screen[gridok],dep) for dep in maps]
            assert single_max==t['single_max'][i] and ps_max==t['ps_max'][i]
            # Separate brute force norm against raw points, including each method.
            world=unproject(xy[i],z[i])
            err=np.maximum(np.linalg.norm(world[:,None]-q[None,:],axis=2).min(1),np.abs(z[i]-r))
            active=z[i]>0
            assert np.allclose(err[active],errors[i,active],rtol=0.,atol=1.e-8)
            assert np.array_equal(active&(err<=1.),errors[i]<=1.)
            assert np.array_equal(active&(err>5.),active&(errors[i]>5.))
            assert empty7[i]==(ps_max==0 and not active[names.index('hit')])
            assert oracle7[i]==(ps_max==0 and any(active[:19]&(err[:19]<=1.)))
            audit.append([int(i),*map(int,xy[i]),single_max,ps_max,int(empty7[i]),int(oracle7[i])])
    def stats(m):
        correct=(errors[m]<=1.).sum(0)
        gross=((errors[m]>5.)&(z[m]>0)).sum(0)
        empty=(z[m]==0).sum(0)
        assert (correct+gross+empty<=m.sum()).all()
        return {k:[int(m.sum()),int(c),int(g),int(e)] for k,c,g,e in zip(names,correct,gross,empty)}
    counts=dict(all=stats(valid),single=stats(single),seven=stats(seven),both=stats(single&seven),
                empty7=stats(empty7),oracle7=stats(oracle7))
    print(now(),s,len(ids),{k:v['hit'] for k,v in counts.items()},flush=True)
    return dict(scene=s,counts=counts,audit=audit)
start=now()
results=[analyze(s) for s in frozen['test']]
names=list(results[0]['counts']['all'])
assert all(list(rec['counts']['all'])==names for rec in results)
totals={}
for g in results[0]['counts']:
    totals[g]={m:np.sum([rec['counts'][g][m] for rec in results],axis=0).tolist() for m in names}
    print(g,totals[g])
a=np.array([row for rec in results for row in rec['audit']]).reshape(-1,7)
audit=dict(all=len(a),single=int((a[:,3]==0).sum()),seven=int((a[:,4]==0).sum()),both=int((a[:,3:5]==0).all(1).sum()),
           neither=int((a[:,3:5]>0).all(1).sum()),empty7=int(a[:,5].sum()),oracle7=int(a[:,6].sum()))
with open('verified.json','x') as fp:
    json.dump(dict(start=start,end=now(),seed=seed,run_sha=sha('verify.py'),truth_sha=sha('truth/exam.json'),seal_sha=sha('sealed.json'),
                   fields=['eligible','correct','gross','empty'],candidates=names[:19],methods=names,
                   sampler='scan x joint zero status, up to 36 per stratum plus up to 24 per extra subgroup, deduplicated',
                   sample_fields=['row','x','y','single_max','ps_max','empty7','oracle7'],
                   audit=audit,totals=totals,results=results,status='PASS'),fp,indent=2)
print('PASS',now(),audit)

