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

from scipy.optimize import minimize_scalar
from scipy.special import ndtr
from scipy.signal import fftconvolve, find_peaks
from collections import Counter

def guard(event, args):
    if event=='open' and isinstance(args[0], (str,bytes)):
        name = str(args[0]).lower()
        if any(x in name for x in ('/references/', '.ply', '.mat', 'data.json', 'scores.json', 'verify.json')):
            raise PermissionError(name)

sys.addaudithook(guard)
def depth(p):
 with p.open("rb") as f:
  t=b''
  while t.count(b'&')<3:t+=f.read(1)
  w,h,c=map(int,t.split(b'&')[:3]);assert c==1
  return np.fromfile(f,dtype='<f4').reshape(h,w)

def observe(X,cs):
    errors, residuals = [], []
    for rot,cen,K,D in cs:
        y=(X-cen)@rot.T
        z=y[:,2]
        a=y@K.T
        u,v=np.floor(a[:,:2]/a[:,2:3]+.5).astype(int).T
        ok=(u>=0)&(v>=0)&(u<D.shape[1])&(v<D.shape[0])&(z>0)
        d=np.full(len(z),np.nan)
        d[ok]=D[v[ok],u[ok]]
        valid = (d>0)&np.isfinite(d)
        err = np.full(len(z),np.inf)
        t = np.full(len(z),np.nan)
        err[valid] = abs(z[valid]-d[valid])/d[valid]
        t[valid] = np.log(d[valid]/z[valid])
        errors.append(err)
        residuals.append(t)
    return np.array(errors).T, np.array(residuals).T

def evaluate_grid(err,grid):
    # Observation-only decision. None omits the point, no reference distance is available.
    k=(err<=.01).sum(axis=1)
    robust=np.exp(-.5*(err/.005)**2).sum(axis=1)
    ys={}
    for minv in (2,3):
        subset=np.flatnonzero(k>=minv)
        ys[str(minv)]=None if not len(subset) else int(subset[np.argmax(robust[subset])])
    return k,ys


def likelihood(t, occ):
    good = np.isfinite(t)
    x = np.where(good, t, 0.)
    b = 1/(np.pi*.12*(1+(x/.12)**2))
    visible = .4*np.exp(-.5*(x/.0035)**2)/(.0035*np.sqrt(2*np.pi)*b)
    hidden = .8*ndtr(-x/.004) if occ else np.zeros_like(x)
    other = np.full_like(x,.2 if occ else .6)
    parts = np.stack((visible,hidden,other),axis=-1)
    denom = parts.sum(-1)
    return np.where(good,denom,1.), np.where(good[...,None],parts/denom[...,None],np.nan)

def posterior(t,occ):
    ll = np.log(likelihood(t,occ)[0]).sum(axis=1)
    density = np.exp(ll-ll.max())
    mass = density.copy()
    mass[[0,-1]] *= .5
    return mass/mass.sum(),density

def maxima(y,eligible):
    y = np.where(eligible,y,-np.inf)
    indices = find_peaks(np.r_[-np.inf,y,-np.inf])[0]-1
    return indices[np.argsort(-y[indices],kind='stable')]

def decode(grid,k,w,density,reproject):
    # A projective-depth posterior kept as quadrature weights.
    # Integrate the Gaussian reward over ALL modes before maximizing.
    h=grid[1]-grid[0]
    m=len(grid)
    kernel=np.exp(-.5*(np.arange(1-m,m)/20.)**2)
    util=fftconvolve(w,kernel,mode='same')
    def reward(a):
        return float(w @ np.exp(-.5*(grid-a)**2))
    def mass(a):
        return float(w[np.abs(grid-a)<=2.0+1e-10].sum())
    def pick(n,point=False):
        peaks = maxima(density if point else util,k>=n)
        if not len(peaks):
            return dict(a=None, value=None, local_mass=None, peaks=0, votes=0)
        z = float(grid[peaks[0]])
        choices = [z]
        if not point:
            ll,rr = max(grid[0],z-h), min(grid[-1],z+h)
            fit = minimize_scalar(lambda a:-reward(a),bounds=(ll,rr),method='bounded',
                                  options={'xatol':1e-8})
            assert fit.success
            # Keep only feasible sub-grid estimates. A pixel change can break feasibility.
            proposed=float(fit.x)
            if reproject(proposed)[0]>=n:
                choices.append(proposed)
            else:
                low,high = z,proposed
                for i in range(19):
                    mid = (low+high)*.5
                    if reproject(mid)[0]>=n:
                        low=mid
                    else:
                        high=mid
                choices.append(low)
        a=max(choices,key=reward)
        votes,_,_=reproject(a)
        assert votes>=n
        return dict(a=a,value=reward(a),local_mass=mass(a),peaks=len(peaks),votes=votes,
                    grid_peak=z,subgrid_shift_mm=a-z)
    modes=[]
    for i in maxima(density,np.ones(m,dtype=bool)):
        if all(abs(grid[i]-x['z'])>=2 for x in modes):
            modes.append(dict(z=float(grid[i]),relative_density=float(density[i]),
                              local_mass=mass(grid[i]),votes=int(k[i])))
        if len(modes)==6:
            break
    return pick,modes

def infer(sid,row,cs,C,ray,grid,src,profiles):
    def reproject(a):
        err,t = observe(C+a*np.array([ray]),cs)
        return int((err<=.01).sum()),t[0],likelihood(t,True)[1][0]
    err,t = observe(C+grid[:,None]*ray,cs)
    k,old = evaluate_grid(err,grid)
    z={'ray'+n:None if j is None else float(grid[j]) for n,j in old.items()}
    w,rho = posterior(t,True)
    u,rho0 = posterior(t,False)
    profiles.append([w,u])
    pick,modes = decode(grid,k,w,rho,reproject)
    pick0,_ = decode(grid,k,u,rho0,reproject)
    main, no, point, three = pick(2),pick0(2),pick(2,True),pick(3)
    def gate(q):
        return q['a'] if q['a'] is not None and q['local_mass']>=.5 else None
    z.update(bayes=gate(main),no_occ=gate(no),point_map=gate(point),
             bayes_open=main['a'],bayes_3=three['a'],top13=None)
    assert all((z[a] is None)==(z[b] is None) for a,b in [('ray2','bayes_open'),('ray3','bayes_3')])
    states={}
    if main['a'] is not None:
        votes,tt,resp = reproject(main['a'])
        for n,obs,v in zip(src,tt,resp):
            states[n]=None if not np.isfinite(obs) else dict(t=float(obs),visible=float(v[0]),
                                      occluded=float(v[1]),mismatch=float(v[2]))
    return dict(scene=sid,query=row['query'],pixel_xy=row['pixel_xy'],z=z,
                n_raw=len(row['objects']),max_votes=int(k.max()),
                bayes_open=main,no_occ_open=no,point_map_open=point,
                three=three,modes=modes,states_at_bayes_open=states)

def main():
    start = utc()
    t0=time.monotonic()
    rows,profiles,hashes=[],[],{}
    counts=Counter()
    for pd in SOURCES:
        p=ROOT/pd
        for f in [p/'PLAN.json',p/'PREDICTIONS.json']:
            hashes[str(f)]=digest(f)
        raw=read(p/'PREDICTIONS.json')['rows']
        for ss,s in scene_map(p).items():
            sid=int(ss)
            assert len(s['source_names'])==6
            dm=Path(s['workspace'])/'stereo/depth_maps'
            cs=[]
            for n in s['source_names']:
                c=s['cameras'][n]
                f=dm/(n+'.photometric.bin')
                hashes[str(f)]=digest(f)
                cs.append((np.array(c['R']),np.array(c['center']),np.array(c['K_half']),depth(f)))
            P=np.array(s['cameras'][s['reference']]['P'])
            inv=np.linalg.inv(P[:,:3])
            center=-inv@P[:,3]
            lo,hi=s['depth_range_mm']
            assert (lo,hi)==(457.,758.)
            grid=lo+np.arange(round((hi-lo)*20)+1)/20
            for row in raw:
                if row['scene']!=sid or row['predictions']['official_colmap7']['valid']:
                    continue
                ray=inv@np.r_[row['pixel_xy'],1.]
                ob=row['objects']
                X=np.array([o['xyz_mm'] for o in ob]).reshape(-1,3)
                zz=np.array([o['depth_mm'] for o in ob])
                assert np.allclose(center+zz[:,None]*ray,X)
                err,_=observe(X,cs)
                saved=np.array([[row['evidence'][str(o['candidate_id'])]['views'][n]['nominal']['relative_abs_residual']
                                 for n in s['source_names']] for o in ob],dtype=float).reshape(-1,6)
                saved[np.isnan(saved)]=np.inf
                assert np.allclose(err,saved,atol=1e-8)
                passed=(err<=.01).sum(axis=1)>=2
                counts.update(dict(missing=1,raw=len(ob),passed=int(passed.sum())))
                if passed.any():
                    continue
                counts[sid]+=1
                rows.append(infer(sid,row,cs,center,ray,grid,s['source_names'],profiles))
            print('scan',sid,'empty',counts[sid],flush=True)
    assert [counts[i] for i in range(3,9)]==[19,11,12,11,37,24]
    assert (counts['missing'],counts['raw'],counts['passed'])==(171,735,187)
    assert len(rows)==len({(r['scene'],r['query']) for r in rows})==114
    assert sum(r['n_raw'] for r in rows)==348
    pool=sorted((r for r in rows if r['z']['bayes_open'] is not None),
                key=lambda r:(-r['bayes_open']['value'],r['scene'],r['query']))
    assert len(pool)==54 and sum(r['z']['ray3'] is not None for r in rows)==13
    for r in pool[:13]:
        r['z']['top13']=r['z']['bayes_open']
    with Path('posterior.npz').open('xb') as f:
        np.savez_compressed(f,grid_mm=grid,ids=np.array([(r['scene'],r['query']) for r in rows]),
                            masses=np.array(profiles,dtype='float64'),models=['occ','no_occ'])
    write('predictions.json',dict(rows=rows,counts=counts,main='bayes',
          outputs={a:sum(r['z'][a] is not None for r in rows) for a in rows[0]['z']}))
    write('inputs.json',dict(sha256=hashes,python=sys.version,scipy=scipy.__version__,
          numpy=np.__version__,host=platform.node(),started_utc=start,finished_utc=utc(),
          seconds=time.monotonic()-t0))
    seal={x:digest(x) for x in ['PROTOCOL.md','predict.py','score.py','inputs.json',
                                'posterior.npz','predictions.json']}
    write('seal.json',dict(sha256=seal,utc=utc()))
    print('predictions sealed',utc(),digest('seal.json'))
    print(read(Path('predictions.json'))['outputs'])

if __name__=='__main__':
    main()
