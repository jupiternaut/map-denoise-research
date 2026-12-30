"""Post-score diagnostics only, no new deployable policy. Independent analytic check uses ray/ball intersection."""
from grade import *
def check(s,g):
 dt=isinstance(s,int)
 t=dict(np.load(f.labels(s) if dt else LAST/s.removesuffix('_stress')/'labels.npz'))
 p=obs(s);h=p['h'];c=p['c'];sel=np.load(A/f'pick{s}.npz');ix=sel['ix']
 z=dict(np.load(A/('submitted' if dt else 'external')/f'{s}.npz'))
 e=f.errors(t,np.c_[h,c]);ok=np.isfinite(e[:,0]);a,b=e.T
 for d in [1,5]:
    hit=feasible(t,h,c,ok,d)
    for i in ix[ok[ix]]:
        points=t['points'][t['offsets'][i]:t['offsets'][i+1]]-t['center']
        ray=t['rays'][i];rr=ray@ray
        proj=(points@ray)/rr
        rem=d*d-np.sum((points-proj[:,None]*ray)**2,1)
        half=np.sqrt(np.maximum(0,rem)/rr)
        lo=max(min(h[i],c[i]),t['zref'][i]-d);hi=min(max(h[i],c[i]),t['zref'][i]+d)
        assert hit[i]==bool(lo<=hi and ((rem>=0)&(proj-half<=hi)&(proj+half>=lo)).any()),(s,d,i)
 assert np.array_equal(z['v41_old'],np.load(LAST/(f'submitted/{s}.npz' if dt else f'{s}/all.npz'))['v40_interval'])
 result=[]
 small=ok[ix]&~sel['old']
 for k in ['shared','separate']:
    decide=z['v41_'+k][ix]!=h[ix]
    for scope,restrict in [('all',small),('eligible',small&(sel['paired' if k=='shared' else 'allvotes']>=2))]:
        assert not np.any(small&decide&~restrict)
        pool=ix[restrict];n=len(pool);m=int(decide[restrict].sum())
        y=(a[pool]>5).astype(float)-(b[pool]>5)
        damage=(a[pool]<=1)&(b[pool]>1)
        result.append(dict(scene=s,group=g,method=k,scope=scope,n=n,m=m,
          net=y[decide[restrict]].sum(),expected=m*y.mean() if n else 0.,
          variance=m*(n-m)/(n-1)*y.var() if n>1 else 0.,
          lost=damage[decide[restrict]].sum(),lost_expected=m*damage.mean() if n else 0.))
 return result
if __name__=='__main__':
 verify(get(A/'seal.json')['files'])
 out=[]
 for g,sc in sets.items():
    tables=[check(s,g) for s in sc]
    out+=sum(tables,[])
    if g in ['six','nine']:
        for i,r in enumerate(tables[0]):
            out.append({k:('all' if k=='scene'else val if k in ['group','scope','method']else sum(t[i][k]for t in tables))for k,val in r.items()})
 dump('matched.csv',out)
 for x in out:
    if x['scene']=='all' or x['group']=='ext':print(x['group'],x['scene'],x['method'],x['scope'],x['n'],x['m'],x['net'],round(x['expected'],2),round(np.sqrt(x['variance']),2),x['lost'],round(x['lost_expected'],2))
