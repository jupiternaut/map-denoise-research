"""Exploratory within-scene control for observable composition, no decisions changed."""
from grade import *
def strat(s):
 dt=isinstance(s,int);g='submitted' if dt else 'external'
 t=dict(np.load(f.labels(s) if dt else LAST/s.removesuffix('_stress')/'labels.npz'))
 p=obs(s);h=p['h'];c=p['c'];sel=np.load(A/f'pick{s}.npz');ix=sel['ix']
 z=np.load(A/g/f'{s}.npz');r=np.load(A/f'rays{s}.npz')['F']
 e=f.errors(t,np.c_[h,c]);d=abs(c[ix]-h[ix]);a,b=e[ix].T
 ok=np.isfinite(a)&~sel['old']
 mask=ok&(sel['paired']>=2)
 accept=z['v41_shared'][ix]!=h[ix]
 y=(a>5).astype(float)-(b>5)
 px=np.ma.median(np.ma.masked_array(r[:,:,1],r[:,:,0]==0),axis=1).filled(-1.)
 codes=[np.digitize(d,[1,2,5,10,20,50]),c[ix]<h[ix],np.digitize(px,[.25,.5,1,2]),sel['paired']]
 out=[]
 for k in [1,2,3,4]:
    _,j=np.unique(np.column_stack(codes[:k]),axis=0,return_inverse=True)
    exp=0.;var=0.;mx=0;loss=0.
    for q in np.unique(j[mask]):
        pool=mask&(j==q);n=pool.sum();m=accept[pool].sum()
        exp+=m*y[pool].mean();loss+=m*((a[pool]<=1)&(b[pool]>1)).mean()
        if n>1:var+=m*(n-m)/(n-1)*y[pool].var()
        if n>m:mx+=m
    out.append(dict(scene=s,levels=k,n=mask.sum(),accepted=accept[mask].sum(),replaceable=mx,net=y[mask&accept].sum(),expected=exp,sd=np.sqrt(var),lost_expected=loss))
 return out
if __name__=='__main__':
 verify(get(A/'seal.json')['files'])
 out=sum([strat(s) for g in sets.values()for s in g],[])
 dump('stratified.csv',out)
