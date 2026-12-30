"""Post-hoc matched move count and independent deletion checks."""
from grade import *
def check(g,s):
 o=obs(s);h=o['h'];c=o['c'];d=np.load(A/f'obs{s}.npz');ix=d['ix'];Z=d['Z'];S=d['S'].astype(float)
 wn=np.load(A/f'winners{s}.npz');pred=np.load(A/f'submitted/{s}.npz');j=np.arange(len(ix))
 t=dict(np.load(f.labels(s)))
 names=list(wn.files);w=np.column_stack([wn[k][:,0]for k in names])
 z=np.tile(c[:,None],(1,len(names)+1));z[ix,1:]=w
 e=f.errors(t,z)[ix];base=e[:,0];valid=np.isfinite(base)
 out=[]
 for i,k in enumerate(names):
    cols=wn[k][:,4].astype(int);u=S.mean(3) if k.endswith('joint')else S[:,:,:,int(k.endswith('depth'))]
    m=u[j,cols]-u[:,0];minimum=np.stack([np.delete(m,r,axis=1).mean(1)for r in range(4)]).min(0)
    np.testing.assert_allclose(minimum,wn[k][:,2],atol=1e-12)
    avg=pred['v43_'+k+'_mean'][ix]!=h[ix];rob=pred['v43_'+k+'_robust'][ix]!=h[ix]
    np.testing.assert_array_equal(rob,(minimum>.1)&(wn[k][:,3]>0))
    assert np.all(~rob|avg)
    rate=rob[valid].sum()/max(1,avg[valid].sum())
    y=e[:,i+1];net=(base>5).astype(int)-(y>5)
    loss=(base<=1)&(y>1)
    out.append(dict(group=g,scene=s,name=k,n=valid.sum(),m=(avg&valid).sum(),keep=(rob&valid).sum(),net=net[rob&valid].sum(),rand=rate*net[avg&valid].sum(),lost=loss[rob&valid].sum(),random_lost=rate*loss[avg&valid].sum()))
 return out
if __name__=='__main__':
 verify(get(A/'seal.json')['files'])
 rows=sum([check(g,s) for g in ['six','nine'] for s in sets[g]],[])
 for k in dict.fromkeys(x['name']for x in rows):
    print(k,*[round(sum(x[t]for x in rows if x['name']==k),2)for t in ['m','keep','net','rand','lost','random_lost']])
 dump('matched.csv',rows)
