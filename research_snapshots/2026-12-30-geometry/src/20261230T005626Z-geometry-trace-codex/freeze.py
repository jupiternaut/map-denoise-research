from geometry import *
def predict(s):
 o=obs(s);h=o['h'];c=o['c'];b=np.load(A/f'bank{s}.npz');t=np.load(A/f'trace{s}.npz')
 ix=b['ix'];a=h[ix];r=np.arange(len(a))
 assert np.array_equal(ix,np.flatnonzero((h>0)&(h==c)))
 policies=dict(unlock=t['win'][ix])
 for k in ['axial','plane','odd']:
    layer=b[k];n=b[k+'_votes']
    assert np.array_equal(layer>0,n>=3) and np.all(n[:,1:]<=n[:,:-1])
    policies[k]=layer[:,0]
    if k!='odd':
        policies[k+'_near']=layer[r,np.where(layer<=0,np.inf,layer).argmin(1)]
        policies[k+'_far']=layer.max(1)
 count=b['check'].sum(1);key=count[:,1:].argmax(1)
 score=count[r,key+1];alt=layer[r,key]
 policies['checked']=np.where((score>=2)&(score>count[:,0]),alt,0.)
 policies['margin']=np.where((score>=3)&(score>=count[:,0]+2),alt,0.)
 pred={'xy':o['xy']}
 for k,v in policies.items():
    x=c.copy();x[ix]=np.where(v>0,v,a)
    assert np.array_equal(x>0,h>0) and np.isfinite(x).all() and np.array_equal(x[h!=c],c[h!=c])
    pred['v42_'+k]=x
 (A/'submitted').mkdir(exist_ok=True)
 write(A/f'submitted/{s}.npz',**pred)
if __name__=='__main__':
 files=[X/f for f in 'TASK.md PROTOCOL.md support.py sources.py geometry.py resize.py trace.py field.py run.sh compare.py freeze.py'.split()]
 for s in six+nine:
    predict(s);files.extend([A/f'trace{s}.npz',A/f'bank{s}.npz',A/f'submitted/{s}.npz',PRE/f'obs{s}.npz',E/f'pred/{s}.npz'])
 for s in ext:
    files.extend([A/f'external/{s}.npz',A/f'diag{s}.npz',LAST/f'obs{s}.npz',PRE41/f'external/{s}.npz'])
    for w in [400,800]:
        files.extend((A/f'{s}_{w}').glob('*.json'))
 path=A/'seal.json'
 if not path.exists():save(path,dict(utc=now(),files={str(f):sha(f) for f in files}))
 verify(get(path)['files']);print(now(),sha(path))
