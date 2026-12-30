from geometry import *
def decide(s):
 o=obs(s);h=o['h'];c=o['c'];d=np.load(A/f'obs{s}.npz')
 ix=d['ix'];S=d['S'].astype(float);Z=d['Z'];t=np.load(PRE42/f'trace{s}.npz')
 assert np.array_equal(Z[:,0],h[ix])
 y={};pred={'xy':o['xy']};j=np.arange(len(ix))
 def submit(k,v):
    x=c.copy();x[ix]=v
    assert np.isfinite(x).all()and np.all((x>0)==(h>0))and np.all(x[c!=h]==c[c!=h])
    pred['v43_'+k]=x
 submit('old',t['win'][ix])
 for k,u in dict(photo=S[:,:,:,0],depth=S[:,:,:,1],joint=S.mean(3)).items():
    for pool,cols in dict(old19=np.arange(1,20),rays=np.arange(20,48),layers=np.arange(48,51),union=np.arange(1,48)).items():
        if k!='joint' and pool!='old19':continue
        key=pool+'_'+k;delta=u[:,cols]-u[:,0:1]
        legal=(Z[:,cols]>0)&(Z[:,cols]!=h[ix,None])
        avg=delta.mean(2);drop=(delta.sum(2)-delta.max(2))/3
        # Same first candidate for both policies to isolate the gate.
        top=np.where(legal,avg,-np.inf).argmax(1)
        ok=legal.any(1);v=np.where(ok,Z[j,cols[top]],h[ix]);m=avg[j,top];b=drop[j,top]
        y[key]=np.column_stack([v,m,b,ok,cols[top]])
        for test,margin in [('mean',m),('robust',b)]:
            submit(key+'_'+test,np.where(ok&(margin>.10),v,h[ix]))
        assert np.all((b<=m+1e-12)|~ok)
 write(A/f'winners{s}.npz',**y)
 (A/'submitted').mkdir(exist_ok=True)
 write(A/f'submitted/{s}.npz',**pred)
if __name__=='__main__':
 files=[X/k for k in 'TASK.md PROTOCOL.md sources.py support.py geometry.py evidence.py decision.py theory.py THEORY.md run.sh'.split()]
 for s in six+nine:
    decide(s)
    files+=[A/f'obs{s}.npz',A/f'winners{s}.npz',A/f'submitted/{s}.npz',PRE42/f'trace{s}.npz',PRE42/f'bank{s}.npz',PRE/f'obs{s}.npz',LAST/f'extra{s}/jobs.json']
 path=A/'seal.json'
 if not path.exists():save(path,dict(utc=now(),files={str(f):sha(f)for f in files}))
 verify(get(path)['files']);print(sha(path),now())
