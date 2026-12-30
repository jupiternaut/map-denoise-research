from geometry import *
import warnings
def med(z,mask):
 with warnings.catch_warnings():
    warnings.filterwarnings('ignore','All-NaN slice encountered')
    return np.nanmedian(np.where(mask,z,np.nan),axis=1)
def solve(s):
 o=obs(s);h=o['h'];c=o['c'];r=np.load(A/f'rays{s}.npz');ix=r['ix']
 ok,disp,score,same,alpha,beta,vh,vc,ph,pc,bh,bc=r['F'].transpose(2,0,1)
 ok=ok.astype(bool);same=same.astype(bool)
 pick=np.argsort(-np.where(ok,score,-np.inf),axis=1,kind='stable')[:,:4]
 mask=np.zeros_like(ok);np.put_along_axis(mask,pick,True,axis=1);mask&=ok
 nc=(mask*vc).sum(1);nh=(mask*vh).sum(1)
 move=(nc>=2)&(nc>nh)
 a=h[ix];b=c[ix];gap=abs(a-b);large=gap>.02*a
 mm=gap>5;px=med(disp,ok)>=.5
 gates=dict(old=large,mm=mm,pixel=px,union=px|mm,all=np.ones_like(px))
 out={k:np.where(m&~move,a,b)for k,m in gates.items()}
 accepted=ok&((vh+vc)>0)
 useful=accepted&same&(abs(alpha)>=.1)
 truez=(bh-beta)/np.where(useful,alpha,1.)
 candidate=np.clip(med(truez,useful),np.minimum(a,b),np.maximum(a,b))
 continuous=np.where(useful.sum(1)>=2,candidate,a)
 eh=abs(ph-bh)/np.maximum(ph,1e-9);ec=abs(pc-bc)/np.maximum(pc,1e-9)
 def compare(m):
    t=(m&(ec<eh)).sum(1);u=(m&(ec>eh)).sum(1)
    return np.where((t>=2)&(t>u),b,a)
 out.update(bigonly=np.where(large,b,a),smallonly=np.where(large,a,b))
 for name,x in dict(hold=a,mid=(a+b)/2,invert=continuous,separate=compare(accepted),shared=compare(accepted&same)).items():
    out[name]=np.where(large,out['old'],x)
    out['open_'+name]=np.where(large,b,x)
 assert np.array_equal(out['open_hold'],out['bigonly'])
 del out['open_hold']
 dt=isinstance(s,int)
 prev=LAST/f'submitted/{s}.npz' if dt else LAST/s/'all.npz'
 tgt=A/('submitted' if dt else 'external')/f'{s}.npz';tgt.parent.mkdir(exist_ok=True)
 pred=dict(xy=o['xy'])
 for name,val in out.items():
    assert np.all((val>=np.minimum(a,b))&(val<=np.maximum(a,b)))
    b0=h.copy();b0[ix]=val;pred['v41_'+name]=b0
 with np.load(prev) as z:
    np.testing.assert_array_equal(z['v40_interval'],pred['v41_old'])
 write(tgt,**pred)
 write(A/f'pick{s}.npz',ix=ix,**gates,usable=useful.sum(1),coincident=(ok&same).sum(1),paired=(accepted&same).sum(1),allvotes=accepted.sum(1))
 print(s,len(ix),int((useful.sum(1)>=2).sum()),flush=True)
 return [prev,tgt,A/f'pick{s}.npz',A/f'rays{s}.npz',(PRE if dt else LAST)/f'obs{s}.npz']
def seal():
 paths=[X/k for k in 'PROTOCOL.md TASK.md predict.py collect.py parallel.sh sources.py geometry.py support.py'.split()]
 for group in sets.values():
    for s in group:paths.extend(solve(s))
 fp=A/'seal.json'
 if not fp.exists():save(fp,dict(utc=now(),files={str(x):sha(x)for x in paths}))
 verify(get(fp)['files']);print(now(),sha(fp))
if __name__=='__main__':
 if sys.argv[1]=='seal':seal()
 else:
    for s in sets[sys.argv[1]]:solve(s)
