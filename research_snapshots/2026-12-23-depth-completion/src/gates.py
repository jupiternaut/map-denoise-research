"""Descriptive decomposition only. No model changes."""
import os,json,hashlib
import numpy as np
from pathlib import Path
from metric import errors
def read(f):return json.loads(Path(f).read_bytes())
def report(root,folder):
    rows=[]
    for a in read(root/'truth/exam.json')['results']:
        s=a['scene'];l=np.load(root/f'truth/{s}.npz');q=np.load(f'{folder}/{s}.npz')
        assert q['fam'][-1]=='risk' and q['fam'][-2]=='match'
        assert np.array_equal(q['raw'][:,-1],q['raw'][:,-2])
        er=errors(l,q['raw'][:,-1:])[:,0]
        ok=er<=1;big=er>5
        p=q['p'][:,-1];b=q['b'][:,-1];benefit=p-.1*(1-p-b)-2*b
        m=(l['ps_max']==0)&q['empty'];blocked=q['blocked']
        final=q['z'][:,-1]>0
        assert np.all(final[m]==((benefit[m]>0)&~blocked[m]))
        r=np.stack([ok,big,blocked,benefit<=0,final,p,b,q['p'][:,-2],q['b'][:,-2],q['over'],q['under'],np.full(len(p),s)],1)
        rows.append(r[m])
    arr=np.concatenate(rows)
    ok,big,no,neg,yes=[a.astype(bool) for a in arr.T[:5]]
    def summary(m):
        return [int(m.sum()),int((ok&m).sum()),int((big&m).sum())]
    res={key:summary(m) for key,m in dict(all=ok|~ok,only_info=no&~neg,only_risk=neg&~no,both=neg&no,
           accepted=yes,over=arr[:,9]>0,under=arr[:,10]>0).items()}
    for tag,target,ix in [('correct',ok,5),('gross',big,6)]:
        res[tag]=dict(observed=float(target.mean()),raw=float(arr[:,ix+2].mean()),post=float(arr[:,ix].mean()),
            rawMSE=float(np.mean((arr[:,ix+2]-target)**2)),postMSE=float(np.mean((arr[:,ix]-target)**2)))
    return res
d=dict(main=report(Path('.'),'pred'),bridge=report(Path(os.environ['O']),'back'))
print(d)
with open('gates.json','x') as f:json.dump(d,f,indent=1)
