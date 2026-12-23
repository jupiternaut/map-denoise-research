"""Read the sealed forward outputs only. Calculate every comparison on identical questions."""
import csv,hashlib,json,os
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from metric import errors
from collections import Counter
def read(f):return json.loads(Path(f).read_bytes())
def sha(f):
    with open(f,'rb') as fh:return hashlib.file_digest(fh,'sha256').hexdigest()
def save(f,v):
    with open(f,'x') as fh:json.dump(v,fh,allow_nan=False,ensure_ascii=False,indent=1)
seal=read('sealed.json');frozen=read('frozen.json');truth=read('truth/exam.json')
assert sha('frozen.json')==seal['frozen'] and frozen['time']<seal['time']<truth['start']
assert all(sha(f)==v for d in [frozen['files'],seal['outputs']] for f,v in d.items())
assert truth['truth_sha']==sha('truth.py') and truth['metric_sha']==sha('metric.py')
train=read('learning.json')
assert train['end']<frozen['time']
test=frozen['test']
assert sorted(test)==sorted([r['scene'] for r in truth['results']])
out=[]
tags=['preview','plain','rote','hard','review']
for s in test:
    a=np.load(f'pred/{s}.npz')
    path=f'truth/{s}.npz'
    meta=next(b for b in truth['results'] if b['scene']==s)
    assert sha(path)==meta['output_sha']
    l=np.load(path)
    assert np.array_equal(a['xy'],l['xy'])
    z=a['z']; names=a['names'].tolist()
    assert names[-5:]==tags and np.isfinite(z).all()
    assert not np.any((z[:,4]>0)&(z[:,-1]==0))
    g=l['valid']
    err=errors(l,z)
    se=errors(l,a['seeds'].reshape(len(z),-1)).reshape(len(z),5,3)
    stable=(abs(l['tight']-l['zref'])<=.5)&(abs(l['loose']-l['zref'])<=.5)
    out.append([v[g] for v in (np.full(len(z),s),a['xy'],l['single_max'],l['ps_max'],stable,l['zref'],z,err,se,a['choice'],a['prob'],a['bad'])])
sid,xy,sm,pm,stable,ref,z,e,se,choice,p,b=[np.concatenate(v) for v in zip(*out)]
assert len(z)==truth['totals']['valid']
assert np.array_equal(np.isinf(e),z==0)
ok=e<=1
big=(z>0)&(e>5)
na=z==0
methods=['dense','full','plane5','agree','hit','photo','patch','patchNear']+tags
ix=names.index
h=ix('hit'); r=ix('review'); u=ix('plain')
ids=[ix(a) for a in methods]
cohorts=dict(all=sid>0,single=sm==0,seven=pm==0,both=(sm==0)&(pm==0),rescued=(sm==0)&(pm>0),
             empty=na[:,h],empty7=na[:,h]&(pm==0),emptyBoth=na[:,h]&(pm==0)&(sm==0),stable=stable,stable7=stable&(pm==0),
             positive=(pm>0)&(sm>0),thin7=(pm==1)|(pm==2))
def total(v):return int(v.sum())
def cells(mask):
    out={}
    for i in ids:
        out[names[i]]=[total(mask&v[:,i]) for v in (ok,big,na)]
    return dict(n=total(mask),counts=out)
def compare(mask,i,j):
    gain=mask&~ok[:,i]&ok[:,j]
    loss=mask&ok[:,i]&~ok[:,j]
    blank=mask&na[:,i]
    filled=blank&~na[:,j]
    return dict(new=total(gain),lost=total(loss),delta=total(gain)-total(loss),grossDelta=total(mask&big[:,j])-total(mask&big[:,i]),
        newGross=total(mask&~big[:,i]&big[:,j]),fixedGross=total(mask&big[:,i]&~big[:,j]),
        blank=total(blank),filled=total(filled),fromBlank=total(blank&gain),blankGross=total(filled&big[:,j]),
        corrected=total(gain&~na[:,i]),fromGross=total(gain&big[:,i]),lostGross=total(loss&big[:,j]),
        dropped=total(mask&~na[:,i]&na[:,j]))
def cluster(mask,i,j):
    n=np.array([total(mask&(sid==s)) for s in test])
    d=np.array([total(mask&(sid==s)&ok[:,j])-total(mask&(sid==s)&ok[:,i]) for s in test])
    g=n>0
    if not g.any():return {}
    v=d[g]/n[g]*100
    idx=np.random.default_rng(8841).integers(0,len(v),size=(20000,len(v)))
    macro=v[idx].mean(1)
    micro=d[g][idx].sum(1)/n[g][idx].sum(1)*100
    return dict(scenes=total(g),win=total(v>0),tie=total(v==0),loss=total(v<0),macroPP=float(v.mean()),
        macroCI=np.quantile(macro,[.025,.975]).tolist(),microPP=float(d.sum()/n.sum()*100),
        microCI=np.quantile(micro,[.025,.975]).tolist(),leaveOneOutNet=(d.sum()-d[g]).tolist())
details={}
for key,m in cohorts.items():
    row=cells(m)
    row['scenes']={s:cells(m&(sid==s)) for s in test}
    row['pairs']={}
    for left,right in [('hit','review'),('agree','review'),('preview','review'),('plain','review'),('rote','review'),('hard','review'),('hit','plain'),('hit','preview')]:
        i,j=ix(left),ix(right)
        row['pairs'][left+'_'+right]={**compare(m,i,j),**cluster(m,i,j)}
    row['seedCorrect']={a:(se[m,k,:]<=1).sum(0).tolist() for k,a in enumerate(tags)}
    row['oracle']={k:total(m&ok[:,v].any(1)) for k,v in [('old',slice(0,7)),('without_patch',slice(0,16)),('any',slice(0,19))]}
    row['noNear']=total(m&(e[:,:19].min(1)>5))
    row['rawSelected']=total(m&ok[np.arange(len(ok)),choice[:,-1]])
    row['selectedGood']=dict(Counter(names[z] for z in choice[m&ok[:,r],-1]))
    row['newSelected']=dict(Counter(names[z] for z in choice[m&ok[:,r]&~ok[:,h],-1]))
    details[key]=row
    print(key,row['n'],[row['counts'][a] for a in ['hit','preview','plain','rote','hard','review']],flush=True)
def write_csv(file,mask):
    with open(file,'x',newline='',encoding='utf-8-sig') as fd:
        w=csv.writer(fd)
        w.writerow(['scan','x','y','single_max','seven_max','both_radii_stable','zref_mm']+[names[j]+'_'+key for j in ids for key in ('z','err_mm','status')]+['review_choice','p_good','p_large'])
        for i in np.flatnonzero(mask):
            vals=[]
            for j in ids:
                vals.extend(['','','empty'] if na[i,j] else [z[i,j],e[i,j],'good' if ok[i,j] else 'large' if big[i,j] else 'miss'])
            w.writerow([sid[i],*xy[i],sm[i],pm[i],int(stable[i]),ref[i]]+vals+[names[choice[i,-1]] if z[i,-1]>0 else '',p[i,-1],b[i,-1]])
write_csv('all_exam.csv',cohorts['all'])
write_csv('zeros.csv',(sm==0)|(pm==0))
save('results.json',dict(end=datetime.now(timezone.utc).isoformat(),seal=sha('sealed.json'),truth=sha('truth/exam.json'),methods=methods,
    test=test,totals=truth['totals'],cases=details))
print('complete',sha('results.json'))
