from sources import *
import csv,io
sys.path.insert(0,str(X.parent/'20261228T061750Z-final-p0-codex'))
import project as f
def dump(k,rows):
 fp=A/k
 z=io.StringIO();w=csv.DictWriter(z,list(rows[0]));w.writeheader();w.writerows(rows)
 if not fp.exists():fp.write_bytes(z.getvalue().encode())
 assert fp.read_bytes()==z.getvalue().encode()
def feasible(t,h,c,ok,d):
 # Axial interval clipped to both endpoints and axial tolerance. For each cluster point,
 # the closest depth in this interval is the clipped scalar projection.
 l=np.maximum(np.minimum(h,c),t['zref']-d);u=np.minimum(np.maximum(h,c),t['zref']+d)
 count=np.diff(t['offsets']);rays=t['rays']
 slots=np.flatnonzero(ok&(l<=u)&(count>0))
 j=np.repeat(slots,count[slots]);starts=np.cumsum(count[slots])-count[slots]
 idx=t['offsets'][j]+np.arange(len(j))-np.repeat(starts,count[slots])
 q=t['points'][idx]-t['center'];r=rays[j]
 z=np.clip((q*r).sum(1)/(r*r).sum(1),l[j],u[j])
 dist=np.linalg.norm(r*z[:,None]-q,axis=1)
 best=np.full(len(h),np.inf);np.minimum.at(best,j,dist)
 w=np.zeros_like(h);keep=dist==best[j];w[j[keep]]=z[keep]
 hit=best<=d
 assert np.all((w[hit]>=np.minimum(h,c)[hit])&(w[hit]<=np.maximum(h,c)[hit]))
 e=f.errors(t,w[:,None])[:,0]
 assert np.all(e[hit]<=d+1e-8)
 return hit
def evaluate(g,s,mode):
 live=isinstance(s,int);p=obs(s);h=p['h'];c=p['c'];v=np.load(A/f'pick{s}.npz');idx=v['ix']
 if live:
    path=f.labels(s) if mode=='fixed' else B/f'runs/20261229T082422Z-geometry-range-codex/laser/{s}.npz'
    if mode=='fixed':assert sha(path)==next(r['output_sha'] for r in get(path.parent/'exam.json')['results']if r['scene']==s)
 else:
    base=LAST/s.removesuffix('_stress');verify(get(base/'label_receipt.json')['files']);path=base/'labels.npz'
 t=dict(np.load(path))
 z=dict(np.load(A/('submitted'if live else 'external')/f'{s}.npz'))
 assert np.array_equal(t['xy'],z.pop('xy'))
 z={'h':h,'C':c,**{k[4:]:w for k,w in z.items()}}
 ok=t['valid']&(h>0);n=ok.sum();ref=t['zref'];S=np.column_stack(list(z.values()))
 e=f.errors(t,S);a,b=e[:,:2].T
 assert np.all(np.isfinite(e)==ok[:,None])
 rows=[];ceil=[];cuts=[]
 for name,x,w in zip(z,e.T,S.T):
    act=w!=h;good=x<=1;bad=ok&(x>5)
    r=dict(group=g,scene=s,name=name,N=len(h),n=n,holes=(t['valid']&~ok).sum(),unknown=(~t['valid']).sum(),actions=act.sum(),unrated=(act&~ok).sum(),
     good=good.sum(),bad=bad.sum(),lost=((a<=1)&~good).sum(),fix=((a>1)&good).sum(),newbad=((a<=5)&bad).sum(),heal=((a>5)&(x<=5)).sum(),direct=((a>5)&good).sum(),
     lost_C=((b<=1)&~good).sum(),newbad_C=((b<=5)&bad).sum(),lost_heal=((a>5)&(b<=5)&bad).sum(),
     tail=(ok&(x>50)).sum(),sse=np.square(w[ok]-ref[ok]).sum(),combined_sse=x[ok]@x[ok])
    assert r['bad']==(ok&(a>5)).sum()-r['heal']+r['newbad']
    assert r['good']==(a<=1).sum()+r['fix']-r['lost']
    if mode=='full' and name not in ['h','C']:
        tab=next(x for x in csv.DictReader(open(A/f'full_{g}.csv'))if x['scene']==str(s)and x['name']=='v41_'+name)
        for m,k in [('n','n'),('good','correct'),('bad','bad'),('holes','holes'),('lost_heal','lost_repair'),('lost_C','lost'),('newbad_C','newbad'),('combined_sse','sse')]:
            np.testing.assert_allclose(r[m],float(tab[k]),rtol=1e-10)
    rows.append(r)
 for d in [1,5]:
    hit=feasible(t,h,c,ok,d);ends=np.minimum(a,b)<=d
    assert np.all(hit[ends]) and not np.any((e<=d)&~hit[:,None])
    extra=hit&~ends
    for gate in ['old','mm','pixel','union','all']:
        mask=np.zeros_like(ok);mask[idx]=v[gate]
        fail=ok&(b>d)
        ceil.append(dict(group=g,scene=s,name=gate,d=d,review=(ok&mask).sum(),hfail=(ok&(a>d)).sum(),Cfail=fail.sum(),bound=(fail&~(mask&ends)).sum(),
         segment=(fail&~(mask&hit)).sum(),inside=(mask&extra).sum(),immovable=(ok&~hit&(h==c)).sum(),movedfail=(ok&~hit&(h!=c)).sum(),
         keepwins=(mask&fail&(a<=d)).sum(),Cwins=(mask&(a>d)&(b<=d)).sum(),
         **{'inter_'+k:((e[:,i]<=d)&extra&mask).sum() for i,k in enumerate(z) if k in ['mid','invert']}))
 eligible=v['usable']>=2
 for k,m in [('small',~v['old']),('shared_small',~v['old']&eligible),('unshared_small',~v['old']&~eligible),('large',v['old']),('under5',~v['mm']),('small_over5',v['mm']&~v['old'])]:
    w=idx[m&ok[idx]]
    for i,name in enumerate(z):
        x=e[w,i];y=a[w]
        cuts.append(dict(group=g,scene=s,cut=k,name=name,n=len(w),actions=(S[w,i]!=h[w]).sum(),heal=((y>5)&(x<=5)).sum(),newbad=((y<=5)&(x>5)).sum(),lost=((y<=1)&(x>1)).sum(),fix=((y>1)&(x<=1)).sum(),gain=np.sum((h[w]-ref[w])**2-(S[w,i]-ref[w])**2)))
 return rows,ceil,cuts
def run(g):
 verify(get(A/'seal.json')['files'])
 for m in (['fixed','full'] if g in ('six','nine')else ['external']):
    tables=[evaluate(g,s,m)for s in sets[g]]
    for suffix,parts in zip(['scores','oracle','cuts'],zip(*tables)):
        rows=sum(parts,[])
        if m!='external':
            for i,r in enumerate(parts[0]):
                rows.append({k:('all' if k=='scene'else val if k in ['group','name','d','cut'] else sum(p[i][k]for p in parts))for k,val in r.items()})
        if suffix=='scores':
            for r in rows:r['mse']=r['sse']/r['n'];r['combined_mse']=r['combined_sse']/r['n']
        dump(f'{g}_{m}_{suffix}.csv',rows)
    print(now(),g,m,flush=True)
if __name__=='__main__':run(sys.argv[1])
