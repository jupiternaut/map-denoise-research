from sources import *
import csv,io
sys.path.insert(0,str(X.parent/'20261228T061750Z-final-p0-codex'))
import project as f
def dump(k,rows):
 fp=A/k
 z=io.StringIO();w=csv.DictWriter(z,list(rows[0]));w.writeheader();w.writerows(rows)
 if not fp.exists():fp.write_bytes(z.getvalue().encode())
 assert fp.read_bytes()==z.getvalue().encode()
def evaluate(g,s,mode):
 live=isinstance(s,int);p=obs(s);h=p['h'];c=p['c']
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
        tab=next(x for x in csv.DictReader(open(A/f'full_{g}.csv'))if x['scene']==str(s)and x['name']=='v43_'+name)
        for m,k in [('n','n'),('good','correct'),('bad','bad'),('holes','holes'),('lost_heal','lost_repair'),('lost_C','lost'),('newbad_C','newbad'),('combined_sse','sse')]:
            np.testing.assert_allclose(r[m],float(tab[k]),rtol=1e-10)
    rows.append(r)
 data=np.load(A/f'obs{s}.npz');ix=data['ix'];win=np.load(A/f'winners{s}.npz')
 old=np.load(PRE42/f'trace{s}.npz');Z=data['Z'];n=len(ix);j=np.arange(n)
 def err(w):
    mat=np.zeros((len(h),w.shape[1]));mat[ix]=w
    return f.errors(t,mat)[ix]
 # Old ranked winner is reconstructed from the stored output before gate.
 H=a[ix];valid=ok[ix];target=valid&(H>5)
 O=e[ix,list(z).index('old')]
 T=err(Z);legal=T[:,1:20].min(1)<=5;stored=err(old['z'][ix]).min(1)<=5
 raw=(T[:,20:48]<=5).sum(1)
 rank=target&legal&(O>5);gate=target&legal&(O<=5)
 if mode=='fixed':
    src=next(r for r in csv.DictReader(open(PRE42/f'{g}_fixed_causes.csv'))if r['scene']==str(s))
    assert (target.sum(),rank.sum(),gate.sum())==tuple(int(src[k])for k in ['n','rank','gate'])
 groups=dict(all=target,rank=rank,gate=gate,new=target&~stored,zero=target&~stored&(raw==0),weak=target&~stored&(raw>0)&(raw<3),strong=target&~stored&(raw>=3))
 for name in win.files:
    w=win[name];col=w[:,4].astype(int);chosen=np.where(w[:,3]>0,T[j,col],H)
    pool=name.split('_')[0];m=dict(old19=legal,rays=raw>0,layers=T[:,48:].min(1)<=5,union=legal|(raw>0))[pool]
    assert not np.any(target&~m&(chosen<=5))
    for k,mask in groups.items():
        r=dict(group=g,scene=s,name=name,subset=k,n=mask.sum(),possible=(mask&m).sum(),top=(mask&(chosen<=5)).sum(),direct=(mask&(chosen<=1)).sum())
        for how,ci in [('mean',1),('robust',2)]:
            ei=e[ix,list(z).index(name+'_'+how)]
            np.testing.assert_array_equal(ei,np.where(w[:,ci]>.1,chosen,H))
            r[how]=(mask&(ei<=5)).sum()
        cuts.append(r)
 for k,(name,x) in enumerate(z.items()):
    row=rows[k];y=e[ix,k]
    row.update(edits=(ok&(x!=c)).sum(),blind=(~ok&(x!=c)).sum(),recover=(target&(y<=5)).sum(),direct_C=(target&(y<=1)).sum(),rank=(rank&(y<=5)).sum(),gate=(gate&(y<=5)).sum(),novel=(groups['new']&(y<=5)).sum(),weak=(groups['weak']&(y<=5)).sum())
    if name not in ['h','C']:
        assert row['bad']==rows[1]['bad']-row['recover']+row['newbad_C']
 return rows,cuts
def run(g):
 verify(get(A/'seal.json')['files'])
 for m in ['fixed','full']:
    parts=[evaluate(g,s,m)for s in sets[g]]
    for k,part in zip(['scores','cuts'],zip(*parts)):
        rows=sum(part,[])
        for i,r in enumerate(part[0]):
            assert all(x[i]['name']==r['name']for x in part)
            rows.append({a:('all' if a=='scene' else b if a in ['group','name','subset']else sum(x[i][a]for x in part))for a,b in r.items()})
        if k=='scores':
            for row in rows:row['mse']=row['sse']/row['n'];row['combined_mse']=row['combined_sse']/row['n']
        dump(f'{g}_{m}_{k}.csv',rows)
    print(now(),g,m,flush=True)
if __name__=='__main__':run(sys.argv[1])
