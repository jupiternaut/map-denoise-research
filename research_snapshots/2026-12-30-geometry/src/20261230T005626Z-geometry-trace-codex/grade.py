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
        tab=next(x for x in csv.DictReader(open(A/f'full_{g}.csv'))if x['scene']==str(s)and x['name']=='v42_'+name)
        for m,k in [('n','n'),('good','correct'),('bad','bad'),('holes','holes'),('lost_heal','lost_repair'),('lost_C','lost'),('newbad_C','newbad'),('combined_sse','sse')]:
            np.testing.assert_allclose(r[m],float(tab[k]),rtol=1e-10)
    rows.append(r)
 if not live:
    v=np.load(A/f'diag{s}.npz');ix=v['ix'];sm=ix[~v['large']&ok[ix]]
    for k,(name,y) in enumerate(z.items()):
        if name in ['h','C']:continue
        m,kind=name.split('_');eligible=v[m][~v['large']&ok[ix]]
        take=y[sm]!=h[sm];x=e[sm,k];base=a[sm]
        cuts.append(dict(group=g,scene=s,name=name,n=len(sm),same=(eligible[:,0]>=2).sum(),able=(eligible[:,1+(kind=='shared')]>=2).sum(),
             accept=take.sum(),heal=((base>5)&(x<=5)).sum(),harm=((base<=5)&(x>5)).sum(),lost=((base<=1)&(x>1)).sum(),net=(base>5).sum()-(x>5).sum(),flip=(y[sm]!=z['prior_'+kind][sm]).sum()))
    return rows,cuts
 v=np.load(A/f'bank{s}.npz');ix=v['ix'];q=np.load(A/f'trace{s}.npz')
 target=ok&(a>5)&(c==h)
 elig=q['elig'];avail=q['avail']
 olderr=f.errors(t,q['z']);best=olderr.min(1)
 win=e[:,list(z).index('unlock')]
 causes=[~elig,elig&~avail,avail&(best>5),avail&(best<=5)&(win>5),avail&(win<=5)]
 assert np.all(np.stack(causes).sum(0)[target]==1)
 tab=dict(group=g,scene=s,name='causes',n=target.sum(),**{k:(target&m).sum()for k,m in zip(['blocked','empty','nohit','rank','gate'],causes)},
          stored=(target&(best<=5)).sum(),stored1=(target&(best<=1)).sum(),legal=(target&elig&(best<=5)).sum(),legal1=(target&elig&(best<=1)).sum(),
          blocked_hit=(target&~elig&(best<=5)).sum(),alt=(target&((q['z']>0)&(q['z']!=h[:,None])).any(1)).sum())
 assert tab['legal']==tab['rank']+tab['gate']
 bank=[];hw=target[ix];prev=best[ix]
 def err(data):
    Z=np.zeros((len(h),data.shape[1]));Z[ix]=data
    return f.errors(t,Z)[ix]
 def add(k,ee):
    y=ee.min(1)
    bank.append(dict(group=g,scene=s,name=k,n=hw.sum(),any=(hw&np.isfinite(y)).sum(),good=(hw&(y<=1)).sum(),heal=(hw&(y<=5)).sum(),
      novel=(hw&(prev>5)&(y<=5)).sum(),novel1=(hw&(prev>1)&(y<=1)).sum(),overlap=(hw&(prev<=5)&(y<=5)).sum(),
      at2=(hw&((ee<=5).sum(1)>=2)).sum(),at3=(hw&((ee<=5).sum(1)>=3)).sum()))
    return y
 raw=v['raw']
 src=err(raw[:,:,0]);planes=err(raw[:,:,1])
 add('src',src);add('tangent',planes)
 ax=err(v['axial']);pl=err(v['plane'])
 add('axial_top',ax[:,:1]);add('axial',ax);add('plane_top',pl[:,:1]);add('plane',pl);add('odd',err(v['odd']))
 joint=add('union',np.c_[ax,pl])
 add('allraw',np.c_[src,planes])
 counts=(src<=5).sum(1);missing=~np.isfinite(src).any(1)
 for k,m in dict(no_source=missing,none_correct=~missing&(counts==0),one_two=(counts>0)&(counts<3),threeplus=counts>=3).items():
    tab[k]=(hw&m).sum()
 assert sum(tab[k]for k in ['no_source','none_correct','one_two','threeplus'])==tab['n']
 for j,k in enumerate(z):
    if k not in ['h','C']:
        rows[j]['recovered']=(target&(e[:,j]<=5)).sum()
        rows[j]['novel']=(target&(e[:,j]<=5)&(best>5)).sum()
        rows[j]['edits']=((z[k]!=c)&ok).sum()
        rows[j]['ungraded']=((z[k]!=c)&~ok).sum()
    else:rows[j].update(recovered=0,novel=0,edits=0,ungraded=0)
 out=[]
 for j in np.flatnonzero(hw):
    i=ix[j];out.append(dict(scene=s,ix=i,x=t['xy'][i,0],y=t['xy'][i,1],h=h[i],ref=ref[i],priority=q['score'][i],cause=next(k for k,m in zip(['blocked','empty','nohit','rank','gate'],causes)if m[i]),best19=prev[j],winner=win[i],visible=np.isfinite(src[j]).sum(),within5=counts[j],srcmin=src[j].min(),tangentmin=planes[j].min(),layer=joint[j]))
 return rows,[tab],bank,out
def run(g):
 verify(get(A/'seal.json')['files'])
 for m in (['fixed','full'] if g!='ext'else ['external']):
    tables=[evaluate(g,s,m) for s in sets[g]]
    for k,part in zip((['scores','causes','bank','positions'] if g!='ext' else ['scores','scale']),zip(*tables)):
        rows=sum(part,[])
        if g!='ext' and k!='positions':
            for i,r in enumerate(part[0]):
                assert all(x[i]['name']==r['name']for x in part)
                rows.append({a:('all' if a=='scene' else b if a in ['group','name']else sum(x[i][a]for x in part))for a,b in r.items()})
        if k=='scores':
            for row in rows:row['mse']=row['sse']/row['n'];row['combined_mse']=row['combined_sse']/row['n']
        dump(f'{g}_{m}_{k}.csv',rows)
    print(now(),g,m,flush=True)
if __name__=='__main__':run(sys.argv[1])
