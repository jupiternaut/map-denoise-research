from grade import *
def check(s,g):
 t=dict(np.load(f.labels(s)));v=np.load(A/f'bank{s}.npz');o=obs(s);h=o['h'];c=o['c'];q=np.load(A/f'trace{s}.npz')
 ix=v['ix'];z=q['z'][ix];p=np.load(A/f'submitted/{s}.npz')
 err=f.errors(t,h[:,None])[ix,0];inside=np.isfinite(err)&(err>5)
 valid=t['valid'][ix]
 def test(z):
    Z=np.zeros((len(h),z.shape[1]));Z[ix]=z
    return f.errors(t,Z)[ix]
 orig=test(z);could=orig.min(1)<=5
 win=test(q['win'][ix,None])[:,0];chosen=q['elig'][ix]
 assert ((q['score'][ix]>.35)&q['avail'][ix]).sum()==0
 # The line-segment result from the previous round must coincide with these positions.
 tab=next(r for r in csv.DictReader(open(PRE41/f'{g}_fixed_oracle.csv'))if r['scene']==str(s) and r['d']=='5'and r['name']=='all')
 assert int(tab['immovable'])==inside.sum()
 rows=[]
 raw=v['raw'][:,:,0];ok=test(raw)<=5;pl=test(v['axial'])<=5
 # Which true hits could be captured by any 3-view kernel before mode suppression?
 ix0=np.flatnonzero(inside)
 # Independent point-to-cluster checks of the finite candidate pool on the frozen errors.
 for i in ix0:
    j=ix[i];points=t['points'][t['offsets'][j]:t['offsets'][j+1]]
    Z=z[i][z[i]>0];x=t['center']+Z[:,None]*t['rays'][j]
    hits=(np.abs(Z-t['zref'][j])<=5)&(np.sum((x[:,None,:]-points[None,:,:])**2,axis=2).min(1)<=25)
    assert bool(hits.any())==could[i]
 for label,vv in [('seen',could),('new',~could)]:
    sel=inside&vv
    a=raw[sel];k=ok[sel].sum(1);group=pl[sel];anyhit=group.any(1)
    density=(abs(a[:,:,None]-a[:,None,:])<=2)&(a[:,:,None]>0)&(a[:,None,:]>0)
    per=density.sum(2);sane=(per>=3)
    kernel=np.zeros_like(a)
    i,j=np.where(sane)
    if len(i):kernel[i,j]=np.nanmedian(np.where(density[i,j],a[i],np.nan),1)
    full=np.zeros_like(raw);full[sel]=kernel
    feasible=(test(full)[sel]<=5).any(1)
    rows.append(dict(scene=s,label=label,n=sel.sum(),none=(k==0).sum(),one=(k==1).sum(),two=(k==2).sum(),three=(k>=3).sum(),
      any_kernel=feasible.sum(),keep=anyhit.sum(),top=group[:,0].sum(),suppress=(feasible&~anyhit).sum(),induced=(~feasible&anyhit).sum(),
      alt_gt5=((np.abs(z[sel]-h[ix][sel,None])>5)&(z[sel]>0)).any(1).sum(),legal=(sel&chosen).sum(),gate=(sel&chosen&(win<=5)).sum()))
 return rows
def contrast(s):
 o=obs(s);d=np.load(A/f'diag{s}.npz');ix=d['ix'];t=dict(np.load(LAST/s/'labels.npz'));z=np.load(A/f'external/{s}.npz')
 h=o['h'];c=o['c'];i=ix[t['valid'][ix]&~d['large']]
 a,b=f.errors(t,np.c_[h,c])[i].T;y=(a>5).astype(int)-(b>5).astype(int)
 result=[]
 for q,r in [('prior','grid'),('grid','half'),('prior','half'),('grid2','half2')]:
    eligibility=[d[k][t['valid'][ix]&~d['large'],2]>=2 for k in (q,r)]
    m,n=[z['v42_'+k+'_shared'][i]!=h[i] for k in (q,r)]
    for name,mask in [('both',eligibility[0]&eligibility[1]),('lost',eligibility[0]&~eligibility[1]),('gained',eligibility[1]&~eligibility[0])]:
        w=m&mask;v=n&mask
        result.append(dict(scene=s,left=q,right=r,scope=name,n=mask.sum(),m=w.sum(),v=v.sum(),net_m=y[w].sum(),net_v=y[v].sum(),only_m=y[w&~v].sum(),only_v=y[v&~w].sum(),both=y[v&w].sum()))
    if r=='half' and q=='grid':
        for tag,mask in [('both',eligibility[0]&eligibility[1]),('all',np.ones(len(i),bool))]:
            a0=m&mask;b0=n&mask
            size=min(a0.sum(),b0.sum())
            print('equal',s,tag,size,*[round(y[x].mean()*size,2)if x.any() else '-'for x in (a0,b0)])
 return result
if __name__=='__main__':
 verify(get(A/'seal.json')['files'])
 rows=sum([check(s,g) for g in ('six','nine')for s in sets[g]],[])
 for k in ['seen','new']:
    t=[r for r in rows if r['label']==k];rows.append(dict(scene='all',label=k,**{n:sum(r[n]for r in t)for n in t[0]if n not in ['scene','label']}));print(rows[-1],flush=True)
 dump('loss.csv',rows)
 dump('contrast.csv',sum([contrast(s)for s in ext],[]))
