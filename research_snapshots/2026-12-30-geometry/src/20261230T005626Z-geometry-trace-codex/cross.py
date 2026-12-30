from grade import *
def run(s,g):
 v=np.load(A/f'bank{s}.npz');ix=v['ix'];t=dict(np.load(f.labels(s)))
 def hits(z):
    w=np.zeros((len(t['valid']),z.shape[1]));w[ix]=z
    return f.errors(t,w)[ix]<=5
 pos={int(r['ix']):r for r in csv.DictReader(open(A/f'{g}_fixed_positions.csv'))if r['scene']==str(s)}
 z=v['raw'][:,:,0];i=np.flatnonzero([x in pos and float(pos[x]['best19'])>5 for x in ix])
 a=z[i];near=(abs(a[:,:,None]-a[:,None,:])<=2)&(a[:,:,None]>0)&(a[:,None,:]>0)
 cand=np.zeros_like(z);l,k=np.where(near.sum(2)>=3)
 if len(l):cand[i[l],k]=np.nanmedian(np.where(near[l,k],a[l],np.nan),1)
 src=np.array([int(pos[ix[j]]['within5'])for j in i])
 kernel=hits(cand)[i].any(1);top=hits(v['axial'])[i];sel=top.any(1)
 rows=[]
 for n,m in [('0',src==0),('1',src==1),('2',src==2),('3+',src>=3)]:
    rows.append(dict(scene=s,depth_support=n,N=m.sum(),kernel=(m&kernel).sum(),layers=(m&sel).sum(),top=(m&top[:,0]).sum()))
 return rows
if __name__=='__main__':
 verify(get(A/'seal.json')['files'])
 rows=sum([run(s,g) for g in ('six','nine')for s in sets[g]],[])
 for k in ['0','1','2','3+']:
    rows.append(dict(scene='all',depth_support=k,**{n:sum(r[n]for r in rows if r['depth_support']==k)for n in ['N','kernel','layers','top']}))
    print(rows[-1])
 dump('cross.csv',rows)
