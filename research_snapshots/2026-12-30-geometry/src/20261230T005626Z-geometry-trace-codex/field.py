from geometry import *
def row(s,u,p,lookup,ray):
 root=Q38/f'extra{s}' if u in extra else ws(s)
 d=maps(root,[u])[u];v=cam[str(u)]
 with open(root/f'stereo/normal_maps/v{u:02}.png.photometric.bin','rb')as f:
    assert f.read(10)==b'800&600&3&'
    normal=np.fromfile(f,dtype='<f4').reshape(3,600,800).transpose(1,2,0)
 j,i=np.nonzero(d>0)
 X=world(v,np.c_[i,j],d[j,i]);uv,z=project(cam['1'],X)
 # Lookup contains exact target id within a one pixel box, disjoint on this grid.
 x,y=np.rint(uv).astype(int).T
 fi=np.flatnonzero((x>=0)&(y>=0)&(x<800)&(y<600)&(z>0))
 k=lookup[y[fi],x[fi]];good=k>=0;k=k[good];fi=fi[good]
 dist=np.linalg.norm(uv[fi]-p[k],axis=1);keep=dist<=.75
 k=k[keep];fi=fi[keep];dist=dist[keep]
 ix=np.lexsort((fi,dist,k));first=np.unique(k[ix],return_index=True)[1]
 fi=fi[ix[first]];k=k[ix[first]]
 ref=cam['1'];center=matrix(ref)[2]
 N=normal[j[fi],i[fi]]@matrix(v)[1]
 den=np.sum(N*ray[k],1);num=np.sum(N*(X[fi]-center),1)
 plane=num/np.where(abs(den)>.15,den,1.)
 out=np.zeros((len(p),2));out[k,0]=z[fi]
 out[k,1]=np.where((abs(den)>.15)&(np.abs(plane-z[fi])<=.02*z[fi]),plane,0.)
 return out
def modes(z):
 # Densest 2 mm neighbourhood, remove contributors and iterate, up to 3 surfaces.
 z=z.copy();out=np.zeros((len(z),3));votes=np.zeros_like(out,dtype=int)
 for t in range(3):
    ids=np.flatnonzero((z>0).sum(1)>=3)
    if not len(ids):break
    a=z[ids];hit=(abs(a[:,:,None]-a[:,None,:])<=2)&(a[:,None,:]>0)&(a[:,:,None]>0)
    k=hit.sum(2).argmax(1);m=hit[np.arange(len(a)),k];take=m.sum(1)>=3
    b=ids[take];m=m[take]
    if not len(b):break
    out[b,t]=np.nanmedian(np.where(m,z[b],np.nan),axis=1)
    votes[b,t]=m.sum(1);z[b]=np.where(m,0,z[b])
 return out,votes
def generate(s):
 o=obs(s);xy=o['xy'];h=o['h'];c=o['c'];ids=o['ids']
 ix=np.flatnonzero((h==c)&(h>0));p=xy[ix]
 lookup=np.full((600,800),-1,int)
 for dx,dy in np.mgrid[-1:2,-1:2].reshape(2,-1).T:
    x,y=p.T
    assert np.all(lookup[y+dy,x+dx]==-1)
    lookup[y+dy,x+dx]=np.arange(len(p))
 ray=world(cam['1'],p,np.ones(len(p)))-matrix(cam['1'])[2]
 raw=np.stack([row(s,u,p,lookup,ray) for u in ids],axis=1)
 fields=dict(ix=ix,raw=raw,ids=ids)
 for k,z in dict(axial=raw[:,:,0],plane=raw[:,:,1],odd=raw[:,ids%2==1,1]).items():
    layers,votes=modes(z);fields[k]=layers;fields[k+'_votes']=votes
 zz=np.column_stack([h[ix],fields['odd']]);evidence=[]
 for u in ids[ids%2==0]:
    root=Q38/f'extra{s}' if u in extra else ws(s)
    d=maps(root,[u])[u]
    evidence.append(np.column_stack([sample(cam,u,p,z,d)[:,0]for z in zz.T]))
 fields['check']=np.stack(evidence,1).astype(bool)
 write(A/f'bank{s}.npz',**fields)
 print(now(),s,len(ix),(raw[:,:,0]>0).sum(),flush=True)
if __name__=='__main__':
 for s in sets[sys.argv[1]]:generate(s)
