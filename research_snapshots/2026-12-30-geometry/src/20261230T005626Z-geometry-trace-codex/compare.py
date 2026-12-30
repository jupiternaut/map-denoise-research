from geometry import *
from resize import loadmap
def decide(s):
 o=obs(s);h=o['h'];c=o['c'];caps=cameras(s);ix=np.flatnonzero(h!=c)
 p=o['xy'][ix];a=h[ix];b=c[ix];large=abs(a-b)>.02*a
 out=dict(xy=o['xy']);diag=dict(ix=ix,large=large)
 old=np.load(PRE41/f'external/{s}.npz')
 for mode in ['prior','repeat','grid','half','grid2','half2']:
    scale=1. if mode in ['prior','repeat'] else .5
    tol=2 if mode.endswith('2') else 1
    votes=[];flags=[]
    for u in o['ids']:
        if mode=='prior' or mode.startswith('grid'):
            d=maps(ws(s),[u])[u]
            if mode.startswith('grid'):
                block=d.reshape(300,2,400,2).transpose(0,2,1,3).reshape(300,400,4)
                # Nearest valid child to median; no invented average depth at discontinuities.
                sort=np.sort(np.where(block>0,block,np.inf),axis=2)
                median=np.maximum(0,((block>0).sum(2)-1)//2)
                d=np.take_along_axis(sort,median[:,:,None],axis=2)[:,:,0];d=np.where(np.isfinite(d),d,0.)
        else:
            w=int(800*scale);root=A/f'{s}_{w}'
            verify(get(root/f'{u}.json')['files'])
            d=loadmap(root/f'stereo/depth_maps/v{u:02}.png.photometric.bin',w)
        v=caps[str(u)];o0=matrix(caps['1']);sz=(o0[1]@(matrix(v)[2]-o0[2]))[2]
        ok=sz<np.minimum(a,b);data=[]
        for z in [a,b]:
            uv,q=project(v,world(caps['1'],p,z));ok&=(q>0)&((uv>=0)&(uv<[799,599])).all(1)
            ij=np.rint((uv+.5)*scale-.5).astype(int)
            i,j=ij.T;valid=(i>=0)&(i<d.shape[1])&(j>=0)&(j<d.shape[0]);ok&=valid
            depth0=d[j.clip(0,d.shape[0]-1),i.clip(0,d.shape[1]-1)].astype(float)
            xy,r=project(caps['1'],world(v,(ij+.5)/scale-.5,depth0))
            diff=np.abs(depth0-q)
            hit=(depth0>0)&(r>0)&(diff<=.01*q)&(np.linalg.norm(xy-p,axis=1)<=tol)
            data.append((ij,hit,diff/np.maximum(q,1e-9)))
        (i,h1,e1),(j,h2,e2)=data
        m=ok&(h1|h2);same=ok&np.all(i==j,axis=1)
        flags.append(np.c_[same,m,m&same]);votes.append(np.sign(e1-e2))
    flags=np.stack(flags,1);votes=np.stack(votes,1);diag[mode]=flags.sum(1)
    for k,t in enumerate(['separate','shared']):
        m=flags[:,:,k+1]
        count=(m&(votes>0)).sum(1)
        go=(count>=2)&(count>(m&(votes<0)).sum(1))
        target=h.copy();target[ix]=np.where(large|go,b,a)
        out['v42_'+mode+'_'+t]=target
        if mode=='prior':np.testing.assert_array_equal(target,old['v41_open_'+t])
    if mode=='prior':np.testing.assert_array_equal(diag[mode][:,2],np.load(PRE41/f'pick{s}.npz')['paired'])
    print(s,mode,(diag[mode][~large]>=2).sum(0))
 (A/'external').mkdir(exist_ok=True)
 write(A/f'external/{s}.npz',**out);write(A/f'diag{s}.npz',**diag)
if __name__=='__main__':
 for s in ext:decide(s)
