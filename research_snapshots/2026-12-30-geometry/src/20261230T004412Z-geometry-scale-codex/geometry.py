"""World coordinates in mm, depth in camera z, zero is missing."""
from sources import *
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
sys.addaudithook(guard)
def matrix(c):
 return [np.asarray(c[k]) for k in ('K','Q','C')]
def world(c,xy,z):
 K,Q,C=matrix(c)
 return C+(np.c_[xy,np.ones(len(xy))]@np.linalg.inv(K).T@Q)*z[:,None]
def project(c,x):
 K,Q,C=matrix(c)
 p=(x-C)@Q.T@K.T
 return p[:,:2]/np.where(p[:,2:]!=0,p[:,2:],1.),p[:,2]
def sample(cams,u,xy,z,d,shift=(0,0)):
 uv,p=project(cams[str(u)],world(cams['1'],xy,z))
 i,j=(np.rint(uv).astype(int)+shift).T
 valid=(p>0)&(z>0)&(i>=0)&(j>=0)&(i<800)&(j<600)
 b=np.where(valid,d[np.clip(j,0,599),np.clip(i,0,799)],0.).astype(float)
 q,r=project(cams['1'],world(cams[str(u)],np.c_[i,j],b))
 delta=np.linalg.norm(q-xy,axis=1)
 good=(b>0)&(r>0)&(np.abs(b-p)<=.01*p)&(delta<=1.)
 return np.c_[good,p,b,delta,r,i,j]
def props(cams,maps,xy,h,minimum=3):
 # Map a source measurement to closest target pixel. Break exact ties in raster order.
 buf=[]
 for u,d in maps.items():
    j,i=np.nonzero(d>0)
    t,z=project(cams['1'],world(cams[str(u)],np.c_[i,j],d[j,i]))
    t=t[z>0];z=z[z>0]
    if not len(z):
        buf.append(np.zeros(len(h)));continue
    tree=cKDTree(t)
    dist,k=tree.query(xy,k=2)
    for r in np.flatnonzero((dist[:,0]==dist[:,1])&(dist[:,0]<=.75)):
        k[r,0]=min(tree.query_ball_point(xy[r],dist[r,0]+1e-12),key=lambda j:(np.linalg.norm(t[j]-xy[r]),j))
    buf.append(np.where(dist[:,0]<=.75,z[k[:,0]],0.))
 Z=np.asarray(buf).T
 c=h.copy()
 for i in np.flatnonzero(h>0):
    z=Z[i];z=z[z>0]
    if len(z)<minimum:continue
    near=np.abs(z[:,None]-z)<=.01*z[:,None]
    q=near[near.sum(1).argmax()]
    if q.sum()>=minimum:
        k=np.median(z[q])
        if abs(k-h[i])>.001*h[i]:c[i]=k
 return c,Z
def maps(ws,vs):
 return {v:depth(ws/f'stereo/depth_maps/v{v:02}.png.photometric.bin') for v in vs}
def write(p,**kw):
 if p.exists():
    with np.load(p) as t:
        assert set(t.files)==set(kw)
        for k,v in kw.items():np.testing.assert_array_equal(t[k],v)
 else:
    with p.open('xb')as f:np.savez_compressed(f,**kw)
