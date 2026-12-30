from geometry import *
from PIL import Image
from scipy.ndimage import map_coordinates
cams=cam|get(LAST/'active.json')['cameras']
views=[26,27,30,31]
def gray(path):return np.asarray(Image.open(path).convert('L'),float)
def sample_patch(im,p):
 x,y=p.T
 shifts=np.mgrid[-2:3,-2:3].reshape(2,-1)
 t=map_coordinates(im,[y[:,None]+shifts[0],x[:,None]+shifts[1]],order=1,mode='nearest')
 t-=t.mean(1,keepdims=True)
 return t/np.maximum(np.linalg.norm(t,axis=1,keepdims=True),1e-9)
def build(s):
 o=obs(s);trace=np.load(PRE42/f'trace{s}.npz');bank=np.load(PRE42/f'bank{s}.npz')
 ix=bank['ix'];p=o['xy'][ix];h=o['h'][ix]
 assert np.array_equal(ix,np.flatnonzero((o['h']==o['c'])&(o['h']>0)))
 z=trace['z'][ix];z=np.where(trace['elig'][ix,None],z,0.)
 Z=np.column_stack([h,z,bank['raw'][:,:,0],bank['axial']])
 assert Z.shape==(len(p),51)
 img=gray(ws(s)/'images/v01.png');target=sample_patch(img,p)
 root=LAST/f'extra{s}';m=maps(root,views)
 assert set(views).isdisjoint(bank['ids'])
 scores=np.zeros(Z.shape+(4,2),dtype=np.float32)
 ii,kk=np.where((Z>0)&((Z!=h[:,None])|(np.arange(51)==0)))
 for col,u in enumerate(views):
    im=gray(root/f'images/v{u:02}.png')
    for j in range(0,len(ii),24000):
        i=ii[j:j+24000];k=kk[j:j+24000];x=p[i];a=Z[i,k]
        uv,q=project(cams[str(u)],world(cam['1'],x,a))
        v=sample(cams,u,x,a,m[u])
        mask=(q>0)&((uv>=2)&(uv<[797,597])).all(1)
        dvalid=mask&(v[:,2]>0)&(v[:,4]>0)
        # Bounded triangular kernel on 2 mm axial mismatch and 1 pixel reprojection error.
        cost=np.maximum(np.abs(q-v[:,2])/2,v[:,3])
        scores[i,k,col,1]=np.where(dvalid,np.maximum(1-cost,0.),0.)
        unit=sample_patch(im,uv)
        scores[i,k,col,0]=np.where(mask,np.maximum((unit*target[i]).sum(1),0.),0.)
 assert np.isfinite(scores).all() and scores.min()>=0 and scores.max()<=1.000001
 write(A/f'obs{s}.npz',ix=ix,Z=Z,S=scores)
 print(now(),s,len(ix),len(ii),flush=True)
if __name__=='__main__':
 for s in sets[sys.argv[1]]:build(s)
