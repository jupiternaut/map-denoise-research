import sys, json, hashlib, time, os
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
R=Path(sys.argv[1]).resolve()
PREV=R/'surface-20261222T185154Z-UtFTAP'
RUNS=('dual-track-20261015T061530Z/geometry/revision_1','completion-transfer-20261016T041050Z','f1b-confirm-20261024T220000Z')
OLD=[9,17,25,33,41,49]
ADD=[2,3,4,5,6,7,8,10,11,12,13,14,15,16,21,29,37,45]
VIEWS=sorted(OLD+ADD)
BASE=[]
EXT=[13,41,103,64,60,47,32,95]
def utc():return datetime.now(timezone.utc).isoformat()
def read(f): return json.loads(Path(f).read_bytes())
def write(f,d):
    with Path(f).open("x") as fp: json.dump(d,fp,ensure_ascii=False,allow_nan=False,indent=1)
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def plan(sid):
    p=R/RUNS[(sid-3)//2]
    x=read(p/'PLAN.json')
    return (x['variants']['delta0'] if 'variants' in x else x)['scenes'][str(sid)]
def block(event,args):
    if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
        q=os.fsdecode(args[0]).lower()
        if any(x in q for x in ('.ply','/references/','/evaluation_only/','.mat','scores.json','verify.json','geometry_check.json','results.json','data.json')):
            raise PermissionError(q)

import cv2,concurrent.futures,itertools,multiprocessing
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
sys.addaudithook(block)
cams={int(v):{k:np.array(d[k]) for k in ('P','K','C','Q')} for v,d in read('cameras.json').items()}
Y,X=np.mgrid[:600,:800].astype(np.float32)
def unit(x):return x/np.linalg.norm(x)
def stereo(a,b,images):
    # Common optical frame, epipolar lines horizontal. C_b-C_a points along +x.
    A,B=cams[a],cams[b]
    delta=B['C']-A['C']
    baseline=float(np.linalg.norm(delta))
    x=unit(delta)
    y=unit(np.cross(A['Q'][2]+B['Q'][2],x))
    z=unit(np.cross(x,y))
    Z=np.array([x,y,z])
    # Fit the rectified field to the mean viewing direction and baseline.
    f=min(1140.,205000./baseline)
    W,H=864,768
    focus=np.array([-45.,-20.,635.])
    uc=f*(x@(focus-A['C']))/(z@(focus-A['C']))
    vc=f*(y@(focus-A['C']))/(z@(focus-A['C']))
    cz=np.clip(z@(focus-A['C']),450.,730.)
    bias=f*baseline/cz
    lo=max(225.,cz-180.)
    hi=cz+250.
    minimum=int(np.floor((f*baseline/hi-bias-4)/16)*16)
    nn=int(np.ceil((f*baseline/lo-bias-minimum+4)/16)*16)
    if nn>336:
        minimum=max(minimum,-144)
        nn=336
    # Project world points to the two virtual cameras. cx_A - cx_B = -bias.
    def Hrect(M,cx):
        K=np.array([[f,0,cx],[0,f,H/2-vc],[0,0,1.]])
        return K@Z@M['Q'].T@np.linalg.inv(M['K'])
    L=Hrect(A,W/2-uc)
    T=Hrect(B,W/2-uc+bias)
    left=cv2.warpPerspective(images[a],L,(W,H))
    right=cv2.warpPerspective(images[b],T,(W,H))
    stereo=cv2.StereoSGBM_create(minDisparity=minimum,numDisparities=nn,blockSize=5,
              P1=8*25,P2=32*25,disp12MaxDiff=1,preFilterCap=31,uniquenessRatio=10,
              speckleWindowSize=48,speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM)
    disp=stereo.compute(left,right).astype(np.float32)/16.
    valid=(disp>=minimum)&(disp<minimum+nn-1)&(disp+bias>1.)
    # Check support footprint for both warped patches and consistency at their centers.
    vy,vx=np.mgrid[:H,:W].astype(np.float32)
    def mask(M):
        m=cv2.warpPerspective(np.ones((600,800),np.uint8),M,(W,H),flags=cv2.INTER_NEAREST)
        return cv2.erode(m,np.ones((7,7),np.uint8))
    valid&=(mask(L)>0)&(cv2.remap(mask(T),vx-disp,vy,cv2.INTER_NEAREST)>0)
    diff=cv2.absdiff(left,cv2.remap(right,vx-disp,vy,cv2.INTER_LINEAR))
    valid&=cv2.blur(diff,(5,5))<=24
    # For the source grid invert common-camera axial Z back to the original optical axis.
    L=L.astype(np.float32)
    k=L[2,0]*X+L[2,1]*Y+L[2,2]
    u=(L[0,0]*X+L[0,1]*Y+L[0,2])/k
    v=(L[1,0]*X+L[1,1]*Y+L[1,2])/k
    Zrect=f*baseline/np.maximum(disp+bias,1.)
    D=cv2.remap(np.where(valid,Zrect,0.).astype(np.float32),u,v,cv2.INTER_NEAREST)/k
    D[(D<200.)|(D>1100.)]=0.
    return D

def match(job):
    sid,tag,anchor,partners=job
    folder=Path(tag)/f'scan{sid}'
    path=folder/f'v{anchor:02d}.npy'
    folder.mkdir(exist_ok=True,parents=True)
    assert anchor!=1 and 1 not in partners and len(set(partners+[anchor]))==4
    names=partners+[anchor]
    images={i:np.load(Path('images')/f'scan{sid}'/f'v{i:02d}.npy') for i in names}
    maps=[stereo(anchor,i,images) for i in partners]
    # Require agreement of at least two distinct partners. No reference camera 1 used.
    d=np.zeros_like(maps[0])
    best=np.full_like(d,np.inf)
    for l,r in itertools.combinations(maps,2):
        err=np.abs(l-r)/np.maximum(.5*(l+r),1.)
        sel=(l>0)&(r>0)&(err<=.015)&(err<best)
        d[sel]=(l[sel]+r[sel])*.5
        best[sel]=err[sel]
    img=images[anchor].astype(np.float32)
    var=cv2.blur(img**2,(7,7))-cv2.blur(img,(7,7))**2
    d[var<1.5**2]=0.
    assert d.shape==(600,800) and np.isfinite(d).all()
    with path.open('xb') as fp: np.save(fp,d.astype(np.float32))
    return dict(scene=sid,folder=tag,view=anchor,partners=partners,valid=int((d>0).sum()),
                per_pair=[int((m>0).sum()) for m in maps],file=str(path),sha256=sha(path))
def main():
    start=utc()
    jobs=[]
    for sid in BASE+EXT:
        for tag,pool in [('depths',VIEWS)]:
            for i in pool:
                partners=sorted((v for v in pool if i!=v),key=lambda j:np.linalg.norm(cams[j]['C']-cams[i]['C']))[:3]
                jobs.append((sid,tag,i,partners))
    info=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=6,mp_context=multiprocessing.get_context('fork')) as ex:
        for i,msg in enumerate(ex.map(match,jobs)):
            info.append(msg)
            if (i+1)%6==0:
                print(utc(),i+1,'of',len(jobs),msg['scene'],msg['folder'],'valid',msg['valid'],flush=True)
    write('maps.json',dict(start=start,end=utc(),opencv=cv2.__version__,rows=info))
if __name__=='__main__':main()
