from geometry import *
def run(s):
 o=obs(s);xy,h,c=[o[k]for k in ['xy','h','c']]
 assert np.array_equal(h>0,c>0)
 ix=np.flatnonzero(h!=c);p=xy[ix];a=h[ix];b=c[ix];n=np.minimum(a,b);f=np.maximum(a,b)
 caps=cameras(s);K,R,O=matrix(caps['1'])
 z=depth(ws(s)/'stereo/depth_maps/v01.png.geometric.bin')
 assert np.array_equal(z[p[:,1],p[:,0]],a)
 r=np.c_[p,np.ones(len(p))]@np.linalg.inv(K).T
 Xn=world(caps['1'],p,n);Xf=world(caps['1'],p,f)
 rows=[]
 for u in o['ids']:
    v=caps[str(u)];ku,ru,ou=matrix(v)
    d=maps(Q38/f'extra{s}' if isinstance(s,int) and u in extra else ws(s),[u])[u]
    sn,zn=project(v,Xn);sf,zf=project(v,Xf)
    ok=(zn>0)&(zf>0)
    for q in (sn,sf):ok&=((q>=0)&(q<[799,599])).all(1)
    S=R@(ou-O);ok&=S[2]<n
    delta=(S[:2]-S[2]*r[:,:2])*((f-n)/np.maximum(f-S[2],1e-6))[:,None]
    dp=delta@K[:2,:2].T/n[:,None];length=np.linalg.norm(dp,axis=1)
    unit=dp/np.maximum(length[:,None],1e-9)
    i,j=np.rint(p[:,None,:]+unit[:,None,:]*np.arange(1,65)[None,:,None]).astype(int).transpose(2,0,1)
    Z=z[np.clip(j,0,599),np.clip(i,0,799)]
    radius=.5+np.cumprod((i>=0)&(j>=0)&(i<800)&(j<600)&(abs(Z-n[:,None])<=.01*n[:,None]),axis=1).sum(1)
    disp=np.linalg.norm(sn-sf,axis=1)
    H,C=[sample(caps,u,p,t,d) for t in (a,b)]
    slope=(r@R)@ru[2];beta=ru[2]@(O-ou)
    np.testing.assert_allclose(H[:,1],slope*a+beta,atol=1e-8)
    np.testing.assert_allclose(C[:,1],slope*b+beta,atol=1e-8)
    same=np.all(H[:,5:]==C[:,5:],1)
    assert np.array_equal(H[same,2],C[same,2])
    rows.append(np.column_stack([ok,disp,np.minimum(disp-1,radius-length),same,slope,np.full(len(a),beta),H[:,0],C[:,0],H[:,1],C[:,1],H[:,2],C[:,2]]))
 F=np.stack(rows,axis=1)
 k=abs(a-b)>.02*a
 assert np.array_equal(ix[k],o['ix'])
 np.testing.assert_array_equal(F[k,:,0],o['V'])
 np.testing.assert_allclose(F[k,:,1],o['F'][:,:,0],atol=1e-8)
 y=F[k,:,6:8].copy();rev=a[k]>b[k];y[rev]=y[rev,:,::-1]
 np.testing.assert_array_equal(y,o['Y'])
 write(A/f'rays{s}.npz',ix=ix,F=F)
 print(now(),s,len(ix),k.sum(),flush=True)
if __name__=='__main__':
 for s in sets[sys.argv[1]]:run(s)
