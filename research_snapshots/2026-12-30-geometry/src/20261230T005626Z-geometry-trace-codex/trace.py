from geometry import *
def trace(s):
 root=E if s in six else B/'runs/20261228T045359Z-p0p1-codex'
 path=root/f'obs/{s}.npz';assert sha(path)==get(path.with_suffix('.json'))['files'][str(path)]
 with np.load(path)as t:z,h,xy=[t[k]for k in ['z','h','xy']]
 o=obs(s);p=np.load(E/f'pred/{s}.npz')
 assert np.array_equal(h,o['h'])and np.array_equal(xy,o['xy'])
 i=np.arange(len(h));elig=z[:,4]>0
 assert np.array_equal(elig,(h>=457)&(h<=758))
 avail=elig&((z>0)&(z!=h[:,None])).any(1)
 win=np.where(avail,z[i,p['winner']],h)
 score=p['rank_score'];take=avail&(score>.35)
 assert np.all((win[avail]!=h[avail])&(win[avail]>0))
 np.testing.assert_array_equal(win,p['r'])
 np.testing.assert_array_equal(np.where(take,win,h),o['c'])
 write(A/f'trace{s}.npz',z=z,elig=elig,avail=avail,win=win,score=score)
 print(s,len(h),int(take.sum()),flush=True)
if __name__=='__main__':
 for s in six+nine:trace(s)
