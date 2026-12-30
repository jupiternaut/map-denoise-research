from support import *
E=B/'runs/20261228T061750Z-final-p0-codex'
extra=[28,24,32,18]
old=get(E/'fresh/exam/cameras.json')
cam=old|{str(i):get(B/'runs/20261228T042033Z-owner-codex/newviews/cameras.json')[str(i)] for i in extra}
assert len(old)==25 and len(cam)==29
six=[89,33,42,73,82,127]
nine=[49,50,85,52,54,101,100,128,61]
def source(s):
 r=E/'fresh' if s in six else B/'runs'/('20261228T035516Z-harm-codex' if s in nine[:3] else '20261228T033006Z-microgain-codex' if s in nine[3:6] else '20261228T045359Z-p0p1-codex/fresh')
 return r/f'{s}-geo'
PRE=B/'runs/20261229T233428Z-geometry-interval-codex'
Q38=B/'runs/20261229T230501Z-geometry-stability-codex'
def ws(s):return source(s) if isinstance(s,int) else LAST/(s.removesuffix('_stress')+'-geo')
def cameras(s):return cam if isinstance(s,int) else get(LAST/s.removesuffix('_stress')/'cameras.json')
def obs(s):return dict(np.load((PRE if isinstance(s,int) else LAST)/f'obs{s}.npz'))
def photo(s,u):
 return (Q38/f'extra{s}' if isinstance(s,int)and u in extra else ws(s))/f'images/v{u:02}.png'
LAST=B/'runs/20261230T002651Z-geometry-evidence-codex'
ext=['relief_2','delivery_area']
sets={'six':six,'nine':nine,'ext':ext,'stress':[s+'_stress' for s in ext]}
PRE41=B/'runs/20261230T004412Z-geometry-scale-codex'
PRE42=B/'runs/20261230T005626Z-geometry-trace-codex'
