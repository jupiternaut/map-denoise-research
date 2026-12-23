import sys, json, hashlib, platform, time
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import scipy

ROOT = Path(sys.argv[1]).resolve()
SOURCES = ('dual-track-20261015T061530Z/geometry/revision_1',
           'completion-transfer-20261016T041050Z', 'f1b-confirm-20261024T220000Z')
def read(p):
    return json.loads(p.read_bytes())

def write(p, data):
    with Path(p).open('x') as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=1)
        f.write('\n')

def utc():
    return datetime.now(timezone.utc).isoformat()

def digest(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def scene_map(p):
    plan = read(p/'PLAN.json')
    return plan['variants']['delta0']['scenes'] if 'variants' in plan else plan['scenes']

from scipy.spatial import cKDTree
from collections import Counter
def ply(p):
 with p.open("rb") as f:
  while True:
   t=f.readline().strip()
   if t.startswith(b'element vertex'): n=int(t.split()[-1])
   if t==b'end_header':break
  assert (p.stat().st_size-f.tell())==27*n
  return np.fromfile(f,dtype=[('pos','<f4',(3,)),('aux','u1',(15,))],count=n)['pos'].astype(float)


def grade(x):
    return 'missing' if x is None else 'good' if x<=1 else 'mid' if x<=5 else 'bad'

def main():
    seal=read(Path('seal.json'))
    for name,h in seal['sha256'].items():
        assert h==digest(name),name
    pred=read(Path('predictions.json'))['rows']
    assert len(pred)==114
    arms=list(pred[0]['z'])
    start=utc()
    refs={}
    scores=[]
    for pd in SOURCES:
        p=ROOT/pd
        for ss,s in scene_map(p).items():
            sid=int(ss)
            P=np.array(s['cameras'][s['reference']]['P'])
            inv=np.linalg.inv(P[:,:3])
            C=-inv@P[:,3]
            file,=(p/'references').glob('**/stl%03d_total.ply'%sid)
            pts=ply(file)
            refs[str(file)]=dict(sha256=digest(file),vertices=len(pts))
            tree=cKDTree(pts)
            for r in pred:
                if r['scene']!=sid:
                    continue
                ray=inv@np.r_[r['pixel_xy'],1.]
                dist={a:None if z is None else float(tree.query(C+z*ray)[0]) for a,z in r['z'].items()}
                scores.append(dict(scene=sid,query=r['query'],distance_mm=dist,
                                   bins={a:grade(v) for a,v in dist.items()}))
            del tree,pts
            print('scan',sid,'cumulative',len(scores),flush=True)
    assert len(scores)==114
    def tab(rows):
        return {a:{key:sum(r['bins'][a]==key for r in rows) for key in ('good','mid','bad','missing')}
                for a in arms}
    total=tab(scores)
    per_scene={s:tab([r for r in scores if r['scene']==s]) for s in range(3,9)}
    write('scores.json',dict(rows=scores,totals=total,by_scene=per_scene,refs=refs,
            started_utc=start,finished_utc=utc(),seal_sha256=digest('seal.json')))
    print(json.dumps(total))
if __name__=='__main__':
    main()
