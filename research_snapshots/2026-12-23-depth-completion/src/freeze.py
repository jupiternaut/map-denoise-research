import json,hashlib
from pathlib import Path
from datetime import datetime,timezone
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(f):return json.loads(Path(f).read_bytes())
s=read('exam/exam_scenes.json')
assert s==[13,41,103,64,60,47,32,95] and set(s)==set(map(int,read('exam_polygons.json')))
assert not any(Path(f'truth/{i}.npz').exists() or Path(f'bank/{i}.npz').exists() for i in s)
d=read('main.json')
assert not set(s)&set(d['trained']+d['calibration'])
assert sha('main.pt')==d['model'] and all(sha(f)==v for f,v in d['source'].items())
assert len(read('exam/stereo.json')['records'])==len(read('exam/calibration.json')['records'])==200
files=list(d['source'])+['PLAN.md','main.pt','main.json','grid.py','bank.py','truth.py','run.py','freeze.py','exam_polygons.json','outline_notes.md']
files+=['exam/'+k+'.json' for k in ('selection','cameras','exam_scenes','stereo','maps','calibration')]
files+=[f'grid/{i}.json' for i in s]
with open('frozen.json','x') as f:json.dump(dict(time=datetime.now(timezone.utc).isoformat(),test=s,files={k:sha(k) for k in files}),f,indent=1)
print('frozen',sha('frozen.json'))
