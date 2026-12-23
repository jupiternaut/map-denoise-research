from pathlib import Path
import json,os,sys
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import distance_transform_edt
F=Path(os.environ['F'])
def read(f): return json.loads(Path(f).read_bytes())
dev=sys.argv[1]=='dev'
seen=set()
if dev:
    pol={s:[ring] for n in (6,10) for s,ring in read(F/f'silhouettes{n}.json').items() if s not in ('7','8')}
    pol.update(read(F/'silhouettes4.json'))
    assert len(pol)==18
    seen={(r['scene'],*r['xy']) for r in read(F/'scores.json')['rows']}
    step=8
else:
    pol=read('exam_polygons.json')
    assert len(pol)==8
    step=6
Path('grid').mkdir(exist_ok=True)
tot=0
for key,rings in pol.items():
    s=int(key)
    mask=Image.new('L',(800,600))
    for ring in rings:ImageDraw.Draw(mask).polygon(list(map(tuple,ring)),fill=1)
    m=distance_transform_edt(np.array(mask))>=9
    xy=[[x,y] for y in range(26,575,step) for x in range(26,775,step) if m[y,x] and (s,x,y) not in seen]
    print(s,len(xy))
    with open(f'grid/{s}.json','x') as f:json.dump(xy,f)
    tot+=len(xy)
print('sum',tot)
