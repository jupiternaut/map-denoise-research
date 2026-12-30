from sources import *
import shutil
sys.addaudithook(guard)
def loadmap(path,w):
 with open(path,'rb')as f:
    fmt=f'{w}&{w*3//4}&1&'.encode()
    assert f.read(len(fmt))==fmt
    v=np.fromfile(f,dtype='<f4').reshape(w*3//4,w)
    assert np.all(np.isfinite(v))
    return np.maximum(v,0)
def main():
 import pycolmap as pc
 from PIL import Image
 assert pc.has_cuda and pc.__version__=='4.2.1'
 for w in [400,800]:
    for s in ext:
        src=ws(s);dst=A/f'{s}_{w}';ratio=w/800
        data=get(LAST/f'{s}_lock.json');verify(data['files'])
        for sub in ['images','sparse','stereo/depth_maps','stereo/normal_maps','stereo/consistency_graphs']:(dst/sub).mkdir(parents=True,exist_ok=True)
        if not (dst/'config.json').exists():
            for f in (src/'images').glob('*.png'):
                if w==800:shutil.copyfile(f,dst/'images'/f.name)
                else:Image.open(f).resize((w,w*3//4),Image.Resampling.BOX).save(dst/'images'/f.name)
            for k in ['images.txt','points3D.txt']:shutil.copyfile(src/'sparse'/k,dst/'sparse'/k)
            lines=[]
            for l in (src/'sparse/cameras.txt').read_text().splitlines():
                if not l.strip():continue
                j,kind,_,_,*par=l.split()
                lines.append(f'{j} {kind} {w} {w*3//4} '+' '.join(str(float(v)*ratio)for v in par))
            (dst/'sparse/cameras.txt').write_text('\n'.join(lines)+'\n')
            assert pc.Reconstruction(dst/'sparse').num_reg_images()==14
            save(dst/'config.json',dict(utc=now(),files={str(f):sha(f)for f in dst.rglob('*')if f.is_file()},jobs=data['jobs'][1:14:2]))
        cfg=get(dst/'config.json');verify(cfg['files'])
        for j in cfg['jobs']:
            u=j['view'];p=dst/f'{u}.json'
            assert u in range(2,15,2) and not j['options']['geom_consistency']
            if not p.exists():
                with lock():
                    start=now()
                    pc.patch_match_stereo(workspace_path=str(dst),config_path=j['cfg'],options=pc.PatchMatchOptions(j['options']))
                    files=[dst/f'stereo/{k}/v{u:02}.png.photometric.bin'for k in ['depth_maps','normal_maps']]
                    n=int((loadmap(files[0],w)>0).sum())
                    save(p,dict(start=start,end=now(),files={str(f):sha(f) for f in files},n=n))
            verify(get(p)['files']);print(now(),s,w,u,get(p)['n'],flush=True)
if __name__=='__main__':main()
