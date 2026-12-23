from solver import *
def block(event,args):
    if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
        s=os.fsdecode(args[0]).lower()
        if any(k in s for k in ('.ply','.mat','truth/','refs.json','scores.json','results.json','/real/','_book.csv','_pairs.csv','verified.json')):raise PermissionError(s)
if __name__=='__main__':
    sys.addaudithook(block)
    bridge=sys.argv[1]=='bridge'
    stage='bridge' if bridge else 'main'
    root=O if bridge else Path('.')
    out=Path('back' if bridge else 'pred')
    out.mkdir(exist_ok=True)
    suffix='replay_seal.json' if bridge else 'sealed.json'
    spec=read(stage+'.json')
    assert spec['model']==sha(stage+'.pt')
    assert all(sha(f)==h for f,h in spec['source'].items())
    scans=REPLAY if bridge else read('exam/exam_scenes.json')
    assert not set(scans)&set(spec['trained']+spec['calibration'])
    if not bridge:
        lock=read('frozen.json')
        assert lock['test']==scans and all(sha(f)==v for f,v in lock['files'].items())
    old=t.load('model.pt',map_location='cuda',weights_only=True)
    state=t.load(stage+'.pt',map_location='cuda',weights_only=True)
    outputs={}
    print(now(),stage,'begin',t.cuda.get_device_name(0),flush=True)
    for s in scans:
        d=data(s,root)
        pred=forward(d,state,old)
        if bridge:
            # Check frozen comparison arms only; no prior laser labels are loaded.
            a=np.load(O/f'pred/{s}.npz')
            for k in ['review','plain']:
                assert np.max(abs(a['z'][:,a['names'].tolist().index(k)]-pred[k]['z']))<1.e-7
        path=str(out/f'{s}.npz')
        savepred(d,pred,path)
        for f in [path,str(root/f'bank/{s}.npz'),f'optics/{s}.npz']:outputs[f]=sha(f)
        print(now(),s,len(d['z']),outputs[path],flush=True)
    if not bridge:assert all(sha(f)==v for f,v in lock['files'].items())
    write(suffix,dict(time=now(),outputs=outputs,stage=stage,src=sha('run.py'),frozen=sha('bridge.json' if bridge else 'frozen.json')))
    print('finished',now(),suffix)
