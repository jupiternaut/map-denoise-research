"""Evaluation of sealed arrays. No access to training code is necessary."""
import os,csv,hashlib,json,sys
import numpy as np
from pathlib import Path
from metric import errors
from datetime import datetime,timezone
def read(f):return json.loads(Path(f).read_bytes())
def sha(f):
    with open(f,'rb') as fh:return hashlib.file_digest(fh,'sha256').hexdigest()
def count(m):return int(m.sum())
def write(f,v):
    with open(f,'x') as fh:json.dump(v,fh,indent=1,allow_nan=False,ensure_ascii=False)
def run(stage):
    replay=stage=='bridge'
    root=Path(os.environ['O']) if replay else Path('.')
    folder='back' if replay else 'pred'
    sf='replay_seal.json' if replay else 'sealed.json'
    seal=read(sf)
    assert all(sha(f)==h for f,h in seal['outputs'].items())
    labels=read(root/'truth/exam.json')
    if not replay:
        assert read('frozen.json')['time']<seal['time']<read('eval_lock.json')['time']<labels['start']
        for f in ['eval_lock.json','frozen.json']:assert all(sha(k)==v for k,v in read(f)['files'].items())
    records=[]
    for item in labels['results']:
        s=item['scene']
        a=np.load(f'{folder}/{s}.npz')
        lf=root/f'truth/{s}.npz';assert sha(lf)==item['output_sha']
        l=np.load(lf)
        assert np.array_equal(a['xy'],l['xy'])
        names=a['names'].tolist();fam=a['fam'].tolist()
        z=a['z'];v=l['valid']
        e=errors(l,z)
        rawerr=errors(l,a['raw'])
        stable=(abs(l['tight']-l['zref'])<=.5)&(abs(l['loose']-l['zref'])<=.5)
        tags=['blocked','over','under','white','black','weak','occlusion','free','low_signal']
        records.append([q[v] for q in [np.full(len(z),s),a['xy'],z,e,rawerr,a['rank'],a['k'],a['p'],a['b'],l['single_max'],l['ps_max'],l['zref'],stable,
              np.stack([a[k] for k in tags],1),a['info'],a['coverage']]])
    sid,xy,z,e,er,rank,k,p,b,sm,pm,ref,stable,flags,fisher,cov=[np.concatenate(q) for q in zip(*records)]
    assert len(sid)==labels['totals']['valid'] and np.array_equal(np.isinf(e),z==0)
    ix=names.index
    hit=ix('hit');risk=ix('risk');review=ix('review')
    ok=e<=1;bad=(e>5)&(z>0);na=z==0
    assert not (na[:,risk]&~na[:,hit]).any()
    methods=['dense','full','agree','hit']+fam
    zero=pm==0;empty=na[:,hit];ora=ok[:,:19].any(1)
    masks=dict(all=sid>0,single=sm==0,seven=zero,both=(sm==0)&zero,empty7=zero&empty,existing7=zero&~empty,oracle7=zero&ora,
        absent7=zero&~ora,all_empty=empty,over7=zero&empty&flags[:,1],under7=zero&empty&flags[:,2],
        white7=zero&empty&flags[:,3],stable7=zero&stable)
    scans=np.unique(sid)
    def counts(m):
        lines={}
        for a in methods:
            i=ix(a);lines[a]=[count(m&d[:,i]) for d in [ok,bad,na]]
        return dict(n=count(m),counts=lines)
    def compare(m,base):
        h=ix(base);i=risk
        gain=m&~ok[:,h]&ok[:,i];lost=m&ok[:,h]&~ok[:,i]
        n=np.array([count(m&(sid==s)) for s in scans])
        delta=np.array([count(gain&(sid==s))-count(lost&(sid==s)) for s in scans])
        good=n>0
        ci=None
        if good.any():
            r=np.random.default_rng(954).choice(np.flatnonzero(good),(20000,count(good)))
            ci=np.quantile(100*delta[r].sum(1)/n[r].sum(1),[.025,.975]).tolist()
        return dict(new=count(gain),lost=count(lost),net=count(gain)-count(lost),large=count(bad[:,i]&m)-count(bad[:,h]&m),
          blank_ok=count(gain&na[:,h]),repaired=count(gain&~na[:,h]),blank_big=count(m&na[:,h]&bad[:,i]),
          stopped=count(m&na[:,i]&~na[:,h]),lost_to_blank=count(lost&na[:,i]),wins=count(delta>0),ties=count(good&(delta==0)),losses=count(delta<0),ci=ci)
    def layer(m):
        q={}
        for j,a in enumerate(fam):
            ii=ix(a)
            raw=ok[np.arange(len(z)),k[:,j]]
            q[a]=dict(chosen=count(raw&m),kept=count(raw&m&~na[:,ii]),offset_good=count(m&(er[:,j]<=1)),
               refused_after_offset=count(m&(er[:,j]<=1)&na[:,ii]),assigned=count(m&~na[:,ii]))
        return q
    def budgets(m):
        available=np.flatnonzero(m)
        result={}
        for key,num in [('previous',count(m&~na[:,review])),('10%',len(available)//10),('25%',len(available)//4),('50%',len(available)//2)]:
            line={}
            for j,a in enumerate(fam):
                take=available[np.argsort(-rank[m,j],kind='stable')[:num]]
                line[a]=[count(er[take,j]<=1),count(er[take,j]>5)]
            result[key]=dict(k=num,counts=line)
        return result
    cases={}
    for key,m in masks.items():
        row=counts(m)
        row.update(scenes={int(s):counts(m&(sid==s)) for s in scans},layers=layer(m),
          compare={a:compare(m,a) for a in ['hit','plain','review','regular','regularRisk','info','infoRisk','match']})
        if key in ['empty7','all_empty']:row['budgets']=budgets(m)
        cases[key]=row
        print(key,row['n'],[row['counts'][a] for a in ['hit','plain','review','regular','info','infoRisk','match','risk']],flush=True)
    if replay:
        assert cases['oracle7']['n']==615 and cases['seven']['counts']['review']==[87,638,945]
    def export(filename,mask):
        with open(filename,'x',encoding='utf-8-sig',newline='') as fd:
            w=csv.writer(fd)
            w.writerow(['scan','x','y','reference_mm','single_max','seven_max','any_correct_in_19','fisher','coverage_score','risk_choice','cal_p','cal_large']+tags
                 +[f'{a}_{k}' for a in methods for k in ['depth','error','status']])
            for i in np.flatnonzero(mask):
                vals=[]
                for a in methods:
                    j=ix(a)
                    vals+=['','','empty'] if na[i,j] else [z[i,j],e[i,j],'good' if ok[i,j] else 'large' if bad[i,j] else 'miss']
                w.writerow([sid[i],*xy[i],ref[i],sm[i],pm[i],int(ora[i]),fisher[i],cov[i],names[k[i,-1]],p[i,-1],b[i,-1],*flags[i].astype(int),*vals])
    if replay:export('old615.csv',masks['oracle7'])
    else:
        export('exam_all.csv',masks['all']);export('exam_seven.csv',zero)
    write(stage+'_results.json',dict(end=datetime.now(timezone.utc).isoformat(),stage=stage,seal=sha(sf),scenes=scans.tolist(),
        counts=labels['totals'],methods=methods,cases=cases))
    print('done',stage)
if __name__=='__main__':run(sys.argv[1])
