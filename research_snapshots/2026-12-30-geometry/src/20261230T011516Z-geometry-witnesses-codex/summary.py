from sources import *
import csv
def table(group,mode,tag):
 return list(csv.DictReader(open(A/f'{group}_{mode}_{tag}.csv')))
def pooled(m,k):
 parts=[[x for x in table(g,m,k)if x['scene']=='all']for g in ['six','nine']]
 for a,b in zip(*parts):
    yield {q:v if q in ['name','subset']else 'all'if q in ['scene','group']else int(v)+int(b[q]) if q not in ['sse','combined_sse','mse','combined_mse']else float(v)+float(b[q])for q,v in a.items()}
if __name__=='__main__':
 for m in ['fixed','full']:
    for x in pooled(m,'scores'):
        if m=='full'and x['name'] not in ['C','old19_joint_robust','rays_joint_robust','union_joint_robust']:continue
        print(m,x['name'],*[x[k] for k in 'good bad edits blind recover direct_C rank gate novel weak newbad_C lost_C'.split()],round(x['sse']/x['n'],2))
 for x in pooled('fixed','cuts'):
    if x['subset']in ['all','rank','weak','gate']:print(x['name'],x['subset'],*[x[k]for k in 'n possible top direct mean robust'.split()])
