from sources import *
import csv
def read(k):
 return list(csv.DictReader(open(A/(k+'.csv'))))
def pooled(measure,mode='fixed'):
 r=[x for g in ['six','nine']for x in read(f'{g}_{mode}_{measure}') if x['scene']=='all']
 for k in dict.fromkeys(x['name']for x in r):
    t=[x for x in r if x['name']==k]
    yield dict(name=k,**{m:sum(float(x[m])for x in t)for m in t[0] if m not in ['scene','name','group']})
if __name__=='__main__':
 for m in ['fixed','full']:
    for q in pooled('causes',m):print(q)
    for q in pooled('scores',m):
        if m=='fixed' or q['name'] in ['C','unlock','axial_near']:print(q['name'],*[int(q[t])for t in ['good','bad','lost_C','newbad_C','recovered','novel','edits','ungraded']],round(q['sse']/q['n'],2))
 for q in pooled('bank'):print(q['name'],*[int(q[t])for t in ['any','good','heal','novel','at2','at3']])
 for q in read('ext_external_scores'):
    if q['name'] in ['h','C'] or 'shared' in q['name']:print(q['scene'],q['name'],q['good'],q['bad'],q['lost'],round(float(q['mse']),2))
