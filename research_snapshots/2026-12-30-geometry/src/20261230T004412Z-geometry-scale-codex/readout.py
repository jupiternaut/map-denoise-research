from sources import *
import csv
groups=['six_fixed','nine_fixed','ext_external','stress_external','six_full','nine_full']
def rows(g,t='scores'):
 return [r for r in csv.DictReader(open(A/f'{g}_{t}.csv')) if r['scene']=='all' or 'external' in g]
def view(g):
 if not (A/f'{g}_scores.csv').exists():return
 for s in dict.fromkeys(x['scene']for x in rows(g)):
    print(g,s,'n good bad lost newbad heal direct lost_C newbad_C lost_heal tail MSE')
    for x in rows(g):
        if x['scene']==s:print(x['name'],*[x[k]for k in 'n good bad lost newbad heal direct lost_C newbad_C lost_heal tail'.split()],round(float(x['mse']),1))
    for x in rows(g,'oracle'):
        if x['scene']==s and (x['d']=='5' or x['name']=='all'): print('oracle',x['d'],x['name'],*[x[k]for k in 'review bound segment inside immovable movedfail keepwins Cwins inter_mid inter_invert'.split()])
if __name__=='__main__':
 for g in sys.argv[1:] or groups:view(g)
