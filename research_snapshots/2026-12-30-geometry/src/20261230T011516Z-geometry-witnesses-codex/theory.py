import itertools
from fractions import Fraction as F
n=0
for v in itertools.product(range(-4,5),repeat=4):
 d=[F(q,4) for q in v]
 a=sum(d)/4;p=(sum(d)-max(d))/3
 assert p==min((sum(d)-q)/3 for q in d)and p<=a
 for g in [F(1,4),F(1,2),F(3,4),F(1)]:
    b=sum(x<g for x in d)
    assert sum(d)>=(4-b)*g-b
 if sum(x>0 for x in d)<2:assert p<=0
 n+=1
for data,b in [('aahh',2),('ahhh',3)]:
 assert all(sum(t!=label for t in data)<=b for label in 'ah')
print('PASS',n,'four-view score vectors, two indistinguishable pairs')
