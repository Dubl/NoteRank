from model import *
from distort import measure
from clean import cv
from collections import defaultdict
def historical():
 ref,q,ix,split=ids()
 G=dict(np.load('gallery.npz'))
 gallery=inputs(np.stack([G[k][0] for k in ref]))
 model=dict(np.load('correction.npz'))
 forms=defaultdict(list)
 for r in csv.DictReader(open('NR-Parity/fixtures/inputs/crops.csv')):
  forms[r['id']].append(cv.imread('NR-Parity/fixtures/inputs/crops/'+r['crop'],0))
 forms['R0101 print']=[forms['sample letter'][0][66:],*forms['sample letter'][1:]]
 pages=[measure(forms['page '+str(i)]) for i in range(1,4)]
 samples={k:measure(v) for k,v in forms.items() if not k.startswith('page ')}
 rows=[];gs=[];pos={}
 for target,ps in [('all',pages),('first',pages[:1]),('last_two',pages[1:])]:
  n=np.sum(ps,axis=0)
  n[512:]=np.mean(ps,axis=0)[512:]
  assert float(model['aux'])==0
  values=inputs(np.stack([n,*samples.values()]))
  for strength in [0,.5,.8,1.]:
   desc=apply(values,model,strength)
   g=apply(gallery,model,strength)
   distances=np.linalg.norm(g-desc[0],axis=1)
   if target=='all':
    gs.append(np.sort(distances))
    print('strength',strength,'closest IAM',min(distances))
   for name,a in zip(samples,desc[1:]):
    d=np.linalg.norm(a-desc[0])
    r=1+int(sum(distances<d))
    rows.append([target,strength,name,d,r]);pos[target,strength,name]=distances<d
    if target=='all' and strength in [0,1]:print(name,round(d,6),r)
 summary=[]
 for k in samples:
  a,b=pos['all',0,k],pos['all',1,k]
  summary.append([k,sum(a),sum(b),sum(a&b),sum(~a&b),sum(a&~b)])
 save('movement','sample closer_before closer_after closer_both newly_closer no_longer_closer',summary)
 save('case-scores','target strength sample distance rank_of_658',rows)
 save('note-gallery','baseline half four_fifths full',zip(*gs))
if __name__=='__main__':historical()
