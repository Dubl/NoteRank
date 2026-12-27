from reference import encode
import numpy as np, json,csv,cv2,bisect,statistics
bins=json.load(open('bins.json'))
iam=json.load(open('control-distances.json'))
def get(k,r='1',o=0):return np.array(bins[f'frozen|{k}|{r}|{o}'])
def norm(a):
 a=a.reshape(2,256)
 return np.sqrt(a/a.sum(axis=1,keepdims=True))/2
def score(a,t='1+2+3'):
 n=sum(get('page '+p) for p in t.split('+'))
 d=float(np.linalg.norm(norm(n)-norm(a)))
 g=iam[t][0]
 assert len(g)==657 and g==sorted(g)
 return d,1+bisect.bisect_left(g,d)
rows=[]
for z in csv.DictReader(open('grid-729.csv')):
 if z['target']=='1+2+3' and z['gallery']=='0':
  k,r,o=z['id'],z['scale_factor'],int(z['threshold_delta'])
  d,rank=score(get(k,r,o))
  assert rank==int(z['rank_of_658']) and abs(d-float(z['distance']))<1e-12
  rows.append([k,r,o,d,rank])
assert len(rows)==81
for r in ['1','0.8','1.2']:
 for o in [0,-15,15]:
  imgs=[cv2.imread(f'legacy/letter-{j}_{r}.png',0) for j in range(1,5)]
  a=sum(encode(im,1,138+o) for im in imgs[1:])
  assert np.array_equal(a+encode(imgs[0],1,138+o),get('sample letter',r,o))
  # first full print line begins around y=78 in source, y=12 is the archived crop origin.
  y=round(66*1.45*float(r))
  b=a+encode(imgs[0][y:],1,138+o)
  l=get('writing exercise',r,o)
  f=get('pageant',r,o)
  for name,v in [('R0101 print',b),('R0101 omit first crop',a),('print + London',b+l),('London + form',l+f),('print + London + form',b+l+f)]:
   rows.append([name,r,o,*score(v)])
with open('results.csv','w') as h:
 w=csv.writer(h);w.writerow(['sample','scale_multiplier','threshold_delta','distance','rank_of_658']);w.writerows(rows)
for k,r,o,d,rank in rows:
 if r=='1' and not o:
  ranks=[row[-1] for row in rows if row[0]==k]
  print(k,round(d,6),rank,min(ranks),statistics.median(ranks),max(ranks))
