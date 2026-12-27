from validate import *
from engine import process,cv
import json
from pathlib import Path
ref,q,ix,split,features=arrays()
base=Path('audit/fixtures')
bins=json.load(open('audit/results/bins.json'))
orig=json.load(open(base/'audit/control-distances.json'))['1+2+3'][0]
imgs=defaultdict(list)
for r in csv.DictReader(open(base/'inputs/crops.csv')):
 imgs[r['id']].append(cv.imread(str(base/'inputs/crops'/r['crop']),0))
imgs['R0101 print']=[imgs['sample letter'][0][66:],*imgs['sample letter'][1:]]
cases={};geometry=[]
for name,images in imgs.items():
 v,m=process(images)
 old=bins['frozen|'+name+'|1|0'] if name!='R0101 print' else np.zeros(512)
 cases[name]=np.vstack([old,v]);geometry.append([name,*m])
 print(name,*np.round(m,3))
save('case-geometry','sample input_height scale estimated_width step height_only_H height_only_W combined_H combined_W',geometry)
results=[];gals=[]
for j,label in enumerate(labels):
 g=norm([features[k][0,j] for k in ref])
 note=norm([sum(cases['page '+str(i)][j] for i in (1,2,3))])[0]
 d=np.linalg.norm(g-note,axis=1)
 if j==0:assert np.max(abs(np.sort(d)-orig))<1e-12
 gals.append(np.sort(d))
 print(label,np.sort(d)[:4],ref[np.argmin(d)])
 for name,v in cases.items():
  if name.startswith('page '):continue
  s=np.linalg.norm(norm([v[j]])[0]-note) if name!='R0101 print' or j else 0.17274639408138184
  row=[label,name,s,1+sum(d<s)]
  results.append(row);print(name,round(s,6),row[-1])
save('case-ranks','method sample distance rank_of_658',results)
save('control-distances','original height height_width',zip(*gals))
