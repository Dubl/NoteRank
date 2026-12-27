from clean import *
from evaluate import *
from pathlib import Path
import json
def old_print():
 orig=[cv.imread(f'NR-Parity/legacy/letter-{i}_1.png',0) for i in range(1,5)]
 orig[0]=orig[0][96:]
 from features import encode
 return sum(encode(z,1,138) for z in orig)
if __name__=='__main__':
 base=Path('NR-Parity/fixtures'); ref,q,ix,split=ids()
 bins=json.load(open('NR-Parity/results/bins.json'))
 f=dict(np.load('clean.npz'))
 orig=json.load(open(base/'audit/control-distances.json'))['1+2+3'][0]
 imgs=defaultdict(list)
 for r in csv.DictReader(open(base/'inputs/crops.csv')):
  imgs[r['id']].append(cv.imread(str(base/'inputs/crops'/r['crop']),0))
 imgs['R0101 print']=[imgs['sample letter'][0][66:],*imgs['sample letter'][1:]]
 case={};stats=[];byimg={};diag=[]
 for name,images in imgs.items():
  bg,cleaned,removed=prepare(images)
  byimg[name]=cleaned
  v=[bins['frozen|'+name+'|1|0'] if name!='R0101 print' else old_print()]
  for m,x in zip(methods[1:],[images,bg,cleaned]):
   desc,masks,h,s=height_only(x,return_masks=True)
   v.append(desc)
   stats.append([name,m,h,s,height(masks),sum(np.sum(i) for i in masks)/sum(i.size for i in masks),desc.sum()])
   if name=='right':
    for i,mask in enumerate(masks):cv.imwrite(f'{m}-{i}.png',255-255*mask)
  for i,(a,b,c,r) in enumerate(zip(images,bg,cleaned,removed)):
   def runs(img):
    return int(cv.morphologyEx(binary(img),cv.MORPH_OPEN,np.ones((1,round(img.shape[1]*.08)|1),np.uint8)).sum())
   diag.append([name,i,int(r.sum()),a.size,runs(a),runs(b),runs(c)])
  case[name]=np.array(v)
 results=[];dists=[]
 for j,method in enumerate(methods):
  note=norm([sum(case['page '+str(i)][j] for i in (1,2,3))])[0]
  g=norm([f[k][0,j] for k in ref])
  d=np.linalg.norm(g-note,axis=1);dists.append(sorted(d))
  if j==0:assert max(abs(np.sort(d)-orig))<1e-12
  print(method,'best',d.min())
  for name,v in case.items():
   if name.startswith('page '):continue
   score=np.linalg.norm(norm([v[j]])[0]-note)
   results.append([method,name,score,1+sum(d<score)])
   print(name,round(score,6),results[-1][-1])
 save('ranks','method sample distance rank_of_658',results)
 save('gallery',' '.join(methods),zip(*dists))
 save('geometry','sample method original_proxy scale measured_after coverage counts',stats)
 save('historical-edits','sample region edited_pixels total_pixels long_ink_original long_ink_paper long_ink_clean',diag)
 sens=[]
 for h in range(19,26):
  v=height_only(byimg['right'],H=h)
  s=np.linalg.norm(norm([v])[0]-note)
  sens.append([h,s,1+sum(d<s)])
 save('sample-height-check','sample_target_height distance rank_of_658',sens)
 print('sensitivity',sens)
