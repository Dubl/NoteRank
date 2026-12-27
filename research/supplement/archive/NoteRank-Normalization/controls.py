from case import *
import engine
from features import encode
cut={r['id']:int(r['base_threshold']) for r in csv.DictReader(open(base/'inputs/crops.csv'))}
cut['R0101 print']=138
auto=engine.binary
def calc(k,policy):
 t=cut[k] if policy=='archived' else None
 engine.binary=auto if t is None else lambda im:(im<=t).astype('uint8')
 try:
  return process(imgs[k])
 finally:engine.binary=auto
rows=[]
for p in ['automatic','archived']:
 for k in imgs:
  if k.startswith('page '):continue
  v,m=calc(k,p)
  for npol in ['automatic','archived']:
   n=sum(calc('page '+str(i),npol)[0] for i in (1,2,3))
   for j in (1,2):
    g=norm([features[r][0,j] for r in ref])
    note=norm([n[j-1]])[0];d=np.linalg.norm(g-note,axis=1)
    s=np.linalg.norm(norm([v[j-1]])[0]-note)
    row=[k,labels[j],p,npol,s,1+sum(d<s),*m]
    rows.append(row)
    if k=='right':print(row)
save('cutoff-check','sample method sample_cutoff note_cutoff distance rank_of_658 input_height scale width_estimate step height_only_H height_only_W combined_H combined_W',rows)
rows=[]
for p in ['automatic','archived']:
 for npol in ['automatic','archived']:
  n=sum(encode(imgs['page '+str(i)][0],1,127 if npol=='archived' else None) for i in (1,2,3))
  note=norm([n])[0]
  g=norm([features[r][0,0] for r in ref])
  d=np.linalg.norm(g-note,axis=1)
  planes=[cv.imread('audit/legacy/p-%d_1.png'%i,0) for i in [1,2]]
  v=sum(encode(im,1,134 if p=='archived' else None) for im in planes)
  s=np.linalg.norm(norm([v])[0]-note)
  row=[p,npol,s,1+sum(d<s)]
  rows.append(row);print(row)
print('auto at historical scale', [cv.threshold(im,0,1,cv.THRESH_OTSU)[0] for im in planes])
save('baseline-cutoff','sample_cutoff note_cutoff distance rank_of_658',rows)
note=norm([sum(calc('page '+str(i),'archived')[0][1] for i in (1,2,3))])[0]
d=np.linalg.norm(norm([features[r][0,2] for r in ref])-note,axis=1)
print('nearest',min(d))
sweep=[]
for t in range(110,181):
 cut['right']=t
 v,m=calc('right','archived')
 s=np.linalg.norm(norm([v[1]])[0]-note)
 sweep.append([t,s,1+sum(d<s),m[0],m[1],m[3]])
save('threshold-sweep','cutoff distance rank_of_658 measured_height scale step',sweep)
