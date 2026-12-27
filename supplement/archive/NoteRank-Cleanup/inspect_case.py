from clean import *
from evaluate import *
from iam import ids
from collections import defaultdict
ref,q,ix,split=ids()
F=dict(np.load('clean.npz'))
groups=defaultdict(list)
for r in csv.DictReader(open('NR-Parity/fixtures/inputs/crops.csv')):
 groups[r['id']].append(cv.imread('NR-Parity/fixtures/inputs/crops/'+r['crop'],0))
p=[groups['page '+k] for k in '123']
def compute(inputs,mode,h=22):
 bg,c,r=prepare(inputs)
 return height_only([inputs,bg,c][mode],h,True)
G=norm([F[k][0,3] for k in ref])
rows=[]
for name in ['writing exercise','right']:
 src=groups[name]
 for i in [1,2]:
  desc,ms,h,s=compute(src,i)
  if name=='writing exercise':cv.imwrite('London-%d.png'%i,255-255*ms[0])
  for j in [1,2]:
   note=norm([sum(compute(a,j)[0] for a in p)])[0]
   g=np.linalg.norm(G-note,axis=1)
   score=np.linalg.norm(norm([desc])[0]-note)
   rows.append([name,i,j,h,score,1+sum(g<score)])
 print(rows[-4:])
 if name=='writing exercise':
  for u in range(19,26):
   score=np.linalg.norm(norm([compute(src,2,u)[0]])[0]-note)
   print(u,score,1+sum(g<score))
save('isolation','sample sample_stage target_stage height distance rank',rows)
groups['R0101 print']=[groups['sample letter'][0][66:],*groups['sample letter'][1:]]
distances=[]
for name in ['right','sample letter','R0101 print','word list','left']:
 for j in range(3):
  a,b=norm([compute(groups[k],j)[0] for k in ['writing exercise',name]])
  distances.append([name,j,np.linalg.norm(a-b)])
save('london-pairs','sample stage distance',distances)
