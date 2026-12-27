import numpy as np,csv
from iam import ids
from collections import defaultdict
r,q,ix,split=ids()
f=dict(np.load('clean.npz'));old=defaultdict(lambda: np.zeros(512))
with np.load('lines.npz') as lines:
 for key in lines.files:old[key.rsplit('-',1)[0]]+=lines[key][0]
assert all(np.array_equal(f[k][0,0],old[k]) for k in r+q)
print('baseline features verified',len(f))
def read(n):return list(csv.DictReader(open(n)))
a=read('iam-results.csv')
assert [int(v['correct']) for v in a if v['condition']=='standard' and v['split']=='all'][:2]==[264,264]
for k in [0,1]:
 rows=[z for z in read('edits.csv') if int(z['index'])>=657 and int(z['condition'])==k]
 for splitname,rows2 in [('all',rows),('evaluation',[rows[i] for i in split[150:]])]:
  ink,changed,added,hit,fixed=[sum(int(z[m]) for z in rows2) for m in ['source_ink','edited_source_ink','added_rule_pixels','edited_added_rule','total_edited']]
  print(k,splitname,'ink touched',changed/max(ink,1),'line touched',hit/max(added,1))
