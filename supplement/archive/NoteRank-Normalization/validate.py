from iam import ids
import numpy as np,csv
from collections import defaultdict
def norm(x):
 x=np.array(x).reshape(-1,2,256)
 assert x.sum(2).min()>0
 return np.sqrt(x/x.sum(2,keepdims=True)).reshape(-1,512)/2
def save(name,cols,rows):
 with open(name+'.csv','w') as f:
  w=csv.writer(f);w.writerow(cols.split());w.writerows(rows)
def arrays():
 ref,q,ix,split=ids()
 old=defaultdict(lambda:np.zeros((3,512),np.int64))
 with np.load('lines.npz') as z:
  for name in z.files:old[name.rsplit('-',1)[0]]+=z[name]
 new=dict(np.load('normalized.npz'))
 return ref,q,ix,split,{k:np.concatenate([old[k][:len(v),None,:],v],1) for k,v in new.items()}
labels=['original','height','height_width']
if __name__=='__main__':
 ref,q,ix,split,features=arrays()
 results=[];details=[]
 for t,setting in enumerate(['standard','lowres','thick']):
  for j,method in enumerate(labels):
   g=norm([features[k][0,j] for k in ref]);b=norm([features[k][t,j] for k in q])
   d=np.stack([np.linalg.norm(g-v,axis=1) for v in b])
   genuine=d[np.arange(301),ix]
   ranks=(d<genuine[:,None]).sum(1)+1
   d[np.arange(301),ix]=np.inf
   if j==0:base=ranks.copy()
   for i in range(301):details.append([i,'evaluation' if i in split[150:] else 'development',setting,method,ranks[i],genuine[i],d[i].min()])
   for tag,subset in [('development',split[:150]),('evaluation',split[150:]),('all',split)]:
    hit=ranks[subset]==1;old=base[subset]==1
    other=d[subset];other=other[np.isfinite(other)]
    row=[setting,method,tag,len(hit),sum(hit),hit.mean(),sum(hit&~old),sum(old&~hit),np.median(genuine[subset]),np.median(other),np.mean((ranks[subset]-1)/656)]
    results.append(row)
    if tag!='development':print(*row[:8],np.round(row[8:],5))
 save('benchmark','condition method split queries correct rate gained_vs_original lost_vs_original median_genuine median_other mean_fraction_closer_than_true',results)
 save('per-query','index split condition method rank true_distance nearest_other',details)
 met=dict(np.load('measurements.npz'))
 allm=np.array([met[k][0] for k in ref+q])
 print('geometry',np.percentile(allm,[10,50,90],axis=0).round(2))
 print('steps',np.unique(allm[:,3],return_counts=True))
 save('geometry','index input_height scale width_estimate step height_only_H height_only_W combined_H combined_W',[[i,*x] for i,x in enumerate(allm)])
