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
methods=['historical','height','paper_height','clean_height']
if __name__=='__main__':
 ref,q,ix,split=ids()
 f=dict(np.load('clean.npz'));meta=dict(np.load('metrics.npz'))
 summary=[];details=[]
 for t,cond in enumerate(['standard','synthetic']):
  z=np.array([meta[k][t] for k in q])
  print(cond,'metrics',z.sum(0),'queries with edits',sum(z[:,4]>0))
  for j,label in enumerate(methods):
   gallery=norm([f[k][0,j] for k in ref]);X=norm([f[k][t,j] for k in q])
   D=np.stack([np.linalg.norm(gallery-u,axis=1) for u in X])
   pos=D[np.arange(len(q)),ix];rank=(D<pos[:,None]).sum(1)+1
   D[np.arange(len(q)),ix]=np.inf
   if j==0:old=rank.copy()
   if j==1:ht=rank.copy()
   if j==2:paper=rank.copy()
   for tag,sub in [('development',split[:150]),('evaluation',split[150:]),('all',split)]:
    correct=rank[sub]==1
    row=[cond,label,tag,len(sub),sum(correct),correct.mean(),np.median(pos[sub]),np.median(D[sub].min(1))]
    if j>=2:
     for base in [old,ht,paper]:
      yes=base[sub]==1
      row.extend([sum(correct&~yes),sum(~correct&yes)])
    else:row.extend(['']*6)
    summary.append(row)
    if tag!='development':print(cond,label,tag,row[4],round(row[5],4),*row[8:])
   for i in range(len(q)):details.append([cond,label,i,'evaluation' if i in split[150:] else 'development',rank[i],pos[i],D[i].min()])
 save('iam-results','condition method split N correct rate median_genuine median_closest_other gains_over_historical losses_vs_historical gains_over_height losses_vs_height gains_over_paper losses_vs_paper',summary)
 save('iam-queries','condition method index split true_rank genuine closest_other',details)
 save('edits','index condition source_ink edited_source_ink added_rule_pixels edited_added_rule total_edited',[[i,t,*meta[k][t]] for i,k in enumerate(ref+q) for t in range(len(meta[k]))])
