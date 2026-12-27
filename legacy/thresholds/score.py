import os,sys
os.chdir(sys.argv[1])
import csv,json,re,itertools,statistics
from collections import defaultdict,Counter
import numpy as np
def save(file,fields,rows):
 with open(file+'.csv','w') as f:
  wr=csv.writer(f);wr.writerow(fields.split());wr.writerows(rows)
def norm(x):
 x=np.array(x).reshape(-1,2,256)
 assert np.all(x.sum(2)>0)
 return np.sqrt(x/x.sum(2,keepdims=True)).reshape(-1,512)/2
def root(f):return re.sub('[a-z]+$','',f)
def dist(x,y):return np.sqrt(np.maximum(0,1-x@y.T*2))
def pair(x,y):return float(np.linalg.norm(x-y))
def pct(d):return np.round(np.percentile(d,[5,50,95]),7).tolist()
data=defaultdict(list)
with np.load('lines.npz') as f:
 for name in sorted(f.files):data[name.rsplit('-',1)[0]].append((name,f[name]))
ids=defaultdict(list)
who={}
for l in open('forms.txt'):
 if l.startswith('#'):continue
 k,w=l.split()[:2]
 if k in data:ids[w].append(k);who[k]=w
forms={k:np.stack([a for _,a in v]) for k,v in data.items()}
assert len(forms)==len(who)==1539 and min(a.sum(0).reshape(6,-1).sum(1).min() for a in forms.values())>500
refs=[min(v) for v in ids.values()]
ix=np.array([i for i,v in enumerate(ids.values()) if len(v)>1])
qs=[max(v) for v in ids.values() if len(v)>1]
assert len(qs)==301 and len(refs)==657
print('same prefix',sum(root(q)==root(refs[i]) for i,q in zip(ix,qs)))
A=norm([forms[k][:,0].sum(0) for k in refs])
D=dist(norm([forms[k][:,0].sum(0) for k in qs]),A)
best=D.min(1);right=D.argmin(1)==ix
true=D[np.arange(len(ix)),ix]
rank=1+(D<true[:,None]).sum(1)
second=np.sort(D,axis=1)[:,1]
D[np.arange(len(ix)),ix]=np.inf
alt,alt2=np.sort(D,axis=1)[:,:2].T
print(right.sum(),best[~right].min(),alt.min(),sorted(best[~right])[:6])
old=[r for r in csv.DictReader(open('queries.csv')) if r['mode']=='standard']
assert all(abs(true[i]-float(z['same_writer_distance']))<1e-10 and rank[i]==int(z['true_writer_rank']) for i,z in enumerate(old))
os.chdir(os.path.dirname(os.path.abspath(__file__)))
save('searches','query_index true_distance rank nearest runner_up closest_wrong second_wrong',zip(range(301),true,rank,best,second,alt,alt2))
rows=[];extra=[]
for mode,t,n in [('standard',0,99),('lowres',1,99),('thick',2,99),('first1',0,1),('first2',0,2),('first4',0,4)]:
 j=np.array([a for a,k in enumerate(qs) if len(forms[k])>=n or n==99])
 M=dist(norm([forms[qs[a]][:n,t].sum(0) for a in j]),A)
 correct=M.argmin(1)==ix[j]
 b,s=np.sort(M,axis=1)[:,:2].T
 M[np.arange(len(j)),ix[j]]=np.inf
 a,c=np.sort(M,axis=1)[:,:2].T
 for threshold in [.08,.09,.10,.105,.11,.115,.12,.125,.126,.13,.14,.145,.15,.16,.17,.18,.2,1]:
  for gap in [0,.01,.02,.03,.04]:
   accept=(b<threshold)&(s-b>=gap);miss=(a<threshold)&(c-a>=gap)
   rows.append([mode,threshold,gap,len(j),accept.sum(),(accept&correct).sum(),(accept&~correct).sum(),(~accept).sum(),miss.sum()])
   if threshold in [.125,.12] and gap in [0,.02,.03]:print(rows[-1])
save('thresholds','mode distance_strictly_below minimum_gap queries accepted correct incorrect withheld absent_false_accepts',rows)
