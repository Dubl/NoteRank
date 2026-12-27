import csv,json,re,itertools,statistics
from collections import defaultdict,Counter
import numpy as np
from features import cv,encode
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
cases=[]
for off in [-15,0,15]:
 imgs=[cv.imread('legacy/letter-%d_1.png'%j,0) for j in range(1,5)]
 imgs[0]=imgs[0][96:]
 b=sum(encode(im,1,138+off) for im in imgs)
 l=encode(cv.imread('legacy/lon-1_1.png',0),1,134+off)
 cases.append(pair(*norm([l,b])))
print('case',cases)
summary=[];long=[]
for mode,t,n in [('standard',0,99),('lowres',1,99),('thick',2,99),('first1',0,1),('first2',0,2),('first4',0,4),('lowres_first2',1,2)]:
 j=np.array([a for a,k in enumerate(qs) if len(forms[k])>=n or n==99])
 X=norm([forms[qs[a]][:n,t].sum(0) for a in j])
 D=dist(X,A)
 hit=np.arange(len(A))[None,:]==ix[j,None]
 pos=D[hit];neg=D[~hit]
 ranks=1+(D<pos[:,None]).sum(1)
 row=[mode,len(pos),int(sum(ranks==1)),*pct(pos),len(neg),*pct(neg),*[int(sum(pos>=c)) for c in cases]]
 print(row);summary.append(row)
 for a,p,r in zip(j,pos,ranks):long.append([mode,a,p,r])
save('summary','mode N top1 same_p05 same_median same_p95 other_N other_p05 other_median other_p95 ge_minus15 ge_base ge_plus15',summary)
save('queries','mode query_index same_writer_distance true_writer_rank',long)
save('case','offset distance',zip([-15,0,15],cases))
# Match amount by nearest cumulative number of retained feature observations.
def take(k,target,t):
 z=forms[k][:,t].cumsum(0)
 i=int(np.argmin(abs(z.sum(1)-target)))
 return z[i],i+1
amount=[]
for mode,t in [('standard',0),('lowres',1),('thick',2)]:
 for j,(i,q) in enumerate(zip(ix,qs)):
  a,u=take(refs[i],35514,0);b,v=take(q,15686,t)
  d=pair(*norm([a,b]))
  amount.append([mode,j,u,v,a.sum(),b.sum(),d])
 z=np.array([r[2:] for r in amount if r[0]==mode])
 for tol in [10,.25]:
  s=z[(abs(z[:,2]/35514-1)<=tol)&(abs(z[:,3]/15686-1)<=tol)]
  print(mode,tol,len(s),np.median(s,axis=0),pct(s[:,-1]),sum(s[:,-1]>=cases[1]))
save('amount','mode query_index reference_lines query_lines reference_count query_count distance',amount)
m=json.load(open('match.json'))
texts={k:re.sub('[^a-z0-9]','',''.join(m[name] for name,_ in v).lower()) for k,v in data.items() if all(name in m for name,_ in v)}
print('complete',len(texts))
def full(k):return forms[k][:,0].sum(0)
vectors=dict(zip(data,norm([full(k) for k in data])))
def dd(a,b):return pair(vectors[a],vectors[b])
def study(label,T):
 groups=defaultdict(list)
 for k in T:groups[T[k]].append(k)
 same=[];diff=[];sw=[];paired=[]
 for a,b in itertools.combinations(T,2):
  d=dd(a,b)
  if who[a]==who[b]:
   if T[a]!=T[b]:sw.append(d)
   continue
  if T[a]!=T[b]:
   if root(a)!=root(b):diff.append(d)
   continue
  same.append(d)
  for x,y in [(a,b),(b,a)]:
   controls=[dd(x,k) for k in ids[who[y]] if k in T and T[k]!=T[x] and root(k)!=root(x)]
   if controls:paired.append([d,np.mean(controls)])
 print(label,'groups',sum(len(v)>1 for v in groups.values()))
 for category,z in [('same_writer_other_passage',sw),('other_writer_same_passage',same),('other_writer_other_passage',diff)]:
  if z:print(category,len(z),pct(z));stats.append([label,category,len(z),*pct(z)])
 if paired:
  delta=np.array([b-a for a,b in paired])
  print('paired',len(delta),sum(delta>0),delta.mean(),pct(delta))
  save(label+'_paired','shared_distance mean_different_distance',paired)
stats=[]
study('transcript',texts)
study('prefix',{k:root(k) for k in data})
save('wording','grouping category pairs p05 median p95',stats)
# Each writer pair contributes once. Both writers copied both passages.
mapping=defaultdict(dict)
for k in sorted(texts):mapping[who[k]].setdefault(texts[k],k)
cross=[];people=set();prompts=set()
for i,j in itertools.combinations(sorted(mapping),2):
 u,v=mapping[i],mapping[j]
 contrasts=[]
 for p,q in itertools.combinations(sorted(u.keys()&v.keys()),2):
  if root(u[p])==root(u[q]) or root(v[p])==root(v[q]):continue
  same=(dd(u[p],v[p])+dd(u[q],v[q]))/2
  other=(dd(u[p],v[q])+dd(u[q],v[p]))/2
  people.update([i,j]);prompts.update([p,q])
  contrasts.append([same,other,other-same])
 if contrasts:cross.append([len(contrasts),*np.mean(contrasts,axis=0)])
save('cross','prompt_pairs same_text different_text reduction',cross)
c=np.array(cross)
print('cross',c.shape,c.sum(0),c.mean(0),np.median(c,axis=0),sum(c[:,3]>0),pct(c[:,3]))
print('writers and prompts',len(people),len(prompts))
