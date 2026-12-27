from patches import details
import csv,json,numpy as np
from functools import lru_cache
def save(f,h,r):
 with open(f+'.csv','w') as s:
  w=csv.writer(s);w.writerow(h.split());w.writerows(r)
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def counts(x):
 a=x.reshape(-1,2,256)
 assert np.all(a.sum(2)>0)
 return np.sqrt(a/a.sum(2,keepdims=True)).reshape(len(a),-1)/2
def vl(x):return unit(np.sign(x)*np.sqrt(abs(x)))
@lru_cache(None)
def read(f):return dict(np.load(f+'.npz'))
def data(keys,mode='standard',local=True):
 z=read(mode);a=np.stack([z[k] for k in keys])
 out=[counts(a[:,0]),counts(a[:,1])]
 if local:out.append(vl(np.stack([read('local-'+mode)[k] for k in keys])))
 return out
def fit(g,x,r,y):
 model={'muL':g[2].mean(0)}
 for tag,cols in [('C',[1]),('B',[0,1])]:
  G,X,R=[np.hstack([a[i] for i in cols]) for a in [g,x,r]]
  model['mu'+tag]=G.mean(0)
  dif=np.vstack([X-G[y],R-G[y]])
  _,s,v=np.linalg.svd(dif,full_matrices=False)
  ridge=(s@s)/dif.shape[1]
  model[tag]=np.eye(len(G[0]))+(v.T*(np.sqrt(ridge/(ridge+s*s))-1))@v
 return model
def transform(a,model):
 o,c,l=a
 return {'original':unit(o),'cleanup':unit(c),'centered':unit(c-model['muC']),'stable':unit((c-model['muC'])@model['C']),'two_view':unit((np.hstack([o,c])-model['muB'])@model['B']),'patch':unit(l-model['muL'])}
def sims(g,x,model):
 u=transform(g,model);v=transform(x,model)
 z={k:v[k]@u[k].T for k in u}
 for k in ['stable','two_view']:
  for a in [25,50,75]:
   z[k+'_'+str(a)]=(1-a/100)*z[k]+a/100*z['patch']
 return z
def ranks(d,y):
 true=d[np.arange(len(y)),y]
 return 1+(d>true[:,None]).sum(1)
def take(a,j):return [v[j] for v in a]
def development():
 ref,q,ix,split,mid=details()
 keep=np.ones(657,bool);keep[ix[split[150:]]]=False
 keys=[q[i] for i in split[:150]];y=keep.cumsum()[ix[split[:150]]]-1
 g=data(list(np.array(ref)[keep]));x=data(keys);r=data(keys,'ruled',False);short=data(keys,'short')
 results={}
 for fold in range(5):
  test=np.arange(len(y))%5==fold
  m=fit(g,take(x,~test),take(r,~test),y[~test])
  for j,probe in enumerate([x,short]):
   for k,d in sims(g,take(probe,test),m).items():
    if k not in results:results[k]=np.zeros((2,150),int)
    results[k][j,test]=ranks(d,y[test])
 options=[]
 for name,z in results.items():
  c,s=(z==1).sum(1)
  options.append([name,int(c),int(s),int(c+s),float(np.mean(1/z))])
  print(*options[-1])
 floor=max(r[1] for r in options)-2
 best=max([r for r in options if r[1]>=floor],key=lambda a:(a[3],a[4]))
 print('selected',best)
 save('development','method full_correct two_lines_correct sum mean_reciprocal_rank',options)
 json.dump(best[0],open('choice.json','w'))
 np.savez('metric.npz',**fit(g,x,r,y))
if __name__=='__main__':development()
