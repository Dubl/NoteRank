"""Post-hoc robustness experiment, fitted only with development writer features."""
from choose import *
def parts(x):return [np.hstack(x[:2]),x[2]]
def train(g,probes,ix):
 out={}
 for a,G in enumerate(parts(g)):
  k=str(a)
  # Downweight shared directions of within-writer variation; retain low-rank basis.
  m=np.vstack([parts(p)[a]-G[ix] for p in probes])
  eig,u=np.linalg.eigh(m@m.T)
  keep=eig>1e-9
  out['e'+k]=eig[keep]
  out['v'+k]=(u[:,keep].T@m)/np.sqrt(eig[keep,None])
  out['mu'+k]=G.mean(0)
 return out
def trans(x,m,reg):
 z=[]
 for j,a in enumerate(parts(x)):
  k=str(j)
  v=m['v'+k];s=m['e'+k];b=reg*s.sum()/a.shape[1]
  c=a-m['mu'+k]
  z.append(unit(c+((c@v.T)*(np.sqrt(b/(s+b))-1))@v))
 return z
def score(g,x,m,reg,patch):
 return sum(w*(v@u.T) for u,v,w in zip(trans(g,m,reg),trans(x,m,reg),[1-patch,patch]))
def run():
 ref,q,ix,split,mid=details()
 y=ix[split[:150]];valid=np.ones(len(ref),bool);valid[ix[split[150:]]]=False
 gallery=data(list(np.array(ref)[valid]))
 y=valid.cumsum()[y]-1
 keys=[q[i] for i in split[:150]]
 cond=['standard','short','dev-ruled','dev-blur_jpeg','dev-ruled_low']
 X=[data(keys,c) for c in cond]
 grid=[(reg,w) for reg in [.1,1.,10.] for w in [.25,.5,.75]]
 hits=np.zeros((len(grid),len(cond)),int)
 for fold in range(5):
  val=np.arange(len(keys))%5==fold
  m=train(gallery,[take(x,~val) for x in X],y[~val])
  for j,(reg,w) in enumerate(grid):
   for t,x in enumerate(X):
    d=score(gallery,take(x,val),m,reg,w)
    hits[j,t]+=sum(d.argmax(1)==y[val])
 table=[[reg,w,*map(int,z),int(z.sum())] for (reg,w),z in zip(grid,hits)]
 print(table,flush=True)
 save('robust-dev','regularization patch_weight full short ruled blur low sum',table)
 eligible=[x for x in table if x[2]>=max(z[2] for z in table)-2]
 best=max(eligible,key=lambda v:(v[-1],v[2]))
 m=train(gallery,X,y)
 np.savez_compressed('robust.npz',**m,reg=best[0],patch=best[1])
 print(best)
if __name__=='__main__':run()
