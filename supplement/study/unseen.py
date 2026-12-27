from contours import *
from local import pool
from robust import *
def trial(arg):
 k,ls=arg
 x=[cv.imdecode(np.frombuffer(v,np.uint8),0) for _,v in sorted(ls)]
 r=np.random.default_rng(int(hashlib.sha256(('untrained-cross-1/'+k).encode()).hexdigest()[:16],16))
 out=[]
 for mode in ['mixed','bleed']:
  raw=[damage(a,mode,r) for a in x]
  out.append((np.stack([sum(encode(a,1/3) for a in raw),height_only(prepare(raw)[1])]),np.vstack(extract(raw))))
 return out
if __name__=='__main__':
 ref,q,ix,s,mid=details()
 keys=[q[i] for i in s[150:]]
 rows=loadforms(keys)
 voc=dict(np.load('vocab.npz'))
 store=[[],[]]
 with Pool(6) as jobs:
  for ret in jobs.imap(trial,[(k,rows[k]) for k in keys],chunksize=2):
   for j,(a,d) in enumerate(ret):store[j].append((a,pool(d,voc)))
 g=data(ref);target=ix[s[150:]];m=dict(np.load('robust.npz'))
 out=[]
 for h,values in zip(['mixture','spread'],store):
  a,d=zip(*values);a=np.stack(a)
  x=[counts(a[:,0]),counts(a[:,1]),vl(np.stack(d))]
  sim=sims(g,x,dict(np.load('metric.npz')))
  sim['augmented']=score(g,x,m,float(m['reg']),float(m['patch']))
  for name in ['original','cleanup','two_view_50','augmented']:
   r=ranks(sim[name],target)
   print(h,name,sum(r==1))
   for i,j in enumerate(r):out.append([h,name,i,j])
 save('unseen-results','mode method query_index rank',out)
