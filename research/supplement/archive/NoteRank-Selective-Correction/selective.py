from model import *
from sensors import tags
from sklearn.ensemble import ExtraTreesClassifier
import json
def dataset(part):
 G,X,ix=load(part)
 M=np.load('s-'+part+'.npz');a=np.load('s-gallery.npz')['signals'][:,0]
 if part=='dev':
  ref,q,idx,split=ids();a=np.delete(a,idx[split[150:]],axis=0)
 X=np.concatenate([X,inputs(M['features'])],axis=1)
 s=np.concatenate([M['signals'],X[:,:,512:]],axis=2)
 gs=np.column_stack([a,G[:,512:]])
 raw=np.zeros((8,5),int);raw[1:6]=np.eye(5);raw[6:,1:]=1
 Y=np.concatenate([np.tile(raw,(len(X),1,1)),M['labels']],axis=1)
 return G,gs,X,s,Y,ix
def train(s,y,x,lam=.03):
 # No mixed or ruled_low examples from the original simulation in training.
 use=[0,1,2,3,4,5]+list(range(8,x.shape[1]))
 a=s[:,use].reshape(-1,s.shape[-1]);b=y[:,use].reshape(-1,5)
 det=ExtraTreesClassifier(n_estimators=160,min_samples_leaf=2,random_state=131,n_jobs=1)
 det.fit(a,b)
 maps=[]
 for j in range(5):
  src=x[:,use,:512]
  tgt=np.broadcast_to(x[:,0:1,:512],src.shape)
  mask=(b.sum(1)==1)&(b[:,j]==1)
  U=src.reshape(-1,512)[mask];D=tgt.reshape(-1,512)[mask]-U
  mu=U.mean(0);V=U-mu
  coef=V.T@np.linalg.solve(V@V.T+lam*np.eye(len(V)),D-D.mean(0))
  maps.append(np.vstack([coef,D.mean(0)-mu@coef]))
 return det,np.array(maps)
def prob(det,s):
 return np.column_stack([u[:,1] for u in det.predict_proba(s.reshape(-1,s.shape[-1]))]).reshape(s.shape[:-1]+(5,))
def gate(x,p,maps,t,strength):
 a=x[...,:512].reshape(-1,512);b=p.reshape(-1,5)
 w=np.where(b>=t,b,0)
 w=w/np.maximum(1e-8,w.sum(1,keepdims=True))
 changed=w.sum(1)>0
 result=a.copy()
 for j in range(5):
  k=w[:,j]>0
  if k.any():result[k]+=strength*w[k,j,None]*(a[k]@maps[j,:-1]+maps[j,-1])
 r=np.maximum(0,result[changed]).reshape(-1,2,256)
 result[changed]=(r/np.linalg.norm(r,axis=2,keepdims=True)/2).reshape(-1,512)
 return result.reshape(x.shape[:-1]+(512,))
def export(det,maps,t,strength):
 d=dict(maps=maps,threshold=t,strength=strength)
 for i,a in enumerate(det.estimators_):
  z=a.tree_
  d[str(i)]=np.column_stack([z.children_left,z.children_right,z.feature,z.threshold,z.value[:,:,1]])
 np.savez_compressed('selective-model.npz',**d)
def portable(m,s):
 x=s.reshape(-1,s.shape[-1]).astype('float32')
 out=np.zeros((len(x),5))
 for i in range(160):
  tree=m[str(i)];pos=np.zeros(len(x),int)
  while True:
   nodes=tree[pos];k=np.where(nodes[:,0]>=0)[0]
   if len(k)==0:break
   side=(x[k,nodes[k,2].astype(int)]>nodes[k,3]).astype(int)
   pos[k]=nodes[k,side].astype(int)
  out+=nodes[:,4:]
 return (out/160).reshape(s.shape[:-1]+(5,))
if __name__=='__main__':
 G,gs,X,s,Y,ix=dataset('dev')
 grid=[(t,a) for t in [.35,.45,.55,.65,.75] for a in [.5,.8,1.]]
 correct=np.zeros((len(grid),len(X),X.shape[1]),bool)
 for fold in range(5):
  v=np.arange(len(X))%5==fold
  det,maps=train(s[~v],Y[~v],X[~v])
  pg=prob(det,gs);px=prob(det,s[v])
  for j,(t,a) in enumerate(grid):
   correct[j,v]=ranks(gate(G,pg,maps,t,a),gate(X[v],px,maps,t,a),ix[v])==1
 baseline=ranks(G[:,:512],X[:,:,:512],ix)==1
 def stats(c):
  singles=c[:,1:6].mean();variable=c[:,8:].mean()
  return [c[:,0].sum(),singles,variable,(singles+variable)/2]
 print('baseline',stats(baseline))
 options=[[t,a,*stats(c)] for (t,a),c in zip(grid,correct)]
 save('selection','gate strength clean_correct fixed_rate variable_rate objective',options)
 best=max([z for z in options if z[2]>=baseline[:,0].sum()-1],key=lambda z:(z[-1],z[2],z[0]))
 print('choice',best)
 det,maps=train(s,Y,X)
 export(det,maps,*best[:2])
 pr=portable(dict(np.load('selective-model.npz')),s)
 assert np.max(abs(pr-prob(det,s)))<1e-10
