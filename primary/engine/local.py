from patches import *
from sklearn.cluster import MiniBatchKMeans
from scipy.sparse import csr_matrix
def read(k,mode='standard'):
 return np.load(f'cache/{mode}/{k}.npy')
def root(d):return np.sqrt(d.astype(np.float32)/np.maximum(1,d.astype(np.float32).sum(1,keepdims=True)))
def learn(keys):
 rng=np.random.default_rng(8664)
 data=[]
 for k in keys:
  a=read(k)
  data.append(a[rng.choice(len(a),min(200,len(a)),replace=False)])
 x=root(np.vstack(data))
 mu=x.mean(0)
 val,vec=np.linalg.eigh(np.cov(x.T))
 P=vec[:,::-1][:,:64].astype(np.float32)
 z=(x-mu)@P
 centers=MiniBatchKMeans(96,random_state=712,batch_size=2048,n_init=3,max_iter=60).fit(z).cluster_centers_
 return dict(mu=mu,P=P,C=centers)
def pool(a,vocab):
 C=vocab['C']
 x=(root(a)-vocab['mu'])@vocab['P']
 labels=(x@C.T*2-(C*C).sum(1)).argmax(1)
 d=x-C[labels]
 m=csr_matrix((np.ones(len(labels),np.float32),(labels,np.arange(len(labels)))),shape=(len(C),len(labels)))
 return (m@d).ravel()
if __name__=='__main__':
 ref,q,ix,split,middle=details()
 devref=[k for i,k in enumerate(ref) if i not in ix[split[150:]]]
 vocab=learn(devref)
 np.savez('vocab.npz',**vocab)
 print('vocab ready',flush=True)
