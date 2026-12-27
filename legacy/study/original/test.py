from features import *
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score
from collections import defaultdict
import csv
forms=np.load('three.npz')
ids=defaultdict(list)
for l in open('forms.txt'):
 if l.startswith('#'):continue
 k,w=l.split()[:2]
 if k in forms and forms[k].reshape(6,-1).sum(1).min()>500:ids[w].append(k)
A=np.array([forms[sorted(v)[0]] for v in ids.values()])
ix=[i for i,v in enumerate(ids.values()) if len(v)>1]
B=np.array([forms[sorted(v)[-1]] for v in ids.values() if len(v)>1])
def norm(x):
 x=x.reshape(len(x),2,-1)
 return np.sqrt(x/x.sum(2,keepdims=True)).reshape(len(x),-1)/2
def dist(a,b):return cdist(norm(a),norm(b))
print(len(forms.files),len(ids),len(ix))
for scale in [0,1,2]:
 D=dist(B[:,scale],A[:,0])
 hit=np.arange(len(A))[None,:]==np.array(ix)[:,None]
 print(scale,'top1',sum(D.argmin(1)==ix),'AUC',roc_auc_score(hit.flatten(),-D.flatten()),'same,other',np.percentile(D[hit],[5,50,95]),np.percentile(D[~hit],[5,50,95]))
np.savez_compressed('benchmark.npz',A=A,B=B,ix=ix)
