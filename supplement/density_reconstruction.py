"""Reconstruction of the discarded adaptive-density trial from session code. Historical scores only."""
from pathlib import Path
from audit import write
import os,sys,csv
from collections import defaultdict
root=Path(__file__).resolve().parent
arc=Path(sys.argv[1]).resolve()/'fixtures/inputs'
os.chdir(Path(sys.argv[2]).resolve())
sys.path.insert(0,os.getcwd())
from clean import *
import clean
from iam import ids
def candidate(imgs):
 z=prepare(imgs)[1]
 masks=[binary(im) for im in z]
 ink=sum(int(m.sum()) for m in masks)
 coverage=ink/sum(m.size for m in masks)
 hist=sum(cv.calcHist([im],[0],m,[256],[0,256]).reshape(-1) for im,m in zip(z,masks))
 t=np.searchsorted(hist.cumsum(),ink*.5)
 old=height_only(z)
 clean.binary=lambda im:(im<=t).astype('uint8')
 try:new=height_only(z) if coverage>.2 else old
 finally:clean.binary=binary
 return coverage,t,old,new
def norm(x):
 a=np.array(x).reshape(-1,2,256);assert a.sum(-1).min()>0
 return np.sqrt(a/a.sum(-1,keepdims=True)).reshape(-1,512)/2
forms=defaultdict(list)
for r in csv.DictReader(open(arc/'crops.csv')):
 forms[r['id']].append(cv.imread(str(arc/'crops'/r['crop']),0))
hist={k:candidate(imgs) for k,imgs in forms.items()}
ref,q,ix,s=ids()
from patches import loadforms
from multiprocessing import Pool
def worker(rows):return candidate([cv.imdecode(np.frombuffer(v,np.uint8),0) for _,v in sorted(rows)])
if __name__=='__main__':
 raw=loadforms(ref+q)
 with Pool(6) as p:data=dict(zip(ref+q,p.imap(worker,[raw[k] for k in ref+q],chunksize=3)))
 out=[]
 for gate in [.2,.225,.25,.275,.30,1]:
  def choose(v):return v[3] if v[0]>gate else v[2]
  G=norm([choose(data[k]) for k in ref]);X=norm([choose(data[k]) for k in q])
  hits=(X@G.T).argmax(1)==ix
  note=norm([sum(choose(hist['page '+str(i)]) for i in [1,2,3])])[0]
  d=np.linalg.norm(G-note,axis=1)
  for k in hist:
   if k.startswith('page'):continue
   a=np.linalg.norm(norm([choose(hist[k])])[0]-note)
   out.append([gate,sum(x[0]>gate for x in data.values()),sum(hits),sum(hits[s[150:]]),k,hist[k][0],a,1+sum(d<a)])
 write(root/'results/density-reconstruction.csv','gate affected_of_958 top1_of_301 top1_of_151 id coverage distance rank_of_658',out)
