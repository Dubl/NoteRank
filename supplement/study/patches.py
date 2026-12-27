from clean import *
from iam import ids
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import hashlib,glob,pyarrow.parquet as pq,sys
from distort import damage
def details():
 ref,q,ix,split=ids()
 groups=defaultdict(list)
 for line in open('forms.txt'):
  if not line.startswith('#'):
   k,w=line.split()[:2];groups[w].append(k)
 middle=[(k,ix[i]) for i in split[150:] for k in sorted(list(groups.values())[ix[i]])[1:-1]]
 return ref,q,ix,split,middle
def line_features(im,s):
 a=cv.resize(im,None,fx=s,fy=s,interpolation=cv.INTER_AREA if s<1 else cv.INTER_CUBIC)
 # Upright SIFT: preserve habitual slant.
 sift=cv.SIFT_create(nOctaveLayers=3,contrastThreshold=.05,edgeThreshold=12)
 pts=sift.detect(a,None)
 seen=set();unique=[]
 for k in pts:
  if k.size<2.5 or k.size>25 or (k.pt,k.size) in seen:continue
  seen.add((k.pt,k.size));k.angle=0
  unique.append(k)
 if not unique:return np.zeros((0,128),np.uint8)
 return np.clip(sift.compute(a,unique)[1],0,255).astype('uint8')
def extract(images):
 z=prepare(images)[1]
 h=height([binary(im) for im in z])
 scale=float(np.clip(32/h,.15,4.5))
 return [line_features(im,scale) for im in z]
def stress(im,key):
 rng=np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:16],16))
 h,w=im.shape
 x=np.linspace(0,1,w,dtype=np.float32)
 shade=230+20*np.cos(5*x+rng.random()*6)
 p=im*(shade/255)+rng.standard_normal(im.shape,dtype=np.float32)*7
 p=np.clip(p,0,255).astype('uint8')
 a=np.full_like(im,255)
 y=int(h*rng.uniform(.57,.81));delta=round(w*rng.uniform(-.009,.009))
 cv.line(a,(0,y),(w-1,y+delta),int(rng.integers(90,146)),max(1,round(w/650)),cv.LINE_AA)
 return np.minimum(a,p)
def loadforms(keys):
 data=defaultdict(list);keys=set(keys)
 for f in sorted(glob.glob('train*.parquet')):
  for batch in pq.ParquetFile(f).iter_batches(64):
   for row in batch.to_pylist():
    k=row['writer']
    if k in keys:data[k].append((row['image']['path'],row['image']['bytes']))
 return data
def worker(args):
 k,ls,mode=args
 raw=[cv.imdecode(np.frombuffer(b,np.uint8),0) for n,b in sorted(ls)]
 if mode=='ruled':
  raw=[stress(im,n) for im,(n,_) in zip(raw,sorted(ls))]
 elif mode in ['blur_jpeg','ruled_low']:
  r=np.random.default_rng(int(hashlib.sha256(('NR-repro1/'+k+'/'+mode).encode()).hexdigest()[:16],16))
  raw=[damage(im,mode,r) for im in raw]
 elif mode=='short':raw=raw[:2]
 out=extract(raw)
 desc=np.vstack(out)
 assert len(desc)>0
 np.save(f'cache/{mode}/{k}.npy',desc)
 return len(desc)
if __name__=='__main__':
 ref,q,ix,split,middle=details()
 data=loadforms(ref+q+[k for k,i in middle])
 with Pool(6) as p:
  for mode,keys in [('standard',[k for j,k in enumerate(ref) if j not in ix[split[150:]]]+[q[i] for i in split[:150]]+[ref[ix[i]] for i in split[150:]]+[q[i] for i in split[150:]]+[k for k,i in middle]),('short',q)]+[(mode,[q[i] for i in split[150:]]) for mode in ['ruled','blur_jpeg','ruled_low']]:
   Path('cache/'+mode).mkdir(parents=True,exist_ok=True)
   for i,v in enumerate(p.imap(worker,[(k,data[k],mode) for k in keys if not Path(f'cache/{mode}/{k}.npy').exists()],chunksize=2)):
    if i%100==0:print(mode,i,v,flush=True)
