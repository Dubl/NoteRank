from clean import *
from iam import ids
from features import encode
import hashlib,glob,pyarrow.parquet as pq
from multiprocessing import Pool
from collections import defaultdict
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
 return np.minimum(a,p),a<225
def run(arg):
 k,rows,isq=arg
 rows=sorted(rows)
 raw=[cv.imdecode(np.frombuffer(v,np.uint8),0) for _,v in rows]
 results=[];meta=[]
 for test in range(1+int(isq)):
  if test:
   imgs,truth=zip(*(stress(im,name) for (name,_),im in zip(rows,raw)))
  else:imgs=raw
  bg,filtered,masks=prepare(imgs)
  original=sum(encode(x,1/3) for x in imgs)
  a=height_only(imgs);b=height_only(bg)
  c=height_only(filtered) if any(m.any() for m in masks) else b
  results.append([original,a,b,c])
  ink=changed=tp=added=0
  for j,m in enumerate(masks):
   orig=binary(raw[j])
   ink+=int(orig.sum());changed+=int((orig&m).sum())
   if test:
    new=truth[j]&(orig==0)&(imgs[j]<180)
    added+=int(new.sum());tp+=int((new&m).sum())
  meta.append([ink,changed,added,tp,sum(int(m.sum()) for m in masks)])
 return k,np.array(results),np.array(meta)
if __name__=='__main__':
 ref,q,ix,split=ids()
 data=defaultdict(list)
 for f in sorted(glob.glob('train*.parquet')):
  for b in pq.ParquetFile(f).iter_batches(64):
   for row in b.to_pylist():
    k=row['writer']
    if k in ref or k in q:data[k].append((row['image']['path'],row['image']['bytes']))
 with Pool(6) as pool:
  out={};metrics={}
  for j,(k,v,m) in enumerate(pool.imap_unordered(run,((k,data[k],k in q) for k in ref+q),chunksize=3)):
   if j%100==0:print(j,flush=True)
   out[k]=v;metrics[k]=m
 np.savez('clean.npz',**out);np.savez('metrics.npz',**metrics)
