from engine import *
from collections import defaultdict
import hashlib,glob,pyarrow.parquet as pq,sys
from multiprocessing import Pool
from pathlib import Path
def ids():
 writers=defaultdict(list)
 for line in open('forms.txt'):
  if line.startswith('#'):continue
  k,w=line.split()[:2];writers[w].append(k)
 ref=[min(v) for v in writers.values()]
 query=[max(v) for v in writers.values() if len(v)>1]
 ix=[i for i,v in enumerate(writers.values()) if len(v)>1]
 split=sorted(range(len(ix)),key=lambda i:hashlib.sha256(('NR-normalize-1/'+list(writers)[ix[i]]).encode()).digest())
 assert len(ref)==657 and len(query)==301
 return ref,query,np.array(ix),split
def run(arg):
 k,rows,isq=arg
 imgs=[cv.imdecode(np.frombuffer(v,np.uint8),0) for _,v in sorted(rows)]
 results=[process(imgs)]
 if isq:
  for t in [1,2]:
   resized=[]
   for x in imgs:
    s=1/5 if t==1 else 1/3
    im=cv.resize(x,None,fx=s,fy=s,interpolation=cv.INTER_AREA)
    resized.append(cv.resize(im,None,fx=5/3,fy=5/3,interpolation=cv.INTER_CUBIC) if t==1 else cv.erode(im,cross))
   results.append(process(resized))
 return k,np.stack([r[0] for r in results]),np.array([r[1] for r in results])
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
 np.savez('normalized.npz',**out);np.savez('measurements.npz',**metrics)
