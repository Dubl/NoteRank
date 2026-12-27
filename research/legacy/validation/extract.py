from features import *
from multiprocessing import Pool
import hashlib
def source():
 for f in sorted(glob.glob('train*.parquet')):
  for batch in pq.ParquetFile(f).iter_batches(64):
   for r in batch.to_pylist():yield r
def run(r):
 im=cv.imdecode(np.frombuffer(r['image']['bytes'],np.uint8),0)
 name=r['image']['path']
 assert name.rsplit('-',1)[0]==r['writer']
 return name,np.array([encode(im,1/3),encode(cv.resize(im,None,fx=.2,fy=.2,interpolation=cv.INTER_AREA),5/3),thick(im)],np.int32)
if __name__=='__main__':
 for l in open('hashes.txt'):
  h,f=l.split()
  if f.endswith('.parquet') or f=='forms.txt':
   with open(f,'rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==h
 with Pool(5) as workers:
  data=dict(workers.imap(run,source(),chunksize=16))
 assert len(data)==13353
 np.savez('lines.npz',**data)
