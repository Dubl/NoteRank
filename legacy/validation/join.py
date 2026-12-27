from extract import *
import json
def digest(r):
 im=cv.imdecode(np.frombuffer(r['image']['bytes'],np.uint8),0)
 return cv.resize(im,(96,12),interpolation=cv.INTER_AREA)
def item(r):
 return digest(r),r['text'] if 'text' in r else r['image']['path']
def extra():
 for f in sorted(glob.glob('text*.parquet')):
  with open(f,'rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()+'  '+f in open('hashes.txt').read()
  for batch in pq.ParquetFile(f).iter_batches(64):yield from batch.to_pylist()
if __name__=='__main__':
 with Pool(5) as workers:
  x,tx=zip(*workers.imap(item,extra(),chunksize=16))
  y,names=zip(*workers.imap(item,source(),chunksize=16))
 def norm(z):
  a=np.stack(z).reshape(len(z),-1).astype('float32')
  a-=a.mean(1,keepdims=True)
  return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-6)
 X=norm(x);Y=norm(y)
 m={};scores=[]
 for start in range(0,len(Y),256):
  sim=Y[start:start+256]@X.T
  for name,row in zip(names[start:],sim):
   i=row.argmax();score=row[i];row[i]=-1
   scores.append(score)
   if score>=.95 and score-row.max()>.10:m[name]=tx[i]
 print(len(m),np.percentile(scores,[0,10,25,50,90,99]))
 json.dump(m,open('match.json','w'))
