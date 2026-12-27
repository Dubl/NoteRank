from clean import *
from iam import ids
import hashlib,glob,pyarrow.parquet as pq
from multiprocessing import Pool
from collections import defaultdict
conditions=['clean','copy','halftone','bleed','blur_jpeg','contrast','mixed','ruled_low']
def resize(a,s):
 return cv.resize(a,None,fx=s,fy=s,interpolation=cv.INTER_AREA)
def gray(a):return np.clip(a,0,255).astype('uint8')
def blur(a,s):return cv.GaussianBlur(a,(0,0),s)
def jpeg(a,q):
 ok,data=cv.imencode('.jpg',a,[cv.IMWRITE_JPEG_QUALITY,q])
 assert ok
 return cv.imdecode(data,0)
def screened(a,period):
 y,x=np.ogrid[:a.shape[0],:a.shape[1]]
 screen=(np.sin((x+.32*y)*2*np.pi/period)+np.sin((y-.32*x)*2*np.pi/period))
 return blur(np.where(a>128+59*screen,245,24).astype(np.uint8),.78)
def damage(a,mode,r):
 if mode=='clean':return a
 if mode=='copy':
  b=resize(a,.68)
  for _ in range(2):
   b=blur(b,.85)
   b=gray((b.astype('float32')-r.uniform(123,161))*2.3+128+r.standard_normal(b.shape,dtype='float32')*5)
   b=resize(b,.85)
  return b
 if mode=='halftone':return screened(resize(a,.60),r.uniform(3.4,5.4))
 if mode=='bleed':
  b=resize(a,.66)
  return blur(cv.erode(b,cross,iterations=int(r.integers(1,3))),.8)
 if mode=='blur_jpeg':return jpeg(blur(resize(a,.5),r.uniform(.85,1.65)),int(r.integers(13,38)))
 if mode=='contrast':
  b=resize(a,.63)
  return gray(90+130*(b.astype('float32')/255)**r.uniform(.60,1.85)+r.standard_normal(b.shape,dtype='float32')*8)
 b=resize(a,.62)
 b=cv.erode(b,cross)
 b=screened(blur(b,.7),r.uniform(3.4,4.5))
 b=resize(b,.65 if mode=='mixed' else .39)
 b=gray(63+.7*b+r.standard_normal(b.shape,dtype='float32')*5)
 if mode=='ruled_low':
  h,w=b.shape;y=int(h*r.uniform(.56,.8))
  cv.line(b,(0,y),(w-1,y+int(r.integers(-3,4))),134,1,cv.LINE_AA)
 return jpeg(b,42)
def measure(imgs):
 z=prepare(imgs)[1]
 v,masks,h,s=height_only(z,return_masks=True)
 # image-only cues, pooled by area
 hist=sum(cv.calcHist([a],[0],None,[256],[0,256]).reshape(-1).astype(float) for a in imgs)
 lo,hi=np.searchsorted(hist.cumsum(),hist.sum()*np.array([.03,.90]))
 t=np.mean([cv.threshold(a,0,1,cv.THRESH_OTSU)[0] for a in imgs])
 return np.r_[v,np.log(h),lo,hi,t,width(masks)]
def worker(pair):
 k,raw,query=pair
 ims=[cv.imdecode(np.frombuffer(b,np.uint8),0) for _,b in sorted(raw)]
 out=[]
 for m in (conditions if query else ['clean']):
  r=np.random.default_rng(int(hashlib.sha256(('NR-repro1/'+k+'/'+m).encode()).hexdigest()[:16],16))
  out.append(measure([damage(a,m,r) for a in ims]))
 return k,np.stack(out)
if __name__=='__main__':
 ref,q,ix,split=ids()
 data=defaultdict(list)
 for f in sorted(glob.glob('train*.parquet')):
  for b in pq.ParquetFile(f).iter_batches(64):
   for row in b.to_pylist():
    k=row['writer']
    if k in ref or k in q:data[k].append((row['image']['path'],row['image']['bytes']))
 # Cache untouched reference descriptors first, then dev and test queries.
 with Pool(6) as pool:
  for filename,keys in [('gallery',ref),('dev',[q[i] for i in split[:150]]),('test',[q[i] for i in split[150:]])]:
   output={}
   for j,(k,v) in enumerate(pool.imap_unordered(worker,((k,data[k],k in q) for k in keys),chunksize=2)):
    if j%50==0:print(filename,j,flush=True)
    output[k]=v
   np.savez(filename+'.npz',**output)
