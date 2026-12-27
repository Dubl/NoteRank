import numpy as np, cv2 as cv, glob, pyarrow.parquet as pq
from PIL import Image
cv.setNumThreads(1)
def encode(im,scale=1,threshold=None):
 if scale!=1: im=cv.resize(im,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA if scale<1 else cv.INTER_CUBIC)
 if threshold is None: threshold=cv.threshold(im,0,255,cv.THRESH_OTSU)[0]
 ink=(im<=threshold).astype('uint8')
 # Standardize thin strokes before contour tracing
 ink=cv.medianBlur(ink,3)
 if ink.sum() and ink.sum()/max(1,(ink[:,1:]!=ink[:,:-1]).sum()+(ink[1:]!=ink[:-1]).sum())<1.15: ink=cv.dilate(ink,cv.getStructuringElement(cv.MORPH_CROSS,(3,3)))
 # remove thin lines and single pixels
 ink=cv.morphologyEx(ink,cv.MORPH_OPEN,cv.getStructuringElement(cv.MORPH_CROSS,(3,3)))
 cc,_=cv.findContours(ink,cv.RETR_LIST,cv.CHAIN_APPROX_NONE)
 coords=[c[:,0,:] for c in cc if len(c)>=24]
 if not coords:return np.zeros(512)
 p=np.concatenate(coords)
 edges=np.cumsum([len(c) for c in coords]);i=np.arange(len(p));result=[]
 for n in [4,9]:
  valid=np.ones(len(p),bool)
  for end in edges:valid[(np.arange(-n,n)+end)%len(p)]=False
  def bin(d):
   return np.floor(np.arctan2(d[:,1],d[:,0])*8/np.pi+.5).astype(int)%16
  u=bin(p-np.roll(p,n,axis=0));v=bin(np.roll(p,-n,axis=0)-p)
  result.append(np.bincount((16*u+v)[valid],minlength=256))
 
 return np.concatenate(result)
def thick(im):
 im=cv.resize(im,None,fx=1/3,fy=1/3,interpolation=cv.INTER_AREA)
 return encode(cv.erode(im,cv.getStructuringElement(cv.MORPH_CROSS,(3,3))))
if __name__=='__main__':
 from collections import defaultdict
 data=defaultdict(list)
 for f in sorted(glob.glob('train*.parquet')):
  for batch in pq.ParquetFile(f).iter_batches(64):
   for r in batch.to_pylist():
    im=cv.imdecode(np.frombuffer(r['image']['bytes'],np.uint8),0)
    fid=r['image']['path'].rsplit('-',1)[0]
    assert fid==r['writer']
    data[fid].append([encode(im,1/3),encode(cv.resize(im,None,fx=.2,fy=.2,interpolation=cv.INTER_AREA),5/3),thick(im)])
 
 np.savez('three.npz',**{k:np.sum(v,axis=0) for k,v in data.items()})
