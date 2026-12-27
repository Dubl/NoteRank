"""Inference subset of primary/engine. Keep the audited equations unchanged."""
import cv2 as cv
import numpy as np
from pathlib import Path
from scipy.sparse import csr_matrix

ROOT=Path(__file__).resolve().parents[1]/'primary'
cv.setNumThreads(1)
cross=cv.getStructuringElement(cv.MORPH_CROSS,(3,3))

def binary(im):
 return cv.threshold(im,0,1,cv.THRESH_BINARY_INV|cv.THRESH_OTSU)[1]

def height(masks):
 stats=np.concatenate([cv.connectedComponentsWithStats(m,8)[2][1:] for m in masks])
 w,h,a=stats[:,2:].T
 keep=(h>=4)&(a>=8)&(w<=5*h)&(w*15>=h)
 if not keep.any():return np.nan
 order=np.argsort(h[keep])
 weights=a[keep][order].astype(float)**.5
 return int(h[keep][order][np.searchsorted(weights.cumsum(),weights.sum()/2)])

def describe(ink):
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

def background(im):
 h,w=im.shape
 k=max(15,min(101,round(w*.065)|1))
 paper=cv.morphologyEx(im,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_RECT,(k,k)))
 paper=cv.blur(paper,(k,k))
 out=cv.divide(im,np.maximum(paper,64),scale=255)
 out[out>=242]=255
 return out

def rules(im):
 h,w=im.shape
 mask=np.zeros_like(im)
 if w<160 or h<30:return im,mask
 r=max(2,round(w*.0025))
 white=cv.morphologyEx(im,cv.MORPH_CLOSE,np.ones((2*r+1,1),np.uint8))
 ridge=cv.subtract(white,im)
 cand=(ridge>=30).astype(np.uint8)
 if cand.sum()<w*.50:return im,mask
 # Detect sustained dark ridges in a narrow angular band.
 tol=max(1,round(w*.0015))
 near=cv.dilate(cand,np.ones((2*tol+1,1),np.uint8))
 lines=cv.HoughLines(near,1,np.pi/1440,int(.57*w),min_theta=np.pi/2-.0349,max_theta=np.pi/2+.0349)
 if lines is None:return im,mask
 x=np.arange(w)
 taken=[]
 for rho,theta in lines.reshape(-1,2):
  y=np.rint((rho-x*np.cos(theta))/np.sin(theta)).astype(int)
  if any(abs(y[w//2]-b)<4*r for b in taken):continue
  v=(y>=0)&(y<h)
  if near[y[v],x[v]].sum()<.66*w:continue
  # Estimate line darkness and refine its centre in short blocks.
  ys=np.clip(y[None,:]+np.arange(-tol-1,tol+2)[:,None],0,h-1)
  z=ridge[ys,x]
  val=im[ys,x].min(axis=0)
  good=(z.max(0)>=30)&v
  if good.sum()<.66*w:continue
  level=np.percentile(val[good],62)
  taken.append(y[w//2])
  yy=np.clip(y[None,:]+np.arange(-r-1,r+2)[:,None],0,h-1)
  ok=(ridge[yy,x]>=15)&(im[yy,x].astype(float)>=level-24)
  mask[yy,x]|=ok.astype(np.uint8)
 out=im.copy()
 out[mask>0]=white[mask>0]
 return out,mask

def prepare(imgs):
 bg=[background(a) for a in imgs]
 clean,removed=zip(*(rules(a) for a in bg))
 return bg,list(clean),removed

def height_only(imgs,H=22,return_masks=False):
 h=height([binary(im) for im in imgs])
 if not np.isfinite(h):raise ValueError("height")
 s=float(np.clip(H/h,.1,5));masks=[]
 for im in imgs:
  high=cv.medianBlur(binary(cv.resize(im,None,fx=s*2,fy=s*2,interpolation=cv.INTER_AREA if s*2<1 else cv.INTER_CUBIC)),3)
  small=cv.resize(high*255,((high.shape[1]+1)//2,(high.shape[0]+1)//2),interpolation=cv.INTER_AREA)
  masks.append((small>=128).astype('uint8'))
 v=sum(describe(m) for m in masks)
 if return_masks:return v,masks,h,s
 return v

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

def root(d):return np.sqrt(d.astype(np.float32)/np.maximum(1,d.astype(np.float32).sum(1,keepdims=True)))

def pool(a,vocab):
 C=vocab['C']
 x=(root(a)-vocab['mu'])@vocab['P']
 labels=(x@C.T*2-(C*C).sum(1)).argmax(1)
 d=x-C[labels]
 m=csr_matrix((np.ones(len(labels),np.float32),(labels,np.arange(len(labels)))),shape=(len(C),len(labels)))
 return (m@d).ravel()

def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

def counts(x):
 a=x.reshape(-1,2,256)
 assert np.all(a.sum(2)>0)
 return np.sqrt(a/a.sum(2,keepdims=True)).reshape(len(a),-1)/2

def vl(x):return unit(np.sign(x)*np.sqrt(abs(x)))

def transform(a,model):
 o,c,l=a
 return {'original':unit(o),'cleanup':unit(c),'centered':unit(c-model['muC']),'stable':unit((c-model['muC'])@model['C']),'two_view':unit((np.hstack([o,c])-model['muB'])@model['B']),'patch':unit(l-model['muL'])}

def extract_inputs(lines):
 a=counts(sum(encode(im,1/3) for im in lines)[None,:])
 b=counts(height_only(prepare(lines)[1])[None,:])
 patches=np.vstack(extract(lines))
 if len(patches)==0:raise ValueError('No keypoints')
 c=vl(pool(patches,dict(np.load(ROOT/'engine/vocab.npz')))[None,:])
 return [a,b,c]

def vector(inputs):
    out=transform(inputs,dict(np.load(ROOT/'engine/metric.npz')))
    return np.hstack([out['two_view']*np.sqrt(.5),out['patch']*np.sqrt(.5)])

VERSION='noterank-primary-two_view_50-v1'
with np.load(ROOT/'reference.npz',allow_pickle=False) as f:
    NOTE=f['note']
    IAM=f['iam']
if NOTE.shape!=(7168,) or IAM.shape!=(657,) or not np.isfinite(IAM).all() or not np.isfinite(NOTE).all():
    raise RuntimeError('Invalid study references')
def embed(regions):
    if not len(regions) or any(a is None or a.ndim!=2 or a.dtype!=np.uint8 or min(a.shape)<12 or np.ptp(a)==0 for a in regions):
        raise ValueError('Expected nonempty 8-bit grayscale handwriting crops')
    try:
        features=extract_inputs(regions)
        z=vector(features)[0]
    except (ValueError,AssertionError) as error:
        raise ValueError('Insufficient usable handwriting features') from error
    if z.shape!=NOTE.shape or not np.isfinite(z).all() or abs(np.linalg.norm(z)-1)>1e-5:
        raise ValueError('Invalid embedding')
    return z
def score(regions):
    s=float(embedded_similarity(embed(regions)))
    return dict(method=VERSION,similarity=s,rank=1+int((IAM>s).sum()),out_of=658)
def embedded_similarity(z):
    return z@NOTE
