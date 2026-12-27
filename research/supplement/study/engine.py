import numpy as np, cv2 as cv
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
def width(masks):
 # Estimate mean ink thickness via the area and Crofton perimeter of strokes.
 area=per=0
 for m in masks:
  area+=cv.countNonZero(m)
  per+=cv.countNonZero(cv.bitwise_xor(m[1:],m[:-1]))+cv.countNonZero(cv.bitwise_xor(m[:,1:],m[:,:-1]))+m[0].sum()+m[-1].sum()+m[:,0].sum()+m[:,-1].sum()
 return 8*area/(np.pi*max(per,1))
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
def process(imgs,H=22,W=3.5):
 raw=[binary(im) for im in imgs]
 h=height(raw)
 if not np.isfinite(h):raise ValueError("no usable height")
 scale=float(np.clip(H/h,.1,5))
 high=[cv.medianBlur(binary(cv.resize(im,None,fx=scale*2,fy=scale*2,interpolation=cv.INTER_AREA if scale*2<1 else cv.INTER_CUBIC)),3) for im in imgs]
 w=width(high)/2
 step=int(np.clip(round(W-w),-min(4,int(.40*w)),3))
 def finish(m):
  z=cv.resize(m*255,((m.shape[1]+1)//2,(m.shape[0]+1)//2),interpolation=cv.INTER_AREA)
  return (z>=128).astype('uint8')
 def branch(k):
  op=cv.dilate if k>0 else cv.erode
  ms=[finish(op(m,cross,iterations=abs(k)) if k else m) for m in high]
  return sum(describe(m) for m in ms),height(ms),width(ms)
 a,ha,wa=branch(0)
 b,hb,wb=branch(step) if step else (a,ha,wa)
 return np.array([a,b],np.int64),[h,scale,w,step,ha,wa,hb,wb]
