from engine import *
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
