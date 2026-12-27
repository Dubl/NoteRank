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
 r=max(2,round(w*.002))
 white=cv.morphologyEx(im,cv.MORPH_CLOSE,np.ones((2*r+1,1),np.uint8))
 ridge=cv.subtract(white,im)
 cand=(ridge>=30).astype(np.uint8)
 if cand.sum()<w*.30:return im,mask
 lines=cv.HoughLinesP(cand,1,np.pi/720,max(30,int(w*.085)),minLineLength=w*.30,maxLineGap=w*.075)
 if lines is None:return im,mask
 tol=max(1,int(round(.0009*w)))
 near=cv.dilate(cand,np.ones((2*tol+1,1),np.uint8))
 x=np.arange(w)
 for a,b,c,d in lines.reshape(-1,4):
  if abs(d-b)>.035*abs(c-a) or c==a:continue
  y=np.rint(b+(x-a)*(d-b)/(c-a)).astype(int)
  v=(y>=0)&(y<h)
  if near[y[v],x[v]].sum()<.38*w:continue
  cv.line(mask,(0,int(y[0])),(w-1,int(y[-1])),255,2*tol)
 out=im.copy()
 z=(mask>0)&(ridge>=15)
 out[z]=white[z]
 return out,z.astype('uint8')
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
