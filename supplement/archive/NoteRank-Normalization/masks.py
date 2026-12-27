import cv2 as cv,numpy as np,base64,json
from engine import cross
def mask(im,t):
 ink=cv.medianBlur((im<=t).astype('uint8'),3)
 ratio=ink.sum()/max(1,(ink[:,1:]!=ink[:,:-1]).sum()+(ink[1:]!=ink[:-1]).sum())
 if ratio<1.15:ink=cv.dilate(ink,cross)
 return cv.morphologyEx(ink,cv.MORPH_OPEN,cross)
stats=[]
for i in [1,2]:
 a=cv.imread(f'audit/legacy/p-{i}_1.png',0)
 for t in [134,int(cv.threshold(a,0,1,cv.THRESH_OTSU)[0])]:
  m=mask(a,t)
  lines=cv.morphologyEx(m,cv.MORPH_OPEN,np.ones((1,55),np.uint8))
  stats.append((i,t,m.mean(),int(lines.sum())))
  cv.imwrite(f'mask-{i}-{t}.png',255-m*255)
print(stats)
