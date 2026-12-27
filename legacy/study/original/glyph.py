from pairs import *
from scipy.spatial.distance import cdist
from scipy.stats import permutation_test
from PIL import ImageDraw,ImageFont
def hog(im,lo,hi):
 a=cv.resize(np.array(im,dtype='float32'),(32,32))
 a=cv.GaussianBlur(np.clip((hi-a)/(hi-lo),0,1),(5,5),1.3)
 u=cv.Sobel(a,-1,1,0);v=cv.Sobel(a,-1,0,1)
 b=np.floor(np.arctan2(v,u)*8/np.pi+.5).astype(int)%8
 y,x=np.indices(a.shape)
 h=np.bincount((b+8*(x//8+4*(y//8))).ravel(),np.hypot(u,v).ravel(),minlength=128)
 return np.sqrt(h/h.sum())
cs=list(crops())
x=np.array([hog(a,15,225) for w,a,b in cs])
y=np.array([hog(b,90,161) for w,a,b in cs])
D=cdist(x,y)
rng=np.random.default_rng(23)
def calc(ix):
 r=D[ix,ix].mean()
 null=np.mean(D[ix,rng.permuted(np.tile(ix,(50000,1)),axis=1)],axis=1)
 print('n',len(ix),'true',r,'average shuffled',null.mean(),'fraction <=',(1+(null<=r).sum())/50001)
calc(np.arange(len(cs)))
calc(np.array([i for i,(w,a,b) in enumerate(cs) if w not in ['a','that','and','adequate-1','adequate-2']]))
print("Central half of each crop")
def center(a):
 w,h=a.size;return a.crop((w//4,h//4,w-w//4,h-h//4))
D=cdist([hog(center(a),15,225) for w,a,b in cs],[hog(center(b),90,161) for w,a,b in cs])
calc(np.arange(len(cs)))
def font(sz,b=False):return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if b else '')+'.ttf',sz)
out=Image.new('RGB',(1140,1470),'#f3f4f0');d=ImageDraw.Draw(out)
def label(x,y,t,s=20,b=False,col='#193146'):d.text((x,y),t,font=font(s,b),fill=col)
label(48,32,'Lowercase a in corresponding words',42,True)
label(50,96,'Ransom note, page 1   /   Reported right-hand writing sample, R 0028',24)
for x in (50,600):
 for offset,title in [(0,'WORD'),(204,'NOTE'),(354,'SAMPLE')]:label(x+offset,161,title,18,True,'#19695d')
for i,(word,a,b) in enumerate(cs):
 x=50+i//13*550;y=197+i%13*85
 d.line((x,y,x+485,y),fill='#cad6d6')
 label(x,y+24,word,23)
 for offset,img in [(204,a),(354,b)]:out.paste(img.resize((86,76),Image.Resampling.BICUBIC),(x+offset,y+4))
label(50,1332,'Each pair shows a manually selected location. Crops are enlarged to comparable sizes.',21)
label(50,1367,'Neighboring strokes, ruled lines and differences in reproduction quality remain visible.',21)
label(50,1415,'Sources     JonBenetRamsey.com, Ransom.pdf     /     A Candy Rose, patsychart2-rhsample2.gif',17,False,'#19695d')
out.save('Letter-comparison.png')
