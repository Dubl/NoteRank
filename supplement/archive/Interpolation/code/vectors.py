"""Generate non-case test vectors deterministically. Re-run only for a new version."""
from resize import resize,gray_rgba,otsu
import numpy as np,hashlib,json
from pathlib import Path
cases=[]
for w,h,p,q in [(1,1,5,2),(1,11,167,100),(17,19,1,1),(97,39,4,5),(1307,1501,850,1307),(105,144,3,7),(192,100,1,3),(241,301,340,241),(101,109,17,20),(5,4,1,2),(416,172,167,100),(429,247,167,100),(235,270,3,2),(421,75,29,20),(1,1,65535,65534),(3,3,65534,65535)]:
 x=np.arange(w*h,dtype=np.int64)
 im=((x*73+(x//w)*29+(x%17)*x)%256).astype('uint8').reshape(h,w)
 result=resize(im,p,q)
 rgba=np.stack([im,im^57,im^190,im^97],axis=-1)
 cases.append([w,h,p,q,result.shape[1],result.shape[0],hashlib.sha256(result.tobytes()).hexdigest(),otsu(result),hashlib.sha256(gray_rgba(rgba).tobytes()).hexdigest()])
Path(__file__).with_name('vectors.js').write_text('const vectors='+json.dumps(cases)+';\n')
