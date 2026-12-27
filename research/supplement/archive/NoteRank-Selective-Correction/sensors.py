from distort import *
tags=conditions[1:6]
def sensor(a):
 # No metadata or transcription. Pool regional quality cues.
 hist=cv.calcHist([a],[0],None,[256],[0,256]).ravel().astype(float);hist/=a.size
 qs=np.searchsorted(hist.cumsum(),[.005,.03,.1,.25,.5,.75,.95,.995])
 t=float(cv.threshold(a,0,1,cv.THRESH_OTSU)[0])
 s=[*qs,t,hist[:4].sum(),hist[-4:].sum(),hist[65:192].sum(),hist.max(),np.sum(hist**2)]
 for b in (a,cv.GaussianBlur(a,(5,5),1.1)):
  dx=cv.absdiff(b[:,1:],b[:,:-1])
  lap=cv.convertScaleAbs(cv.Laplacian(b,cv.CV_16S))
  for f in [dx,lap]:
   h=cv.calcHist([f],[0],None,[256],[0,256]).ravel()/f.size
   s.extend([cv.mean(f)[0],h[0],h[3:18].sum(),h[35:].sum(),h[75:].sum(),*np.searchsorted(h.cumsum(),[.8,.97,.995])])
 s.append(cv.mean(cv.absdiff(a,cv.medianBlur(a,3)))[0])
 # Repeating texture at offsets 2-8
 for off in [2,3,4,5,6,8]:
  s.append(cv.mean(cv.absdiff(a[:,off:],a[:,:-off]))[0]/(s[14]+.01))
 return np.array(s,float)
def sense(ims):
 return np.average(np.stack([sensor(a) for a in ims]),axis=0,weights=[a.size for a in ims])
def varied(a,flags,r,scale):
 b=resize(a,scale)
 copy,screen,ink,fuzz,contrast=flags
 if ink:b=blur(cv.erode(b,cross,iterations=int(r.integers(1,3))),.55)
 if copy:
  for _ in range(2):
   b=gray((blur(b,.7).astype('float32')-r.uniform(115,160))*r.uniform(1.6,2.7)+128+r.standard_normal(b.shape,dtype='float32')*4)
 if screen:b=screened(b,r.uniform(3.1,5.8))
 if contrast:b=gray(r.uniform(42,95)+r.uniform(116,159)*(b.astype('float32')/255)**r.uniform(.6,1.6)+r.standard_normal(b.shape,dtype='float32')*r.uniform(3,10))
 if fuzz:b=jpeg(blur(b,r.uniform(.55,1.45)),int(r.integers(14,48)))
 return b
def job(arg):
 k,rows,isq,dev=arg
 imgs=[cv.imdecode(np.frombuffer(v,np.uint8),0) for _,v in sorted(rows)]
 signals=[];features=[];labels=[]
 for mode in (conditions if isq else ['clean']):
  r=np.random.default_rng(int(hashlib.sha256(('NR-repro1/'+k+'/'+mode).encode()).hexdigest()[:16],16))
  signals.append(sense([damage(a,mode,r) for a in imgs]))
 if isq:
  r=np.random.default_rng(int(hashlib.sha256(('var-v1/'+k).encode()).hexdigest()[:16],16))
  for j in range(8 if dev else 4):
   flags=np.zeros(5,dtype=int)
   flags[r.choice(5,size=([0,1,2,3][j%4]),replace=False)]=1
   scale=r.uniform(.25,.76)
   mod=[varied(a,flags,r,scale) for a in imgs]
   labels.append(flags);features.append(measure(mod));signals.append(sense(mod))
 return k,np.array(signals),np.array(features),np.array(labels)
if __name__=='__main__':
 ref,q,ix,split=ids()
 data=defaultdict(list)
 for f in sorted(glob.glob('train*.parquet')):
  for b in pq.ParquetFile(f).iter_batches(64):
   for row in b.to_pylist():
    k=row['writer']
    if k in ref or k in q:data[k].append((row['image']['path'],row['image']['bytes']))
 with Pool(6) as pool:
  for name,keys in [('gallery',ref),('dev',[q[i] for i in split[:150]]),('test',[q[i] for i in split[150:]])]:
   res=[]
   for j,(_,a,b,c) in enumerate(pool.imap(job,((k,data[k],k in q,name=='dev') for k in keys),chunksize=2)):
    if j%50==0:print(name,j,flush=True)
    res.append((a,b,c))
   np.savez('s-'+name+'.npz',signals=np.stack([a for a,b,c in res]),features=np.stack([b for a,b,c in res]),labels=np.stack([c for a,b,c in res]))
