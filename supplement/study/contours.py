from patches import *
from features import encode
def inputs(k,ls,mode):
 items=sorted(ls)
 raw=[cv.imdecode(np.frombuffer(b,np.uint8),0) for n,b in items]
 if mode=='ruled':raw=[stress(im,n) for im,(n,_) in zip(raw,items)]
 elif mode in ['blur_jpeg','ruled_low']:
  r=np.random.default_rng(int(hashlib.sha256(('NR-repro1/'+k+'/'+mode).encode()).hexdigest()[:16],16))
  raw=[damage(im,mode,r) for im in raw]
 elif mode=='short':raw=raw[:2]
 return raw
def work(arg):
 k,ls,mode=arg
 raw=inputs(k,ls,mode)
 pair=np.stack([sum(encode(a,1/3) for a in raw),height_only(prepare(raw)[1])])
 return k,pair
if __name__=='__main__':
 ref,q,ix,split,middle=details()
 data=loadforms(ref+q+[k for k,i in middle])
 old=dict(np.load('clean.npz')) if Path('clean.npz').exists() else {}
 with Pool(4) as pool:
  for mode,keys in [('short',q),('standard',ref+q+[k for k,i in middle]),('ruled',q)]+[(mode,[q[i] for i in split[150:]]) for mode in ['blur_jpeg','ruled_low']]:
   output={k:old[k][int(mode=='ruled'),[0,3]] for k in keys if k in old and mode in ['standard','ruled']}
   output.update(dict(pool.imap_unordered(work,[(k,data[k],mode) for k in keys if k not in output],chunksize=3)))
   np.savez(mode+'.npz',**output);print(mode,flush=True)
