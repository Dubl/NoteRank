from contours import *
from local import pool,read
def calc(args):
 k,ls,mode=args
 raw=inputs(k,ls,mode)
 v=np.vstack(extract(raw))
 return k,np.stack([sum(encode(a,1/3) for a in raw),height_only(prepare(raw)[1])]),v
if __name__=='__main__':
 ref,q,ix,split,middle=details()
 data=loadforms(q)
 voc=dict(np.load('vocab.npz'))
 with Pool(6) as poolset:
  for mode in ['blur_jpeg','ruled_low','ruled']:
   kk=[q[i] for i in split[:150]];a={};b={}
   for k,v,d in poolset.imap_unordered(calc,[(k,data[k],mode) for k in kk],chunksize=2):
    a[k]=v;b[k]=pool(d,voc)
   np.savez('dev-'+mode+'.npz',**a)
   np.savez('local-dev-'+mode+'.npz',**b)
   print(mode,flush=True)
