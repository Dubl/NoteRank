from local import *
import time
if __name__=='__main__':
 ref,q,ix,split,middle=details();vocab=dict(np.load('vocab.npz'))
 for mode,keys in [('standard',ref+q+[k for k,i in middle]),('short',q)]+[(m,[q[i] for i in split[150:]]) for m in ['ruled','blur_jpeg','ruled_low']]:
  out={}
  for k in keys:
   out[k]=pool(read(k,mode),vocab)
  np.savez('local-'+mode+'.npz',**out)
  print(mode,len(out),flush=True)
