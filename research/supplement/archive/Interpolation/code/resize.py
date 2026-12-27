"""NoteRank resampler NR-Q14-1. One-channel uint8 input. Positive rational scale p/q."""
from functools import lru_cache
import numpy as np
Q=16384
def rounded(n,d):
    k,r=divmod(n,d)
    return k+int(2*r>d or (2*r==d and k%2!=0))
@lru_cache(maxsize=8192)
def weights(r,d):
    # Keys a=-3/4. Round outer coefficients and first centre, use residual for second centre.
    a=rounded(-3*r*(d-r)**2*Q,4*d**3)
    b=rounded((4*d**3-9*r*r*d+5*r**3)*Q,4*d**3)
    e=rounded(-3*r*r*(d-r)*Q,4*d**3)
    return a,b,Q-a-b-e,e
def axis(n,p,q):
    out=rounded(n*p,q)
    if not 1<=out<=16384:raise ValueError('invalid output dimension')
    for j in range(out):
        if p>=q:
            i,r=divmod((2*j+1)*q-p,2*p)
            yield [(min(n-1,max(0,i+k-1)),w) for k,w in enumerate(weights(r,2*p))]
        else:
            l=j*q;u=l+q
            yield [(min(n-1,k),min(u,(k+1)*p)-max(l,k*p)) for k in range(l//p,(u-1)//p+1)]
def resize(a,p,q):
    if a.ndim!=2 or a.dtype!=np.uint8 or type(p)!=int or type(q)!=int or not all(1<=k<=65535 for k in (p,q)):
        raise ValueError('expected uint8 plane and integer scale')
    h,w=a.shape
    if not all(1<=k<=16384 for k in (h,w)):raise ValueError('invalid dimensions')
    nx,ny=rounded(w*p,q),rounded(h*p,q)
    if min(nx,ny)<1 or max(nx,ny)>16384 or max(w*h,nx*ny,h*nx)>16777216:raise ValueError('image bounds')
    if p==q:return a.copy()
    x=np.zeros((h,nx),dtype=np.int32)
    for j,taps in enumerate(axis(w,p,q)):
        for k,c in taps:x[:,j]+=a[:,k].astype(np.int32)*c
    d=(Q if p>=q else q)**2
    result=np.empty((ny,nx),np.uint8)
    for j,taps in enumerate(axis(h,p,q)):
        z=sum(x[k].astype(np.int64)*c for k,c in taps)
        f,r=np.divmod(z,d)
        result[j]=np.clip(f+((2*r>d)|((2*r==d)&(f%2==1))),0,255)
    return result

def gray_rgba(rgba):
    """Straight 8-bit RGBA, composited on white in byte space. No color management."""
    if rgba.ndim!=3 or rgba.shape[2]!=4 or rgba.dtype!=np.uint8:raise ValueError('expected RGBA8')
    rgb=np.zeros(rgba.shape[:2],np.int64)
    for j,c in enumerate([299,587,114]):rgb+=c*rgba[:,:,j].astype(np.int64)
    alpha=rgba[:,:,3].astype(np.int64)
    return ((alpha*rgb+(255-alpha)*255000+127500)//255000).astype(np.uint8)

def otsu(a):
    """For new photographs only. Exact rational comparison, lowest winning threshold."""
    if a.ndim!=2 or a.dtype!=np.uint8:raise ValueError('expected uint8 plane')
    hist=np.bincount(a.ravel(),minlength=256).tolist()
    n=sum(hist)
    total=sum(i*v for i,v in enumerate(hist))
    count=acc=0
    best,den,threshold=-1,1,0
    for t,h in enumerate(hist):
        count+=h
        acc+=t*h
        if count==0 or count==n:continue
        score=(total*count-acc*n)**2
        divisor=count*(n-count)
        if score*den>best*divisor:best,den,threshold=score,divisor,t
    return threshold
