"""One short-lived scoring process per request. Stdin holds grayscale pixels only."""
import sys, json, struct, resource
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
resource.setrlimit(resource.RLIMIT_CPU,(18,20))
resource.setrlimit(resource.RLIMIT_AS,(1100*1024**2,1100*1024**2))
import primary_runtime as model
from primary_runtime import np, cv

def regions(data):
    count=data[0]
    if count not in (1,2):
        raise ValueError
    offset=1
    pages=[]
    for _ in range(count):
        w,h=struct.unpack_from('>HH',data,offset)
        offset+=4
        if min(w,h)<80 or max(w,h)>1200:
            raise ValueError
        im=np.frombuffer(data,np.uint8,w*h,offset).reshape(h,w)
        offset+=w*h
        if np.ptp(im)<32:
            raise ValueError
        ink=model.binary(model.prepare([im])[1][0])
        if not .004<ink.mean()<.4 or cv.connectedComponents(ink)[0]<10:
            raise ValueError
        height=model.height([ink])
        if not np.isfinite(height) or w*h*(32/height)**2>4500000:
            raise ValueError
        pages.append([im])
    if offset!=len(data):
        raise ValueError
    return pages

try:
    pages=regions(sys.stdin.buffer.read())
    if len(pages)==1:
        result=model.score(pages[0])
    else:
        result=dict(method=model.VERSION,similarity=float(model.embed(pages[0])@model.embed(pages[1])))
    print(json.dumps(result,allow_nan=False))
except (ValueError,IndexError,struct.error,cv.error):
    sys.exit(2)
