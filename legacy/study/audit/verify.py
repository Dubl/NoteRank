"""Repeat the case calculation separately, using only study crops and sorted control distances.
With --rebuild PATH_TO_benchmark.npz reconstruct the anonymous score lists first.
This does not independently reconstruct the original IAM line features.
"""
from pathlib import Path
import csv, sys, json, hashlib, math, bisect, zipfile
from collections import defaultdict
import numpy as np
import cv2
root=Path(__file__).resolve().parents[1]
def table(path):
    with (root/path).open(newline='') as f:return list(csv.DictReader(f))
def check(condition,reason):
    if not condition:raise ValueError(reason)
with zipfile.ZipFile(root/'Handwriting-study.zip') as z:
    for name in z.namelist():
        check(z.read(name)==(root/'original'/name).read_bytes(),name)
expected={line.split()[1]:line.split()[0] for line in (root/'original/hashes.txt').read_text().splitlines()}
for r in table('inputs/sources.csv'):
    check(hashlib.sha256((root/'inputs'/r['file']).read_bytes()).hexdigest()==expected[r['file']],r['file'])
def trace(im,scale,t):
    if scale!=1:
        im=cv2.resize(im,(0,0),fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC if scale>1 else cv2.INTER_AREA)
    mask=cv2.medianBlur(cv2.inRange(im,0,t),3)
    cross=np.array([[0,1,0],[1,1,1],[0,1,0]],np.uint8)
    edges=sum(np.count_nonzero(np.diff(mask,axis=i)) for i in (0,1))
    if np.count_nonzero(mask)<1.15*max(1,edges):
        mask=cv2.dilate(mask,cross)
    mask=cv2.dilate(cv2.erode(mask,cross),cross)
    lines=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)[0]
    hist=np.zeros((2,256))
    for c in lines:
        if len(c)<24:continue
        p=c.reshape(-1,2)
        for j,n in enumerate([4,9]):
            delta=p[n:]-p[:-n]
            directions=np.floor(np.rad2deg(np.arctan2(delta[:,1],delta[:,0]))/22.5+.5).astype(int)%16
            hist[j]+=np.bincount(directions[:-n]*16+directions[n:],minlength=256)
    return hist
def normalize(h):
    return np.sqrt(h/h.sum(axis=-1,keepdims=True))
def measure(a,b):
    return np.sqrt(np.square(normalize(a)-normalize(b)).sum(axis=(-2,-1))*.25)
boxes=defaultdict(list)
for r in table('inputs/crops.csv'):
    im=cv2.imread(str(root/'inputs/decoded'/r['decoded']),0)
    x,y,X,Y=[int(r[k]) for k in ['x0','y0','x1_exclusive','y1_exclusive']]
    cut=im[y:Y,x:X]
    check(np.array_equal(cut,cv2.imread(str(root/'inputs/crops'/r['crop']),0)),r['crop'])
    boxes[r['id']].append((cut,float(r['base_scale']),int(r['base_threshold'])))
from functools import lru_cache
@lru_cache(None)
def feature(k,factor=1,offset=0):
    return sum(trace(a,s*factor,t+offset) for a,s,t in boxes[k])
targets={name:sum(feature('page '+i) for i in name.split('+')) for name in ('1','2+3','1+2+3')}
path=root/'audit/control-distances.json'
if len(sys.argv)==3 and sys.argv[1]=='--rebuild':
    A=np.load(sys.argv[2])['A'].reshape(657,3,2,256)
    groups={name:[sorted(measure(A[:,g],q).tolist()) for g in range(3)] for name,q in targets.items()}
    if path.exists():check(all(np.allclose(v,json.loads(path.read_text())[k],rtol=0,atol=1e-12) for k,v in groups.items()),'gallery mismatch')
    else:path.write_text(json.dumps(groups,separators=(',',':')))
groups=json.loads(path.read_text())
for galleries in groups.values():
    for v in galleries:check(len(v)==657 and sorted(v)==v,'reference list')
rows=table('original/sensitivity.csv')
keys=set()
errors=[]
for r in rows:
    t,k,g,f,o=r['target'],r['reference'],int(r['gallery']),float(r['scale']),int(r['threshold adjustment'])
    keys.add((t,k,g,f,o))
    d=measure(targets[t],feature(k,f,o))
    errors.append(abs(d-float(r['distance'])))
    check(bisect.bisect_left(groups[t][g],d)==int(r['controls closer']),r)
check(len(keys)==len(rows)==729 and max(errors)<1e-12,'grid')
print('Original ZIP contents and ten case input hashes matched.')
print('All',len(rows),'rank counts matched. Maximum absolute distance discrepancy:',max(errors))
