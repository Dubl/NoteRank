"""Compare two folders of line crops. Use only for the controlled IAM-style pipeline."""
from pathlib import Path
from patches import cv,np,extract,prepare,height_only
from features import encode
from local import pool
from robust import counts,vl,trans,transform
import sys
ROOT=Path(__file__).resolve().parent
def images(folder):
 paths=sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png','.tif','.tiff','.bmp'})
 out=[cv.imread(str(p),0) for p in paths]
 if not out or any(a is None or min(a.shape)<12 for a in out):raise ValueError('Supply a folder of readable grayscale line scans at IAM scale')
 return out
def extract_inputs(lines):
 a=counts(sum(encode(im,1/3) for im in lines)[None,:])
 b=counts(height_only(prepare(lines)[1])[None,:])
 patches=np.vstack(extract(lines))
 if len(patches)==0:raise ValueError('No keypoints')
 c=vl(pool(patches,dict(np.load(ROOT/'vocab.npz')))[None,:])
 return [a,b,c]
def vector(inputs,augmented=False):
 if augmented:
  model=dict(np.load(ROOT/'robust.npz'))
  a,b=trans(inputs,model,float(model['reg']));w=float(model['patch'])
 else:
  out=transform(inputs,dict(np.load(ROOT/'metric.npz')))
  a,b,w=out['two_view'],out['patch'],.5
 return np.hstack([a*np.sqrt(1-w),b*np.sqrt(w)])
if __name__=='__main__':
 if len(sys.argv)!=3:raise SystemExit('python compare.py FOLDER_A FOLDER_B')
 a,b=[extract_inputs(images(d)) for d in sys.argv[1:]]
 for aug in [False,True]:
  print('Augmented' if aug else 'Primary',float((vector(a,aug)@vector(b,aug).T)[0,0]))
