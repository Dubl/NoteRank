import cv2 as cv,numpy as np,csv,sys,hashlib
from pathlib import Path
source=Path(sys.argv[1]);out=Path(sys.argv[2])
rows=list(csv.DictReader(open(out/'manifest.csv')))
pix={(r['crop'],r['multiplier'],r['method']):r['raw_sha256'] for r in csv.DictReader(open(out/'pixels.csv'))}
cv.setNumThreads(1)
with (out/('native-'+cv.__version__+'.csv')).open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['crop','factor','IPP','geometry','raw_sha256','matches_js_fx','matches_js_size','matches_legacy'])
 for r in rows:
  if r['frozen']=='identity':continue
  a=cv.imread(str(source/'inputs/crops'/r['crop']),0)
  s=float.fromhex(r['original_float_hex'])
  for ipp in [True,False]:
   cv.setUseOptimized(True);cv.ipp.setUseIPP(ipp)
   for sz in [None,(int(r['width']),int(r['height']))]:
    y=cv.resize(a,sz,fx=s,fy=s,interpolation=cv.INTER_CUBIC)
    digest=hashlib.sha256(y.tobytes()).hexdigest()
    w.writerow([r['crop'],r['multiplier'],cv.ipp.useIPP(),'fx' if sz is None else 'size',digest]+[int(digest==pix[r['crop'],r['multiplier'],m]) for m in ['js_fx','js_size','frozen']])
