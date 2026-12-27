import csv,json,sys,os,base64,hashlib,platform,bisect,math
from pathlib import Path
from collections import defaultdict
from fractions import Fraction
import numpy as np,cv2 as c
from playwright.sync_api import sync_playwright
from resize import resize
from reference import encode
CODE=Path(__file__).resolve().parent
NR=Path(sys.argv[1]).resolve()
OUT=Path(sys.argv[2]).resolve()
OUT.mkdir(exist_ok=True,parents=True)
LEGACY=CODE.parent/'legacy'
generate='--freeze' in sys.argv
def save(name,header,rows):
 with (OUT/name).open('w',newline='') as f:
  wr=csv.writer(f);wr.writerow(header.split());wr.writerows(rows)
def read(file):return list(csv.DictReader(open(NR/file)))
def b64(im):return base64.b64encode(im.tobytes()).decode()
def digest(im):return hashlib.sha256(im.tobytes()).hexdigest()
def native(a,s,ipp,wh=None):
 c.ipp.setUseIPP(ipp)
 return c.resize(a,wh,fx=s,fy=s,interpolation=c.INTER_CUBIC) if s!=1 else a
def norm(v):
 return np.sqrt(v/v.sum(axis=1,keepdims=True))/2
def distance(x,y):return float(np.linalg.norm(norm(x.reshape(2,256))-norm(y.reshape(2,256))))
def check(a,msg):
 if not a:raise RuntimeError(msg)
c.setNumThreads(1)
cases=read('inputs/crops.csv')
rows=read('results/grid-729.csv')
gallery=json.loads((NR/'audit/control-distances.json').read_text())
methods=['py_fx','py_noipp','py_size','js_fx','js_size','frozen','q14_py','q14_js']
pool=defaultdict(lambda:np.zeros(512,np.int64))
pixels=[];manifest=[];book=[];extra=[]
with sync_playwright() as pw:
 browser=pw.chromium.launch(executable_path=os.getenv('CHROME_PATH') or None)
 page=browser.new_page()
 for name in ['opencv.js','engine.js','resize.js','bridge.js']:page.add_script_tag(path=str(CODE/name))
 build=page.evaluate('async()=>{const c=await window.cv;return c.getBuildInformation()}')
 (OUT/'browser-build.txt').write_text(build)
 (OUT/'python-build.txt').write_text(c.getBuildInformation())
 print(browser.version,build.splitlines()[1],c.__version__,c.ipp.useIPP())
 (OUT/'versions.txt').write_text(str((browser.version,c.__version__,sys.version,platform.platform(),c.getCPUFeaturesLine()))+'\n')
 def browse(a,ref,s,fraction,ts,which):
  ret=page.evaluate('args=>probe(args)',dict(src=b64(a),ref=b64(ref),w=a.shape[1],h=a.shape[0],dw=ref.shape[1],dh=ref.shape[0],s=s,p=fraction.numerator,q=fraction.denominator,thresholds=ts,methods=which))
  return {k:(np.frombuffer(base64.b64decode(r['bytes']),np.uint8).reshape(r['shape']),np.array(r['bins'])) for k,r in ret.items()}
 for spec in cases:
  key=spec['id'];name=spec['crop']
  a=c.imread(str(NR/'inputs/crops'/name),0)
  target=key.startswith('page ')
  for rel in (['1'] if target else ['1','0.8','1.2']):
   s=float(spec['base_scale'])*float(rel)
   rat=Fraction(spec['base_scale'])*Fraction(rel)
   offsets=[0] if target else [0,-15,15]
   ts=[int(spec['base_threshold'])+x for x in offsets]
   path=LEGACY/(Path(name).stem+'_'+rel+'.png')
   py=native(a,s,True)
   if generate and not target:
    check(c.ipp.useIPP(),'Requires original IPP configuration')
    c.imwrite(str(path),py)
   ref=a if target else c.imread(str(path),0)
   if key=='right' and rel=='1':
    check(np.array_equal(ref,c.imread(str(NR/'inputs/R0028'/(name[2]+'-resized.png')),0)),'R 0028 archive mismatch')
   manifest.append([key,name,rel,str(rat),s.hex(),digest(a),path.name if not target else 'identity',*ref.shape[::-1],digest(ref)])
   outputs=browse(a,ref,s,rat,ts,['fx','size','frozen','q14'])
   got={'py_fx':(py,None),'py_noipp':(native(a,s,False),None),'py_size':(native(a,s,True,ref.shape[::-1]),None),'js_fx':outputs['fx'],'js_size':outputs['size'],'frozen':outputs['frozen'],'q14_py':(resize(a,rat.numerator,rat.denominator),None),'q14_js':outputs['q14']}
   check(np.array_equal(got['q14_js'][0],got['q14_py'][0]),'resampler mismatch')
   for method,(im,bins) in got.items():
    check(im.shape==ref.shape,(name,method,im.shape,ref.shape))
    err=np.abs(im.astype(np.int16)-ref)
    changes=[int(np.count_nonzero((ref<=t)!=(im<=t))) for t in ts]
    pixels.append([key,name,rel,method,im.size,np.count_nonzero(err),int(err.max()),*([changes[0],0,0] if target else changes),digest(im)])
    for j,(off,t) in enumerate(zip(offsets,ts)):
     v=encode(im,1,t) if bins is None else bins[j]
     if method in ['q14_js','frozen']:
      check(np.array_equal(v,encode(im,1,t)),('contour mismatch',method,name,off))
     pool[method,key,rel,off]+=v.astype(np.int64)
 print('Completed grid',flush=True)
 for w,h,p,q in [(1,1,5,2),(5,7,3,2),(17,19,1,1),(97,39,4,5),(1307,1501,850,1307),(105,144,3,7),(192,100,1,3),(241,301,340,241),(101,109,17,20),(5,4,1,2)]:
  inp=np.random.default_rng(155).integers(0,256,size=(h,w),dtype=np.uint8)
  result=resize(inp,p,q)
  other=browse(inp,result,p/q,Fraction(p,q),[],['q14'])['q14'][0]
  check(np.array_equal(result,other),'fixture')
  extra.append([w,h,p,q,*result.shape[::-1],digest(result)])
 feats={'|'.join(map(str,k)):v.tolist() for k,v in pool.items()}
 (OUT/"bins.json").write_text(json.dumps({k:v for k,v in feats.items() if k.split("|")[0] in ("frozen","q14_js")},indent=None))
 web={m:page.evaluate('arg=>browserRanks(arg)',dict(rows=rows,features=feats,gallery=gallery,method=m)) for m in ('js_fx','js_size','frozen','q14_js')}
 browser.close()
save('extra.csv','width height p q dst_width dst_height raw_sha256',extra)
save('manifest.csv','sample crop multiplier rational original_float_hex src_raw_sha256 frozen width height frozen_raw_sha256',manifest)
save('pixels.csv','sample crop multiplier method pixels changed max_error flips_base flips_minus15 flips_plus15 raw_sha256',pixels)
for ix,r in enumerate(rows):
 target,key,gal,rel,off=r['target'],r['id'],int(r['gallery']),r['scale_factor'],int(r['threshold_delta'])
 d0=float(r['distance']);rank0=int(r['rank_of_658'])
 for method in methods:
  note=sum(pool[method,'page '+i,'1',0] for i in target.split('+'))
  d=distance(note,pool[method,key,rel,off]);rank=1+bisect.bisect_left(gallery[target][gal],d)
  if method in web:
   js_d,js_r=web[method][ix];check(js_r==rank and abs(d-js_d)<1e-12,(method,ix,d,js_d))
  book.append([target,key,gal,rel,off,method,d0,d,rank0,rank,rank-rank0])
  if method=='frozen':check(abs(d-d0)<1e-12 and rank==rank0,'legacy replay failure')
save('comparisons.csv','target sample gallery factor offset method original_distance distance original_rank rank delta',book)
for m in methods:
 subset=[r for r in book if r[5]==m]
 pix=[r for r in pixels if r[3]==m]
 base=[r for r in subset if r[:5]==['1+2+3','right',0,'1',0]][0]
 print(m,sum(r[5] for r in pix),sum(abs(r[6]-r[7])>1e-12 for r in subset),sum(r[-1]!=0 for r in subset),max(abs(r[-1]) for r in subset),base[7],base[9])
