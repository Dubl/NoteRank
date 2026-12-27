from run import *
from evaluate import norm,save
def low(arg):
 k,rows=arg
 raw=[];synthetic=[];totals=np.zeros(4,np.int64)
 for name,v in sorted(rows):
  a=cv.imdecode(np.frombuffer(v,np.uint8),0)
  b=cv.resize(a,None,fx=.2,fy=.2,interpolation=cv.INTER_AREA)
  raw.append(b)
  s,rule=stress(b,name)
  synthetic.append(s)
  ink=binary(b)
  marked=rule&(ink==0)&(s<180)
  bclean,ed=rules(background(s))
  totals+=np.array([ink.sum(),(ink&ed).sum(),marked.sum(),(marked&ed).sum()],np.int64)
 def both(x):
  bg,c,r=prepare(x)
  return [height_only(x),height_only(c)]
 return k,np.array([both(raw),both(synthetic)]),totals
if __name__=='__main__':
 ref,q,ix,split=ids()
 data=defaultdict(list)
 for f in sorted(glob.glob('train*.parquet')):
  for b in pq.ParquetFile(f).iter_batches(64):
   for row in b.to_pylist():
    if row['writer'] in q:data[row['writer']].append((row['image']['path'],row['image']['bytes']))
 with Pool(6) as pool:
  output=pool.map(low,[(k,data[k]) for k in q],chunksize=3)
 z=np.stack([v for k,v,m in output])
 totals=np.stack([m for k,v,m in output])
 print(totals.sum(0))
 save('low-edits','source_ink edited_ink rule_pixels edited_rule',totals)
 f=dict(np.load('clean.npz'));rows=[]
 for t in range(2):
  for j in range(2):
   G=norm([f[k][0,1+2*j] for k in ref])
   X=norm(z[:,t,j])
   D=np.stack([np.linalg.norm(G-v,axis=1) for v in X])
   rk=(D<D[np.arange(301),ix,None]).sum(1)+1
   print(t,j,sum(rk==1))
   for i,r in enumerate(rk):rows.append([i,t,j,r])
 save('low-results','index simulated_paper clean true_rank',rows)
