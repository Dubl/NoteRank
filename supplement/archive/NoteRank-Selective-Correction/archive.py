from selective import *
from sensors import sense,measure
from clean import cv
from collections import defaultdict
from sklearn.neighbors import NearestNeighbors
def archive():
 g,gs,_,_,_,_=dataset('test')
 _,_,_,dev,_,_=dataset('dev')
 idx=[0,1,2,3,4,5]+list(range(8,16))
 z=dev[:,idx].reshape(-1,dev.shape[-1]);std=z.std(0)+1e-8
 nn=NearestNeighbors(n_neighbors=1).fit(z/std)
 _,_,_,test,_,_=dataset('test')
 td=nn.kneighbors(test[:,idx[:6]+idx[6:10]].reshape(-1,z.shape[-1])/std)[0]
 print('diagnostic distance p95',np.quantile(td,.95))
 m=dict(np.load('selective-model.npz'));b=dict(np.load('correction.npz'))
 t=float(m['threshold']);a=float(m['strength'])
 pg=portable(m,gs)
 gn=gate(g,pg,m['maps'],t,a);gb=apply(g,b,1.)
 forms=defaultdict(list)
 for r in csv.DictReader(open('NR-Parity/fixtures/inputs/crops.csv')):
  forms[r['id']].append(cv.imread('NR-Parity/fixtures/inputs/crops/'+r['crop'],0))
 forms['R0101 print']=[forms['sample letter'][0][66:],*forms['sample letter'][1:]]
 raw={k:measure(v) for k,v in forms.items()}
 signals={k:np.r_[sense(v),raw[k][512:]] for k,v in forms.items()}
 for target,ps in [('all',[1,2,3]),('last_two',[2,3])]:
  keys=['page '+str(i) for i in ps]
  raw[target]=np.sum([raw[k] for k in keys],axis=0)
  raw[target][512:]=np.mean([raw[k][512:] for k in keys],axis=0)
  signals[target]=np.mean([signals[k] for k in keys],axis=0)
 X=inputs(np.stack(list(raw.values())));s=np.stack(list(signals.values()))
 p=portable(m,s)
 xn=gate(X,p,m['maps'],t,a);xb=apply(X,b,1.)
 names=list(raw)
 diag=[]
 for i,k in enumerate(names):
  d=nn.kneighbors(s[i:i+1]/std)[0][0,0]
  record=[k,*p[i],'+'.join(np.array(tags)[p[i]>=t]) or 'skip',d,(td<=d).mean()]
  print(k,np.round(p[i],3),record[-3],round(record[-1],4))
  diag.append(record)
 save('archive-flags','sample '+' '.join(tags)+' action nearest_training_distance reference_fraction_below',diag)
 parts=[]
 for usegal in [0,1]:
  for usenote in [0,1]:
   for usecandidate in [0,1]:
    doc=(xn if usenote else X[:,:512])[names.index("all")]
    d=np.linalg.norm((gn if usegal else g[:,:512])-doc,axis=1)
    for i,k in enumerate(names):
     if k.startswith('page ') or k in ('all','last_two'):continue
     e=np.linalg.norm((xn if usecandidate else X[:,:512])[i]-doc)
     parts.append([k,usegal,usenote,usecandidate,e,1+sum(d<e)])
 save('isolate','sample correct_gallery correct_note correct_sample distance rank_of_658',parts)
 rows=[];gals=[]
 for target in ['all','page 1','last_two']:
  j=names.index(target)
  for name,U,V in [('cleanup',g[:,:512],X[:,:512]),('blanket',gb,xb),('selective',gn,xn)]:
   d=np.linalg.norm(U-V[j],axis=1)
   if target=='all':gals.append(np.sort(d))
   for i,k in enumerate(names):
    if k.startswith('page ') or k in ('all','last_two'):continue
    distance=np.linalg.norm(V[i]-V[j])
    rows.append([target,name,k,distance,1+sum(d<distance)])
    if target=='all' and name=='selective':print(rows[-1])
 save('archive-scores','target method sample distance rank_of_658',rows)
 save('archive-gallery','cleanup blanket selective',zip(*gals))
if __name__=='__main__':archive()
