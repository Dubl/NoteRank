import numpy as np,csv
from distort import ids,conditions
def save(name,fields,rows):
 with open(name+'.csv','w') as f:
  wr=csv.writer(f);wr.writerow(fields.split());wr.writerows(rows)
def inputs(a):
 b=a[...,:512].reshape(*a.shape[:-1],2,256)
 assert b.sum(-1).min()>0
 return np.concatenate([np.sqrt(b/b.sum(-1,keepdims=True)).reshape(a.shape[:-1]+(512,))/2,a[...,512:]],-1)
def design(x,mean,std,aux):
 return np.concatenate([x[...,:512]-mean[:512],np.clip((x[...,512:]-mean[512:])/std[512:],-3,3)*aux],-1)
def fit(x,alpha,aux):
 a=x[:,:6].reshape(-1,517)
 y=(x[:,0:1,:512]-x[:,:6,:512]).reshape(-1,512)
 mean=a.mean(0);std=a.std(0)+1e-9
 z=design(a,mean,std,aux)
 bias=y.mean(0);center=z.mean(0)
 z=z-center
 weights=np.linalg.solve(z.T@z+alpha*np.eye(517),z.T@(y-bias))
 return dict(mean=mean,std=std,center=center,bias=bias,weights=weights,alpha=alpha,aux=aux)
def apply(x,model,strength):
 if strength==0:return x[...,:512]
 z=design(x,model['mean'],model['std'],model['aux'])-model['center']
 change=z@model['weights']+model['bias']
 v=np.maximum(0,x[...,:512]+strength*change).reshape(x.shape[:-1]+(2,256))
 return (v/np.linalg.norm(v,axis=-1,keepdims=True)/2).reshape(x.shape[:-1]+(512,))
def ranks(g,x,correct):
 sim=x@g.T
 sc=np.take_along_axis(sim,correct[:,None,None],axis=2)
 return 1+(sim>sc).sum(2)
def load(part):
 ref,q,ix,split=ids()
 sel=np.array(split[:150] if part=='dev' else split[150:])
 G=dict(np.load('gallery.npz'));Q=dict(np.load(part+'.npz'))
 gallery=inputs(np.stack([G[k][0] for k in ref]))
 probes=inputs(np.stack([Q[q[i]] for i in sel]))
 if part=='dev':
  keep=np.ones(len(ref),bool);keep[ix[split[150:]]]=False
  return gallery[keep],probes,np.cumsum(keep)[ix[sel]]-1
 return gallery,probes,ix[sel]
if __name__=='__main__':
 g,x,ix=load('dev')
 base=ranks(g[:,:512],x[:,:6,:512],ix)
 floor=(base[:,0]==1).sum()-1
 print('uncorrected', (base==1).sum(0))
 out=[]
 for aux in [0,.035,.1]:
  for alpha in [.03,.3,3.]:
   pred=np.zeros((3,150,6),int)
   for fold in range(5):
    test=np.arange(len(x))%5==fold
    model=fit(x[~test],alpha,aux)
    for j,strength in enumerate([.5,.8,1.]):
     pred[j,test]=ranks(apply(g,model,strength),apply(x[test,:6],model,strength),ix[test])
   for j,strength in enumerate([.5,.8,1.]):
    counts=(pred[j]==1).sum(0)
    out.append([alpha,aux,strength,*counts,counts[1:].sum(),int(counts[0]>=floor)])
 out.append([0,0,0,*(base==1).sum(0),(base[:,1:]==1).sum(),1])
 save('selection','lambda auxiliary strength clean copy halftone bleed blur_jpeg contrast total_distorted passes_clean_guard',out)
 best=max([r for r in out if r[-1]],key=lambda r:(r[-2],r[3],-r[2]))
 print('selected',best)
 if best[2]==0:best=max(out[:-1],key=lambda r:(r[-2],r[3]));print('challenger only',best)
 np.savez_compressed('correction.npz',**fit(x,*best[:2]),strength=best[2])
