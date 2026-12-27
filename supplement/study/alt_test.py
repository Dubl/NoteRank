from robust import *
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
from collections import defaultdict
import re
def main():
 ref,q,ix,split,mid=details()
 w=ix[split[150:]]
 names=[q[i] for i in split[150:]]
 assert not set(w)&set(ix[split[:150]])
 assert len(set(names+ref+[k for k,i in mid]))==len(names)+len(ref)+len(mid)
 model=dict(np.load('metric.npz'));choice='augmented';alt=dict(np.load('robust.npz'))
 gallery=data(ref)
 rng=np.random.default_rng(126)
 result=[];scores=[];effects=[]
 for mode in ['standard','short','ruled','blur_jpeg','ruled_low','middle']:
  keys=names if mode!='middle' else [k for k,i in mid]
  y=w if mode!='middle' else np.array([i for k,i in mid])
  x=data(keys,mode if mode!='middle' else 'standard')
  sim=sims(gallery,x,model);sim[choice]=score(gallery,x,alt,float(alt['reg']),float(alt['patch']))
  baseline=ranks(sim['original'],y)
  for method in ['original','two_view_50',choice]:
   d=sim[method]
   r=ranks(d,y)
   pos=d[np.arange(len(y)),y];neg=d.copy();neg[np.arange(len(y)),y]=-np.inf
   err=neg.max(1)
   macro=np.mean([np.mean(r[y==v]==1) for v in np.unique(y)])
   result.append([mode,method,len(y),sum(r==1),macro,sum(r<=5),np.mean(1/r),roc_auc_score(np.repeat([1,0],len(y)),np.r_[pos,err])])
   for i in range(len(y)):scores.append([mode,method,i,int(np.where(w==y[i])[0][0]),r[i],pos[i],err[i]])
  r=ranks(sim[choice],y)
  gain=sum((r==1)&(baseline!=1));loss=sum((baseline==1)&(r!=1))
  v=(r==1).astype(float)-(baseline==1)
  means=np.array([np.mean(v[y==i]) for i in np.unique(y)])
  lo,hi=np.percentile(rng.choice(means,(10000,len(means))).mean(1),[2.5,97.5])
  p=binomtest(gain,gain+loss).pvalue if mode!='middle' and gain+loss else ''
  effects.append([mode,len(means),means.mean(),lo,hi,gain,loss,p])
  print(mode,[(s[1],s[3],round(s[4],3),s[5],round(s[-1],4)) for s in result[-3:]])
  print(effects[-1])
 save('extra-results','condition scorer pages correct writer_macro_rate top_five mean_reciprocal_rank true_vs_nearest_other_auc',result)
 save('extra-paired','condition scorer row query_index rank genuine_cosine nearest_other_cosine',scores)
 save('extra-effects','condition writers mean_gain lower upper page_gains page_losses exact_p',effects)
if __name__=='__main__':main()
