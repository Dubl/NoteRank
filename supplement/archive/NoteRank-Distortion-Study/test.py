from model import *
g,x,ix=load('test')
model=dict(np.load('correction.npz'))
p=apply(x,model,model['strength'])
a=apply(g,model,model['strength'])
before=ranks(g[:,:512],x[:,:,:512],ix)
after=ranks(a,p,ix)
same=np.linalg.norm(x[:,:,:512]-x[:,0:1,:512],axis=2)
fixed=np.linalg.norm(p-x[:,0:1,:512],axis=2)
rng=np.random.default_rng(3882);boot=rng.integers(0,len(ix),(10000,len(ix)))
rows=[];details=[]
for j,c in enumerate(conditions+['five_distortions']):
 sub=[j] if j<len(conditions) else list(range(1,6))
 u=before[:,sub]==1;v=after[:,sub]==1
 diff=v.mean(1)-u.mean(1)
 lo,hi=np.percentile(diff[boot].mean(1),[2.5,97.5])
 rows.append([c,u.size,u.sum(),v.sum(),(v&~u).sum(),(u&~v).sum(),diff.mean(),lo,hi,np.median(same[:,sub]),np.median(fixed[:,sub])])
 print(c,*rows[-1][1:6],*np.round(rows[-1][6:],5))
 if j<len(conditions):
  for i in range(len(ix)):details.append([i,c,before[i,j],after[i,j],same[i,j],fixed[i,j]])
save('evaluation','condition n baseline_correct corrected_correct gained lost difference bootstrap_lo bootstrap_hi median_error_before median_error_after',rows)
save('paired','query condition rank_before rank_after error_before error_after',details)
