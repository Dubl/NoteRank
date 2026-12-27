from selective import *
def compare(G,gs,X,s,Y,ix):
 m=dict(np.load('selective-model.npz'));b=dict(np.load('correction.npz'))
 t=float(m['threshold']);a=float(m['strength'])
 pg=portable(m,gs);p=portable(m,s)
 gb=apply(G,b,1.);xb=apply(X,b,1.)
 gn=gate(G,pg,m['maps'],t,a);xn=gate(X,p,m['maps'],t,a)
 raw=ranks(G[:,:512],X[:,:,:512],ix)
 always=ranks(gb,xb,ix)
 auto=ranks(gn,xn,ix)
 print('references flagged',sum(pg.max(1)>=t))
 rows=[];metrics=[];byclass=[];detail=[]
 rng=np.random.default_rng(127);boot=rng.integers(len(X),size=(10000,len(X)))
 names=conditions+['resize_only','one_random','two_random','three_random']
 for j,name in enumerate(names):
  for i in range(len(X)):
   detail.append([i,name,raw[i,j],always[i,j],auto[i,j],*Y[i,j],*p[i,j]])
 sets=[(n,[i]) for i,n in enumerate(names)]+[('fixed_five',list(range(1,6))),('variable_all',list(range(8,12))),('variable_damaged',[9,10,11])]
 for name,subset in sets:
  u,v,w=[z[:,subset]==1 for z in (raw,always,auto)]
  d=(p[:,subset]>=t);truth=Y[:,subset].astype(bool)
  row=[name,w.size,u.sum(),v.sum(),w.sum(),d.any(2).sum(),(d==truth).all(2).sum()]
  for ref in (u,v):
   delta=w.mean(1)-ref.mean(1)
   row.extend([(w&~ref).sum(),(~w&ref).sum(),*np.percentile(delta[boot].mean(1),[2.5,97.5])])
  rows.append(row)
  print(name,*row[1:7],np.round(row[-2:],3))
  for k,key in enumerate(tags):
   c=d[:,:,k];l=truth[:,:,k]
   byclass.append([name,key,l.sum(),c.sum(),(l&c).sum(),(c&~l).sum(),(l&~c).sum()])
 save('held-out','condition searches cleanup blanket selective any_gate exact_flags wins_vs_cleanup losses_vs_cleanup ci_low_vs_cleanup ci_high_vs_cleanup wins_vs_blanket losses_vs_blanket ci_low_vs_blanket ci_high_vs_blanket',rows)
 save('flags','condition detector true predicted TP FP FN',byclass)
 save('per-query','query condition cleanup_rank blanket_rank selective_rank '+' '.join('true_'+k for k in tags)+' '+' '.join('score_'+k for k in tags),detail)
if __name__=='__main__':compare(*dataset('test'))
