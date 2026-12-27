from sensitivity import *
print('Descriptor ablation')
for parts in [[0],[1],[0,1]]:
 for mode in ['joint','directions','turn']:
  def desc(x):
   a=x.reshape(-1,2,16,16)[:,parts]
   if mode=='directions':a=a.sum(-1)
   if mode=='turn':a=np.stack([sum(a[:,:,j,(j+i)%16] for j in range(16)) for i in range(16)],-1)
   return np.sqrt(a.reshape(len(x),len(parts),-1)/a.reshape(len(x),len(parts),-1).sum(-1,keepdims=True)).reshape(len(x),-1)
  gal=desc(A[:,0])
  top=(cdist(desc(B[:,0]),gal).argmin(1)==ix).sum()
  q=desc(feat('note')[None])
  ranks=[int((cdist(q,gal)<cdist(q,desc(feat(k)[None]))).sum()) for k in ['right','pageant','sample letter','left']]
  print(parts,mode,top,ranks)
