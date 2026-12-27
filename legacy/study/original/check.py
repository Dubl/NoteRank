from robustness import *
print('Nearest of three control versions per writer, baseline right sample')
for pageset in [[1],[2,3],[1,2,3]]:
 q=sum(feat('page '+str(n)) for n in pageset)[None]
 ds=np.stack([dist(q,A[:,i])[0] for i in range(3)]).min(0)
 print(pageset,(ds<dist(q,feat('right')[None])[0,0]).sum())
print('Independent pages of Kit letter against 657 controls, controls closer')
for a,b in [('Kit p1','Kit p2'),('Kit p2','Kit p1'),('sample letter','right'),('right','sample letter'),('right','word list'),('word list','right')]:
 q=feat(a)[None];print(a,b,int((dist(q,A[:,0])<dist(q,feat(b)[None])).sum()))
