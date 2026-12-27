from compare import *
samples['left']=(crops('left',[(14,100,440,252),(14,469,437,545)]),1.67,135)
samples['Kit p1']=(crops('kit1',[(14,74,347,434)]),1.65,175)
samples['Kit p2']=(crops('kit',[(11,0,363,426)]),1.65,143)
samples['card']=(crops('card',[(8,10,243,280),(305,212,484,321)]),1.5,150)
with open('sensitivity.csv','w') as out:
 wr=csv.writer(out);wr.writerow(['target','reference','scale','threshold adjustment','gallery','distance','controls closer'])
 for pageset in [[1],[2,3],[1,2,3]]:
  q=sum(feat('page '+str(n)) for n in pageset)
  for name in ['right','left','word list','writing exercise','sample letter','pageant','Kit p1','Kit p2','card']:
   print(pageset,name,end=' ')
   for gal in [0,1,2]:
    ctr=dist(q[None],A[:,gal])[0]
    ranks=[]
    for scale in [1,.8,1.2]:
     for t in [0,-15,15]:
      f=feat(name,scale,t)
      val=dist(q[None],f[None])[0,0]
      n=int((ctr<val).sum());ranks.append(n)
      wr.writerow(['+'.join(map(str,pageset)),name,scale,t,gal,val,n])
    print((ranks[0],min(ranks),max(ranks)),end=' ')
   print()
names=list(samples)
mat=dist(np.stack([feat(k) for k in names]),np.stack([feat(k) for k in names]))
with open('pairwise.csv','w') as out:
 wr=csv.writer(out);wr.writerow(['sample']+names)
 for n,row in zip(names,mat):wr.writerow([n]+row.tolist())
for n,row in zip(names,mat):
 print(n,sorted((round(v.item(),3),a) for a,v in zip(names,row) if a!=n and not a.startswith('page '))[:4])
