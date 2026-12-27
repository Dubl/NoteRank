from test import *
def read(f):return cv.imread(f+'.png',0)
def crops(f,boxes):
 img=read(f)
 return [img[y:Y,x:X] for x,y,X,Y in boxes]
pages=[crops('n-00'+str(i),[b]) for i,b in enumerate([(128,86,810,1054),(136,44,839,1036),(150,101,797,679)])]
samples={'right':(crops('p',[(29,135,445,307),(17,318,446,565)]),1.67,134),
'word list':(crops('ind',[(90,36,370,506)]),2,143),
'writing exercise':(crops('lon',[(18,75,372,255)]),2,134),
'sample letter':(crops('letter',[(12,12,436,192),(13,236,434,311),(16,353,431,398),(14,442,430,535)]),1.45,138),
'pageant':(crops('e',[(48,82,192,100),(92,51,170,69),(71,170,163,189),(74,240,121,259),(71,272,123,290),(148,298,317,318)]),2.4,159)}
for i,p in enumerate(pages):samples['page '+str(i+1)]=(p,1,127)
samples['note']=(sum(pages,[]),1,127)
def feat(name,scale=1,off=0):
 ims,s,t=samples[name]
 return sum(encode(im,s*scale,t+off) for im in ims)
with open('distances.csv','w') as out:
 wr=csv.writer(out);wr.writerow(['sample','relative scale','threshold offset','distance','closer controls','controls','counted contour pairs'])
 for k in samples:
  if k=='note':continue
  query=feat('note') if not k.startswith('page') else sum(feat('page '+str(i)) for i in [1,2,3] if k!='page '+str(i))
  controls=dist(query[None],A[:,0])[0]
  results=[]
  for scale in [1,.8,1.2]:
   for off in [0,-15,15]:
    f=feat(k,scale,off)
    d=dist(query[None],f[None])[0,0]
    rank=(controls<d).sum()
    wr.writerow([k,scale,off,d,rank,len(A),f.sum()])
    results.append((round(float(d),3),int(rank)))
  print(k,results[0],min(results),max(results))
