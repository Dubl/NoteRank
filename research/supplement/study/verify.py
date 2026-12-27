from compare import *
from choose import data
from patches import details,loadforms
import csv
ref,q,ix,s,mid=details()
ev=[q[i] for i in s[150:]]
i=s[150];g=ref[ix[i]]
raw=loadforms([q[i],g])
def direct(k):
 z=extract_inputs([cv.imdecode(np.frombuffer(v,np.uint8),0) for name,v in sorted(raw[k])])
 for a,b in zip(z,data([k])):assert np.allclose(a,b,atol=1e-6)
 return z
a,b=direct(q[i]),direct(g)
for aug,file,method in [(False,'paired.csv','two_view_50'),(True,'extra-paired.csv','augmented')]:
 r=next(r for r in csv.DictReader(open(file)) if r['condition']=='standard' and r['scorer']==method)
 v=vector(a,aug)@vector(b,aug).T
 print(v[0,0],r['genuine_cosine'])
 assert abs(v[0,0]-float(r['genuine_cosine']))<1e-6
print('direct inference passed')
