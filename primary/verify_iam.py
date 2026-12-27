"""Optional benchmark replay against extracted IAM descriptors."""
from primary import *
import os,csv
from patches import details
from choose import data
os.chdir(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else ENGINE)
ref,q,ix,s,mid=details()
g=vector(data(ref),False)
np.testing.assert_allclose(np.sort(g@NOTE)[::-1],IAM,atol=1e-6,rtol=0)
for cond,n in [('standard',143),('short',134)]:
    x=vector(data([q[i] for i in s[150:]],cond),False)
    sims=x@g.T
    y=ix[s[150:]]
    genuine=sims[np.arange(len(y)),y]
    ranks=1+(sims>genuine[:,None]).sum(1)
    rows=[r for r in csv.DictReader(open(BASE/'evidence/paired.csv')) if r['condition']==cond and r['scorer']=='two_view_50']
    np.testing.assert_array_equal(ranks,[int(r['rank']) for r in rows])
    np.testing.assert_allclose(genuine,[float(r['genuine_cosine']) for r in rows],rtol=0,atol=1e-6)
    assert (ranks==1).sum()==n
    print(cond,n,'of 151. All ranks and genuine scores reproduced.')
