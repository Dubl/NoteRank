"""Reproduce the query embedding and historical check from a local NR-Parity archive."""
from primary import *
import csv,cv2 as cv
from collections import defaultdict
def load(root):
    p=root/'fixtures/inputs'
    for ln in (BASE/'evidence/inputs.sha256').read_text().splitlines():
        digest,name=ln.split('  ')
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:raise RuntimeError(name)
    doc=defaultdict(list)
    for r in csv.DictReader(open(p/'crops.csv')):
        doc[r['id']].append(cv.imread(str(p/'crops'/r['crop']),0))
    doc['R0101 print']=[doc['sample letter'][0][66:],*doc['sample letter'][1:]]
    doc['note']=sum((doc['page '+str(i)] for i in (1,2,3)),[])
    return doc
if __name__=='__main__':
    doc=load(Path(sys.argv[1]))
    np.testing.assert_allclose(embed(doc['note']),NOTE,atol=1e-6,rtol=0)
    for row in csv.DictReader(open(BASE/'evidence/historical-ranks.csv')):
        if row['model']!='primary': continue
        r=score(doc[row['id']])
        print(row['id'],r)
        assert r['rank']==int(row['rank_of_658']) and abs(r['similarity']-float(row['similarity']))<1e-6
