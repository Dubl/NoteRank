import sys, os
from pathlib import Path
alg=Path(sys.argv[1]).resolve()
arc=Path(sys.argv[2]).resolve()
sys.path.insert(0,str(alg))
os.chdir(alg)
from compare import vector,extract_inputs,cv,np
from patches import details,loadforms
from pathlib import Path
from multiprocessing import Pool
import csv
from collections import defaultdict
def one(rows):
    return extract_inputs([cv.imdecode(np.frombuffer(image,np.uint8),0) for path,image in sorted(rows)])

if __name__=='__main__':
    ref=details()[0]
    assert len(ref)==657 and len(set(ref))==657
    P=arc/'fixtures/inputs'
    regions=defaultdict(list)
    for r in csv.DictReader(open(P/'crops.csv')):
        regions[r['id']].append(cv.imread(str(P/'crops'/r['crop']),0))
    test=[extract_inputs(r) for r in [regions['page 1']+regions['page 2']+regions['page 3'],regions['right'],regions['writing exercise']]]
    with Pool(4) as p:
        raw=loadforms(ref)
        print('loaded',len(raw),sum(map(len,raw.values())),flush=True)
        for i,f in enumerate(p.imap(one,(raw[k] for k in ref),chunksize=2),1):
            test.append(f)
            if not i%100:print(i,flush=True)
    data=[np.vstack(x) for x in zip(*test)]
    for aug in (False,True):
        out=vector(data,aug)
        assert np.isfinite(out).all() and np.allclose(np.linalg.norm(out,axis=1),1)
        scores=out @ out[0]
        iam=scores[3:]
        print('Augmented' if aug else 'Primary', 'top IAM', sorted(iam,reverse=True)[:2])
        for k,n in enumerate(['right','London'],1):
            s=scores[k];above=sum(iam>s)
            print(n,repr(float(s)),'rank',above+1,'ahead',above,'ties',sum(iam==s),'lead',s-max(iam),'min distance',np.min(np.abs(iam-s)),flush=True)
