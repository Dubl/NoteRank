"""Rebuild the pseudonymous cosine matrices from standard feature files or the compact checkpoint."""
from pathlib import Path
import os,sys,argparse,csv
from audit import write,read,require
root=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('--study',type=Path,default=root/'study')
p.add_argument('--output',type=Path,default=root/'results')
p.add_argument('--checkpoint',type=Path,help='Optional previously exported pooled.npz')
opts=p.parse_args()
folder=opts.output.resolve();folder.mkdir(parents=True,exist_ok=True)
file=opts.checkpoint.resolve() if opts.checkpoint else None
study=opts.study.resolve()
sys.path.insert(0,str(study));os.chdir(study)
from robust import np,score,sims,counts,vl,details
if file is None:
    ref,q,ix,split,_=details()
    perm=np.random.default_rng(271828).permutation(len(ref))
    keys=[ref[i] for i in perm]+[q[i] for i in split[150:]]
    require(len(keys)==len(set(keys))==808,'expected 808 distinct forms')
    truth=np.argsort(perm)[ix[split[150:]]]
    with np.load('standard.npz') as f: hist=np.stack([f[k] for k in keys])
    with np.load('local-standard.npz') as f: local=np.stack([f[k] for k in keys])
    np.savez_compressed(folder/'pooled.npz',hist=hist,local=local,truth=truth)
else:
    with np.load(file,allow_pickle=False) as f:hist,local,truth=[f[k] for k in ('hist','local','truth')]
require(hist.shape==(808,2,512) and local.shape==(808,6144),'shape')
def features(h,l):
    return [counts(h[:,0]),counts(h[:,1]),vl(l)]
G=features(hist[:657],local[:657]);X=features(hist[657:],local[657:])
main=dict(np.load('metric.npz'));alt=dict(np.load('robust.npz'))
matrices={'primary':sims(G,X,main)['two_view_50'],'augmented':score(G,X,alt,float(alt['reg']),float(alt['patch']))}
R=['R%03d'%(i+1) for i in range(657)]
Q=['Q%03d'%(i+1) for i in range(151)]
write(folder/'truth.csv','query_id reference_id',zip(Q,[R[i] for i in truth]))
best=[]
for model,M in matrices.items():
    require(M.shape==(151,657) and np.isfinite(M).all(),'invalid scores')
    write(folder/(model+'.csv'),'query_id '+' '.join(R),([q,*map(float,row)] for q,row in zip(Q,M)))
    for i,row in enumerate(M):
        order=np.argsort(-row,kind='stable')
        a,b=order[:2];u,v=[j for j in order if j!=truth[i]][:2]
        best.append([model,Q[i],R[truth[i]],int(1+(row>row[truth[i]]).sum()),R[a],R[b],R[u],R[v]])
write(folder/'leaders.csv','model query_id truth true_rank first second absent_first absent_second',best)
