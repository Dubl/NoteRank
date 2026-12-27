"""Post-hoc gallery sensitivity. No historical input or model changes."""
from pathlib import Path
import csv,os,sys
from multiprocessing import Pool
from collections import defaultdict
here=Path(__file__).resolve().parent
alg=Path(sys.argv[1]).resolve()
base=Path(sys.argv[2]).resolve()/'fixtures/inputs'
sys.path.insert(0,str(alg))
os.chdir(alg)
from compare import np,cv,vector,extract_inputs,prepare
from patches import details,loadforms
from engine import height,binary
def proxy(imgs):
    return height([binary(x) for x in prepare(imgs)[1]])
def process(rows):
    imgs=[cv.imdecode(np.frombuffer(b,np.uint8),0) for path,b in sorted(rows)]
    h=proxy(imgs)
    out=[]
    for target in (24,15,8):
        scale=target/h
        small=[cv.resize(x,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA if scale<1 else cv.INTER_CUBIC) for x in imgs]
        try:
            inp=extract_inputs(small)
            assert all(np.isfinite(x).all() for x in inp)
            out.append((proxy(small),inp))
        except (ValueError,AssertionError,cv.error) as e:
            print('unscorable',target,repr(e),flush=True)
            out.append((None,None))
    return h,out
def read(path):
    with open(path) as f: return list(csv.DictReader(f))
def save(name,fields,rows):
    with open(here/(name+'.csv'),'w',newline='') as f:
        w=csv.writer(f)
        w.writerow(fields.split())
        w.writerows(rows)
if __name__=='__main__':
    ref=details()[0]
    data=loadforms(ref)
    assert len(data)==len(ref)==657
    imgs=[cv.imread(str(base/'crops'/r['crop']),0) for r in read(base/'crops.csv') if r['id'].startswith('page ')]
    note=extract_inputs(imgs)
    results=[]
    with Pool(6) as pool:
        for i,ret in enumerate(pool.imap(process,(data[k] for k in ref),chunksize=2),1):
            results.append(ret)
            if i%100==0:print(i,flush=True)
    h=[x[0] for x in results]
    print('native min, p25, median, p75, max',np.percentile(h,[0,25,50,75,100]))
    rows=[];sc=[];by=[]
    for j,target in enumerate((24,15,8)):
        probes=[x[1][j][1] for x in results if x[1][j][1] is not None]
        after=[x[1][j][0] for x in results if x[1][j][1] is not None]
        print('target',target,'valid',len(probes),'achieved median',np.median(after),flush=True)
        batch=[np.vstack(z) for z in zip(*probes)]
        for method,aug in [('primary',False),('augmented',True)]:
            sims=(vector(batch,aug)@vector(note,aug).T).ravel()
            assert np.isfinite(sims).all()
            for i,s in enumerate(sorted(sims,reverse=True)):
                sc.append([method,target,i+1,s])
            for row in read(here/'historical-ranks.csv'):
                if row['model']!=method:continue
                x=float(row['similarity'])
                rank=1+int((sims>x).sum())
                r=[method,row['id'],target,len(sims),int(np.median(h)),float(np.median(after)),float(np.median(sims)),float(max(sims)),row['rank_of_658'],x,int((sims==x).sum()),rank]
                rows.append(r)
                if r[1] in ['right','writing exercise']:print(r,flush=True)
    save('resolution','model id target_height usable_IAM native_median achieved_median median_similarity max_similarity main_rank case_similarity ties sensitivity_rank',rows)
    save('resolution-scores','model target_height IAM_rank similarity',sc)
