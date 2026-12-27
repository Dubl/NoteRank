"""Historical replay using the frozen NoteRank models. Run with one BLAS thread."""
from pathlib import Path
import sys, csv, os, hashlib, json
from collections import defaultdict
here=Path(__file__).resolve().parent
alg=Path(sys.argv[1]).resolve()
arc=Path(sys.argv[2]).resolve()
sys.path.insert(0,str(alg))
os.chdir(alg)
from compare import np, cv, extract_inputs, vector, encode, counts, vl, prepare, height_only, extract, pool
from choose import data
from patches import details
from engine import binary, height

def read(path):
    with open(path,newline='') as f: return list(csv.DictReader(f))
def save(name,fields,rows):
    with open(here / (name+'.csv'),'w',newline='') as f:
        w=csv.writer(f)
        w.writerow(fields.split())
        w.writerows(rows)
def check(folder,manifest):
    for line in manifest.read_text().splitlines():
        h,name=line.split('  ',1)
        with open(folder/name,'rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==h,name
check(alg,here/'model.sha256')
check(arc,here/'inputs.sha256')
check(alg,alg/'frozen.sha256')
ref,q,ix,split,mid=details()
assert len(ref)==len(set(ref))==657
gallery=data(ref)
regions=defaultdict(list)
base=arc/'fixtures/inputs'
labels={r['id']:r['exhibit'] for r in read(base/'sources.csv')}
for row in read(base/'crops.csv'):
    im=cv.imread(str(base/'crops'/row['crop']),0)
    assert im.shape==(int(row['height']),int(row['width']))
    regions[row['id']].append(im)
names=[k for k in regions if not k.startswith('page ')]
assert len(names)==9
names+=['R0101 print']
regions['R0101 print']=[regions['sample letter'][0][66:],*regions['sample letter'][1:]]
labels['R0101 print']='R 0101 · Print-only sensitivity'
targets={'all':'123','page 1':'1','page 2':'2','page 3':'3','pages 1+2':'12','pages 1+3':'13','pages 2+3':'23'}
for t,pages in targets.items():
    regions[t]=[regions['page '+p][0] for p in pages]
keys=names+list(targets)
inputs={k:extract_inputs(regions[k]) for k in keys}
diagnostics=[]
vocab=dict(np.load('vocab.npz'))
def raw(ims,key):
    a=sum(encode(im,1/3) for im in ims)
    cleaned=prepare(ims)[1]
    b=height_only(cleaned)
    desc=np.vstack(extract(ims))
    h=height([binary(im) for im in cleaned])
    diagnostics.append([key,len(ims),h,*[int(a[i:i+256].sum()) for i in (0,256)],int(b.sum()),len(desc)])
    return a,b,desc
raws={k:raw(regions[k],k) for k in keys}
tri=[raws['page '+p] for p in '123']
separate=[counts(sum(z[j] for z in tri)[None]) for j in (0,1)]
separate.append(vl(pool(np.vstack([z[2] for z in tri]),vocab)[None]))
inputs['pagewise']=separate
keys+=['pagewise']
save('quality','item regions height_proxy raw_four raw_nine cleaned_total local_patches',diagnostics)
C=[np.vstack([inputs[k][j] for k in keys]) for j in range(3)]
thresholds={(r['scorer'],r['feature']):float(r['exclusive_cutoff']) for r in read('calibration.csv') if r['condition']=='standard'}
rows=[];all_scores=[];within=[];parts=[];controls=[]
for model,method,aug in [('primary','two_view_50',False),('augmented','augmented',True)]:
    G=vector(gallery,aug)
    V=vector(C,aug)
    assert np.allclose(np.linalg.norm(G,axis=1),1,atol=1e-6)
    assert np.allclose(np.linalg.norm(V,axis=1),1,atol=1e-6)
    assert np.all(np.isfinite(V))
    cut=thresholds[method,'margin']
    for target in list(targets)+['pagewise']:
        note=V[keys.index(target)]
        ds=G@note
        top,second=np.sort(ds)[-1:-3:-1]
        assert np.isfinite(ds).all()
        for i,s in enumerate(sorted(ds,reverse=True)):
            all_scores.append([model,target,i+1,s])
        for name in names:
            v=V[keys.index(name)]
            x=float(v@note)
            rank=1+int(np.sum(ds>x))
            row=[target,model,labels[name],name,x,rank,top,x-top,cut,bool(x-top>cut)]
            rows.append(row)
            if target=='all':
                print(*row,flush=True)
                for label,start,end in [('contour',0,1024),('local',1024,len(note))]:
                    w=float(note[start:end]@note[start:end])
                    contribution=float(v[start:end]@note[start:end])
                    sub=G[:,start:end]@note[start:end]
                    parts.append([model,name,label,w,contribution/w,contribution,int(1+(sub>contribution).sum())])
        if target in ['pages 1+2','pages 1+3','pages 2+3']:
            third='page '+next(p for p in '123' if p not in target)
            score=float(V[keys.index(third)]@note)
            controls.append([model,target,third,score,1+sum(ds>score),score-top,cut,score-top>cut])
        if target=='all':
            for i,k in enumerate(names[:-1]):
                for l in names[i+1:-1]:
                    within.append([model,k,l,float(V[keys.index(k)]@V[keys.index(l)])])
fields='query model label id similarity rank_of_658 highest_IAM similarity_minus_highest_IAM development_lead_cutoff exemplar_clears_lead'
save('historical-ranks',fields,[r for r in rows if r[0]=='all'])
save('page-checks',fields,[r for r in rows if r[0]!='all'])
save('reference-scores','model query IAM_rank similarity',all_scores)
save('components','model id branch weight cosine contribution branch_rank_of_658',parts)
save('between-samples','model first second cosine',within)
save('note-check','model query third_page similarity rank_of_658 lead development_lead_cutoff page_clears_lead',controls)
