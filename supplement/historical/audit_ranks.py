"""Check rankings and build a two-model summary. Requires only Python's standard library."""
from pathlib import Path
from collections import defaultdict
import csv
here=Path(__file__).resolve().parent
def read(stem):
    with open(here/(stem+'.csv'),encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def rank(x,dist):
    return 1+sum(v>x for v in dist)
def group(stem,by):
    out=defaultdict(list)
    for r in read(stem):
        z=out[r['model'],r[by]]
        assert len(z)+1==int(r['IAM_rank'])
        z.append(float(r['similarity']))
    for v in out.values():assert v==sorted(v,reverse=True)
    return out
g=group('reference-scores','query')
assert len(g)==16 and all(len(v)==657 for v in g.values())
same=read('historical-ranks')
assert len(same)==20
scores={(r['model'],r['id']):float(r['similarity']) for r in same}
assert len(scores)==20
for r in same+read('page-checks')+read('note-check'):
    dist=g[r['model'],r['query']]
    x=float(r['similarity'])
    assert int(r['rank_of_658'])==rank(x,dist)
    assert abs((x-max(dist))-float(r.get('lead',r.get('similarity_minus_highest_IAM'))))<1e-12
    assert str(x-max(dist)>float(r['development_lead_cutoff']))==r.get('exemplar_clears_lead',r.get('page_clears_lead'))
parts=defaultdict(float)
for r in read('components'):
    parts[r['model'],r['id']]+=float(r['contribution'])
for k,x in scores.items():assert abs(parts[k]-x)<1e-12
sens=group('resolution-scores','target_height')
assert len(sens)==6
checks={}
for r in read('resolution'):
    model,k,target=r['model'],r['id'],r['target_height']
    v=sens[model,target]
    assert len(v)==int(r['usable_IAM'])
    assert rank(scores[model,k],v)==int(r['sensitivity_rank'])
    checks[model,k,target]=int(r['sensitivity_rank'])
print('Verified the main, partial-page, note-control and resampled-gallery ranks.')
with open(here/'NoteRank-Frozen-Ranks.csv','w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f)
    main=[r for r in same if r['model']=='primary']
    main.sort(key=lambda r:({'right':0,'writing exercise':1,'R0101 print':3}.get(r['id'],2),-float(r['similarity'])))
    models=['primary','augmented']
    fields=['rank_of_658','cosine','lead_over_best_IAM','passes_IAM_lead_rule','rank_with_all_nine_of_666']
    w.writerow(['sample','analysis']+[model+'_'+field for model in models for field in fields]+[model+'_if_IAM_target_'+t+'px_rank_of_'+str(len(sens[model,t])+1) for t in ('24','15','8') for model in models])
    for r in main:
        k=r['id']
        row=[r['label'],'sensitivity only' if k=='R0101 print' else 'main']
        for model in models:
            pool=g[model,'all']
            x=scores[model,k]
            extra=[v for (m,key),v in scores.items() if m==model and key!='R0101 print']
            lead=next(v['exemplar_clears_lead'] for v in same if v['id']==k and v['model']==model)
            row.extend([rank(x,pool),x,x-max(pool),lead,rank(x,pool+extra) if k!='R0101 print' else ''])
        row.extend([checks[model,k,t] for t in ('24','15','8') for model in models])
        w.writerow(row)
