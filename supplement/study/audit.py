"""Recompute table counts and margin decisions using only the supplied CSVs and Python."""
from csv import DictReader
from collections import defaultdict

def rows(name):
    with open(name+'.csv', newline='') as f:
        return list(DictReader(f))

ranks={}
for prefix in ('','extra-'):
    groups=defaultdict(list)
    for row in rows(prefix+'paired'):
        key=row['condition'],row['scorer']
        rank=int(row['rank'])
        assert (rank==1)==(float(row['genuine_cosine'])>=float(row['nearest_other_cosine']))
        groups[key].append(rank)
    for row in rows(prefix+'results'):
        key=row['condition'],row['scorer']
        r=groups[key]
        assert len(r)==int(row['pages'])
        assert r.count(1)==int(row['correct'])
        assert sum(v<=5 for v in r)==int(row['top_five'])
        assert abs(sum(1/v for v in r)/len(r)-float(row['mean_reciprocal_rank']))<1e-12
        if key in ranks: assert r==ranks[key]
        ranks[key]=r
    for row in rows(prefix+'effects'):
        c=row['condition']
        a=ranks[c,'original']
        b=ranks[c,'augmented' if prefix else 'two_view_50']
        assert sum(x==1 and y>1 for x,y in zip(b,a))==int(row['page_gains'])
        assert sum(x==1 and y>1 for x,y in zip(a,b))==int(row['page_losses'])
for c in ('standard','short','ruled','blur_jpeg','ruled_low','middle'):
    print(c,*[ranks[c,k].count(1) for k in ('original','two_view_50','augmented')])
trials=defaultdict(list)
for row in rows('absent-rows'):
    k=row['condition'],row['scorer']
    t,a,b=[float(row[f]) for f in ('genuine','best_other','second_other')]
    assert a>=b and (t>a)==(ranks[k][int(row['query_index'])]==1)
    trials[k].append((t,a,b))
for row in rows('calibration'):
    k=row['condition'],row['scorer']
    cutoff=float(row['exclusive_cutoff'])
    totals=[0,0,0,0]
    for t,a,b in trials[k]:
        top,second,_=sorted((t,a,b),reverse=True)
        present,absent=(top,a) if row['feature']=='score' else (top-second,a-b)
        totals[0]+=int(absent>cutoff)
        if present>cutoff: totals[1 if t>a else 2]+=1
        totals[3]+=int(present<=cutoff)
    assert totals==[int(row[f]) for f in ('absent_accepted','present_correct_accepted','present_incorrect_accepted','present_abstained')]
    assert sum(totals[1:])==151
print('CSV audit passed')
