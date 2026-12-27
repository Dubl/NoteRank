"""New exploratory checks on the saved matrices, no adjustment of learned parameters."""
from audit import *
def main():
    target=root/'results'
    curves=[];distributions=[]
    for model in ['primary','augmented']:
        pairs=read(target/(model+'.csv'))
        truth=read(target/'truth.csv')
        assert len(pairs)==len(truth)==151
        all_gaps=[];same=[];different=[]
        for row,mapping in zip(pairs,truth):
            q=row.pop('query_id')
            assert q==mapping['query_id']
            t=math.sqrt(1-float(row.pop(mapping['reference_id'])))
            other=sorted(math.sqrt(1-float(x)) for x in row.values())
            same.append(t);different.extend(other)
            top,nextbest=sorted([t,*other[:2]])[:2]
            all_gaps.append((nextbest-top,t==top,other[1]-other[0]))
        for i in range(301):
            h=i/1000
            n=sum(v>=h for v,c,a in all_gaps)
            k=sum(v>=h and c for v,c,a in all_gaps)
            b=sum(a>=h for v,c,a in all_gaps)
            curves.append([model,h,n,k,n-k,151-n,b,151-b])
        for c in read(root/'historical/historical-ranks.csv'):
            if c['model']!=model:continue
            d=math.sqrt(1-float(c['similarity']))
            distributions.append([model,c['id'],d,len(same),sum(x<=d for x in same),len(different),sum(x<=d for x in different)])
    write(target/'gap-sweep.csv','model threshold present_pass correct_pass wrong_pass withheld false_accept rejected_absent',curves)
    write(target/'distance-check.csv','model sample distance same_total same_at_or_below different_total different_at_or_below',distributions)
if __name__=='__main__': main()
