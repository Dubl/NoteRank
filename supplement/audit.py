"""Exact distance-margin rule. Standard library only, no model or network needed."""
from pathlib import Path
import csv, math, argparse, hashlib, sys
root=Path(__file__).resolve().parent
def read(p):
    with open(p,newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))
def write(p,fields,rows):
    with open(p,'w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(fields.split());w.writerows(rows)
def gap(a,b): return math.sqrt(1-b)-math.sqrt(1-a)
def require(t,msg):
    if not t: raise ValueError(msg)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--dir',type=Path,default=root/'results')
    ap.add_argument('--rows-only',action='store_true',help='replay archived score triples without matrices')
    ap.add_argument('--write',action='store_true',help='emit reports to the selected directory')
    args=ap.parse_args();folder=args.dir;folder.mkdir(exist_ok=True,parents=True)
    historical=read(root/'historical/historical-ranks.csv')
    archived=read(root/'study/absent-rows.csv')
    out=[];totals=[];checks=[]
    for model,key in [('primary','two_view_50'),('augmented','augmented')]:
        original=[r for r in archived if r['condition']=='standard' and r['scorer']==key]
        require(len(original)==151,'row count')
        if not args.rows_only:
            matrix=read(folder/(model+'.csv'));truth=read(folder/'truth.csv')
            require(len(matrix)==len(truth)==151 and len({r['reference_id'] for r in truth})==151,'mapping')
            refs=['R%03d'%i for i in range(1,658)]
        trials=[];diff=0
        for i,r in enumerate(original):
            require(int(r['query_index'])==i,'index')
            q='Q%03d'%(i+1)
            t,a,b=[float(r[k]) for k in ('genuine','best_other','second_other')]
            require(t!=a and a>b,'unexpected tie')
            if not args.rows_only:
                row=matrix[i];k=truth[i]['reference_id']
                require(row['query_id']==truth[i]['query_id']==q and list(row)==['query_id']+refs,'headers')
                s={j:float(row[j]) for j in refs}
                require(all(-1<=v<=1 for v in s.values()),'invalid cosine')
                v=s.pop(k);u,w=sorted(s.values(),reverse=True)[:2]
                diff=max(diff,abs(t-v),abs(a-u),abs(b-w))
                require(diff<=1e-6,'diverged from archived scores')
                require((v>u)==(t>a),'winner disagrees')
                for c in [z for z in historical if z['rank_of_658']=='1' and z['model']==model and z['id'] in ['right','writing exercise']]:
                    h=gap(float(c['similarity']),float(c['highest_IAM']))
                    for x,y in [([t,a,b],[v,u,w]),([a,b],[u,w])]:
                        require((gap(*sorted(x,reverse=True)[:2])>=h)==(gap(*sorted(y,reverse=True)[:2])>=h),'margin mismatch')
            g=gap(*sorted([t,a,b],reverse=True)[:2]);miss=gap(a,b)
            trials.append((q,t,a,b,g,t>a,miss))
        print(model,'correct',sum(x[5] for x in trials),'of 151')
        if not args.rows_only: print('max absolute deviation from archived score triples',diff)
        for c in historical:
            if c['rank_of_658']!='1' or c['model']!=model or c['id'] not in ['right','writing exercise']:continue
            label='R0028' if c['id']=='right' else 'London'
            h=gap(float(c['similarity']),float(c['highest_IAM']))
            hits=[x for x in trials if x[4]>=h]
            n=len(hits);right=sum(x[5] for x in hits);false=sum(x[6]>=h for x in trials)
            for q,t,a,b,g,correct,miss in trials:
                out.append([model,label,q,t,a,b,h,g,int(g>=h),int(correct),miss,int(miss>=h)])
            print(label,'threshold',h,'correct/accepted',right,n,'absent accepted',false,'of 151')
            totals.append([model,label,h,151,n,right,n-right,151-n,151,false,151-false,false/151])
            if model=='primary' and label=='R0028':require((n,right,false)==(93,93,1),'primary result changed')
    for name,fields,rows in [
        ('trials','model case query_id genuine_cosine best_other_cosine second_other_cosine threshold present_gap present_pass winner_correct absent_gap absent_pass',out),
        ('summary','model case threshold present_n present_pass correct_pass wrong_pass withheld absent_n false_accept rejected_absent false_accept_fraction',totals)]:
        p=folder/(name+'.csv')
        if args.write:write(p,fields,rows)
        else:require([list(r.values()) for r in read(p)]==[[str(a) for a in row] for row in rows],name)
if __name__=='__main__':main()
