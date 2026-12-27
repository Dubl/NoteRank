"""Exploratory calibration from development folds. Reuses the already chosen models."""
from choose import fit,take
from robust import data,details,sims,score,train,save,np
from collections import defaultdict
import csv

def calibrate():
    ref,q,ix,s,_=details()
    valid=np.ones(len(ref),bool)
    valid[ix[s[150:]]]=False
    g=data(list(np.array(ref)[valid]))
    ids=valid.cumsum()[ix[s[:150]]]-1
    keys=[q[i] for i in s[:150]]
    X=[data(keys,c) for c in ['standard','short','dev-ruled','dev-blur_jpeg','dev-ruled_low']]
    follow=dict(np.load('robust.npz'))
    dev=defaultdict(list)
    for k in range(5):
        test=np.arange(len(ids))%5==k
        trainset=[take(p,~test) for p in X]
        main=fit(g,trainset[0],trainset[2],ids[~test])
        alt=train(g,trainset,ids[~test])
        x=take(X[0],test)
        scores=sims(g,x,main)
        scores['augmented']=score(g,x,alt,float(follow['reg']),float(follow['patch']))
        for method in ('original','two_view_50','augmented'):
            z=scores[method]
            z[np.arange(test.sum()),ids[test]]=-np.inf
            a,b=np.sort(z)[:,-1:-3:-1].T
            dev[method,'score'].extend(a)
            dev[method,'margin'].extend(a-b)
    inputs=defaultdict(list)
    with open('absent-rows.csv') as f:
        for r in csv.DictReader(f):
            inputs[r['condition'],r['scorer']].append([float(r[k]) for k in ('genuine','best_other','second_other')])
    rows=[]
    for (mode,method),arr in inputs.items():
        t,a,b=np.array(arr).T
        hit=t>a
        for feature,present,missing in [('score',np.maximum(t,a),a),('margin',np.where(hit,t-a,a-np.maximum(t,b)),a-b)]:
            vals=dev[method,feature]
            assert len(vals)==150
            threshold=sorted(vals,reverse=True)[int(.05*len(vals))]
            ok=present>threshold
            rows.append([mode,method,feature,threshold,sum(x>threshold for x in vals),len(t),sum(missing>threshold),sum(ok&hit),sum(ok&~hit),sum(~ok)])
    save('calibration','condition scorer feature exclusive_cutoff development_absent_accepted_of_150 evaluation_n absent_accepted present_correct_accepted present_incorrect_accepted present_abstained',rows)
if __name__=='__main__':calibrate()
