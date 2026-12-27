"""Exploratory writer-removal diagnostic, no training changes or deployable threshold."""
from robust import data,details,sims,score,save,np
from sklearn.metrics import roc_auc_score

def diagnostic():
    ref,q,ix,s,mid=details()
    ids=ix[s[150:]]
    keys=[q[i] for i in s[150:]]
    G=data(ref)
    main=dict(np.load('metric.npz'))
    follow=dict(np.load('robust.npz'))
    summary=[];raw=[]
    for mode in ('standard','short','ruled','blur_jpeg','ruled_low'):
        x=data(keys,mode)
        scores=sims(G,x,main)
        scores['augmented']=score(G,x,follow,float(follow['reg']),float(follow['patch']))
        for method in ('original','two_view_50','augmented'):
            z=scores[method]
            pos=z[np.arange(len(ids)),ids].copy()
            z[np.arange(len(ids)),ids]=-np.inf
            a,b=np.sort(z)[:,-1:-3:-1].T
            correct=pos>a
            assert not (pos==a).any()
            # For the present condition only a true winner can count as an accepted correct ID.
            for feature,genuine,absent in [('score',pos,a),('margin',pos-a,a-b)]:
                labels=np.repeat([1,0],len(ids))
                auc=roc_auc_score(labels,np.r_[genuine,absent])
                # Retrospective operating point, chosen in the same 151 absent trials.
                budget=int(np.floor(.05*len(ids)))
                cutoff=sorted(absent,reverse=True)[budget]
                accepts=(genuine>cutoff)&correct
                summary.append([mode,method,feature,len(ids),int(correct.sum()),auc,cutoff,int((absent>cutoff).sum()),int(accepts.sum())])
            for i,(t,x1,x2) in enumerate(zip(pos,a,b)):
                raw.append([mode,method,i,t,x1,x2])
    save('absent','condition scorer feature trials correct genuine_vs_absent_auc retrospective_exclusive_cutoff absent_accepted present_correct_accepted',summary)
    save('absent-rows','condition scorer query_index genuine best_other second_other',raw)
if __name__=='__main__':diagnostic()
