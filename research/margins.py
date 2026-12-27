"""Compute available winning gaps, optionally replay both searches from all scores."""
import argparse
import math
from pathlib import Path
from primary_audit import rows, check


def distance(score):
    return math.sqrt(1 - score)


def gap(first, second):
    return distance(second) - distance(first)


def searches(scores, truth):
    # Stable order breaks ties for labeling. A tie cannot clear a positive gap.
    others = sorted((v for j, v in enumerate(scores) if j != truth), reverse=True)
    first, second = sorted([scores[truth], *others[:2]], reverse=True)[:2]
    return gap(first, second), scores[truth] > others[0], gap(*others[:2])


def calculate(matrix=None):
    trials = [r for r in rows('paired') if r['condition'] == 'standard'
              and r['scorer'] == 'two_view_50']
    check(len(trials) == 151, 'Expected 151 trials')
    known = [(float(t['genuine_cosine']), float(t['nearest_other_cosine'])) for t in trials]
    complete = []
    if matrix:
        import numpy as np
        with np.load(matrix, allow_pickle=False) as data:
            scores, truth = data['scores'], data['truth']
        check(scores.shape == (151,657) and truth.shape == (151,), 'Matrix shape')
        check(truth.dtype.kind in 'iu' and len(set(truth)) == 151, 'Expected distinct indices')
        check(np.all((truth >= 0) & (truth < 657)), 'Truth out of range')
        check(np.all(np.isfinite(scores)) and np.max(abs(scores)) <= 1, 'Invalid score')
        for a, i, (genuine, other), row in zip(scores, truth, known, trials, strict=True):
            check(abs(a[i]-genuine)<1e-6 and abs(np.delete(a,i).max()-other)<1e-6,
                  'Matrix differs from archived scores')
            check(1+int((a>a[i]).sum()) == int(row['rank']), 'Rank differs')
            complete.append(searches(a, i))
    for r in rows('historical-ranks'):
        if r['model']!='primary' or int(r['rank_of_658'])!=1 or r['id']=='R0101 print':
            continue
        cutoff=gap(float(r['similarity']),float(r['highest_IAM']))
        correct=sum(gap(a,b)>=cutoff for a,b in known)
        print(f"{r['id']}: gap >= {cutoff:.9f}, qualifying correct winners {correct}")
        if complete:
            qualified=[ok for lead,ok,_ in complete if lead>=cutoff]
            print('  Present: correct / qualifying',sum(qualified),'/',len(qualified))
            print('  Absent: qualifying / all',sum(lead>=cutoff for _,_,lead in complete),'/',len(complete))
    if not complete:
        print('Missing runner-up scores. False winners and absent-writer counts require --matrix.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matrix',type=Path)
    calculate(parser.parse_args().matrix)
