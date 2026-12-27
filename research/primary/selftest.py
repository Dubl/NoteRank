from primary import *
import csv
def rows(name):
    with open(BASE/'evidence'/name,newline='') as f: return list(csv.DictReader(f))
def main():
    for line in (BASE/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1)
        assert hashlib.sha256((BASE/n).read_bytes()).hexdigest()==h,n
    assert np.all(np.diff(IAM)<=0) and abs(IAM[0]-.36857160658367877)<1e-9
    actual=score(images(BASE/'tests/lines'))
    expected=json.loads((BASE/'tests/expected.json').read_text())
    assert abs(actual['similarity']-expected['similarity'])<1e-6
    for k in ('method','rank','out_of'):assert actual[k]==expected[k]
    try:score([np.zeros((60,200),np.uint8)])
    except ValueError:pass
    else:raise RuntimeError('Blank input was accepted')
    case=[r for r in rows('historical-ranks.csv') if r['model']=='primary']
    assert len(case)==10
    for r in case:
        assert 1+sum(IAM>float(r['similarity']))==int(r['rank_of_658'])
    data=rows('paired.csv')
    for cond,base,new in [('standard',131,143),('short',104,134)]:
        for method,target in [('original',base),('two_view_50',new)]:
            subset=[r for r in data if r['scorer']==method and r['condition']==cond]
            assert len(subset)==151 and sum(r['rank']=='1' for r in subset)==target
    print('PASS: checksums, scoring fixture, blank rejection, historical ranks and IAM totals')
if __name__=='__main__':main()
