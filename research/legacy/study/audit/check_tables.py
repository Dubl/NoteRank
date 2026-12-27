"""Check the added tables against the archived rows and validate the HTML appendix."""
from pathlib import Path
import csv,statistics,math
from html.parser import HTMLParser
root=Path(__file__).resolve().parents[1]
def load(f):
    with (root/f).open(newline='') as fh:return list(csv.DictReader(fh))
old=load('original/sensitivity.csv')
grid=load('results/grid-729.csv')
summary=load('results/summary-81.csv')
base=load('results/baseline.csv')
params={r['id']:r for r in load('inputs/crops.csv')}
assert [len(x) for x in (old,grid,summary,base)]==[729,729,81,9]
for a,b in zip(old,grid):
    assert (a['reference'],a['target'],a['gallery'],a['scale'],a['threshold adjustment'],a['distance'],a['controls closer'])==(b['id'],b['target'],b['gallery'],b['scale_factor'],b['threshold_delta'],b['distance'],b['closer'])
    assert int(b['rank_of_658'])==1+int(a['controls closer'])
    p=params[b['id']]
    assert math.isclose(float(p['base_scale'])*float(a['scale']),float(b['effective_scale']))
    assert int(p['base_threshold'])+int(a['threshold adjustment'])==int(b['effective_threshold'])
for s in summary:
    subset=[r for r in grid if all(r[k]==s[k] for k in ('id','target','gallery'))]
    assert len(subset)==9
    ranks=[int(r['rank_of_658']) for r in subset]
    assert [min(ranks),statistics.median(ranks),max(ranks)]==[int(s[k+'_rank']) for k in ('best','median','worst')]
    ref=next(r for r in subset if r['scale_factor']=='1' and r['threshold_delta']=='0')
    assert ref['distance']==s['baseline_distance'] and ref['rank_of_658']==s['baseline_rank_of_658']
assert base==sorted([s for s in summary if s['target']=='1+2+3' and s['gallery']=='0'],key=lambda r:int(r['closer']))
class Viewer(HTMLParser):
    def __init__(self):
        super().__init__()
        self.groups=[]
        self.inside=False
    def handle_starttag(self,tag,attrs):
        if tag=='details':self.groups.append(0);self.inside=True
        if self.inside and tag=='tr':self.groups[-1]+=1
    def handle_endtag(self,tag):
        if tag=='details':self.inside=False
v=Viewer()
v.feed((root/'NoteRank-Review.html').read_text(encoding='utf8'))
assert v.groups==[82]*9
print('Checked all 729 rows, 81 summaries and nine baseline rankings. HTML has nine 81-row sections.')
