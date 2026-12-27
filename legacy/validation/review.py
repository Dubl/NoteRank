import csv,itertools,statistics as st
def read(f):
 with open(f+'.csv') as stream:return list(csv.DictReader(stream))
def write(f,cols,rows):
 with open(f+'.csv','w') as stream:
  w=csv.writer(stream);w.writerow(cols.split());w.writerows(rows)
p={r['sample']:r for r in read('pairwise')}
labels={'writing exercise':'London','right':'R 0028 · right hand','left':'R 0060 · left hand','word list':'R 0080 · word list','sample letter':'R 0101 · original mixed crop','Kit p1':'Miss Kit · page 1','Kit p2':'Miss Kit · page 2','card':'Hi Bob card','pageant':'Pageant form · attribution uncertain'}
q={s['mode']:{r['query_index']:r for r in read('queries') if r['mode']==s['mode']} for s in read('summary')}
d=sorted(float(x['same_writer_distance']) for x in q['standard'].values())
assert len(d)==301
cut=d[285]
assert round(cut,7)==.189716
rows=[]
for a,b in itertools.combinations(labels,2):
 v=float(p[a][b]);assert abs(v-float(p[b][a]))<1e-12
 rows.append([labels[a],labels[b],v,sum(x>=v for x in d),int(v>cut)])
for g in [rows[:8],rows[8:],[r for r in rows[:8] if 'Pageant' not in r[1]],[r for r in rows[8:] if 'Pageant' not in r[1]]]:
 print(len(g),sum(r[4] for r in g),st.median(r[2] for r in g))
write('archive-pairs','sample_A sample_B distance iam_at_least_as_far_of_301 above_iam_p95',rows)
common=set.intersection(*(set(z) for z in q.values()))
out=[]
for s in read('summary'):
 m=s['mode'];z=q[m]
 hits=lambda a:sum(int(z[i]['true_writer_rank'])==1 for i in a)
 assert len(z)==int(s['N']) and hits(z)==int(s['top1'])
 out.append([m,hits(z),len(z),hits(common),len(common)])
write('same-cohort','mode correct eligible correct_common common_N',out)
print(out)
