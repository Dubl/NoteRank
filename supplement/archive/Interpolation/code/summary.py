import csv,sys
from pathlib import Path
from collections import Counter
out=Path(sys.argv[1])
def rows(f):return list(csv.DictReader(open(out/f)))
p=rows('pixels.csv');c=rows('comparisons.csv')
by=lambda m:[r for r in c if r['method']==m]
for m in ['py_fx','py_noipp','js_fx','js_size','frozen','q14_js']:
 a=[r for r in p if r['method']==m and not r['sample'].startswith('page ')]
 b=by(m)
 print(m, 'changed planes',sum(int(r['changed'])>0 for r in a),'pixels',sum(int(r['pixels']) for r in a),'max',max(int(r['max_error']) for r in a),'flips',sum(int(r[k]) for r in a for k in ['flips_base','flips_minus15','flips_plus15']))
 print('baseline',[(r['sample'],r['original_rank'],r['rank']) for r in b if (r['target'],r['gallery'],r['factor'],r['offset'])==('1+2+3','0','1','0') and r['delta']!='0'])
 print('max',max(b,key=lambda r:abs(int(r['delta']))))
 print('R0028',[(r['crop'],r['changed'],r['max_error'],r['flips_base']) for r in a if r['sample']=='right' and r['multiplier']=='1'])
print('noipp vs js_fx rank disagreements',sum(a['rank']!=b['rank'] for a,b in zip(by('py_noipp'),by('js_fx'))))
print('noipp vs js_fx distance disagreements',sum(abs(float(a['distance'])-float(b['distance']))>1e-12 for a,b in zip(by('py_noipp'),by('js_fx'))))
for path in sorted(out.glob('native-*.csv')):
 r=rows(path.name)
 for mode in ['fx','size']:
  for ipp in ['True','False']:
   print(path.name,mode,ipp,'matches browser',sum(int(x['matches_js_'+mode]) for x in r if x['IPP']==ipp and x['geometry']==mode),'matches archive',sum(int(x['matches_legacy']) for x in r if x['IPP']==ipp and x['geometry']==mode))
