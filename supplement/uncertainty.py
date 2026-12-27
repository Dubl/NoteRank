"""Descriptive, two-sided Clopper-Pearson intervals, treating queries as independent."""
import csv
from pathlib import Path
from scipy.stats import binomtest
p=Path(__file__).resolve().parent/'results'
with open(p/'intervals.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['model','case','measure','count','denominator','proportion','lower95','upper95'])
 for r in csv.DictReader(open(p/'summary.csv')):
  for k,n in [('correct_pass','present_pass'),('false_accept','absent_n'),('present_pass','present_n')]:
   a,b=int(r[k]),int(r[n]);ci=binomtest(a,b).proportion_ci(method='exact')
   w.writerow([r['model'],r['case'],k,a,b,a/b,ci.low,ci.high])
