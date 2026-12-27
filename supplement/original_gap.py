# Transcription of the earlier interactive Python calculation. Reads the unmodified
# archived CSV directly instead of opening the archive via zipfile.
import csv,math
from pathlib import Path
D=lambda s: math.sqrt(1-s)
l=D(0.4056156997827508); i=D(0.36857160658367877); h=i-l
print(l,i,h)
for gap in (h,0.11590788277373232):
 L=[]
 for r in csv.DictReader(open(Path(__file__).resolve().parent/'study/absent-rows.csv')):
  if r['condition']!='standard' or r['scorer']!='two_view_50':continue
  t,u,v=[D(float(r[k])) for k in ['genuine','best_other','second_other']]
  x,y,_=sorted([t,u,v])
  L.append((y-x>=gap,x==t,v-u>=gap))
 a=sum(p for p,c,q in L); b=sum(p and c for p,c,q in L); d=sum(q for p,c,q in L)
 print(len(L),a,b,d,a/151,b/a,d/151,b/(a+d),a/d)
