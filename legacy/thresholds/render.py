import csv,json
data=list(csv.DictReader(open('thresholds.csv')))
open('NoteRank-Thresholds.html','w').write('''<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>NoteRank | Distance thresholds</title>
<style>body{max-width:720px;margin:4vh auto;padding:0 5%;font:16px/1.5 system-ui;color:#183743;background:#f9f8f4}header{border-top:5px solid #086958;padding-top:12px;font-weight:bold;letter-spacing:2px;font-size:12px}h1,h2{font:normal 2rem Georgia}h2{font-size:1.4rem}form{display:flex;flex-wrap:wrap;gap:14px}label{flex:auto;font-size:14px}select{display:block;width:100%;font:inherit;padding:10px;background:white;color:inherit;border:1px solid #abbeba;border-radius:5px}section{background:white;padding:1px 18px 14px;margin:17px 0;border-left:4px solid #086958}section+section{border-color:#ba6427}strong{font-size:1.5rem}progress{width:100%;accent-color:#086958}section+section progress{accent-color:#ba6427}small{color:#405864}</style>
<header>NOTERANK / IAM DEVELOPMENT STUDY</header><h1>When should NoteRank withhold a match?</h1>
<p>Accept the leading writer only when the distance is below the cutoff and the lead over second place is at least the minimum gap.</p>
<form><label>Query<select id=m><option value=standard>Full form</option><option value=first1>First line</option><option value=first2>First 2 lines</option><option value=first4>First 4 lines</option><option value=lowres>Lower resolution</option><option value=thick>Thicker strokes</option></select></label><label>Distance below<select id=d></select></label><label>Minimum gap<select id=g></select></label></form>
<div aria-live=polite id=out></div>
<small>These settings were explored on the same data. Zero observed errors cannot guarantee future accuracy. This experiment ranks a gallery of writers. It does not estimate who wrote a particular document.</small>
<script>const data='''+json.dumps(data)+''';
const el=id=>document.getElementById(id),percent=(a,b)=>b?(100*a/b).toFixed(1)+'%':'No accepted searches';
for(const [id,key,val] of [['d','distance_strictly_below',.125],['g','minimum_gap',.03]]){
for(const x of new Set(data.map(r=>r[key])))el(id).add(new Option(x==1?'Unrestricted':Number(x).toFixed(3),x));el(id).value=val;}
function show(){const r=data.find(x=>x.mode===el('m').value&&x.distance_strictly_below===el('d').value&&x.minimum_gap===el('g').value);
const n=+r.queries,a=+r.accepted,f=+r.absent_false_accepts;
el('out').innerHTML=`<section><h2>Writer present · 657 candidates</h2><strong>${r.correct} of ${a} accepted correctly</strong><br>${percent(r.correct,a)} · ${r.incorrect} wrong · ${r.withheld} withheld<p>Coverage · ${a}/${n} (${percent(a,n)})</p><progress value="${a}" max="${n}"></progress></section><section><h2>Writer removed · 656 candidates</h2><strong>${f} of ${n} falsely accepted</strong><p>False acceptance rate · ${percent(f,n)}</p><progress value="${f}" max="${n}"></progress></section>`;}
document.querySelector('form').onchange=show;show()</script></html>''')
