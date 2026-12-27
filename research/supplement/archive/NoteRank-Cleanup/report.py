import base64,csv
def img(name):
 return '<img alt="'+name+'" src="data:image/png;base64,'+base64.b64encode(open(name+'.png','rb').read()).decode()+'">'
def load(n):return list(csv.DictReader(open(n+'.csv')))
names=['R 0028 · Right hand','R 0060 · Left hand','R 0080 · Words','London exercise','R 0101 · Mixed','Pageant form*','Miss Kit 1','Miss Kit 2','Hi Bob card','R 0101 · Print only†']
r=load('ranks')
rows=''
for n,a in zip(names,r[:10]):
 v=[z for z in r if z['sample']==a['sample']]
 rows+='<tr><td>'+n+'</td>'+''.join('<td>'+x['rank_of_658']+'</td>' for x in v)+'<td>%.5f</td></tr>'%float(v[-1]['distance'])
html="""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>NoteRank | Paper and ruling</title>
<style>body{max-width:880px;margin:28px auto;padding:0 4% 40px;font:16px/1.55 system-ui;background:#f8f7f1;color:#173343}header{border-top:5px solid #12685d;padding:12px 0;font-weight:650;font-size:12px;letter-spacing:1px}h1,h2{font:normal 2.35rem/1.1 Georgia;margin:20px 0}h2{font-size:1.65rem}aside{background:#e1eee8;border-left:4px solid #12685d;padding:15px}table{width:100%;border-collapse:collapse;font-size:clamp(11px,1.8vw,15px);font-variant-numeric:tabular-nums}td,th{text-align:right;padding:8px 3px;border-bottom:1px solid #d2d7d3}td:first-child,th:first-child{text-align:left}td:last-child{font-weight:bold;color:#12685d}.main tr:nth-child(2),.main tr:nth-child(5){background:#e1eee8}img{display:block;width:100%;margin:8px 0}section{display:grid;grid-template-columns:1fr 1fr;gap:14px}small{display:block;margin:12px 0;color:#425865}article{break-inside:avoid}@media(max-width:600px){section{display:block}h1{font-size:2rem}td,th{padding:6px 2px}}</style>
<header>NOTERANK &nbsp; / &nbsp; PRIVATE RESEARCH &nbsp; • &nbsp; 24 DEC 2026</header>
<h1>How notebook lines affected the rankings</h1>
<aside>After background and line cleanup with height normalization, the London exercise ranked <b>3rd</b> and R 0028 ranked <b>22nd</b>. Both images show residual damage. The study cannot establish who wrote the note.</aside>
<h2>Which sample moved most?</h2>
<p>Each sample enters a separate comparison with 657 IAM forms against all three note pages. Each column uses its own processed gallery. Lower ranks and smaller distances indicate closer contour patterns.</p>
<table class=main><tr><th>Sample</th><th>Original</th><th>Height</th><th>Paper +<br>height</th><th>Clean +<br>height</th><th>Clean<br>distance</th></tr>"""+rows+"""</table>
<small>Paper corrects background shading. Clean adds line suppression. All three new methods detect ink automatically and aim for 22-pixel component height. Only the historical method uses manually chosen case thresholds. * Uncertain attribution. † Alternate crop of R 0101.</small>
<article><h2>Does cleanup improve identification?</h2>
<p>Number of 301 searches that ranked the correct writer first among 657. Height alone is the control for the new cleanup. The correct writer always appeared in the gallery.</p>
<table><tr><th>IAM query condition</th><th>Original</th><th>Height only</th><th>Clean + height</th></tr>
<tr><td>Standard</td><td>264</td><td>264</td><td>262 (87.0%)</td></tr>
<tr><td>Added ruling, shading and noise</td><td>37</td><td>5</td><td>228 (75.7%)</td></tr>
<tr><td>One-fifth resolution</td><td>—</td><td>177</td><td>179 (59.5%)</td></tr>
<tr><td>One-fifth resolution + artifacts</td><td>—</td><td>2</td><td>22 (7.3%)</td></tr></table>
<small>The low-resolution stress test was added after viewing the historical results. It simulates damage and does not estimate accuracy for any individual scan. The detector was revised after an IAM pilot, so the evaluation is internal.</small></article>
<article><h2>London · #185 to #3 after line suppression</h2>
<section><div>Background correction only"""+img('London-1')+"""</div><div>With line suppression"""+img('London-2')+"""</div></section>
<p>Dark coverage fell from 21.8% to 13.5%. The detector also changed the height estimate from 9 to 8 source pixels. Some letters are fragmented. With the cleaned gallery and the note left at background correction only, London still ranked third.</p></article>
<article><h2>R 0028 · #393 to #22 after line suppression</h2><section><div>Background correction only"""+img('paper_height-0')+img('paper_height-1')+"""</div><div>With line suppression"""+img('clean_height-0')+img('clean_height-1')+"""</div></section>
<p>Both versions used a 15-pixel input height estimate. Long horizontal runs fell from 5,521 to 539 pixels in the source masks. Some ruling remains. These runs can include genuine handwriting.</p></article>
<aside>Recommendation: keep this as a diagnostic comparison. Preserve the original results and flag scans with ruling, weak strokes or unstable segmentation for review.</aside>
<small>Historical reproductions attributed to Patsy Ramsey, via A Candy Rose and the National Enquirer. Attribution is unverified. IAM data from U.-V. Marti and H. Bunke (2002). See README.md in the research package for methods, provenance and limitations.</small></html>"""
open('NoteRank-Cleanup.html','w').write(html.replace('Recommendation: keep','Keep'))
