"""Build a self-contained offline reader for the study tables."""
import csv,json
from pathlib import Path

def read(name):
    with open(name+'.csv') as f: return list(csv.DictReader(f))

results=read('results')+read('extra-results')
conditions={'standard':'Full page','short':'First two lines','ruled':'Added lines and noise','blur_jpeg':'Blur and JPEG','ruled_low':'Severe copy defects'}
models={'original':'Original','two_view_50':'Primary','augmented':'Augmented'}
choices=''.join(f'<option value="{k}">{v}</option>' for k,v in conditions.items())
counts={(r['condition'],r['scorer']):int(r['correct']) for r in results}
table=''
for k,label in list(conditions.items())+[('middle','Extra pages¹')]:
    n=244 if k=='middle' else 151
    table+='<tr><th>'+label+'</th>'
    for model in models:
        v=counts[k,model]
        table+=f'<td><b>{v/n:.1%}</b><small>{v} / {n}</small></td>'
    table+='</tr>'
content="""<!doctype html><html lang="en"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NoteRank | Writer identification study</title><style>
*{box-sizing:border-box}body{background:#f6f5f0;color:#172e37;margin:0;font:16px/1.56 system-ui,sans-serif}main{max-width:850px;margin:auto;padding:32px 24px 65px}header{display:flex;justify-content:space-between;border-bottom:2px solid #173941;padding-bottom:14px;align-items:center}header b{font: bold 25px Georgia}header span,small,footer{font-size:13px;color:#485e65}h1,h2{font:normal 43px/1.14 Georgia,serif;letter-spacing:-.025em;margin:18px 0}h2{font-size:30px}p{max-width:74ch}section{border-top:1px solid #b1c1bf;margin-top:30px;padding-top:12px}strong,.tag{color:#07695c}.tag{letter-spacing:.13em;text-transform:uppercase;font-size:12px;font-weight:700;margin:28px 0 10px}.headline{font-size:19px}.panel{background:white;border:1px solid #d8dedc;border-radius:14px;padding:20px}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:10px 7px;text-align:right;border-bottom:1px solid #dbe1de}th:first-child{text-align:left}tbody th{font-weight:500}thead th{font-size:14px}td small{display:block}td:nth-child(3){background:#e5f1eb}footer{margin-top:30px}select{color:inherit;font:inherit;padding:7px;border:1px solid #a8bab7;border-radius:6px;background:#fff;max-width:100%}label{font-size:14px;display:flex;flex-direction:column;gap:4px;flex:1}nav,.chips{display:flex;gap:12px;flex-wrap:wrap}nav{margin-bottom:22px}.chips{justify-content:space-between;margin:15px 0}.chips b{font-size:22px;display:block}.bar{display:flex;height:16px;border-radius:6px;overflow:hidden;background:#dde3e4}.good{background:#12796c}.bad{background:#b45028}.wrong{color:#a44221}.muted{color:#566a70}details{padding:14px 0;border-top:1px solid #c8d0ce}summary{cursor:pointer;font-weight:650}#missing{margin-bottom:0} @media(max-width:600px){main{padding:18px 14px 48px}h1{font-size:34px}h2{font-size:26px}.panel{padding:13px}td,th{padding:8px 3px;font-size:14px}thead th,td small{font-size:11px}nav{flex-direction:column}.chips{font-size:13px;gap:6px}.chips b{font-size:20px}header span{font-size:11px}}@media print{body{background:white;font-size:12px}main{padding:0}section,table,.panel{break-inside:avoid}}
</style><main><header><b>NoteRank</b><span>24 December 2026 · Internal study</span></header>
<p class="tag">Writer identification / IAM</p>
<h1>What makes a handwriting match stronger?</h1>
<p class="headline">Combining local shapes with stroke contours cut full-page errors from <strong>20 to 8</strong> in 151 comparisons. The largest gain on clean handwriting came from just two lines.</p>
<p>For each query, the algorithm ranked one reference page from each of 657 writers. The writer was always in this first test. We held 151 writers out of model fitting. The earlier 87.7% figure used all 301 writers with multiple pages. For a fair comparison, the table uses the same queries for each method.</p>
<section><h2>How often did the right writer come first?</h2>
<table><thead><tr><th>Query</th><th>Original</th><th>Primary</th><th>Augmented</th></tr></thead><tbody>TABLE</tbody></table>
<p><small>¹ 244 additional pages by 79 of the same evaluation writers. The three damage tests alter only the query. They simulate scan defects. Real photocopies and phone captures remain untested.</small></p>
<p><b>Primary.</b> The original method counts turns along ink outlines. The new one adds grayscale patterns around bends and joins, then gives less weight to contour features that often change between a writer’s pages. The two kinds of evidence have equal weight. We fixed this choice before scoring the evaluation queries.</p>
<p><b>Augmented.</b> After seeing poor performance on damaged images, we taught both parts of the model which features change during simulated copying. The development results favored 75% local shapes and 25% contours. This follow-up is exploratory. It still missed 69 of the 151 most degraded queries.</p></section>
<section><p class="tag">Interactive check</p><h2>When should NoteRank withhold a match?</h2>
<p>A ranking always produces a winner. A second rule can withhold the result when the winner’s score is too low or its lead over second place is too small. Compare the rules below. Each cutoff was set on clean development pages and applied unchanged across all five conditions.</p>
<div class="panel"><nav>
<label>Query<select id="cond">CHOICES</select></label>
<label>Method<select id="model"><option value="augmented">Augmented</option><option value="two_view_50">Primary</option><option value="original">Original</option></select></label>
<label>Decision rule<select id="rule"><option value="margin">Lead over second</option><option value="score">Top score</option><option value="all">Always return first</option></select></label>
</nav><div aria-live="polite"><b>True writer present · 151 trials</b>
<div class="chips"><span style="color:#07695c"><b id="right"></b>Correct</span><span class="wrong"><b id="wrong"></b>Incorrect</span><span class="muted"><b id="skip"></b>Withheld</span></div>
<div class="bar"><div id="green" class="good"></div><div id="red" class="bad"></div></div>
<p id="missing"></p><p><small id="cut"></small></p></div>
<noscript>Enable JavaScript for the selector. With the augmented lead rule, 128 were correct, one incorrect and 22 withheld on full pages. Three false matches passed when the true writer was removed.</noscript></div>
<p>The clean full-page result suggests that <strong>the lead over second place is worth testing</strong>. With the augmented method it kept 128 correct matches versus 88 for the top score. Removing the true writer still produced three accepted false matches with the lead rule. These trials reused the same queries with 656 candidates remaining.</p></section>
<section><h2>What the results support</h2>
<p>This is evidence of better retrieval within the IAM benchmark. A historical note may differ in wording, copy quality, writing instrument and intent. No historical samples were scored or used for model selection here. A similarity rank does not establish authorship.</p>
<details><summary>How much changed on the same queries?</summary><p>The primary method fixed 15 errors and introduced 3 on full pages. The gain was 7.95 percentage points, with a paired 95% bootstrap interval of 2.65 to 13.25. On two lines it fixed 33 and introduced 3. The gain was 19.87 points, interval 12.58 to 27.15. Both use 10,000 resamples of evaluation writers with a fixed gallery. They exclude uncertainty from repeated experimentation.</p></details>
<details><summary>How were the models and cutoffs chosen?</summary><p>There were 150 development writers with multiple pages and 356 single-page distractors. Five folds of development queries compared 12 primary options, then nine augmented settings in the follow-up. The vocabulary and reference averages were shared within development. Evaluation writers were excluded from fitting. Earlier NoteRank studies have used this same dataset.</p><p>The exploratory rule used the eighth highest score or lead among 150 development trials after removing the correct reference. A result had to beat the cutoff, so seven false matches passed in development. The evaluation gallery was larger. Cutoffs can change with the gallery and capture conditions. No percentage here is a probability of authorship.</p></details>
<details><summary>What should happen before release?</summary><p>Keep the models fixed and collect new writers, including writers outside the gallery. Pair original pages with real copies and phone photos. Vary the wording, check the rate of false matches and document how often the system declines to choose. Verify data permissions and cross-platform preprocessing before using either model on the site.</p></details>
<footer>NoteRank · Reproduction code, trained parameters and query-level data are included in NoteRank-Algorithm-Study.zip. Higher similarity is closer. Earlier distance cutoffs do not carry over.</footer>
</main><script>
const rows=DATA;
const el=id=>document.getElementById(id);
function draw(){
 const rule=el('rule').value;
 const r=rows.find(r=>r.condition===el('cond').value && r.scorer===el('model').value && r.feature===(rule==='all'?'margin':rule));
 const ok=rule==='all'?r.always:+r.present_correct_accepted, bad=rule==='all'?151-ok:+r.present_incorrect_accepted, skip=151-ok-bad;
 el('right').textContent=ok;el('wrong').textContent=bad;el('skip').textContent=skip;
 el('green').style.width=100*ok/151+'%';el('red').style.width=100*bad/151+'%';
 const wrong=rule==='all'?151:+r.absent_accepted;
 el('missing').textContent='True writer removed · '+wrong+' of 151 false matches accepted ('+(100*wrong/151).toFixed(1)+'%).';
 el('cut').textContent=rule==='all'?'A winner is returned on every query.':(rule==='margin'?'Required lead':'Required similarity')+' above '+Number(r.exclusive_cutoff).toFixed(5)+' (rounded).';
}
document.querySelectorAll('select').forEach(s=>s.onchange=draw);draw();
</script></html>"""
data=read('calibration')
for r in data: r['always']=counts[r['condition'],r['scorer']]
Path('NoteRank-Algorithm-Study.html').write_text(content.replace('TABLE',table).replace('CHOICES',choices).replace('DATA',json.dumps(data)),encoding='utf8')
