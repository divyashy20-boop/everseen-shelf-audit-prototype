"""Create an isolated browser export smoke page; never generate actual human review labels."""
from pathlib import Path
import uuid
root=Path('runs/visibility-review')
nonce=uuid.uuid4().hex
probe='''<script>
localStorage.removeItem(key);
let captured=null;URL.createObjectURL=blob=>{captured=blob;return 'blob:test';};URL.revokeObjectURL=()=>{};
HTMLAnchorElement.prototype.click=function(){};
const checks=[];checks.push(document.querySelectorAll('#cards .card').length===3);
checks.push(document.getElementById('position').textContent.includes('1/30'));
checks.push(Object.values(labels.rows[0].zones).every(z=>z.visible===null));
document.getElementById('next').click();checks.push(document.getElementById('position').textContent.includes('2/30'));
document.getElementById('prev').click();
document.getElementById('export').click();checks.push(document.getElementById('error').textContent.includes('Reviewer ID'));
document.getElementById('reviewer').value='automated-ui-smoke-not-a-human-review';document.getElementById('blind').checked=true;
for(const row of labels.rows)for(const z of Object.values(row.zones))z.note='Automated UI smoke only; not adjudicated';
document.getElementById('export').click();
(async()=>{const exported=JSON.parse(await captured.text());checks.push(exported.manifest_sha256===manifestKey);
checks.push(exported.rows.length===30);checks.push(exported.reviewer.kind==='human'&&exported.reviewer.independently_adjudicated===false);
checks.push(exported.rows.every(r=>Object.values(r.zones).every(z=>z.visible===null)));
document.documentElement.setAttribute('data-ui-smoke',checks.every(Boolean)?'passed':'failed');
document.documentElement.setAttribute('data-ui-smoke-count',String(checks.length));localStorage.removeItem(key);
const state=checks.every(Boolean)?'passed':'failed';document.body.textContent='UI_SMOKE '+state+' | '+checks.length+' checks';
fetch('/__ui_smoke_result__?nonce=__NONCE__&state='+state+'&checks='+checks.length);
})().catch(e=>{document.body.textContent='UI_SMOKE failed: '+e.message;fetch('/__ui_smoke_result__?nonce=__NONCE__&state=failed&checks=0');});</script>'''
(root/'ui-smoke-nonce.txt').write_text(nonce)
probe=probe.replace('__NONCE__',nonce)
(root/'review_smoke.html').write_text((root/'review.html').read_text(encoding='utf-8').replace('</html>',probe+'</html>'),encoding='utf-8')
