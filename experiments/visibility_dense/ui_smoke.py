"""Isolated synthetic navigation/export smoke; creates no real human annotation."""
from pathlib import Path
import uuid
root=Path('runs/visibility-dense-review'); nonce=uuid.uuid4().hex
probe='''<script>
localStorage.removeItem(key);let captured=null;URL.createObjectURL=blob=>{captured=blob;return 'blob:synthetic-test';};URL.revokeObjectURL=()=>{};HTMLAnchorElement.prototype.click=function(){};
const checks=[];checks.push(document.querySelectorAll('#cards .card').length===5);checks.push($('position').textContent.includes('1/132'));
checks.push(Object.values(labels.rows[0].zones).every(z=>z.visible===null));$('next').click();checks.push($('position').textContent.includes('2/132'));$('prev').click();
$('group-choice').value='window_3';$('group-choice').dispatchEvent(new Event('change'));checks.push($('position').textContent.includes('67/132'));checks.push($('frame-number').value==='67');
$('frame-number').value='132';$('jump-frame').click();checks.push($('position').textContent.includes('132/132'));checks.push($('group-choice').value==='window_4');
$('frame-number').value='133';$('jump-frame').click();checks.push($('error').textContent.includes('Valid frame'));checks.push($('position').textContent.includes('132/132'));
$('export').click();checks.push($('error').textContent.includes('Reviewer ID'));$('reviewer').value='automated-smoke-not-a-human-review';$('blind').checked=true;
for(const row of labels.rows)for(const z of Object.values(row.zones))z.note='Synthetic UI smoke only, not human review';$('export').click();
(async()=>{const value=JSON.parse(await captured.text());checks.push(value.manifest_sha256===manifestKey&&value.rows.length===132);
checks.push(value.reviewer.independently_adjudicated===false&&value.rows.every(r=>Object.values(r.zones).every(z=>z.visible===null)));
const state=checks.every(Boolean)?'passed':'failed';localStorage.removeItem(key);document.body.textContent='DENSE_UI_SMOKE '+state+' | '+checks.length+' checks';
fetch('/__dense_ui_smoke__?nonce=__NONCE__&state='+state+'&checks='+checks.length);})().catch(e=>{document.body.textContent='DENSE_UI_SMOKE failed: '+e.message;fetch('/__dense_ui_smoke__?nonce=__NONCE__&state=failed&checks=0');});
</script>'''
(root/'ui-smoke-nonce.txt').write_text(nonce)
(root/'review_smoke.html').write_text((root/'review.html').read_text(encoding='utf-8').replace('</html>',probe.replace('__NONCE__',nonce)+'</html>'),encoding='utf-8')
print('Synthetic dense UI smoke prepared; no actual annotation exported.')
