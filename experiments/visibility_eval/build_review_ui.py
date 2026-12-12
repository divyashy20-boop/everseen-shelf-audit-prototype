"""Local, prediction-free reviewer; export human labels for independent adjudication."""
import argparse,json
from pathlib import Path

HTML='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PS1 Shelf Visibility Review</title>
<style>body{font:16px system-ui;background:#101821;color:#eef3f7;margin:0}main{max-width:1180px;margin:30px auto;padding:20px}h1{font-size:28px;margin:0 0 8px}.hint{color:#b8cad6;line-height:1.6}button,input,select,textarea{font:inherit;border-radius:8px;border:1px solid #415465;padding:10px;background:#1b2b38;color:#fff}button{cursor:pointer;background:#216f84}button:disabled{opacity:.4}img{width:100%;max-height:620px;object-fit:contain;background:#060c12;border-radius:12px}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:18px 0}.card{padding:16px;background:#1a2936;border-radius:12px}textarea{box-sizing:border-box;width:100%;margin-top:10px;height:90px}select{width:100%;margin:5px 0}.toolbar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:18px 0}#status{color:#89d6e5}label{display:block;margin:10px 0}input[type=text]{width:280px}@media(max-width:760px){.cards{grid-template-columns:1fr}}</style>
<main><h1>Shelf visibility review</h1><p class="hint">Sirf cyan rectangles ke andar visible shelf ko judge karein. Haath, person ya object shelf ko cover kare toh <b>Blocked</b>; confidently koi foreground obstruction na ho toh <b>Clear</b>; doubt ho toh <b>Unknown</b>. Yeh hidden inventory ya SKU accuracy ka label nahi hai. Neeche ki unmarked shelf in labels mein covered nahi hai. Is review mein AI predictions nahi dikhaye jaate.</p>
<div class="toolbar"><button id="prev">← Previous</button><span id="position"></span><button id="next">Next →</button><span id="status" aria-live="polite"></span></div><img id="frame" alt="Original source image with calibrated zone rectangles"><div id="cards" class="cards"></div>
<label>Reviewer name / ID <input id="reviewer" type="text" placeholder="Your reviewer ID"></label><label><input id="blind" type="checkbox"> Maine in frames ke model predictions dekhe bina labels review kiye.</label>
<p class="hint">Har frame ke har zone ko review karein aur short reason likhein. Draft isi browser mein save hota hai. Export ek local JSON file download karta hai; koi data external service ko nahi bheja jaata. Independent adjudication ka status export mein false rahega jab tak separate review process complete na ho.</p><button id="export">Export reviewed labels</button><p id="error" aria-live="polite"></p></main>
<script>const manifest=__MANIFEST__, template=__TEMPLATE__, manifestKey=template.manifest_sha256;
let labels=structuredClone(template), index=0;const key='ps1_visibility_'+manifestKey;
try{const draft=JSON.parse(localStorage.getItem(key));if(draft&&draft.manifest_sha256===manifestKey)labels=draft;}catch(e){}
const $=id=>document.getElementById(id);function save(){try{localStorage.setItem(key,JSON.stringify(labels));$('status').textContent='Draft saved locally';}catch(e){$('status').textContent='Browser storage unavailable; export to save';}}
function render(){const row=manifest.rows[index];$('frame').src=row.review_image;$('position').textContent=`Frame ${index+1}/${manifest.rows.length} · ${row.timestamp.toFixed(2)} seconds`;$('prev').disabled=index===0;$('next').disabled=index===manifest.rows.length-1;$('cards').replaceChildren();
for(const zone of manifest.calibration.zones){const value=labels.rows[index].zones[zone.id],card=document.createElement('div');card.className='card';const heading=document.createElement('h3');heading.textContent=zone.id;card.append(heading);
const choice=document.createElement('select');choice.setAttribute('aria-label',zone.id+' visibility');for(const [v,t] of [['unknown','Unknown / not reviewed'],['clear','Clear'],['blocked','Blocked']]){const o=document.createElement('option');o.value=v;o.textContent=t;choice.append(o);}choice.value=value.visible===true?'clear':value.visible===false?'blocked':'unknown';card.append(choice);
const occluder=document.createElement('select');occluder.setAttribute('aria-label',zone.id+' occluder');for(const v of ['none','hand','person','object','uncertain']){const o=document.createElement('option');o.value=v;o.textContent=v;occluder.append(o);}occluder.value=value.occluder;card.append(occluder);
const note=document.createElement('textarea');note.setAttribute('aria-label',zone.id+' review reason');note.placeholder='What do you see inside this rectangle?';note.value=value.note;card.append(note);
choice.onchange=()=>{value.visible=choice.value==='clear'?true:choice.value==='blocked'?false:null;value.occluder=value.visible===true?'none':value.visible===false?'hand':'uncertain';occluder.value=value.occluder;save();};occluder.onchange=()=>{value.occluder=occluder.value;save();};note.oninput=()=>{value.note=note.value;save();};$('cards').append(card);}}
$('prev').onclick=()=>{index--;render();};$('next').onclick=()=>{index++;render();};$('export').onclick=()=>{const id=$('reviewer').value.trim();if(!id||!$('blind').checked){$('error').textContent='Reviewer ID aur blinded-review confirmation required hain.';return;}
for(const row of labels.rows)for(const record of Object.values(row.zones)){if(!record.note.trim()){ $('error').textContent='Har zone ke liye reason likhein; uncertain ho toh Unknown aur reason rakhein.';return;}if(record.visible===true&&record.occluder!=='none'||record.visible===false&&!['hand','person','object'].includes(record.occluder)||record.visible===null&&record.occluder!=='uncertain'){$('error').textContent='Visibility aur occluder selection match nahi karte.';return;}}
labels.reviewer={id,kind:'human',blinded_to_predictions:true,independently_adjudicated:false};save();const blob=new Blob([JSON.stringify(labels,null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='labels_human.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);$('error').textContent='Export complete. Independent adjudication pending.';};render();</script></html>'''


NAV='''<script>
const nav=document.querySelector('.toolbar'), groupChoice=document.createElement('select'), frameNumber=document.createElement('input'), jump=document.createElement('button');
groupChoice.id='group-choice';groupChoice.setAttribute('aria-label','Review sequence');
for(const group of manifest.protocol.groups){const option=document.createElement('option');option.value=group.id;option.textContent=group.review_title||group.id;groupChoice.append(option);}
frameNumber.id='frame-number';frameNumber.type='number';frameNumber.min=1;frameNumber.max=manifest.rows.length;frameNumber.style.width='90px';frameNumber.setAttribute('aria-label','Go to review frame');
jump.id='jump-frame';jump.textContent='Go to frame';nav.append(groupChoice,frameNumber,jump);
const originalRender=render;render=function(){originalRender();groupChoice.value=manifest.rows[index].group;frameNumber.value=index+1;};
groupChoice.onchange=()=>{const nextIndex=manifest.rows.findIndex(row=>row.group===groupChoice.value);if(nextIndex>=0){index=nextIndex;render();}};
jump.onclick=()=>{const value=Number(frameNumber.value);if(!Number.isInteger(value)||value<1||value>manifest.rows.length){$('error').textContent='Valid frame number required.';return;}index=value-1;render();};render();
</script>'''


def main(review):
    manifest=json.loads((review/'manifest.json').read_text()); template=json.loads((review/'labels_template.json').read_text())
    # Unknown defaults; never prefill assistant labels or display model output.
    text=HTML.replace('__MANIFEST__',json.dumps(manifest).replace('<','\\u003c')).replace('__TEMPLATE__',json.dumps(template).replace('<','\\u003c'))
    text=text.replace('Neeche ki unmarked shelf in labels mein covered nahi hai.','Cyan rectangles se bahar ki shelf in labels mein covered nahi hai.')
    text=text.replace('</html>',NAV+'</html>')
    (review/'review.html').write_text(text,encoding='utf-8'); print(str((review/'review.html').resolve()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--review',type=Path,default=Path('runs/visibility-review')); main(p.parse_args().review)
