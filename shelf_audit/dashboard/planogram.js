'use strict';
let planCase, planIndex=2;
const productName = sku => pretty(String(sku||'Unknown').split(':').pop());
function planEvent(event){
 const cancelled=event.status==='CANCELLED';
 const label=cancelled?'Cancelled · rule changed':event.status==='RESOLVED'?'Resolved · shelf confirmed':'Open task';
 return `<div class="event-row"><time>${event.timestamp.toFixed(2)} s</time><div><span>${esc(taskNames[event.kind]||pretty(event.kind))}</span>${cancelled?'<small class="event-explanation">The placement rule changed. Shelf recovery was not confirmed.</small>':''}</div><span class="badge ${cancelled?'neutral':event.status==='OPEN'?'amber':''}">${esc(label)}</span></div>`;
}
function planScene(row){
 let svg='<svg viewBox="0 0 1000 400" role="img" aria-label="Controlled shelf product observations"><rect width="1000" height="400" fill="#e8eee3"/><rect x="30" y="20" width="940" height="350" rx="12" fill="#f9faf4" stroke="#a7b7a2" stroke-width="3"/><rect x="45" y="278" width="910" height="18" fill="#95a689"/>';
 const colors={cola:'#bd5146',juice:'#82a778',water:'#6d9dc2',offer:'#d4a344'};
 for(const d of row.observations){const [a,b,c,e]=d.bbox,x=50+a*900,y=25+b*330,w=(c-a)*900,h=(e-b)*330,color=colors[String(d.sku).split(':').pop()]||'#9da7a0';svg+=`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" fill="${color}"/><text x="${x+w/2}" y="${y+h+25}" text-anchor="middle" font-size="19" fill="#374f40">${esc(productName(d.sku))}</text>`;}
 if(Object.values(row.visibility).some(v=>v!==true))svg+='<rect x="30" y="20" width="940" height="350" rx="12" fill="#809384"/><text x="500" y="182" text-anchor="middle" font-size="30" fill="white">VIEW OBSCURED</text><text x="500" y="216" text-anchor="middle" font-size="20" fill="white">No new shelf counts confirmed</text>';
 return svg+'</svg>';
}
function renderPlanogram(){
 const row=planCase.snapshots[planIndex],zone=row.zones[0],rule=zone.current_rule,trusted=zone.trusted_state,held=zone.status==='held';
 $('plan-timeline').value=planIndex;$('plan-time').textContent=row.timestamp.toFixed(2)+' s';
 $('plan-scene').innerHTML=planScene(row);
 $('plan-status').textContent=held?'Audit held':'Audited';$('plan-status').className='badge '+(held?'amber':'');
 const policyChanged=trusted&&trusted.planogram_rule&&trusted.planogram_rule.rule_id!==rule.rule_id;
 const promotions=rule.active_promotions||[];
 $('plan-metrics').innerHTML=metric('Open tasks',row.tasks.length,'Controlled observations · confirmed issues')+metric('Promotion',promotions.length?'Active':'Inactive','At the selected observation time')+metric('Shelf observation',held?'On hold':'Current',trusted?'Last trusted: '+trusted.observed_at.toFixed(2)+' s':'No trusted observation yet')+metric('Policy vs shelf evidence',policyChanged?'Different rules':'Same rule',policyChanged?'Previous counts belong to the earlier rule':held?'Shelf evidence has not been refreshed':'Current rule and observation');
 $('plan-rule').innerHTML='<strong>Current placement rule</strong><p>'+esc((rule.sequence||[]).map(productName).join(' → ')||'No group-order constraint')+'</p><p>Permitted products: '+esc((rule.allowed||[]).map(productName).join(', '))+'</p><p>Minimum facings: '+esc(Object.entries(rule.expected||{}).map(([s,n])=>productName(s)+' × '+n).join(', ')||'None')+'</p>';
 $('plan-offer').replaceChildren();
 for(const p of planCase.config.zones[0].promotions||[]){const origin=Date.parse(planCase.config.time_origin_utc),start=(Date.parse(p.start)-origin)/1000,end=(Date.parse(p.end)-origin)/1000;const text=document.createElement('p');text.textContent='Offer window: '+start+' s ≤ time < '+end+' s. Recording clock: '+new Date(origin+row.timestamp*1000).toISOString();$('plan-offer').appendChild(text);}
 if(!(planCase.config.zones[0].promotions||[]).length)$('plan-offer').textContent='No timed offer in this example.';
 $('plan-trusted').innerHTML=trusted?'<strong>Last trusted shelf observation · '+trusted.observed_at.toFixed(2)+' s</strong><p>'+esc(Object.entries(trusted.known_counts).map(([s,n])=>productName(s)+': '+n).join(' · '))+'</p><p>Order: '+esc(trusted.order_evidence?pretty(trusted.order_evidence.status):'Not evaluated')+'</p>':'No trusted shelf observation yet.';
 $('plan-note').textContent=held?(policyChanged?'Placement permission changed while the audit was held. The old shelf counts remain visible; they do not confirm recovery.':'The audit is held. Previously open tasks and last trusted shelf evidence remain visible.'):'Counts and order come from the selected controlled observation. A resolved task requires confirmed shelf evidence.';
 $('plan-task-count').textContent=row.tasks.length;
 $('plan-tasks').innerHTML=row.tasks.length?row.tasks.map(t=>`<article class="task"><div class="task-top"><span class="badge amber">Open task</span><span class="priority">P ${t.priority}</span></div><h3>${esc(taskNames[t.kind]||pretty(t.kind))}</h3><p>${t.sku?esc(productName(t.sku))+' · ':''}Opened at ${t.timestamp.toFixed(2)} s</p>${t.kind==='PLANOGRAM_ORDER'?'<p>Observed order: '+esc((t.detail.observed_groups||[]).map(productName).join(' → '))+'</p>':''}</article>`).join(''):'<div class="empty '+(held?'held-empty':'')+'"><strong>No confirmed open task</strong><p>'+esc(held?'The audit is held. A policy cancellation does not confirm shelf recovery.':'This is a controlled example. Fresh temporal confirmation still applies.')+'</p></div>';
 $('plan-events').innerHTML=row.events.length?[...row.events].reverse().map(planEvent).join(''):'<div class="detail">No event emitted at this time. Later events appear only when you move forward.</div>';
 const zoneReasons=zone.held_reasons.map(pretty).join(', ');$('plan-held').textContent=held?'Hold reason: '+zoneReasons:'';$('plan-held').hidden=!held;
}
function setupPlanogram(){
 if(!data.planogram)return;
 $('plan-nav').hidden=false;planCase=data.planogram.scenarios[0];planIndex=Math.min(2,planCase.snapshots.length-1);
 $('plan-scenario').replaceChildren();for(const s of data.planogram.scenarios){const option=document.createElement('option');option.value=s.id;option.textContent=s.title;$('plan-scenario').appendChild(option);}
 function selectIndex(index){planIndex=Math.max(0,Math.min(planCase.snapshots.length-1,index));renderPlanogram();}
 $('plan-scenario').addEventListener('change',()=>{planCase=data.planogram.scenarios.find(s=>s.id===$('plan-scenario').value);$('plan-timeline').max=planCase.snapshots.length-1;selectIndex(0);});
 $('plan-timeline').max=planCase.snapshots.length-1;$('plan-timeline').addEventListener('input',()=>selectIndex(Number($('plan-timeline').value)));
 $('plan-prev').addEventListener('click',()=>selectIndex(planIndex-1));$('plan-next').addEventListener('click',()=>selectIndex(planIndex+1));
 renderPlanogram();
}
