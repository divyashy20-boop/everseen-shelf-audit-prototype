"""Correct task accounting over saved fresh neural outputs; no threshold tuning.

The v2 perception run invalidated every unscheduled idle frame by mistake.
Preserve that run, invalidate its lifecycle verdict, then apply the production
worker's epoch-change and stale-completion invalidation rules. First replay
the unchanged historical source as a golden control against its saved events.
"""
import copy
import json
from pathlib import Path
from experiments.end_to_end.photo_video import ROOT,read,save,file_sha
from experiments.judge_fixes.validate import write_html
from shelf_audit.audit_session import DurableAuditSession

RAW=ROOT/'runs/judge-fixes-v2';OUT=ROOT/'runs/judge-fixes-v3'
OLD=ROOT/'runs/physical-lifecycle-public-full-v6'

def replay(folder,config,pins,frames,rows,by_seq):
    session=DurableAuditSession(folder/'audit.sqlite',config,pins)
    epoch=None;audits=[]
    try:
        for capture in frames:
            seq,t=capture['sequence'],capture['timestamp']
            if epoch is not None and capture['epoch']!=epoch:session.invalidate(t)
            epoch=capture['epoch']
            if seq not in rows:continue
            original=by_seq[seq]['completion']
            if original['audit_eligible']:
                predictions=rows[seq]
                result=session.process(str(seq),t,predictions,{'left_slot':True},pins)
                audits.append({'sequence':seq,**result})
            else:session.invalidate(t)
        events=session.pending_events();save(folder/'receipts.json',audits);save(folder/'events.json',events)
        return events
    finally:session.close()

def main():
    if OUT.exists():raise ValueError('Preserve accounting evidence')
    OUT.mkdir();frames=[json.loads(x) for x in (OLD/'worker/frames.jsonl').read_text().splitlines()]
    old=[json.loads(x) for x in (OLD/'worker/hypotheses.jsonl').read_text().splitlines()]
    by_seq={r['completion']['sequence']:r for r in old if r.get('model_ran')}
    config=read(OLD/'config.json');pins=config['catalog_binding']['runtime_pins']
    summary=read(RAW/'summary.json')
    save(OUT/'protocol.json',{'perception_run':str(RAW),'perception_protocol_sha256':file_sha(RAW/'protocol.json'),
        'perception_source_at_execution_sha256':file_sha(RAW/'source-at-execution.py'),
        'accounting_source_sha256':file_sha(__file__),'rule':'Only epoch changes and noneligible model completions invalidate; skipped quiet frames are not negative evidence.',
        'scope':__doc__})
    golden=OUT/'golden-original';golden.mkdir()
    golden_events=replay(golden,config,pins,frames,{s:r['hypotheses']['predictions'] for s,r in by_seq.items()},by_seq)
    signature=lambda es:[(e['kind'],e['status'],e['timestamp']) for e in es]
    assert signature(golden_events)==signature(read(OLD/'events.json')),'Golden replay must reproduce original lifecycle before interpreting lighting cases'
    cases=[]
    for folder in sorted(RAW.glob('lighting-*')):
        case=read(folder/'result.json');dst=OUT/folder.name;dst.mkdir()
        c=copy.deepcopy(config);c['timeline_id']+=':'+folder.name
        trace=read(folder/'trace.json')
        events=replay(dst,c,pins,frames,{r['sequence']:r['fresh_predictions'] for r in trace},by_seq)
        opens=[e for e in events if e['kind']=='SHELF_STOCKOUT' and e['status']=='OPEN']
        closes=[e for e in events if e['kind']=='SHELF_STOCKOUT' and e['status']=='RESOLVED']
        case.update(stockout_opened=bool(opens),recovery_closed=bool(closes),
                    open_delay_seconds=round(opens[0]['timestamp']-5.5,6) if opens else None,
                    close_delay_seconds=round(closes[-1]['timestamp']-57.8,6) if closes else None,
                    false_stockout_openings=sum(not (5.5 <= e['timestamp']<23) for e in opens),events=events)
        cases.append(case);save(dst/'result.json',case)
    summary.update(stockout_opened_cases=sum(r['stockout_opened'] for r in cases),
                   recovery_closed_cases=sum(r['recovery_closed'] for r in cases),
                   false_stockout_openings=sum(r['false_stockout_openings'] for r in cases),
                   golden_control_reproduces_original=True,perception_run=str(RAW),
                   open_delays_seconds=[r['open_delay_seconds'] for r in cases if r['open_delay_seconds'] is not None],
                   close_delays_seconds=[r['close_delay_seconds'] for r in cases if r['close_delay_seconds'] is not None])
    save(OUT/'cycles.json',cases)
    # Exact decomposition: successful zero window starts after interactions and
    # camera/motion settling. Do not assign the full wait to one guessed cause.
    epoch_changes=[{'sequence':r['sequence'],'timestamp':r['timestamp'],'reason':r['reason']} for i,r in enumerate(frames)
                   if i and 5.5<=r['timestamp']<=16.724889 and r['epoch']!=frames[i-1]['epoch']]
    delay={'first_clear_absence':5.5,'valid_window_start':16.724889,'open':22.726911,
           'before_successful_window_seconds':11.224889,'successful_confirmation_seconds':6.002022,
           'total_delay_seconds':17.226911,'epoch_changes_before_successful_window':epoch_changes,
           'explanation':'Earlier absence checks at 7.522/11.823 seconds did not share an uninterrupted confirmation epoch. Hand/interaction segments at 8.4–9.8 and 12.8–14.7 seconds plus motion settling precede the successful 16.725–22.727 window. 11.225 seconds is the whole wait before that window, not a measured GPU delay.'}
    save(OUT/'delay-accounting.json',delay);summary['delay_accounting']=delay
    # Scenario costs, not vendor quotes. Capacity is not asserted from TOPS.
    costs={'cameras_count':12,'camera_unit_budget':3500,'camera_total':42000,'edge_gpu_budget':75000,
           'poe_ups_storage_install_budget':33000,'capex':150000,'software_monthly':5000,
           'power_watts':120,'hours_per_month':730,'electricity_rupees_kwh':10,
           'support_monthly':1000,'connectivity_storage_monthly':500,'amortization_months':36,
           'gross_margin_fraction':.2,'attributable_recovered_sales_scenario_monthly':100000,
           'scope':'Unquoted pre-tax budgeting assumptions; 12-stream GPU capacity, installation and actual power require a pilot.'}
    costs['power_monthly']=costs['power_watts']/1000*costs['hours_per_month']*costs['electricity_rupees_kwh']
    costs['recurring_monthly']=sum(costs[k] for k in ('software_monthly','power_monthly','support_monthly','connectivity_storage_monthly'))
    costs['amortized_total_monthly']=costs['recurring_monthly']+costs['capex']/36
    costs['break_even_recovered_sales_monthly']=costs['amortized_total_monthly']/.2
    net=costs['attributable_recovered_sales_scenario_monthly']*.2-costs['recurring_monthly']
    costs['simple_cash_payback_months']=costs['capex']/net if net>0 else None
    costs['reuse_existing_12_cameras_capex']=costs['capex']-costs['camera_total']
    market={'dated_store_count_31_March_2026':3386,'software_monthly_hypothesis':5000,
            'full_two_chain_software_ceiling_annual_rupees':3386*5000*12,
            'ten_percent_share_scenario_annual_rupees':3386*.1*5000*12,
            'hundred_store_scenario_annual_rupees':100*5000*12,
            'scope':'Only Blinkit + Instamart dated counts; not current total India TAM, customers, attainable share or booked ARR. Supermarkets/big-box expansion needs a qualified buyer-site list.'}
    save(OUT/'market-hardware-scenarios.json',{'market':market,'hardware':costs});summary['market']=market;summary['hardware_scenario']=costs
    save(OUT/'summary.json',summary)
    for image in ('source-first.png','mask-example.png'):(OUT/image).write_bytes((RAW/image).read_bytes())
    # Renderer uses module OUT; explicitly set it to the corrected run.
    import experiments.judge_fixes.validate as validation
    validation.OUT=OUT;validation.write_html(cases,summary)
    (RAW/'ACCOUNTING_INVALID.md').write_text('Lifecycle verdicts in this run are invalid: unscheduled quiet frames incorrectly reset confirmation. Fresh neural predictions, identity-dropout and mask outputs remain raw evidence. Corrected accounting and golden-control check are in ../judge-fixes-v3/.',encoding='utf-8')
    print(json.dumps({k:summary[k] for k in ('stockout_opened_cases','recovery_closed_cases','false_stockout_openings','occupancy_safety','mask_measurement','hardware_scenario')}),flush=True)

if __name__=='__main__':main()
