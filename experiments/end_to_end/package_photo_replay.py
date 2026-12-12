"""Read-only evidence presentation; never reruns inference or alters predictions."""
import hashlib
import html
import json
from pathlib import Path
import shutil
from .photo_video import ROOT, SOURCE, read, save, file_sha


def package():
    output=ROOT/'runs/neural-photo-task-v2'
    verification=read(output/'verification.json')
    assert verification['status']=='PASS'
    run=read(output/'result.json')
    harness=ROOT/'experiments/end_to_end/photo_video.py'
    assert file_sha(harness)==run['script_sha256']
    for src,dest in ((harness,output/'harness_at_execution.py'),(SOURCE,output/'source.jpg')):
        assert not dest.exists(),str(dest)
        shutil.copyfile(src,dest)
        assert file_sha(dest)==file_sha(src)
    esc=lambda value:html.escape(str(value),quote=True)
    tables=[];summary=[]
    for name in ('low_facings','misplacement'):
        hypotheses=[json.loads(s) for s in (output/name/'worker/hypotheses.jsonl').read_text().splitlines()]
        counts=run['cases'][name]
        summary.append(f"<tr><td>{esc(name)}</td><td>{counts['decoded_frames']}</td><td>{counts['model_calls']}</td><td>{counts['events']}</td></tr>")
        rows=[]
        for h in hypotheses:
            completion=h['completion'];receipt=completion['audit_result']
            visible=h['hypotheses']['zone_visibility']['zones']['target']['supplied_visibility']
            state='committed' if completion['audit_committed'] else 'held'
            events=', '.join(e['kind'] for e in receipt['events']) if receipt else ''
            active=len(receipt['zones']['target']['active_tasks']) if receipt else 'preserved; no new audit'
            rows.append(f"<tr><td>{completion['timestamp']:g}</td><td>{esc(visible)}</td><td>{state}</td><td>{esc(events or '—')}</td><td>{esc(active)}</td></tr>")
        tables.append(f"<h2>{esc(name)}: actual model-result timeline</h2><table><thead><tr><th>Source seconds</th><th>Supplied clear</th><th>Audit</th><th>New events</th><th>Active tasks</th></tr></thead><tbody>{''.join(rows)}</tbody></table>")
    first=json.loads((output/'low_facings/worker/hypotheses.jsonl').read_text().splitlines()[0])
    target=next(p for p in first['hypotheses']['predictions'] if p.get('zone_id')=='target' and p['sku']=='rpc:105')
    x,y,right,bottom=[v*1797 for v in target['bbox']]
    page=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>PS1 · Actual neural predictions to tasks</title>
<style>body{{max-width:1100px;margin:32px auto;padding:0 20px;font:16px/1.55 system-ui;color:#182331;background:#f4f6f8}}h1{{font-size:30px}}h2{{font-size:21px;margin-top:32px}}.note{{background:#fff3cf;border-left:5px solid #a56800;padding:16px}}table{{border-collapse:collapse;width:100%;background:white;margin:16px 0}}th,td{{text-align:left;padding:9px;border-bottom:1px solid #dce1e7}}th{{background:#e8edf3}}svg{{display:block;max-width:700px;width:100%;height:auto;background:white}}.small{{font-size:14px;color:#46576a}}a{{color:#1659a4}}</style>
<h1>Actual neural predictions → saved research tasks</h1><p>Executed 8 October 2026 · Corrected replay verification: <b>PASS</b></p>
<div class="note"><b>Controlled unchanged-photo replay.</b> One previously reviewed RPC checkout photograph, supplied visibility and a configured test planogram. This is not physical shelf removal/restock, automatic clear-view validation or an unseen-scene accuracy benchmark.</div>
<h2>Original photograph and the configured target</h2><p>Blue rectangle: configured audit zone. Green rectangle: actual detector prediction recognized as <b>rpc:105</b>. Inference used the full original photograph. Other predictions were outside this narrow diagnostic zone.</p>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1797 1797" role="img" aria-label="Original RPC photograph with configured zone and actual product prediction"><image href="source.jpg" width="1797" height="1797"/><rect x="700" y="1524" width="360" height="273" fill="none" stroke="#1685ff" stroke-width="10"/><rect x="{x}" y="{y}" width="{right-x}" height="{bottom-y}" fill="none" stroke="#2ee864" stroke-width="8"/></svg>
<p class="small">Only the HTML display adds these rectangles; every decoded video frame retained the original RGB pixels. The selected rectangle is configured geometry, not an inferred physical shelf.</p>
<h2>Executed cases</h2><table><thead><tr><th>Case</th><th>Decoded frames</th><th>Model calls</th><th>Open events</th></tr></thead><tbody>{''.join(summary)}</tbody></table>
<p>Low facings: expect two rpc:105; observe one. Wrong placement: expect and allow rpc:55; observe rpc:105. One extra warmup model call is excluded from the table. Tasks first open at source second 6 after three trusted observations.</p>
<p><b>Visibility test inputs:</b> low-facings clear 0–7 s; blocked 7–10 s; unknown 10–13 s; clear 13–24 s. Audit resumes at 15 s after settling. The existing shortage stays open; no duplicate or recovery event is emitted.</p>
{''.join(tables)}
<h2>Evidence and limitations</h2><p>All 96 source-frame pixel hashes passed. Selected target predictions matched the author SKU/box across 20 repeated neural results. SQLite task/state/receipt accounting passed. Existing software suite: 283 tests passed. Repeated views of one photo do not measure general accuracy.</p>
<p>First attempt <code>neural-photo-task-v1</code> is preserved with a failed coverage check: its two-second unknown interval had no scheduled model call. V2 lengthened that interval; model thresholds and image stayed unchanged.</p>
<p>No operational alert was sent. Physical restock resolution, POS/phantom inventory, disorder accuracy and live deployment remain unvalidated by this run.</p>
<p><a href="verification.json">Verification JSON</a> · <a href="plan.json">Frozen test plan</a> · <a href="low_facings/events.json">Low-facings events</a> · <a href="misplacement/events.json">Placement events</a> · <a href="../../docs/NEURAL_PHOTO_TASK_REPLAY_2026_10_08.md">Full handoff report</a></p></html>'''
    assert not (output/'review.html').exists()
    (output/'review.html').write_text(page,encoding='utf-8')
    save(output/'software-regression.json',{'command':'.venv-gpu/Scripts/python.exe -X utf8 -m unittest discover -s tests -q',
        'executed_on':'2026-10-08','tests':283,'seconds':6.552,'status':'PASS',
        'provenance':'Recorded from successful tool invocation; does not measure operational accuracy.'})
    files=sorted(p for p in output.rglob('*') if p.is_file())
    report=ROOT/'docs/NEURAL_PHOTO_TASK_REPLAY_2026_10_08.md'
    package_source=Path(__file__).resolve()
    index={'schema_version':1,'scope':run['scope'],'status':verification['status'],
        'files':{p.relative_to(ROOT).as_posix():file_sha(p) for p in files+[report,package_source]},
        'shared_model_and_runtime_pins':read(output/'plan.json')['preparation_pins']}
    save(output/'evidence-index.json',index)
    assert all(file_sha(ROOT/p)==pin for p,pin in index['files'].items())
    print(json.dumps({'review':str(output/'review.html'),'indexed_files':len(index['files']),'status':'PASS'}))


if __name__=='__main__':package()
