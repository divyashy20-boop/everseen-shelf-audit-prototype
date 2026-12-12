"""Create a plain-language evidence report; failed tests remain visible."""
import json,html
from pathlib import Path
from experiments.end_to_end.photo_video import ROOT,read
OUT=ROOT/'runs/evidence-batch-v1'
def main():
 naming=read(OUT/'naming/results.json');streams=read(OUT/'streams/verification.json')['results'];perception=read(OUT/'perception-verification.json');public=read(OUT/'public-actions/qualification.json')
 b=perception['blocker'];n=naming['test_selected'];base=naming['test_baseline'];s=streams['single'];four=streams['four'];idle=streams['four_idle']
 cloud=OUT/'kaggle64-download/artifacts/results.json';new=read(cloud) if cloud.exists() else None
 rows=[['Naming threshold sweep','Measured',f'{base["counts"]["known_correct"]}/{base["counts"]["known_truth"]} -> {n["counts"]["known_correct"]}/{n["counts"]["known_truth"]} correct names; precision {n["metrics"]["accepted_identity_precision"]:.2%}','Improved; repeated public test cohort, no new blind test'],
 ['64-photo gallery','Measured' if new else 'Assumed',f'{new["test"]["metrics"]["correct_known_identity_recall"]:.2%} recall; {new["test"]["metrics"]["accepted_identity_precision"]:.2%} precision' if new else 'Private Kaggle job running; no result claimed','5120 new public train photos; frozen encoder, validation-only selection'],
 ['10-minute RTSP replay','Measured + Simulated',f'292 model calls; p95 {s["decode_to_result_p95_ms"]:.0f}ms; successful inference recovery {s["successful_inference_after_restart_seconds"]:.2f}s','Network replay passed; real phone/RTSP-camera test not done'],
 ['4-stream burst,2FPS target','Measured + Simulated',f'{min(four["per_stream_fps"]):.2f} actual FPS/stream; p95 {four["decode_to_result_p95_ms"]:.0f}ms','Failed requested rate;12-camera capacity unproven'],
 ['4-stream idle,0.5FPS target','Measured + Simulated',f'44/45 scheduled jobs per stream; p95 {idle["decode_to_result_p95_ms"]:.0f}ms;90s test','Passed this workload; short recorded-source load test'],
 ['Carton merger v1','Measured','Calibration2/15 ->8/15; new test97/98 ->90/98;3 wrong neighbour merge groups','Rejected'],
 ['Carton merger v2','Measured','New second test96/101 ->93/101;2 wrong neighbour merge groups','Rejected'],
 ['Trained ROI blocker','Measured','Same held-out11 blocked samples: baseline3; trained1. Valid geometry subset: baseline3/6; trained1/6.','Rejected; no automatic clear enabled'],
 ['15–20 independent stockout cycles','Measured',f'20 action samples/{public["video_views"]} views inspected;0 qualified new inventory cycles','Not completed; action clips lack continuous inventory/return truth']]
 if 'four_gallery64' in streams:
  newer=streams['four_gallery64'];rows.insert(5,['4 streams,new64-photo/four-view profile','Measured + Simulated',f'{min(newer["per_stream_fps"]):.2f} actual FPS per stream; p95 {newer["decode_to_result_p95_ms"]:.0f}ms','Passes requested0.5FPS rate' if newer['target_fps_met_95_percent'] else 'Fails requested0.5FPS rate; no capacity extrapolation'])
 text='''# ShelfOps — requested evidence batch,10 October2026

These are actual results, including failures. **Measured** means observed in this experiment. **Simulated** means a controlled recorded-video/network workload. **Assumed** means an untested target or plan. A measured latency on a simulated input remains a simulated workload.

'''
 text+='| Test | Claim type | Result | Decision / limit |\n|---|---|---|---|\n'+''.join('| '+' | '.join(row)+' |\n' for row in rows)
 text+='''
## What this means in simple terms

If100 known products appear in these public checkout photos, the first naming sweep correctly names about35 while rejecting the rest. It does not correctly name95 products:95% is the precision target for names we choose to accept. An unnamed detected packet must remain occupied-unknown, never become an empty bin. Completely missed boxes are a separate remaining risk.

The RTX5050 Laptop8GB test used RF-DETR Nano640, the existing projected DINO SKU encoder and full gallery lookup for every inference. No identity cache, person-mask model or operational alert delivery ran inside the capacity workload. Four inputs were15FPS H264 over TCP/RTSP on this same computer, with the longest source edge capped at640 pixels. This tests configured model service and local transport, not distant-bin readability, real camera placement or the full store workload.

The4-stream2FPS target failed because dense frames had about100 detected crops to recognise. Lowering to0.5FPS allowed44/45 scheduled calls on each stream during90 seconds using the old one-view32-photo recognizer. Use “4 recorded streams at0.5FPS audit rate tested with the baseline recognition profile” in the pitch. Do not claim “12 cameras on one GPU”. The larger64-photo/four-view recognizer has its own separate capacity row; do not transfer baseline speed to that profile. GPU utilisation was sampled approximately once per second: the baseline four-stream burst reached p95100%; sampled memory max666MiB. These are sampled observations, not true instantaneous peak-memory measurements.

The naming improvements are offline public-image results with a validation-selected gallery/scorer/threshold combination. The64-photo experiment reuses180 validation and180 test photos with160 known SKUs, and adds5120 original training photos. It uses mean top3 reference similarity and four query rotations. New default runtime deployment is not enabled by this experiment. The frozen encoder was not retrained; the additional views/gallery and gates must be treated as a separate research profile.

The original RTSP first-decoded-frame recovery timer was wrong and is preserved as invalid evidence. The corrected4.16s is restart-to-successful-inference on a frame decoded after restart. It includes waiting for the next0.5FPS audit, reconnection and inference. Capture-to-network latency and packet-loss rate were not measured. Superseded latest frames are intentional skipping; missed scheduled inference deadlines are reported separately.

The blocker experiment trained a binary ROI classifier on frozen DINO features, not a hand bounding-box detector. It used one already-consumed recording:40 train samples,20 validation samples,35 held-out samples,32 guard samples. Of the35 test samples,17 had invalid registration and stayed unknown;18 could exercise the classifier. Trained recall was worse than the baseline, so the head is not enabled. Zero false blocks in this small test cannot establish production safety or automatic clear.

Both carton mergers are rejected. They improved the consumed failing carton photo but damaged new scenes. The16 new safety-test scenes were not used for fitting either corresponding trial. They contain general tall author labels, not a fresh ice-tea cohort; both tests preserve partial/out-of-image and possibly nonexhaustive labels. Report annotation-relative matches, not exhaustive product accuracy. Do not show2/15 ->8/15 as a validated carton fix.

The20 RetailAction sample groups have40 synchronized camera views and20 author action labels. One group has no action and another has multiple actions. Views of one event are not independent cycles. Authors describe motion-aware sampling of at most32 frames per clip; the encoded5.17s maximum is not proof of uninterrupted original time. These clips do not provide expected-SKU inventory counts, clear long absence and matching product return. No new cycle precision/recall, median/p95 stockout delay or field false-alerts/hour is claimed. The prior qualified physical lifecycle example remains N=1 with supplied registration/visibility and developer labels.

## Verification and repeatability

The naming sweep includes2464 validation gates; selected counts were independently recomputed from frozen embeddings. The stream verifier recomputed trace percentiles, per-stream counts and scheduled-deadline accounting. The perception verifier replayed the saved head, checked train-only normalisation, reconstructed paired counts and confirmed scene-disjoint carton trials. Five focused evidence-safety unit tests pass. Verification PASS means the accounting is consistent; it does not mean a failed model passed its quality gate.

Original failed scripts/logs and raw metrics are preserved. The first blocker split was abandoned before fitting because validation had no usable blocked frames. The repaired split was frozen before fitting. A later NumPy serialization failure occurred before selection/test scoring; the exact frozen-feature cache was reused. Carton v2 initially had a path-hashing bootstrap error before any inference. These engineering errors are recorded, not hidden success runs.

## Source and artifact links

- [RPC author dataset page](https://rpc-dataset.github.io/): existing32-photo multi-view training references already existed before this batch; the larger-gallery job adds32 more original train photos per known SKU.
- [RetailAction author dataset](https://huggingface.co/datasets/standard-cognition/RetailAction): public footage with action/point labels; licenses and revision pin retained in public-actions.
- [GP180/DIHE author page](https://alessiotonioni.github.io/publication/DIHE): existing archived public shelf photos; extracted image CRCs and hashes retained.
- [MediaMTX official release](https://github.com/bluenviron/mediamtx/releases/tag/v1.21.2): server release digest verified; listener restricted to127.0.0.1.
- [Private Kaggle gallery job](https://www.kaggle.com/code/divyashkigf/ps1-gallery64-evidence-20261010).

Local evidence: naming/results.json, naming/verification.json, streams/verification.json, perception-verification.json, blocker-v2/head.pth, blocker-v2/heldout-preview.jpg, cartons*/scenes.json, public-actions/contact-sheet.jpg. Experimental profiles remain outside the default runtime.

## What remains genuinely open

15–20 independently labelled complete removal/return cycles; real-camera10-minute stream with capture timestamps; broad SKU naming coverage at the same precision on an unused query cohort; a carton remedy that survives neighbour-safety checks; a blocker model that improves held-out recall. Additional data and training are needed for these claims. Repeating one recording, synthetically darkening frames, or turning action-point labels into inventory truth will not close them.
'''
 (ROOT/'docs/EVIDENCE_BATCH_2026_10_10.md').write_text(text,encoding='utf-8')
 (OUT/'summary.json').write_text(json.dumps({'rows':rows,'all_six_requested_tests_fully_completed':False,'independent_new_inventory_cycles':0,'real_camera_test':False,'twelve_camera_claim_supported':False,'kaggle64_result_available':new is not None,'failed_remedies_promoted':False},indent=2))
 table='<table><tr><th>Test</th><th>Type</th><th>Result</th><th>Decision</th></tr>'+''.join('<tr>'+''.join('<td>'+html.escape(value)+'</td>' for value in row)+'</tr>' for row in rows)+'</table>'
 page='''<!doctype html><meta charset="utf-8"><title>ShelfOps evidence batch</title><style>body{font:18px Arial;margin:35px auto;max-width:1250px;background:#f5f7fb;color:#14345e}table{border-collapse:collapse;background:white;width:100%}td,th{border:1px solid #bacde5;padding:14px;text-align:left}th{background:#133d71;color:white}img{max-width:95%;margin:20px 0}.chip{display:inline-block;padding:6px 12px;color:white;border-radius:15px;margin-right:10px}.green{background:#147d54}.blue{background:#245dcc}.orange{background:#b05a0a}</style><h1>ShelfOps: measured gains and failed fixes</h1><p><span class="chip green">Measured</span><span class="chip blue">Simulated</span><span class="chip orange">Assumed</span></p><p>Verification checks the numbers. It does not turn a failed model into a working fix.</p>'''+table
 page+='<h2>Real held-out blocker crops</h2><p>truth1=blocked. The trained classifier is rejected.</p><img src="blocker-v2/heldout-preview.jpg"><h2>Carton merger output</h2><p>Green boxes combine multiple detector fragments. Wrong neighbouring merges caused both trials to fail.</p><img src="cartons/s3_190-merged.jpg"><h2>Public footage intake</h2><p>20 sample groups;40 camera views. These are action clips, not20 qualified stockout cycles.</p><img src="public-actions/contact-sheet.jpg">'
 (OUT/'review.html').write_text(page,encoding='utf-8');print('REPORT',ROOT/'docs/EVIDENCE_BATCH_2026_10_10.md')
if __name__=='__main__':main()
