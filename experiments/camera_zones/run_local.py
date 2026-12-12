"""Fixed original-video samples: full-frame/crop hypotheses and person-veto evidence."""
import json, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import av, numpy as np, torch
from PIL import ImageDraw
from shelf_audit.camera_geometry import CameraCalibration, CalibratedDetector
from shelf_audit.image_pipeline import ImagePipeline
from shelf_audit.image_postprocess import load_postprocess_policy
from shelf_audit.person_masks import PersonMaskModel
from shelf_audit.zone_visibility import ZoneVisibility
from shelf_audit.sku_projection import load_sku_encoder
from shelf_audit.sku_retrieval import SKUGallery,file_sha
from shelf_audit.vision import RFDETRDetector


def main():
    output=Path('runs/camera-zones'); output.mkdir(exist_ok=True)
    if (output/'summary.json').exists() or (output/'trace.json').exists(): raise ValueError('Preserve measured output')
    protocol_path=Path('experiments/camera_zones/protocol.json'); protocol=json.loads(protocol_path.read_text())
    assert file_sha(protocol['source_video'])==protocol['source_video_sha256']
    c=CameraCalibration.load(protocol['calibration']); assert c.source_video_sha256==protocol['source_video_sha256']
    samples=[]; target=iter(protocol['sample_seconds']); next_t=next(target)
    with av.open(protocol['source_video']) as container:
        initial=None
        for seq,frame in enumerate(container.decode(video=0)):
            if initial is None: initial=frame.pts*frame.time_base
            t=float(frame.pts*frame.time_base-initial)
            if t+1e-12<next_t: continue
            samples.append((seq,t,frame.to_image().convert('RGB')))
            next_t=next(target,None)
            if next_t is None: break
    assert len(samples)==len(protocol['sample_seconds'])
    checkpoint='runs/resolution-comparison/artifacts/detector_research.pth'
    encoder=load_sku_encoder('runs/sku-adaptation/artifacts/encoder','cuda')
    gallery,meta=SKUGallery.load('runs/sku-adaptation/artifacts/gallery_open',encoder.encoder_id)
    profile='runs/image-postprocess/selection.json'
    policy=load_postprocess_policy(profile,file_sha(checkpoint),encoder.encoder_id,meta['sha256'],.2)
    detector=RFDETRDetector(checkpoint,'runs/resolution-comparison/artifacts/checkpoint.json',.2,'cuda')
    full=ImagePipeline(detector,encoder,gallery,meta['policy'],device='cuda',postprocess=policy)
    cropped=ImagePipeline(CalibratedDetector(detector,c),encoder,gallery,meta['policy'],device='cuda',postprocess=policy)
    person=PersonMaskModel('runs/person-mask-model/weights.pth','runs/person-mask-model/model.json')
    class RecordingProvider:
        def predict(self,image): self.last=person.predict(image); return self.last
    provider=RecordingProvider(); visibility=ZoneVisibility(c,provider)
    snapshot=output/'source_snapshot'; snapshot.mkdir(exist_ok=True); pins={}
    for name in ('camera_geometry','zone_visibility','person_masks','video_runner','video_monitor','scheduler','image_pipeline','vision','sku_query','sku_encoder','sku_projection','sku_retrieval','image_postprocess','identity_cache','adaptive_recognition','rpc_data','domain'):
        source=Path('shelf_audit')/(name+'.py'); pins[name]=file_sha(source); (snapshot/source.name).write_bytes(source.read_bytes())
    for source in (protocol_path,Path(__file__)): (snapshot/source.name).write_bytes(source.read_bytes())
    for _ in range(protocol['warmups']):
        full.predict(samples[0][2]); cropped.predict(samples[0][2]); person.predict(samples[0][2])
    rows=[]
    for index,(seq,t,image) in enumerate(samples):
        frame_path=output/f'frame_{seq:04d}.png'; image.save(frame_path)
        results={}
        for name,pipeline in ([('full',full),('cropped',cropped)] if index%2==0 else [('cropped',cropped),('full',full)]):
            results[name]=pipeline.predict(image)
        for p in results['cropped']['predictions']: p.update(c.assignment(p['bbox']))
        evidence=visibility.evaluate(image,None)
        mask_path=output/f'mask_{seq:04d}.npz'; np.savez_compressed(mask_path,person_mask=provider.last['person_mask'])
        row={'sequence':seq,'timestamp':t,'frame':frame_path.name,'frame_sha256':file_sha(frame_path),
             'rgb_sha256':__import__('hashlib').sha256(np.asarray(image).tobytes()).hexdigest(),
             'mask':mask_path.name,'mask_sha256':file_sha(mask_path),'zone_visibility':evidence,**results}
        rows.append(row)
        preview=image.copy(); array=np.array(preview); mask=provider.last['person_mask']
        array[mask]=(array[mask]*.5+np.array([255,0,0])*.5).astype(np.uint8)
        from PIL import Image
        preview=Image.fromarray(array); draw=ImageDraw.Draw(preview)
        draw.rectangle(c.inference_pixel_xyxy,outline='cyan',width=3)
        for name,r in c.zones: draw.rectangle(r,outline='yellow',width=2); draw.text((r[0]+4,r[1]+4),name,fill='yellow')
        for p in results['cropped']['predictions']:
            draw.rectangle(tuple(v*(c.width if j%2==0 else c.height) for j,v in enumerate(p['bbox'])),outline='lime',width=1)
        preview.save(output/f'overlay_{seq:04d}.jpg')
        print(json.dumps({'t':t,'full_boxes':len(results['full']['predictions']),'shelf_boxes':len(results['cropped']['predictions']),
                          'persons':provider.last['person_count'],'visibility':evidence['global_visibility']}),flush=True)
    measurements={}
    for mode in ('full','cropped'):
        timings=[r[mode]['timing']['pipeline_ms'] for r in rows]
        measurements[mode]={'boxes':sum(len(r[mode]['predictions']) for r in rows),
                            'encoder_views':sum(r[mode]['timing']['encoder_view_count'] for r in rows),
                            'unvalidated_sku_accepts':sum(p['sku'] is not None for r in rows for p in r[mode]['predictions']),
                            'median_pipeline_ms':float(np.median(timings)),'p95_pipeline_ms':float(np.percentile(timings,95))}
    summary={'source_video_sha256':file_sha(protocol['source_video']),'protocol_sha256':file_sha(protocol_path),
             'calibration':c.manifest(),'calibration_id':c.context_id,'calibration_file_sha256':file_sha(protocol['calibration']),
             'source_code_sha256':pins,'model_pins':{'checkpoint_sha256':file_sha(checkpoint),'encoder_id':encoder.encoder_id,
              'gallery_sha256':meta['sha256'],'postprocess_sha256':file_sha(profile),
              'person_mask_sha256':file_sha('runs/person-mask-model/weights.pth'),'person_metadata_sha256':file_sha('runs/person-mask-model/model.json')},
             'samples':len(rows),'measurements':measurements,
             'person_mask_median_ms':float(np.median([r['zone_visibility']['provider']['model_ms'] for r in rows])),
             'person_count_total':sum(r['zone_visibility']['provider']['person_count'] for r in rows),
             'blocked_zone_snapshots':sum(z['visible'] is False for r in rows for z in r['zone_visibility']['zones'].values()),
             'unknown_zone_snapshots':sum(z['visible'] is None for r in rows for z in r['zone_visibility']['zones'].values()),
             'automatic_clear_zone_snapshots':sum(z['visible'] is True for r in rows for z in r['zone_visibility']['zones'].values()),
             'runtime':{'torch':torch.__version__,'gpu':torch.cuda.get_device_name(),'matmul_precision':torch.get_float32_matmul_precision(),
                        'cuda_matmul_tf32':torch.backends.cuda.matmul.allow_tf32,'cudnn_tf32':torch.backends.cudnn.allow_tf32},
             'operational_alerts':False,'scope':protocol['scope']}
    (output/'trace.json').write_text(json.dumps(rows,indent=2),encoding='utf-8'); summary['trace_sha256']=file_sha(output/'trace.json')
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
