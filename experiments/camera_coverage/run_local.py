"""Paired original-frame v1/v2 GPU diagnostic; no label-based accuracy claims."""
import hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import av,numpy as np,torch
from PIL import Image,ImageDraw
from shelf_audit.camera_geometry import CameraCalibration,CalibratedDetector
from shelf_audit.image_pipeline import ImagePipeline
from shelf_audit.image_postprocess import load_postprocess_policy
from shelf_audit.person_masks import PersonMaskModel
from shelf_audit.zone_visibility import ZoneVisibility
from shelf_audit.sku_projection import load_sku_encoder
from shelf_audit.sku_retrieval import SKUGallery,file_sha
from shelf_audit.vision import RFDETRDetector

def main():
    output=Path('runs/camera-coverage-v2'); output.mkdir(exist_ok=True)
    if any(output.iterdir()): raise ValueError('Preserve measured artifacts; choose a fresh output')
    protocol_path=Path('experiments/camera_coverage/protocol.json'); p=json.loads(protocol_path.read_text())
    assert file_sha(p['source_video'])==p['source_video_sha256']
    for key in ('calibration','baseline_calibration'): assert file_sha(p[key])==p[key+'_sha256']
    calibrations={'v1':CameraCalibration.load(p['baseline_calibration']),'v2':CameraCalibration.load(p['calibration'])}
    samples=[]; index=0
    with av.open(p['source_video']) as container:
        first=None
        for seq,f in enumerate(container.decode(video=0)):
            if first is None: first=f.pts*f.time_base
            t=float(f.pts*f.time_base-first)
            if t+1e-12<p['sample_seconds'][index]: continue
            samples.append((seq,t,f.to_image().convert('RGB'))); index+=1
            if index==len(p['sample_seconds']): break
    assert len(samples)==len(p['sample_seconds'])
    checkpoint='runs/resolution-comparison/artifacts/detector_research.pth'
    encoder=load_sku_encoder('runs/sku-adaptation/artifacts/encoder','cuda')
    gallery,meta=SKUGallery.load('runs/sku-adaptation/artifacts/gallery_open',encoder.encoder_id)
    profile='runs/image-postprocess/selection.json'
    policy=load_postprocess_policy(profile,file_sha(checkpoint),encoder.encoder_id,meta['sha256'],.2)
    detector=RFDETRDetector(checkpoint,'runs/resolution-comparison/artifacts/checkpoint.json',.2,'cuda')
    pipelines={name:ImagePipeline(CalibratedDetector(detector,c),encoder,gallery,meta['policy'],device='cuda',postprocess=policy) for name,c in calibrations.items()}
    person=PersonMaskModel('runs/person-mask-model/weights.pth','runs/person-mask-model/model.json')
    # Set after model imports, which may change global precision settings.
    torch.set_float32_matmul_precision('highest'); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    class SavedProvider:
        def predict(self,image): return self.value
    provider=SavedProvider(); gates={name:ZoneVisibility(c,provider) for name,c in calibrations.items()}
    snapshot=output/'source_snapshot'; snapshot.mkdir(); pins={}
    for source in Path('shelf_audit').glob('*.py'):
        pins[source.stem]=file_sha(source); (snapshot/source.name).write_bytes(source.read_bytes())
    for source in (protocol_path,Path(__file__),Path(p['calibration']),Path(p['baseline_calibration'])):
        (snapshot/source.name).write_bytes(source.read_bytes())
    for _ in range(p['warmups']):
        for pipeline in pipelines.values(): pipeline.predict(samples[0][2])
        person.predict(samples[0][2])
    rows=[]
    for index,(seq,t,image) in enumerate(samples):
        frame_path=output/f'frame_{seq:04d}.png'; image.save(frame_path)
        results={}
        for name in (('v1','v2') if index%2==0 else ('v2','v1')):
            results[name]=pipelines[name].predict(image)
            for product in results[name]['predictions']: product.update(calibrations[name].assignment(product['bbox']))
        provider.value=person.predict(image)
        evidence={name:gate.evaluate(image,None) for name,gate in gates.items()}
        mask=provider.value['person_mask']; mask_path=output/f'mask_{seq:04d}.npz'; np.savez_compressed(mask_path,person_mask=mask)
        row={'sequence':seq,'timestamp':t,'frame':frame_path.name,'frame_sha256':file_sha(frame_path),
             'rgb_sha256':hashlib.sha256(np.asarray(image).tobytes()).hexdigest(),'mask':mask_path.name,'mask_sha256':file_sha(mask_path),
             'v1':results['v1'],'v2':results['v2'],'visibility':evidence}
        rows.append(row)
        preview=np.asarray(image).copy(); preview[mask]=(preview[mask]*.5+np.array([255,0,0])*.5).astype(np.uint8)
        preview=Image.fromarray(preview); draw=ImageDraw.Draw(preview)
        c=calibrations['v2']; draw.rectangle(c.inference_pixel_xyxy,outline='cyan',width=3)
        for name,r in c.zones: draw.rectangle(r,outline='yellow',width=2); draw.text((r[0]+3,r[1]+3),name,fill='yellow')
        for anchor in p['anchors']:
            if anchor['sequence']==seq:
                x,y=anchor['point_xy']; draw.ellipse((x-5,y-5,x+5,y+5),outline='magenta',width=3)
        preview.save(output/f'overlay_{seq:04d}.jpg',quality=95)
        print(json.dumps({'timestamp':t,'boxes':{name:len(value['predictions']) for name,value in results.items()},
                          'blocked_zones':{name:[z for z,v in value['zones'].items() if v['visible'] is False] for name,value in evidence.items()}}),flush=True)
    measurements={}
    for name in calibrations:
        timings=[r[name]['timing']['pipeline_ms'] for r in rows]
        measurements[name]={'boxes':sum(len(r[name]['predictions']) for r in rows),
            'encoder_views':sum(r[name]['timing']['encoder_view_count'] for r in rows),
            'unvalidated_sku_accepts':sum(v['sku'] is not None for r in rows for v in r[name]['predictions']),
            'median_pipeline_ms':float(np.median(timings)),'p95_pipeline_ms':float(np.percentile(timings,95)),
            'blocked_zone_snapshots':sum(v['visible'] is False for r in rows for v in r['visibility'][name]['zones'].values()),
            'unknown_zone_snapshots':sum(v['visible'] is None for r in rows for v in r['visibility'][name]['zones'].values()),
            'automatic_clear_zone_snapshots':sum(v['visible'] is True for r in rows for v in r['visibility'][name]['zones'].values())}
    (output/'trace.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    summary={'source_video_sha256':p['source_video_sha256'],'protocol_sha256':file_sha(protocol_path),'trace_sha256':file_sha(output/'trace.json'),
        'calibrations':{name:c.manifest() for name,c in calibrations.items()},'calibration_ids':{name:c.context_id for name,c in calibrations.items()},
        'calibration_file_sha256':{'v1':file_sha(p['baseline_calibration']),'v2':file_sha(p['calibration'])},'source_code_sha256':pins,
        'model_pins':{'checkpoint_sha256':file_sha(checkpoint),'encoder_id':encoder.encoder_id,'gallery_sha256':meta['sha256'],
                      'postprocess_sha256':file_sha(profile),'person_mask_sha256':file_sha('runs/person-mask-model/weights.pth'),
                      'person_metadata_sha256':file_sha('runs/person-mask-model/model.json')},
        'samples':len(rows),'measurements':measurements,'person_mask_median_ms':float(np.median([r['visibility']['v2']['provider']['model_ms'] for r in rows])),
        'runtime':{'torch':torch.__version__,'gpu':torch.cuda.get_device_name(),'matmul_precision':torch.get_float32_matmul_precision(),
                   'cuda_matmul_tf32':torch.backends.cuda.matmul.allow_tf32,'cudnn_tf32':torch.backends.cudnn.allow_tf32},
        'operational_alerts':False,'scope':p['scope']}
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8'); print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
