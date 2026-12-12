"""Predeclared single-scene diagnostic: four pinned JPEGs, one detector call."""
import argparse
import hashlib
import json
from pathlib import Path
import zlib
from PIL import Image,ImageDraw
import numpy as np
from shelf_audit.sku_retrieval import file_sha,SKUGallery
from shelf_audit.research_box_diagnostics import box_diagnostics
from shelf_audit.image_evaluation import match_predictions
from .fetch_gp180 import save
from .fetch_gp180_images import extract_images

NORMALIZED=Path('runs/gp180-annotation-normalization-v3')
ARCHIVE=Path('runs/gp180-images-v1/Grocery_products.7z')
INDEX=Path('runs/gp180-source-v1/reference-archive-index.json')
CHECKPOINT='runs/resolution-comparison/artifacts/detector_research.pth'
METADATA='runs/resolution-comparison/artifacts/checkpoint.json'
BUNDLE='runs/sku-encoder-local'
DEFAULT=Path('runs/gp180-softdrinks-diagnostic-v1')


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def plan(output):
    output=Path(output)
    if output.exists():raise ValueError('Preserve prior diagnostic')
    registry=read(NORMALIZED/'registry.json')
    record=next(r for r in registry if r['case']=='s3_76')
    summary=read(NORMALIZED/'summary.json');acquired=read('runs/gp180-images-v1/manifest.json')
    if file_sha(INDEX)!=summary['pins']['source_member_index_sha256']:raise ValueError('Source index differs')
    if file_sha(NORMALIZED/'registry.json')!=summary['pins']['registry_sha256']:raise ValueError('Normalized registry differs')
    if file_sha(NORMALIZED/record['truth_path'])!=record['truth_sha256']:raise ValueError('Normalized truth differs')
    consumed={r['case'] for r in read('runs/gp180-cohort-v1/manifest.json')['records']}|{'s2_9','s4_46'}
    if record['case'] in consumed or record['status']!='member_resolved':raise ValueError('Scene previously consumed or unresolved')
    value={'schema_version':1,'case':'s3_76','purpose':'Single-scene failure diagnosis; no remedy selection or production promotion',
           'chosen_from':'Only previously unevaluated soft-drinks scene in full author CSV inventory; selection uses annotations, not model outcomes',
           'record':record,'checkpoint':CHECKPOINT,'metadata':METADATA,'encoder_bundle':BUNDLE,
           'checkpoint_sha256':file_sha(CHECKPOINT),'metadata_sha256':file_sha(METADATA),
           'encoder_id':read(Path(BUNDLE)/'encoder.json')['encoder_id'],
           'encoder_metadata_sha256':file_sha(Path(BUNDLE)/'encoder.json'),
           'archive_sha256':acquired['archive_sha256'],'source_index_sha256':file_sha(INDEX),
           'normalized_summary_sha256':file_sha(NORMALIZED/'summary.json'),
           'normalized_registry_sha256':file_sha(NORMALIZED/'registry.json'),
           'input':'square640','detector_threshold':.2,'geometry':{'method':'hard','iou_threshold':.4,'score_floor':.2},
           'match_iou':.5,'scored_detector_calls':1,'warmup_detector_calls':0,
           'query_method':'tight','sku_policy':{'reject_all':True},
           'gallery_scope':'Three annotation-selected references; closed-assortment nearest-reference diagnostic, not independently known store catalog or unknown rejection validation',
           'oracle_policy':'Original fully in-image boxes only; preserve all rows in detection denominator',
           'fragmentation_heuristic':{'candidate_if_best_iou_below':.5,'part_area_ratio':[.1,.7],
                                    'min_part_containment':.8,'max_pair_iou':.1,'min_pair_truth_union_coverage':.5},
           'terms':'Academic research only; no commercial use','operational_events':0,'production_policy_changed':False}
    output.mkdir(parents=True);save(output/'predeclared-plan.json',value)
    print(json.dumps({'stage':'plan_saved','case':value['case'],'references':len(record['reference_bindings']),
                      'truth':record['annotations'],'plan_sha256':file_sha(output/'predeclared-plan.json')},indent=2),flush=True)


def prepare(output):
    output=Path(output);p=read(output/'predeclared-plan.json');r=p['record']
    if (output/'images.json').exists():raise ValueError('Preserve acquired images')
    if file_sha(ARCHIVE)!=p['archive_sha256'] or file_sha(INDEX)!=p['source_index_sha256']:raise ValueError('Archive source changed')
    indexed={m['name']:m for m in read(INDEX)['members']}
    names=[r['shelf_member'],*[b['member'] for b in r['reference_bindings']]]
    if len(names)!=4 or len(set(names))!=4:raise ValueError('Expected one shelf and three references')
    for name in names:
        info=indexed[name]
        if (not name.endswith(('.jpg','.JPG')) or '\\' in name or ':' in name
                or any(s in ('','.', '..') for s in name.split('/')) or info['directory']
                or not 1<=info['uncompressed']<=8*1024*1024):raise ValueError('Unsafe indexed image')
    print(json.dumps({'stage':'extract','jpegs':len(names),'network_downloads':0}),flush=True)
    payloads=extract_images(ARCHIVE,{n:indexed[n] for n in names},sum(m['uncompressed'] for m in indexed.values())+1024)
    images=[]
    for name in names:
        payload=payloads[name];dest=output/'images'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        if len(payload)!=indexed[name]['uncompressed'] or zlib.crc32(payload)!=indexed[name]['crc32']:raise ValueError('Image byte binding differs')
        dest.write_bytes(payload)
        with Image.open(dest) as im:
            if im.format!='JPEG' or im.width*im.height>40_000_000 or im.getexif().get(274,1)!=1:
                raise ValueError('Unsupported image format, resource size or orientation')
            im.load();size=list(im.size);pixel_sha=hashlib.sha256(im.convert('RGB').tobytes()).hexdigest()
        images.append({'member':name,'path':dest.relative_to(output).as_posix(),'sha256':file_sha(dest),
                       'crc32':zlib.crc32(payload),'bytes':len(payload),'size':size,'pixel_sha256':pixel_sha,
                       'role':'shelf' if name==r['shelf_member'] else 'reference'})
    shelf=next(m for m in images if m['role']=='shelf');w,h=shelf['size']
    truth=read(NORMALIZED/r['truth_path'])
    annotations=[dict(a,outside_image=not (0<=a['pixel_xyxy'][0]<a['pixel_xyxy'][2]<=w and
                                          0<=a['pixel_xyxy'][1]<a['pixel_xyxy'][3]<=h)) for a in truth]
    save(output/'images.json',{'plan_sha256':file_sha(output/'predeclared-plan.json'),'images':images,'annotations':annotations})
    # Prepare overlays only after the plan has been recorded; source truth stays intact.
    im=Image.open(output/shelf['path']).convert('RGB');im.thumbnail((1200,1200));draw=ImageDraw.Draw(im)
    for a in annotations:
        b=a['pixel_xyxy'];box=[b[0]/w*im.width,b[1]/h*im.height,b[2]/w*im.width,b[3]/h*im.height]
        draw.rectangle(box,outline='#28ff85',width=3);draw.text((box[0]+3,box[1]+3),f"row {a['row']} ref {Path(a['reference']).stem}",fill='black',stroke_width=1,stroke_fill='#28ff85')
    im.save(output/'author-boxes.png')
    sheet=Image.new('RGB',(1000,400),'white');draw=ImageDraw.Draw(sheet)
    for i,b in enumerate(r['reference_bindings']):
        ref=next(m for m in images if m['member']==b['member']);im=Image.open(output/ref['path']).convert('RGB');im.thumbnail((300,340))
        sheet.paste(im,(i*333+(333-im.width)//2,10));draw.text((i*333+12,365),b['reference'].split('/')[-1],fill='black')
    sheet.save(output/'reference-sheet.png');print(json.dumps({'stage':'prepared','images':len(images),'size':shelf['size'],'outside_rows':[a['row'] for a in annotations if a['outside_image']]}),flush=True)


def run(output):
    output=Path(output);p=read(output/'predeclared-plan.json');images=read(output/'images.json')
    if (output/'pipeline.json').exists():raise ValueError('Preserve consumed inference')
    if images['plan_sha256']!=file_sha(output/'predeclared-plan.json'):raise ValueError('Plan changed')
    if file_sha(p['checkpoint'])!=p['checkpoint_sha256'] or file_sha(p['metadata'])!=p['metadata_sha256']:raise ValueError('Detector changed')
    if file_sha(Path(p['encoder_bundle'])/'encoder.json')!=p['encoder_metadata_sha256']:raise ValueError('Encoder changed')
    for m in images['images']:
        if file_sha(output/m['path'])!=m['sha256']:raise ValueError('Image changed')
    from shelf_audit.sku_encoder import DINOEncoder
    from shelf_audit.vision import RFDETRDetector
    from shelf_audit.image_pipeline import ImagePipeline
    import torch
    torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    encoder=DINOEncoder(p['encoder_bundle'],'cuda')
    if encoder.encoder_id!=p['encoder_id']:raise ValueError('Encoder fingerprint differs')
    reference_images=[];labels=[]
    for b in p['record']['reference_bindings']:
        m=next(m for m in images['images'] if m['member']==b['member'])
        reference_images.append(Image.open(output/m['path']).convert('RGB'));labels.append('gp180:'+b['reference'])
    embeddings=encoder.encode(reference_images);np.save(output/'reference_embeddings.npy',embeddings)
    gallery=SKUGallery(embeddings,labels,encoder.encoder_id);gallery.save(output/'gallery',p['record']['reference_bindings'],p['sku_policy'])
    class CaptureDetector:
        def __init__(self):self.inner=RFDETRDetector(p['checkpoint'],p['metadata'],p['detector_threshold'],'cuda');self.calls=0
        def detect(self,rgb):
            self.calls+=1;result=self.inner.detect(rgb)
            self.raw=[{'bbox':list(d.bbox),'confidence':d.confidence} for d in result];return result
    class CaptureEncoder:
        encoder_id=encoder.encoder_id
        def __init__(self):self.batches=[]
        def encode(self,queries):
            result=encoder.encode(queries);self.batches.append(result);return result
    detector=CaptureDetector();capture=CaptureEncoder()
    pipeline=ImagePipeline(detector,capture,gallery,p['sku_policy'],device='cuda',postprocess={
        'geometry':p['geometry'],'identity':{'min_detector_confidence':.3,'sku_policy':p['sku_policy']}})
    shelf=next(m for m in images['images'] if m['role']=='shelf');image=Image.open(output/shelf['path']).convert('RGB')
    result=pipeline.predict(image);save(output/'pipeline.json',result);save(output/'raw-detections.json',detector.raw)
    queries=np.concatenate(capture.batches) if capture.batches else np.empty((0,384),dtype=np.float32)
    np.save(output/'detected_embeddings.npy',queries)
    annotations=images['annotations'];w,h=image.size
    truth=[{'annotation_id':a['row'],'sku':a['sku'],'bbox':[a['pixel_xyxy'][0]/w,a['pixel_xyxy'][1]/h,a['pixel_xyxy'][2]/w,a['pixel_xyxy'][3]/h]} for a in annotations]
    matched,missed=match_predictions(result['predictions'],truth,p['detector_threshold'],p['match_iou'])
    eligible=[a for a in annotations if not a['outside_image']]
    oracle=encoder.encode([image.crop(tuple(a['pixel_xyxy'])) for a in eligible]) if eligible else np.empty((0,384),dtype=np.float32)
    np.save(output/'oracle_embeddings.npy',oracle);ranks=gallery.rank(oracle) if len(oracle) else []
    oracle_records=[{'row':a['row'],'truth_sku':a['sku'],'rank':rank} for a,rank in zip(eligible,ranks)]
    save(output/'oracle-rankings.json',oracle_records)
    matches=[m for m in matched if m['truth'] is not None]
    correct=sum(result['predictions'][m['prediction']]['candidates'][0][0]==truth[m['truth']]['sku'] for m in matches)
    diagnostics=box_diagnostics(result['predictions'],truth);save(output/'box-diagnostics.json',diagnostics)
    summary={'case':p['case'],'truth':truth,'original_rows':len(truth),'raw_predictions':len(detector.raw),
             'predictions':len(result['predictions']),'matches':matched,'missed_truth':missed,'matched':len(matches),
             'annotation_recall':len(matches)/len(truth),'annotation_precision':len(matches)/len(result['predictions']) if result['predictions'] else None,
             'matched_closed_top1_correct':correct,'oracle_eligible':len(eligible),
             'oracle_closed_top1_correct':sum(r['rank']['ranking'][0]==r['truth_sku'] for r in oracle_records),
             'oracle_excluded_rows':[a['row'] for a in annotations if a['outside_image']],
             'fragmentation_candidate_rows':[r['annotation_id'] for r in diagnostics if r['fragmentation_candidate']],
             'accepted_identities':sum(r['sku'] is not None for r in result['predictions']),
             'scored_detector_calls':detector.calls,'warmup_detector_calls':0,'timing':result['timing'],
             'pins':{'plan_sha256':file_sha(output/'predeclared-plan.json'),'images_sha256':file_sha(output/'images.json'),
                     'gallery_sha256':file_sha(output/'gallery/gallery.npz'),'checkpoint_sha256':p['checkpoint_sha256'],'encoder_id':encoder.encoder_id},
             'operational_events':0,'production_policy_changed':False,'ice_tea_failure_solved':False,
             'scope':'Single annotation-selected photo and three-reference closed gallery; incomplete labels, no unknown or physical shelf validation'}
    save(output/'summary.json',summary)
    preview=image.copy();preview.thumbnail((1200,1200));draw=ImageDraw.Draw(preview)
    for i,r in enumerate(result['predictions']):
        b=r['bbox'];rect=[b[0]*preview.width,b[1]*preview.height,b[2]*preview.width,b[3]*preview.height]
        draw.rectangle(rect,outline='#ff8800',width=3);draw.text((rect[0]+3,rect[1]+3),str(i),fill='black',stroke_width=1,stroke_fill='#ff8800')
    preview.save(output/'detector-preview.png')
    save(output/'environment.json',{'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),
                                  'precision':result['precision'],'model_loaded_before_timing':True,
                                  'timing_scope':'Single first-image GPU pipeline call, not sustained camera throughput'})
    print(json.dumps({k:v for k,v in summary.items() if k not in ('truth','matches','pins')},indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['plan','prepare','run'])
    parser.add_argument('--output',default=str(DEFAULT));args=parser.parse_args()
    {'plan':plan,'prepare':prepare,'run':run}[args.stage](args.output)
