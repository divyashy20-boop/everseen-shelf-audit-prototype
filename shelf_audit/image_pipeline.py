"""One RGB image: verified detector boxes to independent SKU hypotheses."""
import math
import time

from .rpc_data import rpc_crop
from .sku_retrieval import SKUGallery
from .image_postprocess import suppress_predictions,decide_identity,validate_geometry,validate_identity
from .sku_query import QUERY_METHODS,query_views,encode_query_views
from .adaptive_recognition import validate_router,adaptive_rank


class ImagePipeline:
    def __init__(self,detector,encoder,gallery,policy,batch_size=32,device='cuda',postprocess=None):
        if encoder.encoder_id!=gallery.encoder_id: raise ValueError('Pipeline encoder/gallery mismatch')
        if not isinstance(batch_size,int) or batch_size<1: raise ValueError('Invalid crop batch size')
        SKUGallery.validate_policy(policy)
        if postprocess is not None:
            validate_geometry(postprocess['geometry']); validate_identity(postprocess['identity'])
            if postprocess.get('query_method','tight') not in (*QUERY_METHODS,'adaptive_rotations'):
                raise ValueError('Unsupported recognition query method')
            if postprocess.get('query_method')=='adaptive_rotations': validate_router(postprocess.get('router'))
        if device.startswith('cuda'):
            import torch
            # RF-DETR import sets "high" globally; TF32 would also affect the SKU encoder.
            torch.set_float32_matmul_precision('highest')
            torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.cudnn.allow_tf32=False
        self.detector=detector; self.encoder=encoder; self.gallery=gallery
        self.policy=dict(policy); self.batch_size=batch_size; self.device=device
        self.postprocess=postprocess
        self.query_method=postprocess.get('query_method','tight') if postprocess else 'tight'

    def synchronize(self):
        if self.device.startswith('cuda'):
            import torch
            torch.cuda.synchronize()

    def prepare_image(self,image):
        """Detect and suppress in original geometry; recognition can select records later."""
        import numpy as np
        image=image.convert('RGB'); self.synchronize(); started=time.perf_counter()
        detections=self.detector.detect(np.array(image,copy=True)); self.synchronize()
        detected=time.perf_counter(); records=[]; removed=[]
        boxes=[dict({'bbox':list(d.bbox),'confidence':d.confidence},
                    **({'inference_geometry':d.inference_geometry} if hasattr(d,'inference_geometry') else {})) for d in detections]
        raw_count=len(boxes)
        if self.postprocess is not None:
            boxes,removed=suppress_predictions(boxes,self.postprocess['geometry'])
        geometry_finished=time.perf_counter()
        for record in boxes:
            x1,y1,x2,y2=record['bbox']
            if not all(math.isfinite(v) for v in record['bbox']) or not 0<=x1<x2<=1 or not 0<=y1<y2<=1:
                raise ValueError('Invalid normalized detector box')
            _,pixels=rpc_crop(image,[x1*image.width,y1*image.height,
                                       (x2-x1)*image.width,(y2-y1)*image.height])
            records.append(dict(record,crop_pixel_xyxy=pixels))
        return records,removed,raw_count,{'started':started,'detected':detected,'geometry_finished':geometry_finished}

    def recognize_records(self,image,records,expected_skus=None):
        """Encode only supplied detector records, retaining rejection and view evidence."""
        crops=[]; queries=[]; prepared=[]
        for record in records:
            crop=image.crop(tuple(record['crop_pixel_xyxy'])); crops.append(crop); item=dict(record)
            if self.postprocess is not None and 'query_method' in self.postprocess:
                views,metadata=query_views(image,record['bbox'],'tight' if self.query_method=='adaptive_rotations' else self.query_method)
                queries.append(views); item['query_view_metadata']=metadata
            else: queries.append([crop])
            prepared.append(item)
        records=prepared
        products=[]
        encoder_view_count=sum(len(q) for q in queries)
        if self.query_method=='adaptive_rotations':
            products,encoder_view_count=adaptive_rank(image,records,self.encoder,self.gallery,self.postprocess['router'],self.batch_size)
            products=[decide_identity(r,self.postprocess['identity']) for r in products]
        for at in ([] if self.query_method=='adaptive_rotations' else range(0,len(crops),self.batch_size)):
            features=(self.encoder.encode(crops[at:at+self.batch_size]) if self.query_method=='tight'
                      else encode_query_views(self.encoder,queries[at:at+self.batch_size],self.batch_size))
            ranks=self.gallery.rank(features)
            if len(ranks)!=len(crops[at:at+self.batch_size]): raise ValueError('Encoder crop count differs')
            for record,rank in zip(records[at:at+self.batch_size],ranks):
                decision = (SKUGallery.decide_expected(rank,self.policy,expected_skus)
                            if expected_skus is not None else SKUGallery.decide(rank,self.policy))
                product = (dict(record, **decision['global_identity'], expected_identity=decision)
                           if expected_skus is not None else dict(record, **decision))
                if self.postprocess is not None: product=decide_identity(product,self.postprocess['identity'])
                products.append(product)
        return products,encoder_view_count

    def result(self,image,products,removed,raw_count,clocks,encoder_view_count,**extra):
        for product in products:
            if product.get('sku') is not None and product.get('inference_geometry',{}).get('boundary_uncertain'):
                product.update(sku=None,reason='roi_boundary_uncertain')
        self.synchronize(); ended=time.perf_counter()
        started,detected,geometry_finished=(clocks[k] for k in ('started','detected','geometry_finished'))
        return {'width':image.width,'height':image.height,'predictions':products,
                'suppressed_predictions':removed,'raw_detector_count':raw_count,
                'timing':{'detector_ms':(detected-started)*1000,'crop_recognition_ms':(ended-detected)*1000,
                          'pipeline_ms':(ended-started)*1000,'crop_count':len(products),
                          'encoder_view_count':encoder_view_count,
                          'geometry_substage_ms':(geometry_finished-detected)*1000},
                'precision':('FP32; highest matmul precision; CUDA matmul/cudnn TF32 disabled'
                             if self.device.startswith('cuda')
                             else 'CPU inference; CUDA precision controls not applied'),
                'status':'single-image hypotheses; no operational alerts',**extra}

    def predict(self,image,expected_skus=None):
        image=image.convert('RGB')
        records,removed,raw_count,clocks=self.prepare_image(image)
        if expected_skus is not None and self.query_method == 'adaptive_rotations':
            raise ValueError('Expected-bin matching requires a fixed query method')
        products,views=self.recognize_records(image,records,expected_skus)
        return self.result(image,products,removed,raw_count,clocks,views)


def main():
    import argparse
    import json
    from pathlib import Path
    from PIL import Image,ImageDraw
    from .sku_projection import load_sku_encoder
    from .sku_retrieval import file_sha
    from .vision import RFDETRDetector
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('image','checkpoint','metadata','bundle','gallery'):
        parser.add_argument(f'--{name}',required=True)
    parser.add_argument('--threshold',type=float,required=True)
    parser.add_argument('--device',default='cuda'); parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--output',default='runs/full-image')
    parser.add_argument('--postprocess',help='Frozen, model-pinned selection JSON; research quality profile')
    args=parser.parse_args()
    path=Path(args.image)
    with Image.open(path) as handle: image=handle.convert('RGB')
    encoder=load_sku_encoder(args.bundle,args.device)
    gallery,meta=SKUGallery.load(args.gallery,encoder.encoder_id)
    if not args.postprocess and meta['policy'].get('threshold')==-1 and meta['policy'].get('margin')==0:
        parser.error('Uncalibrated/closed-gallery defaults require a model-pinned postprocessing policy')
    postprocess=None
    if args.postprocess:
        from .image_postprocess import load_postprocess_policy
        postprocess=load_postprocess_policy(args.postprocess,file_sha(args.checkpoint),encoder.encoder_id,
                                           meta['sha256'],args.threshold)
    detector=RFDETRDetector(args.checkpoint,args.metadata,args.threshold,args.device)
    pipeline=ImagePipeline(detector,encoder,gallery,meta['policy'],args.batch_size,args.device,postprocess)
    value=pipeline.predict(image)
    value.update(source_image=str(path.resolve()),source_image_sha256=file_sha(path),
                 checkpoint_sha256=file_sha(args.checkpoint),encoder_id=encoder.encoder_id,
                 gallery_sha256=meta['sha256'],detector_threshold=args.threshold,
                 sku_policy=postprocess['identity']['sku_policy'] if postprocess else meta['policy'])
    if postprocess is not None:
        value.update(postprocessing={'geometry':postprocess['geometry'],'identity':postprocess['identity']},
                     postprocessing_selection_sha256=file_sha(args.postprocess))
        if 'query_method' in postprocess: value['postprocessing']['query_method']=postprocess['query_method']
        if 'router' in postprocess: value['postprocessing']['router']=postprocess['router']
    output=Path(args.output); output.mkdir(parents=True,exist_ok=True)
    (output/'pipeline.json').write_text(json.dumps(value,indent=2),encoding='utf-8')
    preview=image.copy(); preview.thumbnail((1200,1200)); draw=ImageDraw.Draw(preview)
    for record in value['predictions']:
        x1,y1,x2,y2=record['bbox']; color='lime' if record['sku'] else 'orange'
        draw.rectangle((x1*preview.width,y1*preview.height,x2*preview.width,y2*preview.height),outline=color,width=2)
        if record['sku']: draw.text((x1*preview.width,y1*preview.height),record['sku'],fill=color)
    preview.save(output/'hypotheses.jpg')
    print(json.dumps({'products':len(value['predictions']),
        'accepted':sum(r['sku'] is not None for r in value['predictions']),
        'cold_first_image_pipeline_ms':value['timing']['pipeline_ms'],
        'output':str(output.resolve()),'operational_alerts':False},indent=2))


if __name__=='__main__': main()
