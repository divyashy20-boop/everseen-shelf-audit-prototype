"""Lower audit-rate capacity follow-up, justified by four-stream burst deadline misses."""
import time,subprocess
from PIL import Image
from experiments.evidence_batch.stream_test import OUT,setup,bench,save
from experiments.end_to_end.photo_video import ROOT,MODEL_PATHS,read,file_sha
deadline=time.monotonic()+600
while not (ROOT/'runs/evidence-batch-v1/cartons/results.json').exists():
 if time.monotonic()>deadline:raise TimeoutError('Earlier GPU jobs unfinished; follow-up not launched')
 time.sleep(3)
time.sleep(3)
if (OUT/'four_idle').exists():raise ValueError('Preserve existing follow-up')
save(OUT/'idle-followup-protocol.json',{'scope':'Measured four-stream idle-rate GPU workload with simulated public-video RTSP sources; no real store capacity claim','reason':'Original four-stream2fps burst run missed deadlines; test actual recommended0.5fps idle audit rate','seconds':90,'streams':4,'infer_hz':.5,'code_sha256':file_sha(__file__),'original_protocol_sha256':file_sha(OUT/'protocol.json')})
exe,config=setup();hidden=getattr(subprocess,'CREATE_NO_WINDOW',0);log=(OUT/'idle-server.log').open('w');server=subprocess.Popen([str(exe),str(config)],stdout=log,stderr=log,creationflags=hidden)
try:
 time.sleep(2)
 if server.poll() is not None:raise RuntimeError('Loopback server failed')
 from shelf_audit.vision import RFDETRDetector
 from shelf_audit.sku_projection import load_sku_encoder
 from shelf_audit.sku_retrieval import SKUGallery
 from shelf_audit.image_pipeline import ImagePipeline
 encoder=load_sku_encoder(MODEL_PATHS['encoder']);gallery,meta=SKUGallery.load(MODEL_PATHS['gallery'],encoder.encoder_id)
 pipeline=ImagePipeline(RFDETRDetector(MODEL_PATHS['checkpoint'],MODEL_PATHS['metadata'],.2),encoder,gallery,meta['policy'],postprocess=read(MODEL_PATHS['postprocess']))
 pipeline.predict(Image.open(ROOT/'runs/fresh-adaptive/artifacts/examples/test_easy.jpg'))
 sources=[ROOT/p for p in ['runs/physical-lifecycle-sources-v1/mart/original.mp4','runs/fixed-video-candidate-v1/source.mp4','runs/physical-restock-source-v1/episode-000.mp4','runs/video-source/1_1_crop.mp4']]
 bench(pipeline,sources,'four_idle',90,.5)
finally:
 if server.poll() is None:server.terminate();server.wait(timeout=10)
 log.close()
