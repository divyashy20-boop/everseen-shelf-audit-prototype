"""Measure the selected four-view64-photo research recognizer, outside runtime defaults."""
import time,subprocess
import numpy as np
from PIL import Image
from experiments.evidence_batch.stream_test import OUT,setup,bench,save
from experiments.end_to_end.photo_video import ROOT,MODEL_PATHS,read,file_sha
from shelf_audit.sku_retrieval import SKUGallery
class Top3Gallery(SKUGallery):
 def rank(self,embeddings):
  q=np.asarray(embeddings,np.float32);q=q/np.linalg.norm(q,axis=1,keepdims=True)
  similarities=q@self.embeddings.T
  scores=np.clip(np.stack([np.partition(similarities[:,g],-3,axis=1)[:,-3:].mean(1) for g in self.groups],axis=1),-1,1)
  order=np.argsort(-scores,axis=1,kind='stable')
  return [{'candidates':[(self.classes[int(i)],float(row[i])) for i in ranked[:5]],'best_score':float(row[ranked[0]]),'margin':float(row[ranked[0]]-row[ranked[1]]),'sku_scores':{self.classes[int(i)]:float(row[i]) for i in ranked},'ranking':[self.classes[int(i)] for i in ranked]} for row,ranked in zip(scores,order)]
def main():
 selection=read(ROOT/'runs/evidence-batch-v1/kaggle64-download/artifacts/selection.json')['winner']
 if selection['gallery']!='top3mean64':raise ValueError('Only frozen selected top3mean64 profile supported here')
 gallerypath=ROOT/'runs/evidence-batch-v1/kaggle64-download/artifacts/gallery64'
 save(OUT/'gallery64-capacity-protocol.json',{'scope':'Measured latency of selected larger research gallery under Simulated4 public RTSP inputs; no product-accuracy truth or real live-camera claim','seconds':90,'target_infer_hz':.5,'query_method':selection['query'],'selected':selection,'gallery_sha256':file_sha(gallerypath/'gallery.npz'),'code_sha256':file_sha(__file__),'runtime_defaults_changed':False})
 exe,config=setup();hidden=getattr(subprocess,'CREATE_NO_WINDOW',0);log=(OUT/'gallery64-server.log').open('w');server=subprocess.Popen([str(exe),str(config)],stdout=log,stderr=log,creationflags=hidden)
 try:
  time.sleep(2)
  if server.poll() is not None:raise RuntimeError('RTSP server failed')
  from shelf_audit.vision import RFDETRDetector
  from shelf_audit.sku_projection import load_sku_encoder
  from shelf_audit.image_pipeline import ImagePipeline
  encoder=load_sku_encoder(MODEL_PATHS['encoder']);gallery,meta=Top3Gallery.load(gallerypath,encoder.encoder_id)
  policy=read(MODEL_PATHS['postprocess']);policy['identity']={'min_detector_confidence':selection['confidence'],'sku_policy':{'threshold':selection['threshold'],'margin':selection['margin']}};policy['query_method']=selection['query']
  pipeline=ImagePipeline(RFDETRDetector(MODEL_PATHS['checkpoint'],MODEL_PATHS['metadata'],.2),encoder,gallery,meta['policy'],postprocess=policy)
  pipeline.predict(Image.open(ROOT/'runs/fresh-adaptive/artifacts/examples/test_easy.jpg'))
  sources=[ROOT/p for p in ['runs/physical-lifecycle-sources-v1/mart/original.mp4','runs/fixed-video-candidate-v1/source.mp4','runs/physical-restock-source-v1/episode-000.mp4','runs/video-source/1_1_crop.mp4']]
  bench(pipeline,sources,'four_gallery64',90,.5)
 finally:
  if server.poll() is None:server.terminate();server.wait(timeout=10)
  log.close()
if __name__=='__main__':main()
