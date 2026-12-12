"""Exact per-SKU cosine retrieval and validation-only unknown rejection."""
import hashlib
import json
import math
from pathlib import Path


def file_sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


class SKUGallery:
    def __init__(self, embeddings, skus, encoder_id):
        import numpy as np
        values=np.asarray(embeddings,dtype=np.float32)
        if values.ndim!=2 or not len(values) or len(values)!=len(skus) or not np.isfinite(values).all():
            raise ValueError('Invalid gallery embeddings')
        norms=np.linalg.norm(values,axis=1,keepdims=True)
        if (norms<=0).any() or any(not str(s) for s in skus): raise ValueError('Empty SKU or zero vector')
        self.embeddings=values/norms
        self.skus=list(map(str,skus))
        self.classes=sorted(set(self.skus))
        self.groups=[np.flatnonzero(np.asarray(self.skus)==s) for s in self.classes]
        if len(self.classes)<2: raise ValueError('At least two SKUs required for ambiguity rejection')
        self.encoder_id=encoder_id

    def rank(self, embeddings):
        import numpy as np
        q=np.asarray(embeddings,dtype=np.float32)
        if q.ndim!=2 or q.shape[1]!=self.embeddings.shape[1] or not np.isfinite(q).all():
            raise ValueError('Invalid query embeddings')
        norms=np.linalg.norm(q,axis=1,keepdims=True)
        if (norms<=0).any(): raise ValueError('Zero query vector')
        reference=(q/norms)@self.embeddings.T
        scores=np.clip(np.stack([reference[:,g].max(axis=1) for g in self.groups],axis=1),-1,1)
        order=np.argsort(-scores,axis=1,kind='stable')
        return [{'candidates':[(self.classes[int(i)],float(row[i])) for i in ranked[:5]],
                 'best_score':float(row[ranked[0]]),'margin':float(row[ranked[0]]-row[ranked[1]]),
                 'sku_scores':{self.classes[int(i)]:float(row[i]) for i in ranked},
                 'ranking':[self.classes[int(i)] for i in ranked]} for row,ranked in zip(scores,order)]

    @staticmethod
    def decide_expected(ranked, policy, expected):
        """Match a bin's expected SKUs; other gallery SKUs remain negative controls.

        Do not force a single expected SKU into a name merely because the bin's
        planogram says it should be there. Keep global identity for misplacement.
        """
        expected = set(expected)
        scores = ranked['sku_scores']
        if not expected or not expected <= set(scores):
            raise ValueError('Expected SKUs must exist in the bound gallery')
        ordered = sorted(expected, key=lambda s: (-scores[s], s))
        best = ordered[0]
        competing = max(v for s,v in scores.items() if s != best)
        scoped = dict(ranked, candidates=[(s,scores[s]) for s in ordered],
                      best_score=scores[best], margin=scores[best]-competing)
        decision = SKUGallery.decide(scoped, policy)
        return dict(decision, expected_skus=ordered,
                    global_identity=SKUGallery.decide(ranked, policy),
                    scope='Expected SKU match with full-gallery competing evidence retained')

    @staticmethod
    def validate_policy(policy):
        if not isinstance(policy,dict) or not isinstance(policy.get('reject_all',False),bool):
            raise ValueError('Invalid rejection policy')
        if policy.get('reject_all'): return
        for key,upper,lower in [('threshold',1,-1),('margin',2,0)]:
            value=policy.get(key)
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not lower<=value<=upper:
                raise ValueError('Invalid rejection policy')

    @staticmethod
    def decide(ranked, policy):
        SKUGallery.validate_policy(policy)
        if policy.get('reject_all'):
            reason='no_validation_operating_point'
        elif ranked['best_score']<policy['threshold']:
            reason='low_similarity'
        elif ranked['margin']<policy['margin']:
            reason='ambiguous_skus'
        else:
            reason=None
        return {'sku':ranked['candidates'][0][0] if reason is None else None,
                'reason':reason,'candidates':ranked['candidates'],'similarity':ranked['best_score'],
                'margin':ranked['margin']}

    def save(self, path, records, policy):
        import numpy as np
        path=Path(path); path.mkdir(parents=True,exist_ok=True)
        if len(records)!=len(self.skus): raise ValueError('Gallery provenance length differs')
        np.savez_compressed(path/'gallery.npz',embeddings=self.embeddings,skus=np.asarray(self.skus))
        (path/'gallery.json').write_text(json.dumps({'schema_version':1,'encoder_id':self.encoder_id,
            'sha256':file_sha(path/'gallery.npz'),'dimension':self.embeddings.shape[1],
            'classes':self.classes,'records':records,'policy':policy},indent=2),encoding='utf-8')

    @classmethod
    def load(cls,path,encoder_id):
        import numpy as np
        path=Path(path); meta=json.loads((path/'gallery.json').read_text())
        if meta['schema_version']!=1 or meta['encoder_id']!=encoder_id:
            raise ValueError('Gallery encoder/preprocessing mismatch')
        if file_sha(path/'gallery.npz')!=meta['sha256']: raise ValueError('Gallery checksum mismatch')
        with np.load(path/'gallery.npz',allow_pickle=False) as data:
            gallery=cls(data['embeddings'],data['skus'].tolist(),encoder_id)
        if gallery.classes!=meta['classes'] or gallery.embeddings.shape[1]!=meta['dimension']:
            raise ValueError('Gallery label schema differs from metadata')
        if len(meta['records'])!=len(gallery.skus): raise ValueError('Gallery provenance length differs')
        cls.validate_policy(meta['policy'])
        return gallery,meta


def retrieval_metrics(ranked, labels, known, policy=None):
    if len(ranked)!=len(labels) or not labels: raise ValueError('Empty/mismatched evaluation')
    known=set(known)
    indices=[i for i,s in enumerate(labels) if s in known]
    unknown=[i for i,s in enumerate(labels) if s not in known]
    result={'queries':len(labels),'known_queries':len(indices),'unknown_queries':len(unknown)}
    if indices:
        positions=[ranked[i]['ranking'].index(labels[i])+1 for i in indices]
        result.update(top1=sum(p==1 for p in positions)/len(positions),
                      top5=sum(p<=5 for p in positions)/len(positions),
                      mrr=sum(1/p for p in positions)/len(positions))
    if policy is not None:
        accepted=[SKUGallery.decide(r,policy)['sku'] is not None for r in ranked]
        correct=sum(accepted[i] and ranked[i]['ranking'][0]==labels[i] for i in indices)
        accepted_known=sum(accepted[i] for i in indices)
        unknown_accept=sum(accepted[i] for i in unknown)
        total_accepted=sum(accepted)
        result.update(known_coverage=accepted_known/len(indices) if indices else None,
                      accepted_known_precision=correct/accepted_known if accepted_known else None,
                      accepted_overall_precision=correct/total_accepted if total_accepted else None,
                      unknown_false_accept=unknown_accept/len(unknown) if unknown else None,
                      known_false_reject=1-accepted_known/len(indices) if indices else None,
                      correct_known_coverage=correct/len(indices) if indices else None)
    return result


def calibrate_rejection(ranked, labels, known, min_precision=.95, max_unknown_accept=.05):
    """Predeclared grid and engineering targets; no test inputs accepted here."""
    if not any(s in known for s in labels) or not any(s not in known for s in labels):
        raise ValueError('Calibration needs both known and held-out validation SKUs')
    feasible=[]
    for threshold in (.3,.4,.5,.6,.65,.7,.75,.8,.85,.9,.95,.99):
        for margin in (0,.01,.02,.03,.05,.08,.1,.15,.2):
            policy={'threshold':threshold,'margin':margin,'reject_all':False}
            m=retrieval_metrics(ranked,labels,known,policy)
            if (m['accepted_known_precision'] is not None and m['accepted_known_precision']>=min_precision
                    and m['unknown_false_accept']<=max_unknown_accept):
                feasible.append((m['correct_known_coverage'],m['accepted_known_precision'],threshold,margin,policy,m))
    targets={'min_accepted_known_precision':min_precision,'max_unknown_false_accept':max_unknown_accept,
             'scope':'validation only; engineering targets, not calibrated business requirements'}
    if not feasible:
        policy={'threshold':1,'margin':1,'reject_all':True}
        return {'policy':policy,'status':'no feasible validation operating point','targets':targets,
                'validation':retrieval_metrics(ranked,labels,known,policy)}
    best=max(feasible,key=lambda v:v[:4])
    return {'policy':best[4],'status':'calibrated on validation','targets':targets,'validation':best[5]}
