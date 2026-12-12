"""Diagnose validation only; never load held-out test embeddings."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from shelf_audit.sku_retrieval import SKUGallery


def main():
    root=Path(__file__).resolve().parents[2]; artifacts=root/'runs/sku-retrieval/artifacts'
    manifest=json.loads((artifacts/'data_manifest.json').read_text())
    calibration=json.loads((artifacts/'calibration.json').read_text())
    encoder=json.loads((artifacts/'encoder/encoder.json').read_text())
    gallery,_=SKUGallery.load(artifacts/'gallery_open',encoder['encoder_id'])
    with np.load(artifacts/'embeddings.npz',allow_pickle=False) as data:
        ranked=gallery.rank(data['validation'])
    confusion=Counter(); failures=Counter(); levels={}; correct=[]; wrong=[]; known=set(manifest['known'])
    for record,rank in zip(manifest['validation'],ranked):
        decision=SKUGallery.decide(rank,calibration['policy'])
        if record['sku'] not in known: continue
        right=rank['ranking'][0]==record['sku']
        (correct if right else wrong).append({'similarity':rank['best_score'],'margin':rank['margin']})
        if not right: confusion[(record['sku'],rank['ranking'][0])]+=1
        if right and decision['sku'] is None: failures[decision['reason']]+=1
        bucket=levels.setdefault(record['level'],{'known':0,'right_nearest':0})
        bucket['known']+=1; bucket['right_nearest']+=int(right)
    result={'source':'validation only','known_queries':len(correct)+len(wrong),'right_nearest':len(correct),
        'wrong_nearest':len(wrong),'correct_but_rejected':dict(failures),
        'score_summary':{name:{key:float(np.median([r[key] for r in rows])) for key in ('similarity','margin')}
                         for name,rows in [('correct',correct),('wrong',wrong)]},
        'levels':levels,'most_frequent_confusions':[{'true':a,'nearest':b,'count':n,
            'true_category':manifest['category_names'][a],'nearest_category':manifest['category_names'][b]}
            for (a,b),n in confusion.most_common(15)],
        'interpretation':'Many known queries are wrongly ranked or fail distinct-SKU separation. Expanded reference views and supervised metric adaptation are hypotheses to validate, not proven causes.'}
    output=root/'runs/sku-adaptation'; output.mkdir(exist_ok=True)
    (output/'validation_diagnosis.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
