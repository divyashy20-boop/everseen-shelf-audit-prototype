"""Offline byte replay plus separately computed public-annotation accounting."""
from collections import Counter
import argparse
import io
import json
import ast
from pathlib import Path
import re
import zlib
from .fetch_gp180 import save
from .fetch_gp180_annotations import extract_members
from .run_gp180 import pinned,sha


class SavedRanges(io.RawIOBase):
    def __init__(self,root,records,total):
        super().__init__();self.pos=0;self.total=total
        self.parts=sorted([(r['start'],r['end'],pinned(root,r).read_bytes()) for r in records],key=lambda t:t[1]-t[0],reverse=True)
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        target=offset if whence==0 else self.pos+offset if whence==1 else self.total+offset if whence==2 else -1
        if not 0<=target<=self.total:raise ValueError('Saved archive seek out of bounds')
        self.pos=target;return target
    def read(self,size=-1):
        if size<0:raise ValueError('No unbounded saved archive read')
        end=min(self.total,self.pos+size);out=[]
        while self.pos<end:
            part=next((p for p in self.parts if p[0]<=self.pos<=p[1]),None)
            if part is None:raise ValueError('Archive image bytes were not downloaded')
            a,b,data=part;n=min(end-self.pos,b+1-self.pos)
            out.append(data[self.pos-a:self.pos-a+n]);self.pos+=n
        return b''.join(out)


def verify(bundle,output):
    bundle=Path(bundle);output=Path(output)
    if output.exists():raise ValueError('Preserve previous verification')
    index=json.loads((bundle/'evidence-index.json').read_text(encoding='utf-8'))
    for item in index['files']:pinned(bundle,item)
    provenance=json.loads((bundle/'provenance.json').read_text(encoding='utf-8'))
    for item in provenance:pinned(Path.cwd(),item)
    source,annotations=Path(index['source']),Path(index['annotations'])
    sm=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    am=json.loads((annotations/'manifest.json').read_text(encoding='utf-8'))
    assert sha(source/'manifest.json')==am['source_manifest_sha256']
    assert sha(source/'reference-archive-index.json')==am['source_index_sha256']
    expected={m['name']:{'uncompressed':m['bytes'],'crc32':m['crc32']} for m in am['members']}
    replay=extract_members(SavedRanges(annotations,am['archive_ranges'],sm['archive_bytes']),expected)
    for member in am['members']:
        payload=pinned(annotations,member).read_bytes()
        assert payload==replay[member['name']] and zlib.crc32(payload)==member['crc32']
    summary=json.loads((bundle/'summary.json').read_text(encoding='utf-8'));results=[]
    for case in ('s2_9','s4_46'):
        data=json.loads((bundle/f'{case}.json').read_text(encoding='utf-8'))
        graph=json.loads((source/'graphs'/f'{case}.json').read_text(encoding='utf-8'))
        expected_counts=Counter('gp180:'+graph['objects'][n['ogg']]['img_path'] for n in graph['graph'])
        rows=(annotations/'members/bb'/f'{case}.csv').read_text(encoding='utf-8').splitlines()
        observed=Counter('gp180:'+r.split(',',1)[0].split('/Training//',1)[1] for r in rows)
        target=[{'sku':s,'expected':expected_counts[s],'annotated':observed[s],
                 'shortfall':max(0,expected_counts[s]-observed[s]),'surplus':max(0,observed[s]-expected_counts[s])}
                for s in sorted(set(expected_counts)|set(observed))]
        assert data['comparison']['per_sku']==target
        listed=next(c for c in summary['cases'] if c['case']==case)
        assert {k:v for k,v in listed.items() if k!='case'}==data['comparison']
        assert len(data['annotations'])==len(rows)
        for number,(raw,annotation) in enumerate(zip(rows,data['annotations']),1):
            points=[ast.literal_eval(p) for p in re.findall(r'\[[^\]]+\]',raw)]
            assert len(points)==4
            assert annotation['row']==number
            assert annotation['pixel_xyxy']==[*points[0],*points[2]]
        assert len(data['graph']['horizontal_chains'])==len([n for n in graph['graph'] if n['w']==-1])
        assert data['graph']['expected']==dict(sorted(expected_counts.items()))
        assert data['comparison']['operational_events']==[]
        for trial in data['controlled_checks']:
            kinds={i['kind'] for i in trial['issues']}
            if trial['case']=='baseline':assert not kinds
            elif trial['case']=='one_removed':assert kinds&{'LOW_FACINGS','SHELF_STOCKOUT'}
            elif trial['case']=='groups_swapped':assert 'PLANOGRAM_ORDER' in kinds
            else:assert trial['state']['uncertain'] and not kinds&{'LOW_FACINGS','SHELF_STOCKOUT','PLANOGRAM_ORDER'}
        assert not data['shelf_image']['acquired'] and all(not r['acquired'] for r in data['reference_images'])
        results.append({'case':case,'expected':sum(expected_counts.values()),'annotated':sum(observed.values()),
                        'shortfall':sum(r['shortfall'] for r in target),'surplus':sum(r['surplus'] for r in target)})
    assert summary['operational_events']==0 and not summary['readiness']['neural_evaluation']
    report={'status':'PASS','verified_bundle_files':len(index['files']),'verified_provenance_files':len(provenance),
            'offline_extracted_members':len(replay),'cases':results,'controlled_checks':8,
            'scope':'Source-byte replay, independent labelled-count accounting and controlled issue expectations; no field accuracy'}
    save(output,report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--bundle',default='runs/gp180-benchmark-v1')
    p.add_argument('--output',default='runs/gp180-verification-v1.json');a=p.parse_args();verify(a.bundle,a.output)
