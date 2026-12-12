"""Bounded, revision-pinned extraction from the author's uncompressed test tar."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
import requests

BASE = 'https://huggingface.co/datasets/standard-cognition/RetailAction'
REVISION = '49cb590723db921a4bd5a38adea92f6abd3f7a00'


class RangeReader:
    def __init__(self, url, budget=48 * 1024**2):
        self.url, self.budget = url, budget
        self.used = 0
        self.start, self.data, self.total, self.etag = -1, b'', None, None
        self.requests = []

    def read(self, offset, size):
        if size < 0 or size > 12 * 1024**2:
            raise ValueError('Member exceeds sample budget')
        result = bytearray()
        while len(result) < size:
            pos = offset + len(result)
            if not self.start <= pos < self.start + len(self.data):
                end = pos + 1024**2 - 1
                if self.total is not None:
                    end = min(end, self.total - 1)
                if end < pos or self.used + end - pos + 1 > self.budget:
                    raise ValueError('Archive ended or network budget exceeded')
                r = requests.get(self.url, headers={'Range': f'bytes={pos}-{end}'},
                                 timeout=(10, 45), stream=True)
                try:
                    if r.status_code != 206:
                        raise ValueError('Server must honor bounded ranges')
                    span, total = r.headers.get('Content-Range', '').split('/')
                    if span != f'bytes {pos}-{end}':
                        raise ValueError('Returned range mismatch')
                    etag = r.headers.get('ETag')
                    if self.total is not None and (self.total != int(total) or self.etag != etag):
                        raise ValueError('Archive changed during extraction')
                    self.total, self.etag = int(total), etag
                    data = r.raw.read(end - pos + 2)
                    if len(data) != end - pos + 1:
                        raise ValueError('Range length mismatch')
                    self.start, self.data = pos, data
                    self.used += len(data)
                    self.requests.append({'start': pos, 'end': end,
                                          'sha256': hashlib.sha256(data).hexdigest()})
                finally:
                    r.close()
            at = pos - self.start
            result.extend(self.data[at:at + min(size - len(result), len(self.data) - at)])
        return bytes(result)


def fetch(output, sample_count=4):
    output = Path(output)
    if output.exists():
        raise ValueError('Use a fresh output; source evidence is immutable')
    if not 1 <= sample_count <= 8:
        raise ValueError('Expected one to eight samples')
    output.mkdir(parents=True)
    for name in ('README.md', 'LICENSE'):
        r = requests.get(f'{BASE}/raw/{REVISION}/{name}', timeout=30)
        r.raise_for_status()
        (output / name).write_bytes(r.content)
    (output / 'NOTICE.txt').write_text(
        'RetailAction by Standard.AI / Standard Cognition. Source: ' + BASE +
        '\nRevision: ' + REVISION + '\nSee LICENSE. Retain deidentification. '
        'Research sample, no reidentification.\n', encoding='utf-8')
    reader = RangeReader(f'{BASE}/resolve/{REVISION}/data/test.tar')
    selected, members, offset = [], [], 0
    while True:
        header = reader.read(offset, 512)
        if not any(header):
            raise ValueError('Archive ended before enough complete samples')
        entry = tarfile.TarInfo.frombuf(header, 'utf-8', 'surrogateescape')
        name = PurePosixPath(entry.name)
        payload_at = offset + 512
        offset = payload_at + ((entry.size + 511) // 512) * 512
        if entry.isfile() and name.name in ('rank0_video.mp4', 'rank1_video.mp4', 'metadata.json'):
            if (len(name.parts) != 3 or name.parts[0] != 'test' or
                    not name.parent.name.isdigit() or len(name.parent.name) != 6):
                raise ValueError('Unexpected archive path')
            sample = name.parent.name
            if sample not in selected and len(selected) < sample_count:
                selected.append(sample)
            if sample in selected:
                data = reader.read(payload_at, entry.size)
                target = output / 'samples' / sample / name.name
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    raise ValueError('Duplicate member')
                target.write_bytes(data)
                members.append({'path': str(target.relative_to(output)).replace('\\', '/'),
                                'archive_name': entry.name, 'size': entry.size,
                                'sha256': hashlib.sha256(data).hexdigest(),
                                'archive_payload_offset': payload_at})
        if len(selected) == sample_count and all(
                len([m for m in members if PurePosixPath(m['path']).parent.name == s]) == 3
                for s in selected):
            break
    manifest = {'dataset': BASE, 'revision': REVISION, 'split': 'test',
                'selection': 'First complete sample groups in author archive order; no model-driven selection',
                'samples': selected, 'members': members, 'archive_total_bytes': reader.total,
                'archive_etag': reader.etag, 'network_bytes': reader.used, 'ranges': reader.requests,
                'scope': 'Action labels, not SKU/catalog, shelf visibility, stock counts, or continuous-time truth'}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps({k: manifest[k] for k in ('revision', 'samples', 'network_bytes', 'scope')}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', required=True)
    p.add_argument('--samples', type=int, default=4)
    a = p.parse_args()
    fetch(a.output, a.samples)
