"""Acquire source-pinned original public videos, without executing repository code."""
import hashlib
import json
import urllib.request
from PIL import Image, ImageDraw
import av
from experiments.end_to_end.photo_video import ROOT, save, file_sha

OUT = ROOT / 'runs/physical-lifecycle-sources-v1'
CANDIDATES = [
    ('mart', 'mzeshanqaisar/camera-inventory-system', 'test.mp4'),
    ('shelf', 'Sara12-2/Smart_Retail_Shelf_Monitoring_with_YOLOv8', 'sample_video.mp4'),
    ('fridge', 'itaim18/PI-AI-fridge', 'assets/demo.mp4'),
]


def fetch(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'PS1-public-physical-validation'})
    with urllib.request.urlopen(req, timeout=40) as response:
        return response.read()


def run():
    if OUT.exists():
        raise ValueError('Preserve existing acquisition; use a new destination')
    OUT.mkdir()
    save(OUT / 'acquisition-plan.json', {'candidates': CANDIDATES,
        'selection': 'Inspect three specifically discovered original demo recordings before any model output. No model-based source selection.',
        'max_bytes_each': 100_000_000, 'harness_sha256': file_sha(__file__),
        'scope': 'Public recording inspection. No stock labels, complete positive event sequence or license grant inferred from repository descriptions.'})
    records = []
    for name, repo, path in CANDIDATES:
        dest = OUT / name
        dest.mkdir()
        info = json.loads(fetch('https://api.github.com/repos/' + repo))
        commit = json.loads(fetch('https://api.github.com/repos/' + repo + '/commits/' + info['default_branch']))
        revision = commit['sha']
        tree = json.loads(fetch('https://api.github.com/repos/' + repo + '/git/trees/' + revision + '?recursive=1'))
        blob = next(r for r in tree['tree'] if r['path'] == path)
        assert blob['size'] < 100_000_000
        url = 'https://raw.githubusercontent.com/' + repo + '/' + revision + '/' + path
        data = fetch(url)
        assert len(data) == blob['size']
        assert hashlib.sha1(('blob ' + str(len(data)) + '\0').encode() + data).hexdigest() == blob['sha']
        video = dest / 'original.mp4'
        video.write_bytes(data)
        images = []
        pts = []
        next_sample = 0.
        with av.open(video) as container:
            stream = container.streams.video[0]
            width, height, rate = stream.width, stream.height, str(stream.average_rate)
            for frame in container.decode(video=0):
                t = float(frame.pts * frame.time_base)
                pts.append(t)
                if t >= next_sample:
                    im = frame.to_image().convert('RGB')
                    filename = f'{t:09.3f}.png'
                    im.save(dest / filename)
                    images.append((t, im.copy(), filename))
                    next_sample = t + 2.
        sheets = []
        for start in range(0, len(images), 30):
            selected = images[start:start+30]
            canvas = Image.new('RGB', (5*384, ((len(selected)+4)//5)*240), '#f0f0f0')
            draw = ImageDraw.Draw(canvas)
            for i, (t, im, _) in enumerate(selected):
                im.thumbnail((380, 210))
                x, y = (i%5)*384, (i//5)*240
                canvas.paste(im, (x, y+24))
                draw.text((x+4, y+4), f'{name}: {t:.3f}s ORIGINAL', fill='black')
            filename = f'contact-{start//30:02d}.jpg'
            canvas.save(dest / filename, quality=92)
            sheets.append(filename)
        record = {'name': name, 'repository': 'https://github.com/' + repo, 'revision': revision,
                  'path': path, 'url': url, 'git_blob_sha1': blob['sha'], 'sha256': file_sha(video),
                  'bytes': len(data), 'width': width, 'height': height, 'fps': rate,
                  'original_frames': len(pts), 'first_pts': pts[0], 'last_pts': pts[-1],
                  'license_metadata': info.get('license'), 'snapshots': [r[2] for r in images],
                  'contact_sheets': sheets, 'status': 'UNLABELLED_NOT_MODEL_EVALUATED'}
        save(dest / 'source.json', record)
        save(dest / 'timestamps.json', pts)
        records.append(record)
        print(json.dumps({k: record[k] for k in ('name','original_frames','last_pts','width','height','contact_sheets')}, ensure_ascii=True), flush=True)
    save(OUT / 'sources.json', records)


if __name__ == '__main__':
    run()
