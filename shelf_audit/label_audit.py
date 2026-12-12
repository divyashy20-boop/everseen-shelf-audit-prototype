"""Compare original-format SKU110K CSV rows with a YOLO mirror without repairing labels."""
from collections import Counter, defaultdict
import csv
import math


def clip_xyxy(box, width, height):
    """Clip actual corners, retaining the original target and visible-area fraction.

    A diagnostic proposal, not authorization to alter benchmark labels. Fully
    invisible, nonpositive and malformed boxes require separate review.
    """
    if len(box)!=4 or width<=0 or height<=0:
        raise ValueError('Invalid box shape or image dimensions')
    a,b,c,d=map(float,box)
    if not all(math.isfinite(v) for v in (a,b,c,d,width,height)) or not (a<c and b<d):
        raise ValueError('Non-finite or nonpositive box')
    clipped=(max(0,min(width,a)),max(0,min(height,b)),
             max(0,min(width,c)),max(0,min(height,d)))
    x1,y1,x2,y2=clipped
    if x1>=x2 or y1>=y2:
        raise ValueError('Box has no visible area inside image')
    return {'original_xyxy':[a,b,c,d],'clipped_xyxy':list(clipped),
            'changed':clipped!=(a,b,c,d),
            'visible_area_fraction':(x2-x1)*(y2-y1)/((c-a)*(d-b))}


def _csv_rows(path):
    with open(path,encoding='utf-8-sig',newline='') as handle:
        yield from csv.reader(handle)


def scan_csv(path, wanted):
    selected=defaultdict(list)
    totals=Counter()
    names=set()
    dimensions={}
    for line_number, row in enumerate(_csv_rows(path),1):
        if not row: continue
        if len(row)!=8:
            raise ValueError(f'Invalid CSV shape at line {line_number}')
        name,*rest=row
        x1,y1,x2,y2=map(float,rest[:4])
        label=rest[4]
        width,height=map(int,rest[5:])
        if width<=0 or height<=0 or not all(math.isfinite(v) for v in (x1,y1,x2,y2)):
            raise ValueError(f'Invalid CSV numbers at line {line_number}')
        if label!='object':
            raise ValueError(f'Unexpected CSV class at line {line_number}: {label}')
        if name in dimensions and dimensions[name]!=(width,height):
            raise ValueError(f'Conflicting dimensions for {name}')
        dimensions[name]=(width,height)
        names.add(name)
        totals['boxes']+=1
        if not (x1<x2 and y1<y2): totals['nonpositive_boxes']+=1
        if not (0<=x1<x2<=width and 0<=y1<y2<=height): totals['invalid_bounds_boxes']+=1
        if name in wanted:
            selected[name].append({'xyxy':(x1,y1,x2,y2),'width':width,'height':height})
    totals['images']=len(names)
    return dict(selected),dict(totals)


def parse_yolo_raw(text, width, height):
    boxes=[]
    for line in text.splitlines():
        if not line.strip(): continue
        parts=line.split()
        if len(parts)!=5 or parts[0]!='0':
            raise ValueError('Expected mirror class 0 with four coordinates')
        cx,cy,bw,bh=map(float,parts[1:])
        if not all(math.isfinite(v) for v in (cx,cy,bw,bh)):
            raise ValueError('Non-finite mirror coordinates')
        boxes.append(((cx-bw/2)*width,(cy-bh/2)*height,
                      (cx+bw/2)*width,(cy+bh/2)*height))
    return boxes


def compare_image(rows, mirror_text, actual_size=None):
    if not rows: raise ValueError('Image missing from original-format CSV')
    width,height=rows[0]['width'],rows[0]['height']
    if any((r['width'],r['height'])!=(width,height) for r in rows):
        raise ValueError('CSV image dimensions disagree')
    original=[r['xyxy'] for r in rows]
    mirror=parse_yolo_raw(mirror_text,width,height)
    expected=[]
    for x1,y1,x2,y2 in original:
        # Reproduce the documented mirror transformation for comparison only.
        cx=min(1,(x1+x2)/2/width); cy=min(1,(y1+y2)/2/height)
        bw=min(1,(x2-x1)/width); bh=min(1,(y2-y1)/height)
        expected.append(((cx-bw/2)*width,(cy-bh/2)*height,
                         (cx+bw/2)*width,(cy+bh/2)*height))
    def canonical(boxes):
        # 1e-4 pixel precision tolerates floating-point serialization, not shifted boxes.
        return Counter(tuple(round(v,4) for v in b) for b in boxes)
    def invalid(boxes):
        return sum(not (-1e-6<=a<c<=width+1e-6 and -1e-6<=b<d<=height+1e-6) for a,b,c,d in boxes)
    raw,converted=canonical(original),canonical(mirror)
    return {'original_count':len(original),'mirror_count':len(mirror),
            'counts_match':len(original)==len(mirror),
            'raw_coordinates_match':raw==converted,
            'matches_published_conversion':canonical(expected)==converted,
            'missing_raw_boxes':sum((raw-converted).values()),
            'extra_raw_boxes':sum((converted-raw).values()),
            'original_invalid_boxes':invalid(original),'mirror_invalid_boxes':invalid(mirror),
            'original_dimensions':[width,height],
            'image_dimensions_match':None if actual_size is None else tuple(actual_size)==(width,height)}
