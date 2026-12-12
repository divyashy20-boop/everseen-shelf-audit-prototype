"""Prepare a deterministic research subset of the split-preserving SKU110K mirror."""
import hashlib
import json
import math
import random
import shutil
from pathlib import Path


def yolo_box(line, width, height):
    parts = line.split()
    if len(parts) != 5 or parts[0] != "0":
        raise ValueError("Expected generic product class 0 and four YOLO coordinates")
    cx, cy, bw, bh = map(float, parts[1:])
    if not all(math.isfinite(v) for v in (cx, cy, bw, bh)) or bw <= 0 or bh <= 0:
        raise ValueError("Invalid YOLO coordinates")
    a, b, c, d = cx-bw/2, cy-bh/2, cx+bw/2, cy+bh/2
    if min(a, b) < -0.002 or max(c, d) > 1.002:
        raise ValueError("Box substantially outside image")
    a, b, c, d = max(0, a), max(0, b), min(1, c), min(1, d)
    if a >= c or b >= d:
        raise ValueError("Empty clipped box")
    return [a*width, b*height, (c-a)*width, (d-b)*height]


def prepare_subset(source, destination, limits=None, seed=42):
    from PIL import Image
    source, destination = Path(source), Path(destination)
    limits = limits or {"train": 128, "valid": 24, "test": 24}
    manifest = {"seed": seed, "source": "thedatasith/sku110k-annotations",
                "original_source": "https://github.com/eg4000/SKU110K_CVPR19",
                "usage": "academic/non-commercial research", "splits": {},
                "selection": "seeded shuffle within each original split; first valid images",
                "exclusions": []}
    hashes, names = {}, set()
    for split, raw in (("train", "train"), ("valid", "val"), ("test", "test")):
        available = sorted((source / "images" / raw).glob("*.jpg"))
        if len(available) < limits[split]:
            raise ValueError(f"Insufficient {raw} images: {len(available)}")
        selected = available.copy()
        random.Random(seed).shuffle(selected)
        output = destination / split
        output.mkdir(parents=True, exist_ok=True)
        images, annotations, records = [], [], []
        for image in selected:
            if len(images) == limits[split]:
                break
            label = source / "labels" / raw / (image.stem + ".txt")
            if not label.exists():
                raise ValueError(f"Missing label: {image.name}")
            with Image.open(image) as im:
                width, height = im.size
                im.verify()
            label_text = label.read_text(encoding="utf-8-sig")
            boxes = []
            row, line = 0, ''
            try:
                for row, line in enumerate(label_text.splitlines(), 1):
                    if line.strip():
                        boxes.append(yolo_box(line, width, height))
                if not boxes:
                    raise ValueError("Unexpected empty product labels")
            except ValueError as error:
                manifest['exclusions'].append({'split': raw, 'image': image.name,
                                               'reason': str(error), 'row': row,
                                               'annotation': line[:200]})
                continue
            image_hash = hashlib.sha256(image.read_bytes()).hexdigest()
            if image.name in names or image_hash in hashes:
                raise ValueError(f"Duplicate selected image: {image.name}")
            names.add(image.name)
            hashes[image_hash] = split
            i = len(images)+1
            images.append({"id": i, "file_name": image.name, "width": width, "height": height})
            for box in boxes:
                annotations.append({"id": len(annotations)+1, "image_id": i, "category_id": 1,
                                    "bbox": box, "area": box[2]*box[3], "iscrowd": 0})
            shutil.copy2(image, output / image.name)
            records.append({"file": image.name, "sha256": image_hash,
                            "label_sha256": hashlib.sha256(label_text.encode()).hexdigest(), "objects": len(boxes)})
        if len(images) != limits[split]:
            raise ValueError(f'Insufficient valid annotations in {raw}: {len(images)}')
        coco = {"info": {"description": "PS1 SKU110K research smoke subset"}, "licenses": [],
                "images": images, "annotations": annotations,
                "categories": [{"id": 1, "name": "product", "supercategory": "product"}]}
        (output / "_annotations.coco.json").write_text(json.dumps(coco), encoding="utf-8")
        manifest["splits"][split] = {"images": len(images), "objects": len(annotations),
                                     "original_split": raw, "records": records}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
