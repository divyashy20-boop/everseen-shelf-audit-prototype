"""Convert official SKU-110K CSV annotations to COCO; no data download."""
import argparse
import csv
import json
from pathlib import Path


def convert(source, destination):
    images, annotations = {}, []
    with open(source, encoding="utf-8-sig", newline="") as handle:
        for row in csv.reader(handle):
            if not row:
                continue
            if len(row) != 8:
                raise ValueError("Expected image,x1,y1,x2,y2,class,width,height")
            name, x1, y1, x2, y2, label, width, height = row
            x1,y1,x2,y2 = map(float,(x1,y1,x2,y2))
            width,height = int(width),int(height)
            if not 0 <= x1 < x2 <= width or not 0 <= y1 < y2 <= height:
                raise ValueError(f"Invalid bounds in {name}")
            if name not in images:
                images[name] = {"id":len(images)+1,"file_name":name,"width":width,"height":height}
            elif (images[name]["width"],images[name]["height"]) != (width,height):
                raise ValueError("Image dimensions disagree")
            annotations.append({"id":len(annotations)+1,"image_id":images[name]["id"],"category_id":1,
                                "bbox":[x1,y1,x2-x1,y2-y1],"area":(x2-x1)*(y2-y1),"iscrowd":0})
    result = {"images":list(images.values()),"annotations":annotations,"categories":[{"id":1,"name":"product"}],
              "info":{"description":"SKU-110K research-only conversion; preserve official split membership"}}
    Path(destination).write_text(json.dumps(result),encoding="utf-8")
    return len(images), len(annotations)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("output")
    a=p.parse_args()
    print(convert(a.csv,a.output))
