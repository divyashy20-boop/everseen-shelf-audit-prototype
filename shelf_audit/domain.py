from dataclasses import dataclass, field
from math import isfinite, sqrt


def box(value):
    b = tuple(float(x) for x in value)
    if len(b) != 4 or not all(isfinite(x) and 0 <= x <= 1 for x in b) or b[0] >= b[2] or b[1] >= b[3]:
        raise ValueError("box must be normalized xyxy with positive area")
    return b


def iou(a, b):
    area = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    return area / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - area)


@dataclass
class Detection:
    bbox: tuple
    confidence: float
    sku: str | None = None
    angle: float | None = None

    def __post_init__(self):
        self.bbox = box(self.bbox)
        if not isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("invalid confidence")
        if self.angle is not None and not isfinite(self.angle):
            raise ValueError("invalid angle")


@dataclass
class Zone:
    id: str
    bbox: tuple
    kind: str = "SHELF"
    expected: dict = field(default_factory=dict)
    allowed: list = field(default_factory=list)
    priority: int = 1
    max_tilt: float = 25
    ordered: bool = True
    sequence: list = field(default_factory=list)
    order_direction: str = "left_to_right"
    order_x_tolerance: float = .02
    order_row_tolerance: float = .25
    promotions: list = field(default_factory=list)

    def __post_init__(self):
        self.bbox = box(self.bbox)
        if not self.id or self.priority < 1 or any(not isinstance(n, int) or n < 1 for n in self.expected.values()):
            raise ValueError("invalid zone configuration")
        from .planogram import validate_merchandising
        validate_merchandising(self)


def deduplicate(detections, threshold=0.8):
    kept = []
    for d in sorted(detections, key=lambda x: -x.confidence):
        if d.confidence >= 0.5 and all(iou(d.bbox, k.bbox) < threshold for k in kept):
            kept.append(d)
    return kept


def assign(d, zones, tolerance=0.015):
    x, y = (d.bbox[0]+d.bbox[2])/2, (d.bbox[1]+d.bbox[3])/2
    hits = [z for z in zones if z.bbox[0]-tolerance <= x <= z.bbox[2]+tolerance and z.bbox[1]-tolerance <= y <= z.bbox[3]+tolerance]
    # Boundary/overlap ambiguity is reviewable, never forced into a wrong zone.
    return hits[0].id if len(hits) == 1 else None


class Catalog:
    """Exact cosine search; scores are similarities, not probabilities."""
    def __init__(self, entries, threshold=0.8, margin=0.08):
        if not entries:
            raise ValueError("empty catalog")
        self.entries = [(sku, self.normalize(v)) for sku, v in entries]
        self.dimension = len(self.entries[0][1])
        if any(len(v) != self.dimension for _, v in self.entries):
            raise ValueError("inconsistent embedding dimensions")
        self.threshold, self.margin = threshold, margin

    @staticmethod
    def normalize(v):
        if not v or not all(isfinite(x) for x in v):
            raise ValueError("invalid embedding")
        norm = sqrt(sum(x*x for x in v))
        if norm == 0:
            raise ValueError("zero embedding")
        return [x/norm for x in v]

    def search(self, vector):
        q = self.normalize(vector)
        if len(q) != self.dimension:
            raise ValueError("embedding dimension mismatch")
        scores = {}
        for sku, v in self.entries:
            scores[sku] = max(scores.get(sku, -1), sum(a*b for a, b in zip(q, v)))
        ranked = sorted(scores.items(), key=lambda p: (-p[1], p[0]))
        gap = ranked[0][1] - (ranked[1][1] if len(ranked) > 1 else -1)
        return {"sku": ranked[0][0] if ranked[0][1] >= self.threshold and gap >= self.margin else None,
                "candidates": ranked[:5], "margin": gap}
