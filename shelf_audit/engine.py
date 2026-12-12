"""Audits consume trusted, quality-gated observations, never missing frames."""
from .domain import assign, deduplicate
from .planogram import effective_rule,order_evidence
from .occupancy import occupancy_evidence
from dataclasses import asdict


def audit(zones, detections, inventory, t, wall_time=None):
    buckets = {z.id: [] for z in zones}
    ambiguous = []
    for d in deduplicate(detections):
        target = assign(d, zones)
        (buckets[target] if target else ambiguous).append(d)
    issues, states = {}, []
    for z in zones:
        ds = buckets[z.id]
        rule=effective_rule(z,wall_time)
        expected=rule.get('expected',z.expected)
        counts = {sku: sum(d.sku == sku for d in ds) for sku in expected}
        unknown = any(d.sku is None for d in ds)
        # Unassigned objects near this zone can invalidate absence evidence.
        uncertain = unknown or any(not (d.bbox[2] < z.bbox[0]-.02 or d.bbox[0] > z.bbox[2]+.02 or d.bbox[3] < z.bbox[1]-.02 or d.bbox[1] > z.bbox[3]+.02) for d in ambiguous)
        # A weak box still represents potentially present stock; it cannot prove absence/order.
        uncertain=uncertain or any(d.confidence<.5 and min(d.bbox[2],z.bbox[2])>max(d.bbox[0],z.bbox[0])
                                   and min(d.bbox[3],z.bbox[3])>max(d.bbox[1],z.bbox[1]) for d in detections)
        layout=order_evidence(z,ds,rule,uncertain)
        uncertain=uncertain or rule['status']=='unknown' or layout['status']=='unknown'
        def add(kind, sku, severity, detail):
            key = f"{z.id}:{kind}:{sku or '*'}"
            issues[key] = {"zone": z.id, "kind": kind, "sku": sku, "priority": min(100, severity*z.priority), "detail": detail}
        for sku, minimum in expected.items():
            n = counts[sku]
            if n < minimum and not uncertain:
                kind = "SHELF_STOCKOUT" if n == 0 else "LOW_FACINGS"
                add(kind, sku, 30 if n == 0 else 15, {"visible_facings": n, "minimum": minimum})
                record = inventory.get(sku, {})
                age = t-record.get("observed_at", float("-inf"))
                if n == 0 and 0 <= age <= 300 and record.get("on_hand", 0) > 0:
                    add("INVENTORY_MISMATCH_REVIEW", sku, 25, {"on_hand": record["on_hand"], "note": "May be backroom stock; not proof of phantom inventory"})
        allowed = set(rule.get('allowed',[]))
        for sku in {d.sku for d in ds if d.sku and allowed and d.sku not in allowed and rule['status']=='known'}:
            add("MISPLACEMENT", sku, 15, {})
        if layout['status']=='violation':
            add("PLANOGRAM_ORDER",None,20,layout)
        if unknown:
            add("UNKNOWN_SKU", None, 5, {})
        # Tilt requires an orientation model or explicit observation; no bbox-ratio inference.
        tilted = sum(d.angle is not None and abs(d.angle) > z.max_tilt for d in ds)
        if z.ordered and tilted:
            add("DISORDER", None, 10, {"tilted_facings": tilted, "method": "orientation heuristic"})
        intervals = sorted((max(d.bbox[0], z.bbox[0]), min(d.bbox[2], z.bbox[2])) for d in ds)
        length, end = 0, z.bbox[0]
        for a, b in intervals:
            length += max(0, b-max(end, a))
            end = max(end, b)
        states.append({"zone": z.id, "kind": z.kind, "visible_facings": len(ds), "known_counts": counts,
                       "occupied_width_ratio": min(1, length/(z.bbox[2]-z.bbox[0])), "uncertain": uncertain})
        states[-1]['occupancy'] = occupancy_evidence(z, [asdict(d) for d in detections])
        if z.sequence or z.promotions:
            states[-1].update(planogram_rule=rule,order_evidence=layout)
    return issues, states


class TemporalValidator:
    def __init__(self, confirm_seconds=6, clear_seconds=3, max_gap=5):
        self.confirm_seconds, self.clear_seconds, self.max_gap = confirm_seconds, clear_seconds, max_gap
        self.pending, self.active, self.clearing = {}, {}, {}
        self.last = None

    def update(self, t, issues):
        if self.last is not None and t <= self.last:
            raise ValueError("audits must be time ordered")
        if self.last is not None and t-self.last > self.max_gap:
            self.pending.clear()
            self.clearing.clear()
        self.last = t
        events = []
        if issues is None:  # occluded, offline, blurry, interacting: unknown, never resolved
            self.pending.clear()
            self.clearing.clear()
            return events
        for key in list(self.pending):
            if key not in issues:
                del self.pending[key]
        for key, issue in issues.items():
            self.clearing.pop(key, None)
            if key in self.active:
                continue
            since, count = self.pending.get(key, (t, 0))
            self.pending[key] = (since, count+1)
            if count+1 >= 3 and t-since >= self.confirm_seconds:
                self.active[key] = issue
                events.append(dict(issue, key=key, status="OPEN", timestamp=t))
                del self.pending[key]
        for key in list(self.active):
            if key not in issues:
                since, count = self.clearing.get(key, (t, 0))
                self.clearing[key] = (since, count+1)
                if count+1 >= 2 and t-since >= self.clear_seconds:
                    events.append(dict(self.active.pop(key), key=key, status="RESOLVED", timestamp=t))
                    del self.clearing[key]
        return sorted(events, key=lambda e: -e["priority"])

    def update_presence(self, t, supported):
        """Clear only active count tasks with positive lower-bound evidence.

        Partial evidence cannot open tasks or clear placement/disorder issues.
        Every unsupported active task loses its unfinished recovery window.
        """
        if self.last is not None and t <= self.last:
            raise ValueError('audits must be time ordered')
        if self.last is not None and t-self.last > self.max_gap:
            self.clearing.clear()
        self.last = t
        self.pending.clear()
        events = []
        for key, issue in list(self.active.items()):
            proof = supported.get(issue.get('sku'))
            if issue['kind'] not in ('SHELF_STOCKOUT','LOW_FACINGS') or proof is None:
                self.clearing.pop(key,None)
                continue
            since,count = self.clearing.get(key,(t,0))
            self.clearing[key] = (since,count+1)
            if count+1 >= 2 and t-since >= self.clear_seconds:
                del self.active[key]
                self.clearing.pop(key,None)
                events.append(dict(issue,key=key,status='RESOLVED',timestamp=t,
                    reason='confirmed_known_presence_lower_bound',presence_evidence=proof))
        return sorted(events,key=lambda e:-e['priority'])
