import argparse
import json
from pathlib import Path
from .domain import Detection, Zone, Catalog
from .scheduler import Scheduler
from .engine import audit, TemporalValidator
from .storage import EventStore


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def replay(config, frames, output):
    zones = [Zone(**z) for z in config["zones"]]
    if any(z.promotions for z in zones):
        raise ValueError('Scheduled promotions require DurableAuditSession with explicit time_origin_utc')
    if len({z.id for z in zones}) != len(zones):
        raise ValueError("duplicate zone IDs")
    scheduler, temporal = Scheduler(), TemporalValidator()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    store = EventStore(output / "events.sqlite")
    rows, events, calls = [], [], 0
    try:
        for f in frames:
            decision = scheduler.tick(f["timestamp"], f.get("motion", 0))
            state, emitted = [], []
            if not f.get("valid", False) or not decision["audit"]:
                if not f.get("valid", False) or f.get("motion", 0) >= scheduler.motion_threshold:
                    temporal.update(f["timestamp"], None)
            else:
                # Detections are observations from replay; missing is not equivalent to empty.
                if "detections" not in f:
                    raise ValueError("valid audit frame requires detections")
                issues, state = audit(zones, [Detection(**d) for d in f["detections"]], f.get("inventory", {}), f["timestamp"])
                emitted = temporal.update(f["timestamp"], None if any(s["uncertain"] for s in state) else issues)
            calls += int(decision["infer"])
            for e in emitted:
                e.update(store=config["store"], camera=config["camera"], planogram_version=config["version"])
                e["id"] = store.put(e)
            events.extend(emitted)
            rows.append({"timestamp": f["timestamp"], **decision, "zones": state, "events": emitted})
        (output / "trace.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        (output / "events.json").write_text(json.dumps(events, indent=2), encoding="utf-8")
        summary = {"input_frames": len(rows), "scheduled_detector_calls": calls, "events": len(events),
                   "open_alerts": len(temporal.active), "data_source": "synthetic/replayed observations; no model accuracy claim"}
        (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
    finally:
        store.close()


def main():
    parser = argparse.ArgumentParser(description="PS1 shelf audit MVP")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("replay")
    p.add_argument("--config", default="configs/demo.json")
    p.add_argument("--frames", default="data/demo.jsonl")
    p.add_argument("--output", default="runs/demo")
    p = sub.add_parser("retrieve")
    p.add_argument("--catalog", default="data/catalog.json")
    p.add_argument("--vector", default="1,0,0")
    args = parser.parse_args()
    if args.command == "replay":
        frames = [json.loads(line) for line in Path(args.frames).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        result = replay(read_json(args.config), frames, args.output)
    else:
        result = Catalog(read_json(args.catalog)).search([float(x) for x in args.vector.split(",")])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
