# Front-facing shelf fill monitor

`FillMonitor` is an additive prototype in `shelf_audit.fill_monitor`. It consumes the per-zone states returned by `shelf_audit.engine.audit` and emits `LOW_FILL` events through the existing `TemporalValidator`. It does not change `engine.audit`, existing count/facing issues, or the dashboard.

## Meaning

`occupied_width_ratio` is the union of detected product bounding-box x intervals divided by the normalized width of a zone. `relative_fill = occupied_width_ratio / full_baseline`, capped at 1.0. This estimates front-facing visible shelf width only. It is not a unit count and cannot measure products stacked behind the visible row. Perspective and zone geometry must be validated against the source camera. A gap may mean low visible facing, pull-forward opportunity, missing products, or a detector miss; this monitor alone cannot distinguish those causes.

## Safety contract

- A zone needs an explicit `zone_visibility[zone_id] is True` on each update to supply evidence. Missing/false/unknown per-zone visibility cannot open a task and holds an already open task.
- `view_valid=False` holds all zones, for frame-wide obstruction, blur or camera motion.
- An audit state must exist uniquely for the zone and have `uncertain is False`; uncertain, missing or duplicate states hold an active task and cannot open a new one.
- Low fill uses `min_fill`; an open task clears only above `clear_fill` (hysteresis).
- The existing temporal validator requires at least three low readings across six seconds to open, and at least two clear readings across three seconds to resolve.
- Numeric thresholds, measurements and timestamps must be finite. Invalid values raise `ValueError`.
- Any threshold derived from demand, refill lead time, capacity or safety margin is an assumed/POS-derived policy input, not an image measurement.

## Example

```python
from shelf_audit.fill_monitor import FillMonitor

monitor = FillMonitor({
    "A2": {"min_fill": 0.30, "clear_fill": 0.50, "full_baseline": 0.85}
})
issues, states = audit(zones, detections, inventory, timestamp)
events = monitor.update(
    timestamp,
    states,
    view_valid=frame_quality_ok,
    zone_visibility={"A2": visibility_for_a2_is_clear},
)
```

`zone_visibility` must come from a source-bound visibility review/detector for the current observation; do not set every zone visible by default. This module is not connected to `image_to_audit` or a production alert service. The selected thresholds and baseline need store-specific evidence and calibration before operational use.

## Tests

Run from the repository root:

```powershell
.\.venv-gpu\Scripts\python.exe -m unittest tests.test_fill_monitor -v
```

The tests exercise threshold arithmetic, baseline estimation, overlap union, temporal open/resolve, hysteresis, uncertainty, frame-wide and per-zone visibility holds, malformed states, and non-finite values.
