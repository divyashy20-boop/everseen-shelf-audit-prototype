"""Estimate front-facing visible shelf-space fill; never estimate hidden units.

This add-on consumes the per-zone states returned by ``engine.audit``. It does
not change ``engine.audit`` or the existing SKU/facing decision rules. A zone
must have explicit current visibility evidence before its fill can open or
resolve a LOW_FILL task.
"""
from collections.abc import Mapping
from math import isfinite

from .engine import TemporalValidator


def _finite_number(name, value):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def threshold_from_lead_time(units_per_hour, refill_minutes, capacity_units, safety=1.2):
    """Return an assumed low-fill threshold from demand and refill lead time.

    Inputs must be finite. They are assumptions or POS-derived values, not
    measurements of hidden inventory. The result is capped at 1.0.
    """
    rate = _finite_number("units_per_hour", units_per_hour)
    minutes = _finite_number("refill_minutes", refill_minutes)
    capacity = _finite_number("capacity_units", capacity_units)
    margin = _finite_number("safety", safety)
    if rate < 0 or minutes <= 0 or capacity <= 0 or margin < 1:
        raise ValueError("invalid lead-time inputs")
    return min(1.0, rate * (minutes / 60) * margin / capacity)


def estimate_baseline(readings, top_fraction=0.25):
    """Estimate full front-facing fill from the highest valid measurements.

    This estimates a typical freshly-restocked visible width ratio. It is not a
    unit count or a measure of product stacked behind the front row.
    """
    fraction = _finite_number("top_fraction", top_fraction)
    if not 0 < fraction <= 1:
        raise ValueError("top_fraction must be in (0, 1]")
    values = []
    for reading in readings:
        if isinstance(reading, bool):
            continue
        try:
            value = float(reading)
        except (TypeError, ValueError, OverflowError):
            continue
        if isfinite(value) and 0 < value <= 1:
            values.append(value)
    values.sort()
    if not values:
        raise ValueError("no valid readings")
    top = values[-max(1, int(len(values) * fraction)):]
    return sum(top) / len(top)


class FillMonitor:
    """Emit temporally confirmed LOW_FILL events for explicitly visible zones.

    ``rules`` maps zone IDs to ``min_fill``, optional ``clear_fill``,
    ``full_baseline`` and optional ``priority``. ``zone_visibility`` passed to
    :meth:`update` must explicitly map a zone to ``True`` for evidence to be
    usable. Missing, false, or unknown visibility holds active tasks and cannot
    open new ones. ``view_valid=False`` holds all zones (for example, on blur,
    camera motion, or a frame-wide obstruction).

    Fill is the union of detected product-box horizontal intervals divided by
    the zone width, normalized by ``full_baseline``. It describes estimated
    front-facing visible shelf space, not total units or stock behind the front
    row. Geometry must be source-bound and perspective-corrected where needed.
    """

    def __init__(self, rules, confirm_seconds=6, clear_seconds=3):
        if not isinstance(rules, Mapping):
            raise ValueError("rules must map zone IDs to fill rules")
        self.rules = {}
        for zone, rule in rules.items():
            if not isinstance(rule, Mapping):
                raise ValueError(f"invalid fill rule for zone {zone}")
            try:
                low = _finite_number("min_fill", rule["min_fill"])
                clear = _finite_number("clear_fill", rule.get("clear_fill", min(1.0, low + 0.15)))
                base = _finite_number("full_baseline", rule.get("full_baseline", 1.0))
                multiplier = _finite_number("priority", rule.get("priority", 1))
            except KeyError as exc:
                raise ValueError(f"missing {exc.args[0]} for zone {zone}") from exc
            if not 0 < low < clear <= 1 or not 0 < base <= 1 or multiplier <= 0:
                raise ValueError(f"invalid fill rule for zone {zone}")
            self.rules[zone] = (low, clear, base, multiplier)

        confirm = _finite_number("confirm_seconds", confirm_seconds)
        clear_for = _finite_number("clear_seconds", clear_seconds)
        if confirm <= 0 or clear_for <= 0:
            raise ValueError("confirmation and clearing durations must be positive")
        self.validator = TemporalValidator(confirm, clear_for)
        self.last_fill = {}

    def relative_fill(self, zone_id, occupied_width_ratio):
        """Normalize an engine width ratio by the zone's full baseline."""
        if zone_id not in self.rules:
            raise ValueError(f"no fill rule for zone {zone_id}")
        ratio = _finite_number("occupied_width_ratio", occupied_width_ratio)
        if not 0 <= ratio <= 1:
            raise ValueError("occupied_width_ratio must be in [0, 1]")
        baseline = self.rules[zone_id][2]
        return min(1.0, ratio / baseline)

    def update(self, t, states, view_valid=True, zone_visibility=None):
        """Consume ``engine.audit`` states and return OPEN/RESOLVED events.

        ``zone_visibility`` is a required evidence map in practice: only an
        explicit ``True`` makes that zone observable. Missing keys, ``False``
        and ``None`` mean unknown. ``states`` missing a configured zone or
        containing duplicate states for a zone also fails closed for that zone.
        """
        timestamp = _finite_number("timestamp", t)
        if view_valid is not True:
            return self.validator.update(timestamp, None)
        if zone_visibility is None:
            zone_visibility = {}
        if not isinstance(zone_visibility, Mapping):
            raise ValueError("zone_visibility must map zone IDs to visibility states")

        state_by_zone = {}
        duplicate_zones = set()
        for state in states:
            zone = state.get("zone")
            if zone in state_by_zone:
                duplicate_zones.add(zone)
            else:
                state_by_zone[zone] = state

        issues = {}
        for zone, (low, clear, _, multiplier) in self.rules.items():
            key = f"{zone}:LOW_FILL:*"
            state = state_by_zone.get(zone)
            active = key in self.validator.active

            # A missing/duplicate state, unknown visibility, or uncertain audit
            # state holds an active task and clears pending confirmation.
            if (state is None or zone in duplicate_zones
                    or zone_visibility.get(zone) is not True
                    or state.get("uncertain") is not False):
                if active:
                    issues[key] = self.validator.active[key]
                continue

            fill = self.relative_fill(zone, state.get("occupied_width_ratio"))
            self.last_fill[zone] = fill
            if fill < (clear if active else low):
                severity = 40 if fill <= low / 2 else 20
                issues[key] = {
                    "zone": zone,
                    "kind": "LOW_FILL",
                    "sku": None,
                    "priority": min(100, severity * multiplier),
                    "detail": {
                        "fill_percent": round(fill * 100, 1),
                        "open_below_percent": round(low * 100, 1),
                        "clear_above_percent": round(clear * 100, 1),
                        "scope": "front-facing visible space, not unit count",
                    },
                }
        return self.validator.update(timestamp, issues)
