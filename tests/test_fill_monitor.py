import math
import unittest

from shelf_audit.domain import Detection, Zone
from shelf_audit.engine import audit
from shelf_audit.fill_monitor import FillMonitor, estimate_baseline, threshold_from_lead_time

ZONE = Zone("A2", (0.1, 0.2, 0.9, 0.8))
BASE = 10 * 0.07 / 0.8


def dets(n):
    return [Detection((0.1 + i * 0.08, 0.3, 0.1 + i * 0.08 + 0.07, 0.7), 0.9, "COLA")
            for i in range(n)]


def state(t, n):
    return audit([ZONE], dets(n), {}, t)[1]


def monitor(**kwargs):
    return FillMonitor({"A2": {"min_fill": 0.3, "clear_fill": 0.5, "full_baseline": BASE}}, **kwargs)


def update(monitor_instance, t, readings, visibility=True, view_valid=True):
    return monitor_instance.update(t, state(t, readings), view_valid=view_valid,
                                   zone_visibility={"A2": visibility})


class FillMonitorTests(unittest.TestCase):
    def test_lead_time_threshold(self):
        self.assertAlmostEqual(threshold_from_lead_time(20, 15, 12, safety=1.0), 5 / 12)
        self.assertAlmostEqual(threshold_from_lead_time(20, 15, 12), 0.5)
        with self.assertRaises(ValueError):
            threshold_from_lead_time(20, 0, 12)

    def test_lead_time_rejects_non_finite_inputs(self):
        for args in ((math.nan, 15, 12), (20, math.inf, 12), (20, 15, math.nan)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                threshold_from_lead_time(*args)

    def test_baseline_from_top_readings(self):
        self.assertAlmostEqual(estimate_baseline([.2, .4, .8, .82, .84, .86, .5, .3]), .85)

    def test_baseline_ignores_non_finite_readings(self):
        self.assertAlmostEqual(estimate_baseline([.4, math.nan, math.inf, .8]), .8)

    def test_baseline_rejects_invalid_top_fraction(self):
        for value in (0, -0.1, 1.1, math.nan, math.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                estimate_baseline([.4, .8], value)

    def test_overlap_not_double_counted(self):
        d = [Detection((.1, .3, .3, .7), .9, "COLA"), Detection((.2, .3, .4, .7), .9, "COLA")]
        s = audit([ZONE], d, {}, 0)[1][0]
        self.assertAlmostEqual(s["occupied_width_ratio"], .3 / .8)

    def test_open_after_confirmation_then_resolve(self):
        m, events = monitor(), []
        for t in range(0, 5):
            events += update(m, t, 10)
        for t in range(5, 15):
            events += update(m, t, 2)
        for t in range(15, 25):
            events += update(m, t, 6)
        self.assertEqual([(e["status"], e["timestamp"]) for e in events], [("OPEN", 11), ("RESOLVED", 18)])
        self.assertEqual(events[0]["kind"], "LOW_FILL")
        self.assertEqual(events[0]["detail"]["fill_percent"], 20.0)

    def test_single_low_reading_never_alerts(self):
        m, events = monitor(), []
        for t in range(0, 20):
            events += update(m, t, 2 if t == 8 else 10)
        self.assertEqual(events, [])

    def test_hysteresis_prevents_flapping(self):
        m, events = monitor(), []
        for t in range(0, 12):
            events += update(m, t, 2)
        for t in range(12, 40):
            events += update(m, t, 4)
        self.assertEqual([e["status"] for e in events], ["OPEN"])

    def test_uncertain_zone_holds_open_task(self):
        m, events = monitor(), []
        for t in range(0, 12):
            events += update(m, t, 2)
        for t in range(12, 30):
            s = state(t, 8)
            s[0]["uncertain"] = True
            events += m.update(t, s, zone_visibility={"A2": True})
        self.assertEqual([e["status"] for e in events], ["OPEN"])

    def test_invalid_global_view_holds_open_task(self):
        m, events = monitor(), []
        for t in range(0, 12):
            events += update(m, t, 2)
        for t in range(12, 30):
            events += update(m, t, 8, view_valid=False)
        self.assertEqual([e["status"] for e in events], ["OPEN"])

    def test_per_zone_unobservable_cannot_open(self):
        m, events = monitor(), []
        for t in range(0, 12):
            events += update(m, t, 2, visibility=False)
        self.assertEqual(events, [])

    def test_per_zone_unobservable_holds_open_task(self):
        m, events = monitor(), []
        for t in range(0, 12):
            events += update(m, t, 2)
        for t in range(12, 30):
            events += update(m, t, 8, visibility=None)
        self.assertEqual([e["status"] for e in events], ["OPEN"])

    def test_missing_zone_visibility_fails_closed(self):
        m, events = monitor(), []
        for t in range(12):
            events += m.update(t, state(t, 2))
        self.assertEqual(events, [])

    def test_uncertain_zone_cannot_open(self):
        m, events = monitor(), []
        for t in range(0, 20):
            s = state(t, 2)
            s[0]["uncertain"] = True
            events += m.update(t, s, zone_visibility={"A2": True})
        self.assertEqual(events, [])

    def test_missing_state_holds_open_task(self):
        m, events = monitor(), []
        for t in range(0, 12):
            events += update(m, t, 2)
        for t in range(12, 30):
            events += m.update(t, [], zone_visibility={"A2": True})
        self.assertEqual([e["status"] for e in events], ["OPEN"])

    def test_invalid_rules_rejected(self):
        bad_rules = (
            {"min_fill": 0}, {"min_fill": .6, "clear_fill": .5},
            {"min_fill": .3, "full_baseline": 1.2},
            {"min_fill": .3, "priority": math.nan},
            {"min_fill": .3, "full_baseline": math.inf},
        )
        for bad in bad_rules:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                FillMonitor({"A2": bad})

    def test_invalid_measurement_and_timestamp_rejected(self):
        m = monitor()
        with self.assertRaises(ValueError):
            m.relative_fill("A2", math.nan)
        with self.assertRaises(ValueError):
            m.update(math.nan, [], zone_visibility={"A2": True})

    def test_duplicate_states_fail_closed(self):
        m, events = monitor(), []
        for t in range(12):
            s = state(t, 2)[0]
            events += m.update(t, [s, s], zone_visibility={"A2": True})
        self.assertEqual(events, [])


if __name__ == "__main__":
    unittest.main()
