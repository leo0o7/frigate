"""Tests for SecondaryTriggerEvaluator."""

import unittest

from frigate.object_detection.secondary_trigger import (
    SecondaryTriggerEvaluator,
)


class FakeAssignment:
    def __init__(self, secondary_trigger=None, secondary_threshold=0.5):
        self.secondary_trigger = secondary_trigger
        self.secondary_threshold = secondary_threshold
        self.primary = ""
        self.secondary = None


class TestSecondaryTriggerEvaluator(unittest.TestCase):
    def setUp(self):
        self.empty_detections = []
        self.some_detections = [("person", 0.8, (0, 0, 10, 10))]
        self.low_conf_detections = [("person", 0.3, (0, 0, 10, 10))]
        self.motion_boxes = [(0, 0, 100, 100)]
        self.regions = [(0, 0, 200, 200)]

    def test_no_trigger_by_default(self):
        evaluator = SecondaryTriggerEvaluator({})
        result = evaluator.evaluate(self.some_detections, [], self.regions, 0.0, 0)
        self.assertFalse(result.should_trigger)
        self.assertEqual(result.reason, "")

    def test_low_confidence_triggers(self):
        evaluator = SecondaryTriggerEvaluator(
            {
                "person": FakeAssignment(
                    secondary_trigger="low_confidence",
                    secondary_threshold=0.5,
                ),
            },
        )
        result = evaluator.evaluate(self.low_conf_detections, [], self.regions, 0.0, 0)
        self.assertTrue(result.should_trigger)
        self.assertIn("low_confidence", result.reason)

    def test_high_confidence_does_not_trigger(self):
        evaluator = SecondaryTriggerEvaluator(
            {
                "person": FakeAssignment(
                    secondary_trigger="low_confidence",
                    secondary_threshold=0.5,
                ),
            },
        )
        result = evaluator.evaluate(self.some_detections, [], self.regions, 0.0, 0)
        self.assertFalse(result.should_trigger)

    def test_always_trigger(self):
        evaluator = SecondaryTriggerEvaluator(
            {
                "person": FakeAssignment(secondary_trigger="always"),
            },
        )
        result = evaluator.evaluate(self.some_detections, [], self.regions, 0.0, 0)
        self.assertTrue(result.should_trigger)
        self.assertIn("object_type_always", result.reason)

    def test_always_trigger_only_matching_labels(self):
        evaluator = SecondaryTriggerEvaluator(
            {
                "car": FakeAssignment(secondary_trigger="always"),
            },
        )
        result = evaluator.evaluate(self.some_detections, [], self.regions, 0.0, 0)
        # "person" is detected, but "car" is configured for always
        self.assertFalse(result.should_trigger)

    def test_motion_spike_no_detections(self):
        evaluator = SecondaryTriggerEvaluator(
            {},
            motion_trigger_enabled=True,
            motion_trigger_threshold=0.1,
        )
        result = evaluator.evaluate(
            self.empty_detections,
            self.motion_boxes,
            self.regions,
            0.0,
            0,
        )
        self.assertTrue(result.should_trigger)
        self.assertIn("motion_spike", result.reason)

    def test_motion_spike_disabled_by_default(self):
        evaluator = SecondaryTriggerEvaluator({})
        result = evaluator.evaluate(
            self.empty_detections,
            self.motion_boxes,
            self.regions,
            0.0,
            0,
        )
        self.assertFalse(result.should_trigger)

    def test_interval_scan(self):
        evaluator = SecondaryTriggerEvaluator(
            {},
            interval_scan_enabled=True,
            interval_scan_frames=10,
        )
        # Frame 10 should trigger
        result = evaluator.evaluate(self.some_detections, [], self.regions, 0.0, 10)
        self.assertTrue(result.should_trigger)
        self.assertIn("interval_scan", result.reason)

        # Frame 11 should not trigger
        result = evaluator.evaluate(self.some_detections, [], self.regions, 0.0, 11)
        self.assertFalse(result.should_trigger)

    def test_interval_scan_disabled_by_default(self):
        evaluator = SecondaryTriggerEvaluator({})
        result = evaluator.evaluate(self.some_detections, [], self.regions, 0.0, 10)
        self.assertFalse(result.should_trigger)

    def test_low_confidence_takes_priority_over_motion(self):
        evaluator = SecondaryTriggerEvaluator(
            {
                "person": FakeAssignment(
                    secondary_trigger="low_confidence",
                    secondary_threshold=0.5,
                ),
            },
            motion_trigger_enabled=True,
            motion_trigger_threshold=0.1,
        )
        result = evaluator.evaluate(
            self.low_conf_detections,
            self.motion_boxes,
            self.regions,
            0.0,
            0,
        )
        self.assertTrue(result.should_trigger)
        self.assertIn("low_confidence", result.reason)

    def test_always_takes_priority(self):
        evaluator = SecondaryTriggerEvaluator(
            {
                "person": FakeAssignment(secondary_trigger="always"),
                "car": FakeAssignment(
                    secondary_trigger="low_confidence",
                    secondary_threshold=0.5,
                ),
            },
            interval_scan_enabled=True,
            interval_scan_frames=10,
        )
        # Frame 10 with person detection: "always" wins over interval
        result = evaluator.evaluate(self.some_detections, [], self.regions, 0.0, 10)
        self.assertTrue(result.should_trigger)
        self.assertIn("object_type_always", result.reason)

    def test_stats_tracking(self):
        evaluator = SecondaryTriggerEvaluator(
            {
                "person": FakeAssignment(
                    secondary_trigger="low_confidence",
                    secondary_threshold=0.5,
                ),
            },
            motion_trigger_enabled=True,
            motion_trigger_threshold=0.1,
        )
        self.assertEqual(evaluator.stats["total_evaluations"], 0)

        evaluator.evaluate(self.low_conf_detections, [], self.regions, 0.0, 0)
        self.assertEqual(evaluator.stats["total_evaluations"], 1)
        self.assertEqual(evaluator.stats["low_confidence_triggers"], 1)

        evaluator.evaluate(self.some_detections, [], self.regions, 0.0, 0)
        self.assertEqual(evaluator.stats["total_evaluations"], 2)
        self.assertEqual(evaluator.stats["low_confidence_triggers"], 1)

    def test_reset_stats(self):
        evaluator = SecondaryTriggerEvaluator(
            {
                "person": FakeAssignment(
                    secondary_trigger="low_confidence",
                    secondary_threshold=0.5,
                ),
            },
        )
        evaluator.evaluate(self.low_conf_detections, [], self.regions, 0.0, 0)
        evaluator.reset_stats()
        self.assertEqual(evaluator.stats["total_evaluations"], 0)

    def test_motion_area_fraction_below_threshold(self):
        evaluator = SecondaryTriggerEvaluator(
            {},
            motion_trigger_enabled=True,
            motion_trigger_threshold=0.9,
        )
        # Motion covers 25% of region area
        small_motion = [(0, 0, 100, 100)]
        large_region = [(0, 0, 200, 200)]
        result = evaluator.evaluate(
            self.empty_detections,
            small_motion,
            large_region,
            0.0,
            0,
        )
        self.assertFalse(result.should_trigger)
