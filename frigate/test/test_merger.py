"""Tests for DetectionMerger."""

import unittest

from frigate.object_detection.merger import DetectionMerger


class TestDetectionMerger(unittest.TestCase):
    def setUp(self):
        self.merger = DetectionMerger()

    def test_no_secondary_passthrough(self):
        primary = [("person", 0.9, (0, 0, 10, 10))]
        result = self.merger.merge(primary, [])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].label, "person")
        self.assertEqual(result[0].confidence, 0.9)
        self.assertTrue(result[0].from_primary)
        self.assertFalse(result[0].from_secondary)
        self.assertEqual(result[0].source, "primary")

    def test_no_primary_passthrough(self):
        secondary = [("car", 0.8, (0, 0, 10, 10))]
        result = self.merger.merge([], secondary)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].label, "car")
        self.assertTrue(result[0].from_secondary)

    def test_same_object_deduplicated(self):
        primary = [("person", 0.7, (0, 0, 10, 10))]
        secondary = [("person", 0.9, (1, 1, 9, 9))]
        result = self.merger.merge(primary, secondary)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].label, "person")
        self.assertEqual(result[0].confidence, 0.9)
        self.assertEqual(result[0].source, "merged")
        self.assertTrue(result[0].from_primary)
        self.assertTrue(result[0].from_secondary)

    def test_highest_confidence_wins(self):
        primary = [("person", 0.9, (0, 0, 10, 10))]
        secondary = [("person", 0.7, (1, 1, 9, 9))]
        result = self.merger.merge(primary, secondary)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].confidence, 0.9)
        self.assertEqual(result[0].source, "merged")

    def test_non_overlapping_kept_separate(self):
        primary = [("person", 0.8, (0, 0, 10, 10))]
        secondary = [("car", 0.7, (100, 100, 110, 110))]
        result = self.merger.merge(primary, secondary)
        self.assertEqual(len(result), 2)

    def test_low_iou_no_merge(self):
        merger = DetectionMerger(iou_threshold=0.5)
        primary = [("person", 0.8, (0, 0, 10, 10))]
        secondary = [("person", 0.9, (5, 5, 15, 15))]
        # IoU between (0,0,10,10) and (5,5,15,15) is 0.25
        result = merger.merge(primary, secondary)
        self.assertEqual(len(result), 2)

    def test_label_conflict_keeps_higher_confidence(self):
        primary = [("person", 0.9, (0, 0, 10, 10))]
        secondary = [("car", 0.7, (1, 1, 9, 9))]
        result = self.merger.merge(primary, secondary)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].label, "person")
        self.assertEqual(result[0].confidence, 0.9)

    def test_label_conflict_secondary_wins_with_higher_conf(self):
        primary = [("person", 0.5, (0, 0, 10, 10))]
        secondary = [("car", 0.9, (1, 1, 9, 9))]
        result = self.merger.merge(primary, secondary)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].label, "car")
        self.assertEqual(result[0].confidence, 0.9)

    def test_prefer_primary_strategy(self):
        merger = DetectionMerger(strategy="prefer_primary")
        primary = [("person", 0.6, (0, 0, 10, 10))]
        secondary = [("car", 0.9, (1, 1, 9, 9))]
        result = merger.merge(primary, secondary)
        self.assertEqual(result[0].label, "person")
        self.assertEqual(result[0].confidence, 0.6)

    def test_prefer_secondary_strategy(self):
        merger = DetectionMerger(strategy="prefer_secondary")
        primary = [("person", 0.9, (0, 0, 10, 10))]
        secondary = [("car", 0.6, (1, 1, 9, 9))]
        result = merger.merge(primary, secondary)
        self.assertEqual(result[0].label, "car")
        self.assertEqual(result[0].confidence, 0.6)

    def test_multiple_detections(self):
        primary = [
            ("person", 0.8, (0, 0, 10, 10)),
            ("car", 0.7, (50, 50, 60, 60)),
        ]
        secondary = [
            ("person", 0.9, (1, 1, 9, 9)),
            ("dog", 0.6, (100, 100, 110, 110)),
        ]
        result = self.merger.merge(primary, secondary)
        # person deduplicated, car unmatched, dog unmatched
        self.assertEqual(len(result), 3)

    def test_stats_tracking(self):
        self.merger.merge(
            [("person", 0.8, (0, 0, 10, 10))],
            [("person", 0.9, (1, 1, 9, 9))],
        )
        self.assertEqual(self.merger.stats["primary_count"], 1)
        self.assertEqual(self.merger.stats["secondary_count"], 1)
        self.assertEqual(self.merger.stats["merged_count"], 1)
        self.assertEqual(self.merger.stats["deduplications"], 1)
        self.assertEqual(self.merger.stats["confidence_upgrades"], 1)

    def test_reset_stats(self):
        self.merger.merge(
            [("person", 0.8, (0, 0, 10, 10))],
            [("person", 0.9, (1, 1, 9, 9))],
        )
        self.merger.reset_stats()
        self.assertEqual(self.merger.stats["primary_count"], 0)

    def test_iou_zero_for_non_overlapping(self):
        from frigate.object_detection.merger import _iou

        box_a = (0, 0, 10, 10)
        box_b = (100, 100, 110, 110)
        self.assertEqual(_iou(box_a, box_b), 0.0)

    def test_iou_one_for_identical(self):
        from frigate.object_detection.merger import _iou

        box = (0, 0, 10, 10)
        self.assertAlmostEqual(_iou(box, box), 1.0)

    def test_iou_partial_overlap(self):
        from frigate.object_detection.merger import _iou

        # (0,0,10,10) and (5,0,15,10)
        # overlap: x=5-10, y=0-10 => area=50
        # union: 100+100-50=150
        result = _iou((0, 0, 10, 10), (5, 0, 15, 10))
        self.assertAlmostEqual(result, 1 / 3)
