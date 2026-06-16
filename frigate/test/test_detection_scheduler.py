"""Tests for DetectionScheduler."""

import unittest
from unittest.mock import MagicMock

import numpy as np

from frigate.object_detection.detection_scheduler import DetectionScheduler


def _make_config():
    """Return a minimal mock detect config."""
    cfg = MagicMock()
    cfg.width = 1920
    cfg.height = 1080
    cfg.stationary = MagicMock()
    cfg.stationary.interval = 10
    cfg.stationary.threshold = 10
    return cfg


def _make_model_config(labelmap=None):
    mc = MagicMock()
    mc.height = 320
    mc.width = 320
    mc.labelmap = labelmap or {0: "person", 1: "car"}
    mc.attributes_map = {}
    mc.all_attributes = []
    return mc


class TestDetectionSchedulerInit(unittest.TestCase):
    """Verify constructor stores references."""

    def test_constructor(self):
        npp = MagicMock()
        graph = MagicMock()
        sched = DetectionScheduler(npp, graph, _make_model_config(), _make_config())
        self.assertIsNotNone(sched)


class TestDetectionSchedulerEmptyRegions(unittest.TestCase):
    """Verify 0-region edge case."""

    def test_no_regions_returns_empty_list(self):
        npp = MagicMock()
        graph = MagicMock()
        sched = DetectionScheduler(npp, graph, _make_model_config(), _make_config())
        result = sched.detect_batch(np.zeros(1, dtype=np.uint8), [], [], {})
        self.assertEqual(result, [])

    def test_no_regions_does_not_call_npp(self):
        npp = MagicMock()
        graph = MagicMock()
        sched = DetectionScheduler(npp, graph, _make_model_config(), _make_config())
        sched.detect_batch(np.zeros(1, dtype=np.uint8), [], [], {})
        npp.process_regions.assert_not_called()


class TestDetectionSchedulerOneRegion(unittest.TestCase):
    """Verify single-region flow."""

    def setUp(self):
        self.npp = MagicMock()
        self.npp.process_regions.return_value = 0xDEAD

        self.graph = MagicMock()
        # Simulate a model that outputs 1 x 20 x 6 array
        # Simulate ORT output shape (1, 20, 6): batch=1, max 20 detections, 6 values
        self.out_array = np.zeros((1, 20, 6), dtype=np.float32)
        self.out_array[0, 0] = [0, 0.95, 0.5, 0.5, 0.2, 0.3]  # person
        self.graph.copy_results_to_cpu.return_value = [self.out_array]

        self.model_config = _make_model_config()
        self.detect_config = _make_config()
        self.sched = DetectionScheduler(
            self.npp, self.graph, self.model_config, self.detect_config
        )

    def test_calls_npp_process_regions_once(self):
        frame = np.zeros(1080 * 3 // 2 * 1920, dtype=np.uint8)
        self.sched.detect_batch(frame, [(0, 0, 320, 320)], ["person"], {})
        self.npp.process_regions.assert_called_once()

    def test_calls_graph_replay(self):
        frame = np.zeros(1080 * 3 // 2 * 1920, dtype=np.uint8)
        self.sched.detect_batch(frame, [(0, 0, 320, 320)], ["person"], {})
        self.graph.replay.assert_called_once()

    def test_calls_copy_results_to_cpu(self):
        frame = np.zeros(1080 * 3 // 2 * 1920, dtype=np.uint8)
        self.sched.detect_batch(frame, [(0, 0, 320, 320)], ["person"], {})
        self.graph.copy_results_to_cpu.assert_called_once()

    def test_returns_detections(self):
        frame = np.zeros(1080 * 3 // 2 * 1920, dtype=np.uint8)
        result = self.sched.detect_batch(frame, [(0, 0, 320, 320)], ["person"], {})
        # Should find the 0.95-confidence person detection
        self.assertGreater(len(result), 0)
        label, score, box, area, ratio, region = result[0]
        self.assertEqual(label, "person")
        self.assertAlmostEqual(score, 0.95)

    def test_detection_parsing(self):
        frame = np.zeros(1080 * 3 // 2 * 1920, dtype=np.uint8)
        result = self.sched.detect_batch(frame, [(100, 200, 420, 520)], ["person"], {})
        self.assertGreater(len(result), 0)
        label, score, box, area, ratio, region = result[0]
        # region is (100, 200, 420, 520), so region_w = 320, region_h = 320
        # Float32 precision: 0.2 -> 0.20000000298023224
        # bw = 0.20000000298023224 * 320 = 64.00000095367432
        # bx/2 = 32.00000047683716
        # x_min = int(260 - 32.00000047683716) = int(227.99999952316284) = 227
        # y_min = int(360 - 48.00000047683716) = int(311.99999952316284) = 311
        self.assertEqual(box, (227, 311, 292, 408))


class TestDetectionSchedulerMultipleRegions(unittest.TestCase):
    """Verify multi-region flow."""

    def setUp(self):
        self.npp = MagicMock()
        self.npp.process_regions.return_value = 0xDEAD

        self.graph = MagicMock()
        out = np.zeros((1, 20, 6), dtype=np.float32)
        out[0, 0] = [0, 0.95, 0.5, 0.5, 0.2, 0.3]
        self.graph.copy_results_to_cpu.return_value = [out]

        self.model_config = _make_model_config()
        self.detect_config = _make_config()
        self.sched = DetectionScheduler(
            self.npp, self.graph, self.model_config, self.detect_config
        )

    def test_npp_called_once_for_three_regions(self):
        frame = np.zeros(1080 * 3 // 2 * 1920, dtype=np.uint8)
        regions = [(0, 0, 320, 320), (100, 100, 420, 420), (200, 200, 520, 520)]
        self.sched.detect_batch(frame, regions, ["person"], {})
        self.npp.process_regions.assert_called_once()

    def test_replay_called_per_region(self):
        frame = np.zeros(1080 * 3 // 2 * 1920, dtype=np.uint8)
        regions = [(0, 0, 320, 320), (100, 100, 420, 420)]
        self.sched.detect_batch(frame, regions, ["person"], {})
        self.assertEqual(self.graph.replay.call_count, 2)
        self.assertEqual(self.graph.copy_results_to_cpu.call_count, 2)


class TestDetectionSchedulerFilters(unittest.TestCase):
    """Verify object filters are applied."""

    def setUp(self):
        self.npp = MagicMock()
        self.npp.process_regions.return_value = 0xDEAD

        self.graph = MagicMock()
        out = np.zeros((1, 20, 6), dtype=np.float32)
        out[0, 0] = [0, 0.95, 0.5, 0.5, 0.2, 0.3]  # person
        self.graph.copy_results_to_cpu.return_value = [out]

        self.model_config = _make_model_config()
        self.detect_config = _make_config()
        self.sched = DetectionScheduler(
            self.npp, self.graph, self.model_config, self.detect_config
        )

    def test_untracked_label_is_filtered(self):
        frame = np.zeros(1080 * 3 // 2 * 1920, dtype=np.uint8)
        result = self.sched.detect_batch(frame, [(0, 0, 320, 320)], ["car"], {})
        # "person" (class_id 0) is not in ["car"], so it should be filtered
        self.assertEqual(result, [])

    def test_object_filter_rejects_low_confidence(self):
        out = np.zeros((1, 20, 6), dtype=np.float32)
        out[0, 0] = [1, 0.3, 0.5, 0.5, 0.2, 0.3]  # car, low conf
        self.graph.copy_results_to_cpu.return_value = [out]
        frame = np.zeros(1080 * 3 // 2 * 1920, dtype=np.uint8)

        # Build a real object filter config
        filter_cfg = MagicMock()
        filter_cfg.min_area = 0
        filter_cfg.max_area = 1_000_000
        filter_cfg.min_score = 0.5
        filter_cfg.min_ratio = 0
        filter_cfg.max_ratio = 10

        result = self.sched.detect_batch(
            frame,
            [(0, 0, 320, 320)],
            ["car"],
            {"car": filter_cfg},
        )
        # min_score=0.5 filter should reject 0.3
        self.assertEqual(result, [])
