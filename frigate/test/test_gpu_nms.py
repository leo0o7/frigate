"""Tests for GPU NMS and py_nms fallback."""

import unittest
from unittest.mock import MagicMock

import cv2

from frigate.detectors.gpu_nms import (
    GpuNms,
    _consolidate_by_label,
    _nms_boxes,
    py_nms,
)


def _make_det(label: str, score: float, box, area=None, ratio=None, region=None):
    a = area or ((box[2] - box[0]) * (box[3] - box[1]))
    r = ratio or ((box[2] - box[0]) / max(1, box[3] - box[1]))
    return (label, score, box, a, r, region or (0, 0, 100, 100))


class TestNmsBoxes(unittest.TestCase):
    """Verify _nms_boxes matches cv2.dnn.NMSBoxes."""

    def _reference_nms(self, boxes, scores, score_thresh=0.5, iou_thresh=0.4):
        """Call cv2.dnn.NMSBoxes and return sorted indices."""
        result = cv2.dnn.NMSBoxes(boxes, scores, score_thresh, iou_thresh)
        if result is None:
            return []
        return sorted([int(idx) for idx in result])

    def test_single_box(self):
        boxes = [(10, 10, 50, 50)]
        scores = [0.9]
        expected = self._reference_nms(boxes, scores)
        result = _nms_boxes(boxes, scores, 0.5, 0.4)
        self.assertEqual(sorted(result), expected)

    def test_two_non_overlapping(self):
        boxes = [(10, 10, 50, 50), (200, 200, 50, 50)]
        scores = [0.9, 0.8]
        expected = self._reference_nms(boxes, scores)
        result = _nms_boxes(boxes, scores, 0.5, 0.4)
        self.assertEqual(sorted(result), expected)

    def test_two_overlapping_keeps_highest(self):
        boxes = [(10, 10, 100, 100), (15, 15, 90, 90)]
        scores = [0.9, 0.8]
        expected = self._reference_nms(boxes, scores)
        result = _nms_boxes(boxes, scores, 0.5, 0.4)
        self.assertEqual(sorted(result), expected)
        # Only the higher-confidence box should be kept
        self.assertIn(0, result)

    def test_empty_boxes(self):
        result = _nms_boxes([], [], 0.5, 0.4)
        self.assertEqual(result, [])

    def test_multiple_overlapping(self):
        boxes = [(10, 10, 100, 100)] * 5
        scores = [0.95, 0.9, 0.8, 0.7, 0.6]
        expected = self._reference_nms(boxes, scores)
        result = _nms_boxes(boxes, scores, 0.5, 0.4)
        self.assertEqual(sorted(result), expected)
        # Only the best should survive
        self.assertEqual(len(result), 1)


class TestPyNms(unittest.TestCase):
    """Verify py_nms against reduce_detections-equivalent logic."""

    def setUp(self):
        self.frame_shape = (1080, 1920)

    def test_empty_detections(self):
        result = py_nms([], self.frame_shape)
        self.assertEqual(result, [])

    def test_single_detection(self):
        dets = [_make_det("person", 0.95, (100, 100, 200, 200))]
        result = py_nms(dets, self.frame_shape)
        self.assertEqual(len(result), 1)

    def test_non_overlapping_different_labels(self):
        dets = [
            _make_det("person", 0.95, (100, 100, 200, 200)),
            _make_det("car", 0.90, (300, 300, 500, 400)),
        ]
        result = py_nms(dets, self.frame_shape)
        self.assertEqual(len(result), 2)

    def test_overlapping_same_label_keeps_best(self):
        dets = [
            _make_det("person", 0.95, (100, 100, 300, 300)),
            _make_det("person", 0.50, (110, 110, 290, 290)),
        ]
        result = py_nms(dets, self.frame_shape)
        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(result[0][1], 0.95)


class TestGpuNms(unittest.TestCase):
    """Verify GpuNms class fallback logic."""

    def test_fallback_to_py_nms_when_kernel_unloaded(self):
        nms = GpuNms(detections_ptr=0xDEAD, nms_output_ptr=0xBEEF)
        dets = [_make_det("person", 0.95, (100, 100, 200, 200))]
        result = nms.run(dets, (1080, 1920))
        self.assertEqual(len(result), 1)

    def test_from_buffer_manager(self):
        bm = MagicMock()
        bm.get_buffer.side_effect = lambda name: {
            "test:output_detections": 0x1000,
            "test:nms_output": 0x2000,
        }.get(name)
        nms = GpuNms.from_buffer_manager(bm, "test")
        self.assertEqual(nms._detections_ptr, 0x1000)
        self.assertEqual(nms._nms_output_ptr, 0x2000)


class TestConsolidation(unittest.TestCase):
    """Verify consolidation logic."""

    def test_single_detection_preserved(self):
        dets = [_make_det("person", 0.95, (100, 100, 200, 200))]
        result = _consolidate_by_label(dets)
        self.assertEqual(len(result), 1)

    def test_small_inside_large_removed(self):
        dets = [
            _make_det("car", 0.9, (100, 100, 400, 300), area=300 * 200),
            _make_det("car", 0.85, (150, 130, 350, 270), area=200 * 140),
        ]
        result = _consolidate_by_label(dets)
        # The smaller box is mostly inside the larger one
        self.assertEqual(len(result), 1)
