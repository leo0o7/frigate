"""Tests for DetectorRouter per-object-type routing."""

import unittest
from multiprocessing import Queue

from frigate.object_detection.detector_router import DetectorRouter


class TestDetectorRouter(unittest.TestCase):
    def setUp(self):
        self.queues = {
            "coral": Queue(),
            "gpu": Queue(),
            "cpu": Queue(),
        }

    def test_default_detector(self):
        router = DetectorRouter({}, "coral", self.queues)
        primary, secondary = router.get_queue(set())
        self.assertIs(primary, self.queues["coral"])
        self.assertIsNone(secondary)

    def test_first_detector_when_no_default(self):
        router = DetectorRouter({}, "", self.queues)
        primary, secondary = router.get_queue(set())
        self.assertIs(primary, self.queues["coral"])
        self.assertIsNone(secondary)

    def test_per_object_override(self):
        router = DetectorRouter(
            {
                "package": type(
                    "Assignment",
                    (),
                    {"primary": "gpu", "secondary": None},
                )(),
            },
            "coral",
            self.queues,
        )
        primary, secondary = router.get_queue({"package"})
        self.assertIs(primary, self.queues["gpu"])
        self.assertIsNone(secondary)

    def test_per_object_override_with_secondary(self):
        router = DetectorRouter(
            {
                "person": type(
                    "Assignment",
                    (),
                    {"primary": "coral", "secondary": "gpu"},
                )(),
            },
            "coral",
            self.queues,
        )
        primary, secondary = router.get_queue({"person"})
        self.assertIs(primary, self.queues["coral"])
        self.assertIs(secondary, self.queues["gpu"])

    def test_motion_region_uses_default(self):
        router = DetectorRouter(
            {
                "person": type(
                    "Assignment",
                    (),
                    {"primary": "coral", "secondary": None},
                )(),
            },
            "cpu",
            self.queues,
        )
        primary, secondary = router.get_queue(
            {"person"},
            is_motion_region=True,
        )
        self.assertIs(primary, self.queues["cpu"])
        self.assertIsNone(secondary)

    def test_fallback_to_first_detector(self):
        router = DetectorRouter({}, "", self.queues)
        primary, secondary = router.get_queue({"person"})
        self.assertIs(primary, self.queues["coral"])
        self.assertIsNone(secondary)

    def test_multiple_object_types_first_match_wins(self):
        router = DetectorRouter(
            {
                "person": type(
                    "Assignment",
                    (),
                    {"primary": "coral", "secondary": None},
                )(),
                "package": type(
                    "Assignment",
                    (),
                    {"primary": "gpu", "secondary": None},
                )(),
            },
            "cpu",
            self.queues,
        )
        primary, secondary = router.get_queue({"car", "person"})
        self.assertIs(primary, self.queues["coral"])
