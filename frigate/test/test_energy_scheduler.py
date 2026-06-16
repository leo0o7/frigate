"""Tests for EnergyAwareScheduler."""

import time
import unittest

from frigate.object_detection.energy_scheduler import (
    DeferredRegion,
    EnergyAwareScheduler,
    EnergySchedulerConfig,
)


class TestEnergyAwareScheduler(unittest.TestCase):
    def test_disabled_by_default_passes_through(self):
        config = EnergySchedulerConfig(enabled=False)
        scheduler = EnergyAwareScheduler(config)
        self.assertTrue(scheduler.should_wake_for("low_confidence", 0, 0.0))
        self.assertFalse(scheduler._enabled)

    def test_wakes_for_pending_frames(self):
        config = EnergySchedulerConfig(enabled=True)
        scheduler = EnergyAwareScheduler(config)
        self.assertTrue(scheduler.should_wake_for("low_confidence", 5, 0.0))

    def test_wakes_for_high_trigger_rate(self):
        config = EnergySchedulerConfig(enabled=True)
        scheduler = EnergyAwareScheduler(config)
        self.assertTrue(scheduler.should_wake_for("low_confidence", 0, 2.0))

    def test_wakes_for_critical_label(self):
        config = EnergySchedulerConfig(enabled=True, critical_labels={"person"})
        scheduler = EnergyAwareScheduler(config)
        self.assertTrue(scheduler.should_wake_for("low_confidence:person", 0, 0.0))

    def test_defers_motion_spike_without_frames(self):
        config = EnergySchedulerConfig(enabled=True)
        scheduler = EnergyAwareScheduler(config)
        self.assertFalse(
            scheduler.should_wake_for("motion_spike_no_detections", 0, 0.0)
        )

    def test_very_low_trigger_rate_skips_gpu(self):
        config = EnergySchedulerConfig(enabled=True)
        scheduler = EnergyAwareScheduler(config)
        # Less than 1 per 5 minutes
        self.assertFalse(scheduler.should_wake_for("low_confidence", 0, 1.0 / 600))

    def test_defer_and_retrieve_regions(self):
        config = EnergySchedulerConfig(enabled=True, max_deferred_regions=10)
        scheduler = EnergyAwareScheduler(config)
        region = DeferredRegion("frame_data", (0, 0, 100, 100), time.monotonic())
        scheduler.defer_trigger(region)
        self.assertEqual(scheduler.stats["deferred_triggers"], 1)

        regions = scheduler.get_deferred_regions()
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0].region, (0, 0, 100, 100))

    def test_deferred_region_expires(self):
        config = EnergySchedulerConfig(enabled=True, max_defer_time=0.01)
        scheduler = EnergyAwareScheduler(config)
        region = DeferredRegion("frame", (0, 0, 10, 10), time.monotonic() - 0.1)
        scheduler.defer_trigger(region)

        time.sleep(0.02)
        regions = scheduler.get_deferred_regions()
        self.assertEqual(len(regions), 0)
        self.assertEqual(scheduler.stats["expired_triggers"], 1)

    def test_report_wake_and_sleep_tracking(self):
        config = EnergySchedulerConfig(enabled=True)
        scheduler = EnergyAwareScheduler(config)
        scheduler.report_wake()
        self.assertEqual(scheduler.stats["wake_count"], 1)

        scheduler.stats["batch_sizes"].append(5)
        scheduler.report_sleep()
        self.assertGreaterEqual(scheduler.stats["energy_saved_joules"], 0)
        self.assertIn("wake_count", scheduler.get_stats())

    def test_get_stats(self):
        config = EnergySchedulerConfig(enabled=True)
        scheduler = EnergyAwareScheduler(config)
        stats = scheduler.get_stats()
        self.assertIn("wake_count", stats)
        self.assertIn("deferred_queue_size", stats)
        self.assertIn("enabled", stats)
        self.assertTrue(stats["enabled"])

    def test_reset_scheduler(self):
        config = EnergySchedulerConfig(enabled=True)
        scheduler = EnergyAwareScheduler(config)
        scheduler.defer_trigger(DeferredRegion("f", (0, 0, 10, 10), time.monotonic()))
        scheduler.report_wake()
        scheduler.reset()

        self.assertEqual(scheduler.stats["wake_count"], 0)
        self.assertEqual(len(scheduler.deferred), 0)
        self.assertEqual(scheduler.stats["deferred_triggers"], 0)

    def test_max_deferred_regions(self):
        config = EnergySchedulerConfig(enabled=True, max_deferred_regions=2)
        scheduler = EnergyAwareScheduler(config)
        now = time.monotonic()
        for i in range(3):
            scheduler.defer_trigger(DeferredRegion(f"f{i}", (0, 0, 10, 10), now))
        self.assertEqual(len(scheduler.deferred), 2)

    def test_get_deferred_regions_empty(self):
        config = EnergySchedulerConfig(enabled=True)
        scheduler = EnergyAwareScheduler(config)
        regions = scheduler.get_deferred_regions()
        self.assertEqual(regions, [])
