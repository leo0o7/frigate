"""Tests for GpuPipelineStateManager."""

import time
import unittest

from frigate.detectors.gpu_pipeline_state import (
    GpuPipelineState,
    GpuPipelineStateManager,
)


class TestInitialState(unittest.TestCase):
    """Verify default initial state."""

    def test_default_is_unavailable(self):
        mgr = GpuPipelineStateManager("test")
        self.assertEqual(mgr.state, GpuPipelineState.UNAVAILABLE)

    def test_custom_initial_state(self):
        mgr = GpuPipelineStateManager("test", GpuPipelineState.ACTIVE)
        self.assertEqual(mgr.state, GpuPipelineState.ACTIVE)


class TestTransitions(unittest.TestCase):
    """Verify valid and invalid transitions."""

    def setUp(self):
        self.mgr = GpuPipelineStateManager("test")

    def test_unavailable_to_active(self):
        self.mgr.transition(GpuPipelineState.ACTIVE, "hardware available")
        self.assertEqual(self.mgr.state, GpuPipelineState.ACTIVE)

    def test_active_to_degraded(self):
        self.mgr.transition(GpuPipelineState.ACTIVE, "hw")
        self.mgr.transition(GpuPipelineState.DEGRADED, "OOM")
        self.assertEqual(self.mgr.state, GpuPipelineState.DEGRADED)

    def test_active_to_fallback_graph(self):
        self.mgr.transition(GpuPipelineState.ACTIVE, "hw")
        self.mgr.transition(GpuPipelineState.FALLBACK_GRAPH, "graph capture failed")
        self.assertEqual(self.mgr.state, GpuPipelineState.FALLBACK_GRAPH)

    def test_degraded_to_active(self):
        self.mgr.transition(GpuPipelineState.ACTIVE, "hw")
        self.mgr.transition(GpuPipelineState.DEGRADED, "OOM")
        self.mgr.transition(GpuPipelineState.ACTIVE, "retry succeeded")
        self.assertEqual(self.mgr.state, GpuPipelineState.ACTIVE)

    def test_degraded_to_unavailable(self):
        self.mgr.transition(GpuPipelineState.ACTIVE, "hw")
        self.mgr.transition(GpuPipelineState.DEGRADED, "OOM")
        self.mgr.transition(GpuPipelineState.UNAVAILABLE, "permanent failure")
        self.assertEqual(self.mgr.state, GpuPipelineState.UNAVAILABLE)

    def test_fallback_graph_to_degraded(self):
        self.mgr.transition(GpuPipelineState.ACTIVE, "hw")
        self.mgr.transition(GpuPipelineState.FALLBACK_GRAPH, "failed")
        self.mgr.transition(GpuPipelineState.DEGRADED, "OOM too")
        self.assertEqual(self.mgr.state, GpuPipelineState.DEGRADED)

    def test_invalid_transition_is_ignored(self):
        self.mgr.transition(GpuPipelineState.ACTIVE, "hw")
        self.mgr.transition(GpuPipelineState.DEGRADED, "OOM")
        # UNAVAILABLE -> FALLBACK_GRAPH is not allowed
        self.mgr.transition(GpuPipelineState.FALLBACK_GRAPH, "should be ignored")
        self.assertEqual(self.mgr.state, GpuPipelineState.DEGRADED)


class TestRetry(unittest.TestCase):
    """Verify OOM retry timing."""

    def test_should_retry_false_when_no_oom(self):
        mgr = GpuPipelineStateManager("test")
        self.assertFalse(mgr.should_retry())

    def test_should_retry_false_before_interval(self):
        mgr = GpuPipelineStateManager("test")
        mgr.transition(GpuPipelineState.ACTIVE, "hw")
        mgr.transition(GpuPipelineState.DEGRADED, "OOM")
        self.assertFalse(mgr.should_retry())

    def test_should_retry_true_after_interval(self):
        mgr = GpuPipelineStateManager("test")
        mgr.transition(GpuPipelineState.ACTIVE, "hw")
        mgr.transition(GpuPipelineState.DEGRADED, "OOM")
        # Fast-forward by overriding _last_oom_time
        mgr._last_oom_time = time.monotonic() - 61
        self.assertTrue(mgr.should_retry())

    def test_mark_retried_resets_timer(self):
        mgr = GpuPipelineStateManager("test")
        mgr.transition(GpuPipelineState.ACTIVE, "hw")
        mgr.transition(GpuPipelineState.DEGRADED, "OOM")
        mgr._last_oom_time = time.monotonic() - 61
        self.assertTrue(mgr.should_retry())
        mgr.mark_retried()
        self.assertFalse(mgr.should_retry())


class TestStats(unittest.TestCase):
    """Verify get_stats returns expected keys."""

    def test_stats_keys(self):
        mgr = GpuPipelineStateManager("test")
        stats = mgr.get_stats()
        self.assertIn("camera", stats)
        self.assertIn("state", stats)
        self.assertIn("transition_count", stats)
        self.assertIn("last_transition_seconds_ago", stats)
        self.assertEqual(stats["camera"], "test")
        self.assertEqual(stats["state"], "unavailable")

    def test_transition_count(self):
        mgr = GpuPipelineStateManager("test")
        mgr.transition(GpuPipelineState.ACTIVE, "hw")
        mgr.transition(GpuPipelineState.DEGRADED, "OOM")
        stats = mgr.get_stats()
        self.assertEqual(stats["transition_count"], 2)
        self.assertEqual(stats["state"], "degraded")
