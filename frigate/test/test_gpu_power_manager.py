"""Tests for GpuPowerManager."""

import time
import unittest
from unittest.mock import Mock, patch

from frigate.detectors.gpu_power_manager import (
    GpuPowerConfig,
    GpuPowerManager,
    GpuPowerState,
)


class TestGpuPowerManager(unittest.TestCase):
    def test_disabled_stays_active(self):
        config = GpuPowerConfig(enabled=False)
        manager = GpuPowerManager(config)
        self.assertEqual(manager.get_state(), GpuPowerState.ACTIVE)

    @patch("frigate.detectors.gpu_power_manager.subprocess.run")
    def test_enabled_checks_nvidia_smi(self, mock_run):
        mock_run.return_value = Mock(returncode=0, stdout="0\n")
        config = GpuPowerConfig(enabled=True)
        manager = GpuPowerManager(config)
        self.assertEqual(manager.get_state(), GpuPowerState.SLEEP)

    @patch("frigate.detectors.gpu_power_manager.subprocess.run")
    def test_request_wake_from_sleep(self, mock_run):
        mock_run.return_value = Mock(returncode=0, stdout="0\n")
        config = GpuPowerConfig(enabled=True)
        manager = GpuPowerManager(config)
        self.assertEqual(manager.get_state(), GpuPowerState.SLEEP)

        manager.request_wake()
        self.assertEqual(manager.get_state(), GpuPowerState.ACTIVE)

    @patch("frigate.detectors.gpu_power_manager.subprocess.run")
    def test_request_wake_from_active_is_noop(self, mock_run):
        mock_run.return_value = Mock(returncode=0, stdout="0\n")
        config = GpuPowerConfig(enabled=True)
        manager = GpuPowerManager(config)
        manager.request_wake()

        # Wake from ACTIVE should keep state as ACTIVE
        manager.request_wake()
        self.assertEqual(manager.get_state(), GpuPowerState.ACTIVE)

    @patch("frigate.detectors.gpu_power_manager.subprocess.run")
    def test_report_idle_transitions_to_cooldown(self, mock_run):
        mock_run.return_value = Mock(returncode=0, stdout="0\n")
        config = GpuPowerConfig(enabled=True)
        manager = GpuPowerManager(config)
        manager.request_wake()
        self.assertEqual(manager.get_state(), GpuPowerState.ACTIVE)

        manager.report_idle()
        self.assertEqual(manager.get_state(), GpuPowerState.COOLDOWN)

    @patch("frigate.detectors.gpu_power_manager.subprocess.run")
    def test_check_sleep_after_timeout(self, mock_run):
        mock_run.return_value = Mock(returncode=0, stdout="0\n")
        config = GpuPowerConfig(enabled=True, idle_timeout=0.01)
        manager = GpuPowerManager(config)
        manager.request_wake()
        manager.report_idle()

        time.sleep(0.02)
        manager.check_sleep()
        self.assertEqual(manager.get_state(), GpuPowerState.SLEEP)

    @patch("frigate.detectors.gpu_power_manager.subprocess.run")
    def test_request_wake_during_cooldown_resets_timer(self, mock_run):
        mock_run.return_value = Mock(returncode=0, stdout="0\n")
        config = GpuPowerConfig(enabled=True, idle_timeout=0.1)
        manager = GpuPowerManager(config)
        manager.request_wake()
        manager.report_idle()
        self.assertEqual(manager.get_state(), GpuPowerState.COOLDOWN)

        # Wake during cooldown should go back to ACTIVE
        manager.request_wake()
        self.assertEqual(manager.get_state(), GpuPowerState.ACTIVE)

    @patch("frigate.detectors.gpu_power_manager.subprocess.run")
    def test_nvidia_smi_not_found_stays_active(self, mock_run):
        mock_run.side_effect = FileNotFoundError()
        config = GpuPowerConfig(enabled=True)
        manager = GpuPowerManager(config)
        self.assertEqual(manager.get_state(), GpuPowerState.ACTIVE)

    @patch("frigate.detectors.gpu_power_manager.subprocess.run")
    def test_get_power_draw_returns_value(self, mock_run):
        mock_run.return_value = Mock(returncode=0, stdout="150.5\n")
        config = GpuPowerConfig(enabled=True, gpu_index=0)
        manager = GpuPowerManager(config)
        power = manager.get_power_draw()
        self.assertAlmostEqual(power, 150.5)

    @patch("frigate.detectors.gpu_power_manager.subprocess.run")
    def test_get_power_draw_when_smi_unavailable(self, mock_run):
        mock_run.side_effect = FileNotFoundError()
        config = GpuPowerConfig(enabled=True)
        manager = GpuPowerManager(config)
        self.assertIsNone(manager.get_power_draw())

    @patch("frigate.detectors.gpu_power_manager.subprocess.run")
    def test_get_stats(self, mock_run):
        mock_run.return_value = Mock(returncode=0, stdout="0\n")
        config = GpuPowerConfig(enabled=True)
        manager = GpuPowerManager(config)
        stats = manager.get_stats()
        self.assertIn("state", stats)
        self.assertIn("last_activity", stats)
        self.assertIn("nvidia_smi_available", stats)
        self.assertEqual(stats["state"], "sleep")

    @patch("frigate.detectors.gpu_power_manager.subprocess.run")
    def test_wake_calls_nvidia_smi_commands(self, mock_run):
        mock_run.return_value = Mock(returncode=0, stdout="0\n")
        config = GpuPowerConfig(enabled=True, gpu_index=0, normal_power_limit=150)
        manager = GpuPowerManager(config)
        manager.request_wake()

        # Called for initial check, then -pm 1, then -pl
        self.assertGreaterEqual(mock_run.call_count, 2)
        calls = [call[0][0] for call in mock_run.call_args_list]
        has_pm1 = any("-pm" in c and "1" in c for c in calls)
        self.assertTrue(has_pm1)

    @patch("frigate.detectors.gpu_power_manager.subprocess.run")
    def test_sleep_calls_nvidia_smi_commands(self, mock_run):
        mock_run.return_value = Mock(returncode=0, stdout="0\n")
        config = GpuPowerConfig(enabled=True, gpu_index=0, idle_timeout=0.01)
        manager = GpuPowerManager(config)
        manager.request_wake()
        manager.report_idle()

        time.sleep(0.02)
        mock_run.reset_mock()
        manager.check_sleep()

        calls = [call[0][0] for call in mock_run.call_args_list]
        has_pm0 = any("-pm" in c and "0" in c for c in calls)
        self.assertTrue(has_pm0)
