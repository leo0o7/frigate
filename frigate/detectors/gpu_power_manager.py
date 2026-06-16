"""GPU power state manager for energy-aware scheduling."""

import logging
import subprocess
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)

DEFAULT_IDLE_TIMEOUT = 30.0
DEFAULT_WAKE_TIMEOUT = 10.0


class GpuPowerState(Enum):
    UNKNOWN = "unknown"
    SLEEP = "sleep"
    WAKING = "waking"
    ACTIVE = "active"
    COOLDOWN = "cooldown"


@dataclass
class GpuPowerConfig:
    enabled: bool = False
    idle_timeout: float = DEFAULT_IDLE_TIMEOUT
    wake_timeout: float = DEFAULT_WAKE_TIMEOUT
    gpu_index: int = 0
    min_power_limit: Optional[int] = None
    normal_power_limit: Optional[int] = None


class GpuPowerManager:
    """Manages NVIDIA GPU power state transitions.

    Keeps the GPU at minimal power when idle and wakes it on demand
    when detection work arrives. Wraps nvidia-smi commands.
    """

    def __init__(self, config: GpuPowerConfig):
        self.config = config
        self.state = GpuPowerState.UNKNOWN
        self.last_activity: float = 0.0
        self.wake_start: float = 0.0
        self._lock = threading.Lock()
        self._nvidia_smi_available: Optional[bool] = None

        if config.enabled:
            self._check_nvidia_smi()
            if self._nvidia_smi_available:
                self.state = GpuPowerState.SLEEP
                logger.info(
                    "GPU power management enabled, idle timeout %.1fs",
                    config.idle_timeout,
                )
            else:
                self.state = GpuPowerState.ACTIVE
                logger.warning("nvidia-smi not found, GPU power management disabled")
        else:
            self.state = GpuPowerState.ACTIVE

    def _check_nvidia_smi(self) -> None:
        """Check if nvidia-smi is available."""
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            self._nvidia_smi_available = result.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            self._nvidia_smi_available = False

    def request_wake(self) -> None:
        """Called when a frame is about to be sent to the GPU detector."""
        with self._lock:
            if self.state == GpuPowerState.SLEEP:
                self.state = GpuPowerState.WAKING
                self.wake_start = time.monotonic()
                logger.info("GPU waking up...")
                self._wake_gpu()
                self.state = GpuPowerState.ACTIVE
                wake_duration = time.monotonic() - self.wake_start
                logger.info("GPU active after %.1fs wake time", wake_duration)
            elif self.state == GpuPowerState.COOLDOWN:
                self.last_activity = time.monotonic()
                self.state = GpuPowerState.ACTIVE
            elif self.state == GpuPowerState.WAKING:
                pass

    def report_idle(self) -> None:
        """Called after GPU finishes processing a frame."""
        with self._lock:
            self.last_activity = time.monotonic()
            if self.state == GpuPowerState.ACTIVE:
                self.state = GpuPowerState.COOLDOWN

    def check_sleep(self) -> None:
        """Called periodically to check if GPU should sleep."""
        with self._lock:
            if self.state != GpuPowerState.COOLDOWN:
                return

            elapsed = time.monotonic() - self.last_activity
            if elapsed >= self.config.idle_timeout:
                logger.info(
                    "GPU idle for %.1fs, putting to sleep",
                    elapsed,
                )
                self._sleep_gpu()
                self.state = GpuPowerState.SLEEP

    def get_state(self) -> GpuPowerState:
        with self._lock:
            return self.state

    def get_power_draw(self) -> Optional[float]:
        """Read current GPU power draw in watts."""
        if not self._nvidia_smi_available:
            return None

        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    f"--id={self.config.gpu_index}",
                    "--query-gpu=power.draw",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0 and result.stdout.strip():
                return float(result.stdout.strip())
        except (ValueError, subprocess.TimeoutExpired, FileNotFoundError):
            pass

        return None

    def _wake_gpu(self) -> None:
        """Enable persistence mode and restore normal power limit."""
        if not self._nvidia_smi_available:
            return

        try:
            subprocess.run(
                ["nvidia-smi", "-pm", "1"],
                capture_output=True,
                text=True,
                timeout=5,
            )

            if self.config.normal_power_limit is not None:
                subprocess.run(
                    [
                        "nvidia-smi",
                        f"--id={self.config.gpu_index}",
                        "-pl",
                        str(self.config.normal_power_limit),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
        except subprocess.TimeoutExpired:
            logger.warning("Timeout waking GPU")
        except FileNotFoundError:
            pass

    def _sleep_gpu(self) -> None:
        """Disable persistence mode and reduce power limit."""
        if not self._nvidia_smi_available:
            return

        try:
            if self.config.min_power_limit is not None:
                subprocess.run(
                    [
                        "nvidia-smi",
                        f"--id={self.config.gpu_index}",
                        "-pl",
                        str(self.config.min_power_limit),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )

            subprocess.run(
                ["nvidia-smi", "-pm", "0"],
                capture_output=True,
                text=True,
                timeout=5,
            )
        except subprocess.TimeoutExpired:
            logger.warning("Timeout sleeping GPU")
        except FileNotFoundError:
            pass

    def get_stats(self) -> dict:
        """Return current stats for metrics emission."""
        with self._lock:
            return {
                "state": self.state.value,
                "last_activity": self.last_activity,
                "nvidia_smi_available": self._nvidia_smi_available or False,
            }
