"""Energy-aware scheduling policy for heterogeneous detection."""

import logging
import time
from collections import deque, namedtuple
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

DeferredRegion = namedtuple("DeferredRegion", ["frame", "region", "timestamp"])


@dataclass
class EnergySchedulerConfig:
    enabled: bool = False
    min_frames_per_wake: int = 5
    max_deferred_regions: int = 30
    critical_labels: set[str] = field(default_factory=lambda: {"person", "car"})
    max_defer_time: float = 5.0


class EnergyAwareScheduler:
    """Decides whether waking the GPU is worth the energy cost.

    Key insight: waking a GPU costs ~300J (150W × 2s). Processing one
    frame costs ~15J (150W × 0.1s). Each wake cycle needs multiple
    frames to break even vs. leaving the GPU on continuously.
    """

    def __init__(self, config: EnergySchedulerConfig):
        self.config = config

        # Energy model defaults (configurable)
        self.wake_energy_joules = 300.0
        self.per_frame_energy_joules = 15.0

        # Wake tracking
        self.wake_window: deque[float] = deque(maxlen=100)
        self._enabled = config.enabled

        # Deferred queue
        self.deferred: deque[DeferredRegion] = deque(maxlen=config.max_deferred_regions)

        # Stats
        self.stats = {
            "wake_count": 0,
            "total_active_time": 0.0,
            "energy_saved_joules": 0.0,
            "deferred_triggers": 0,
            "expired_triggers": 0,
            "batch_sizes": [],
        }
        self._active_start: float = 0.0
        self._active_duration: float = 0.0

    def should_wake_for(
        self,
        trigger_reason: str,
        pending_frames: int,
        recent_trigger_rate: float,
    ) -> bool:
        """Return True if waking the GPU is worth the energy cost.

        Args:
            trigger_reason: Why the trigger fired (e.g. "low_confidence",
                          "motion_spike", "object_type_always")
            pending_frames: Number of frames already queued for GPU
            recent_trigger_rate: Triggers per second in recent history
            critical_labels: Object labels that always wake the GPU

        Returns:
            True if the GPU should be woken, False to defer
        """
        if not self._enabled:
            return True

        # If there are already pending frames, keep GPU awake
        if pending_frames > 0:
            return True

        # If trigger rate is high, keep GPU awake
        if recent_trigger_rate > 1.0:
            return True

        # Critical labels wake immediately
        if self._is_critical_trigger(trigger_reason):
            return True

        # If trigger rate is very low, skip GPU entirely
        if recent_trigger_rate < 1.0 / 300:  # <1 per 5 min
            return False

        # Motion spike with no pending frames: wait for batching
        if "motion_spike" in trigger_reason and pending_frames == 0:
            return False

        # Default: wake if we have enough pending work
        return pending_frames >= self.config.min_frames_per_wake

    def _is_critical_trigger(self, trigger_reason: str) -> bool:
        """Check if trigger reason involves a critical label."""
        for label in self.config.critical_labels:
            if label in trigger_reason:
                return True
        return False

    def defer_trigger(self, region: DeferredRegion) -> None:
        """Add a region to the deferred queue for later processing."""
        self.deferred.append(region)
        self.stats["deferred_triggers"] += 1

    def get_deferred_regions(self) -> list[DeferredRegion]:
        """Pop and return all deferred regions that haven't expired.

        Expired regions are dropped and counted.
        """
        now = time.monotonic()
        ready = []

        while self.deferred:
            region = self.deferred.popleft()
            age = now - region.timestamp

            if age > self.config.max_defer_time:
                self.stats["expired_triggers"] += 1
                logger.debug(
                    "Dropping deferred region after %.1fs (max %.1fs)",
                    age,
                    self.config.max_defer_time,
                )
                continue

            ready.append(region)

        if ready:
            self.stats["batch_sizes"].append(len(ready))

        return ready

    def report_wake(self) -> None:
        """Record a GPU wake event."""
        self._active_start = time.monotonic()
        self.wake_window.append(self._active_start)
        self.stats["wake_count"] += 1

    def report_sleep(self) -> None:
        """Record a GPU sleep event with energy estimation."""
        if self._active_start > 0:
            duration = time.monotonic() - self._active_start
            self._active_duration += duration

            frames_processed = (
                self.stats["batch_sizes"][-1] if self.stats["batch_sizes"] else 0
            )

            energy_if_always_on = duration * self.per_frame_energy_joules / 0.1
            energy_actual = (
                self.wake_energy_joules
                + frames_processed * self.per_frame_energy_joules
            )
            saved = max(0.0, energy_if_always_on - energy_actual)
            self.stats["energy_saved_joules"] += saved

            logger.info(
                "GPU sleep after %.1fs active, ~%.0fJ saved",
                duration,
                saved,
            )

    def get_stats(self) -> dict:
        return {
            **self.stats,
            "deferred_queue_size": len(self.deferred),
            "enabled": self._enabled,
        }

    def reset(self) -> None:
        """Reset scheduler state on config reload."""
        self.deferred.clear()
        self.wake_window.clear()
        for key in self.stats:
            if isinstance(self.stats[key], list):
                self.stats[key] = []
            else:
                self.stats[key] = 0
        self._active_start = 0.0
        self._active_duration = 0.0
