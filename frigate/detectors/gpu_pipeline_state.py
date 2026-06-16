"""Per-camera GPU pipeline state machine for graceful fallback."""

import logging
import time
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)

# Seconds to wait before retrying GPU allocation after OOM
_RETRY_INTERVAL_SECONDS = 60


class GpuPipelineState(str, Enum):
    UNAVAILABLE = "unavailable"
    DEGRADED = "degraded"
    ACTIVE = "active"
    FALLBACK_GRAPH = "fallback_graph"


_VALID_TRANSITIONS: dict[GpuPipelineState, set[GpuPipelineState]] = {
    GpuPipelineState.UNAVAILABLE: {GpuPipelineState.ACTIVE},
    GpuPipelineState.ACTIVE: {
        GpuPipelineState.DEGRADED,
        GpuPipelineState.FALLBACK_GRAPH,
    },
    GpuPipelineState.FALLBACK_GRAPH: {GpuPipelineState.DEGRADED},
    GpuPipelineState.DEGRADED: {
        GpuPipelineState.ACTIVE,
        GpuPipelineState.UNAVAILABLE,
    },
}


class GpuPipelineStateManager:
    """Tracks the GPU pipeline state for a single camera.

    Transitions are validated against :data:`_VALID_TRANSITIONS` and
    every transition is logged with a reason and timestamp.
    """

    def __init__(
        self, camera_name: str, initial: GpuPipelineState = GpuPipelineState.UNAVAILABLE
    ) -> None:
        self._camera_name = camera_name
        self._state = initial
        self._last_transition_time = time.monotonic()
        self._last_oom_time: Optional[float] = None
        self._transition_count = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def state(self) -> GpuPipelineState:
        return self._state

    def transition(self, new_state: GpuPipelineState, reason: str) -> None:
        """Transition to *new_state* with a human-readable *reason*.

        Logs the transition at ``INFO`` level (or ``WARNING`` for
        transitions to less-capable states).
        """
        allowed = _VALID_TRANSITIONS.get(self._state, set())
        if new_state not in allowed:
            logger.debug(
                "Ignoring invalid transition %s -> %s for %s (allowed: %s)",
                self._state.value,
                new_state.value,
                self._camera_name,
                [s.value for s in allowed],
            )
            return

        log_level = (
            logging.INFO if new_state in (GpuPipelineState.ACTIVE,) else logging.WARNING
        )

        self._transition_count += 1
        old = self._state
        self._state = new_state
        self._last_transition_time = time.monotonic()

        if new_state == GpuPipelineState.DEGRADED:
            self._last_oom_time = time.monotonic()

        logger.log(
            log_level,
            "%s: gpu_pipeline %s -> %s (%s)",
            self._camera_name,
            old.value,
            new_state.value,
            reason,
        )

    def should_retry(self) -> bool:
        """Return ``True`` if enough time has passed since the last OOM
        to attempt re-initialising the GPU pipeline."""
        if self._last_oom_time is None:
            return False
        elapsed = time.monotonic() - self._last_oom_time
        return elapsed >= _RETRY_INTERVAL_SECONDS

    def mark_retried(self) -> None:
        """Reset the OOM timer after a retry attempt."""
        self._last_oom_time = None

    def get_stats(self) -> dict:
        """Return a snapshot of the current state for metrics emission."""
        return {
            "camera": self._camera_name,
            "state": self._state.value,
            "transition_count": self._transition_count,
            "last_transition_seconds_ago": time.monotonic()
            - self._last_transition_time,
        }
