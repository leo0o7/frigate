"""NVENC session tracking for concurrent encoding session management.

NVIDIA GPUs have a hard limit on concurrent NVENC encoding sessions,
which varies by generation. This module tracks active sessions and
provides CPU fallback when the limit is reached.
"""

import logging
import threading
from typing import Optional

logger = logging.getLogger(__name__)

_semaphore: Optional[threading.BoundedSemaphore] = None
_limit: int = 2


def _detect_session_limit() -> int:
    """Detect NVENC session limit via NVML, falling back to GPU generation.

    Returns the maximum number of concurrent NVENC sessions supported.
    """
    try:
        import py3nvml.py3nvml as nvml

        nvml.nvmlInit()
        device_count = nvml.nvmlDeviceGetCount()

        if device_count == 0:
            return 2

        handle = nvml.nvmlDeviceGetHandleByIndex(0)
        cuda_major, _ = nvml.nvmlDeviceGetCudaComputeCapability(handle)

        if cuda_major >= 9:
            return 8
        elif cuda_major == 8:
            return 5
        elif cuda_major == 7:
            return 3
        else:
            return 2
    except Exception:
        logger.debug(
            "Failed to detect NVENC session limit via NVML, "
            "falling back to safe default of 2"
        )
        return 2


def _ensure_semaphore() -> None:
    global _semaphore, _limit
    if _semaphore is None:
        _limit = _detect_session_limit()
        _semaphore = threading.BoundedSemaphore(_limit)
        logger.debug("NVENC session limit set to %d", _limit)


def acquire_nvenc_session(timeout: float = 5.0) -> bool:
    """Acquire an NVENC session slot.

    Args:
        timeout: Maximum time to wait for a slot in seconds.

    Returns:
        True if a session slot was acquired, False if the limit is reached.
    """
    _ensure_semaphore()
    result = _semaphore.acquire(blocking=True, timeout=timeout)
    if result:
        logger.debug("NVENC session acquired")
    else:
        logger.warning("NVENC session limit reached, falling back to CPU encoding")
    return result


def release_nvenc_session() -> None:
    """Release an NVENC session slot.

    Safe to call even if no session was acquired by the caller --
    BoundedSemaphore raises ValueError on over-release, which is caught.
    """
    if _semaphore is not None:
        try:
            _semaphore.release()
            logger.debug("NVENC session released")
        except ValueError:
            logger.debug("Ignored spurious NVENC session release")
