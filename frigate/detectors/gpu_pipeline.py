"""GPU pipeline availability detection for Frigate NVR."""

import logging

logger = logging.getLogger(__name__)

# Minimum CUDA driver version required for CUDA graphs (R455+)
_MIN_DRIVER_VERSION = 11000

# CUDA device attribute IDs for compute capability
_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75
_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76


def is_gpu_pipeline_available() -> tuple[bool, str]:
    """Check whether the end-to-end GPU detection pipeline can run.

    The pipeline requires CUDA (via ``cuda-python``), a GPU with
    compute capability >= 6.1 (Pascal or newer), and the NVIDIA NPP
    library for preprocessing.

    Returns:
        A ``(available, reason)`` pair where *available* is ``True``
        when all prerequisites are met and *reason* is a human-readable
        explanation when *available* is ``False`` (empty string on
        success).
    """
    # ------------------------------------------------------------------
    # 1. cuda-python package installed
    # ------------------------------------------------------------------
    try:
        from cuda import cuda
    except ImportError:
        return False, "cuda-python package is not installed"

    # ------------------------------------------------------------------
    # 2. CUDA driver present and recent enough
    # ------------------------------------------------------------------
    try:
        err, ver = cuda.cuDriverGetVersion()
        if err != cuda.CUresult.CUDA_SUCCESS:
            return False, f"cuDriverGetVersion returned error {err}"
        if ver < _MIN_DRIVER_VERSION:
            return (
                False,
                f"CUDA driver version {ver} is too old (need >= {_MIN_DRIVER_VERSION})",
            )
    except Exception as ex:
        logger.exception("Failed to query CUDA driver version")
        return False, f"failed to query CUDA driver: {ex}"

    # ------------------------------------------------------------------
    # 3. At least one CUDA-capable device with CC >= 6.1
    # ------------------------------------------------------------------
    try:
        err = cuda.cuInit(0)
        if err != cuda.CUresult.CUDA_SUCCESS:
            return False, f"cuInit returned error {err}"

        err, count = cuda.cuDeviceGetCount()
        if err != cuda.CUresult.CUDA_SUCCESS or count == 0:
            return False, "no CUDA-capable devices found"

        err, device = cuda.cuDeviceGet(0)
        if err != cuda.CUresult.CUDA_SUCCESS:
            return False, "failed to get primary CUDA device"

        err, major = cuda.cuDeviceGetAttribute(
            device, _CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
        )
        if err != cuda.CUresult.CUDA_SUCCESS:
            return False, "failed to get compute capability major"

        err, minor = cuda.cuDeviceGetAttribute(
            device, _CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR
        )
        if err != cuda.CUresult.CUDA_SUCCESS:
            return False, "failed to get compute capability minor"

        if (major, minor) < (6, 1):
            return (
                False,
                f"GPU compute capability {major}.{minor} is too old (need >= 6.1)",
            )
    except Exception as ex:
        logger.exception("Failed to query GPU compute capability")
        return False, f"failed to query GPU: {ex}"

    # ------------------------------------------------------------------
    # 4. NPP library available
    # ------------------------------------------------------------------
    if not _npp_available():
        return False, "NPP library is not available"

    return True, ""


def _npp_available() -> bool:
    """Check whether the NVIDIA NPP library can be imported."""
    try:
        import cuda.npp  # noqa: F401
    except (ImportError, AttributeError):
        return False
    return True
