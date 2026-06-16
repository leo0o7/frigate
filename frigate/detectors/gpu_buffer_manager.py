"""Pre-allocated GPU buffer manager for the detection pipeline."""

import logging

logger = logging.getLogger(__name__)

# Try to import cuda-python; the module is ``None`` when unavailable.
try:
    from cuda import cuda
except ImportError:
    cuda = None  # type: ignore[assignment]


class GpuBufferManager:
    """Manages a pool of pre-allocated CUDA device buffers.

    All ``cudaMalloc`` / ``cudaFree`` calls happen during
    ``register_model()`` and ``reset()`` — never in the per-frame
    hot path.
    """

    def __init__(self):
        self._pointers: dict[str, int] = {}
        self._sizes: dict[str, int] = {}
        self.out_of_memory: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def register_model(
        self,
        model_name: str,
        frame_height: int,
        frame_width: int,
        model_height: int,
        model_width: int,
        input_tensor_layout: str = "nhwc",
    ) -> None:
        """Allocate all GPU buffers for a camera / model pair.

        Args:
            model_name: Arbitrary label used as a key prefix.
            frame_height: Height of the full-resolution YUV frame (pixels).
            frame_width: Width of the full-resolution YUV frame (pixels).
            model_height: Model input height (pixels).
            model_width: Model input width (pixels).
            input_tensor_layout: ``"nhwc"`` or ``"nchw"`` — currently
                only affects documentation, not buffer size.
        """
        if cuda is None:
            logger.error("cuda-python is not available")
            self.out_of_memory = True
            return

        sizes = _compute_buffer_sizes(
            frame_height, frame_width, model_height, model_width
        )

        for name, size in sizes.items():
            if self.out_of_memory:
                return
            pointer = self._cuda_alloc(size)
            if pointer is None:
                self.out_of_memory = True
                return
            key = f"{model_name}:{name}"
            self._pointers[key] = pointer
            self._sizes[key] = size

    def get_buffer(self, name: str) -> int | None:
        """Return the CUDA pointer for *name*, or ``None``.

        The *name* should be ``"<model_name>:<buffer_name>"``.  For
        backward convenience a bare ``<buffer_name>`` is also accepted
        when only one model has been registered.
        """
        if name in self._pointers:
            return self._pointers.get(name)

        matches = [k for k in self._pointers if k.endswith(":" + name)]
        if len(matches) == 1:
            return self._pointers[matches[0]]

        if matches:
            logger.warning(
                "Ambiguous buffer name %s — matches %d models", name, len(matches)
            )
            return None

        if self.out_of_memory:
            return None
        logger.debug("Buffer %s not found (no model registered yet)", name)
        return None

    def reset(self) -> None:
        """Free all allocated GPU memory and reset state."""
        for key, ptr in self._pointers.items():
            self._cuda_free(ptr)
            logger.debug("Freed GPU buffer %s", key)
        self._pointers.clear()
        self._sizes.clear()
        self.out_of_memory = False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _cuda_alloc(self, size: int) -> int | None:
        """Allocate *size* bytes on the default CUDA device."""
        try:
            err, ptr = cuda.cuMemAlloc(size)
            if err != cuda.CUresult.CUDA_SUCCESS:
                logger.error("cuMemAlloc returned %s for %d bytes", err, size)
                self.out_of_memory = True
                return None
            return ptr
        except Exception as ex:
            logger.exception("cuMemAlloc failed for %d bytes: %s", size, ex)
            self.out_of_memory = True
            return None

    def _cuda_free(self, ptr: int) -> None:
        """Free a CUDA pointer, logging but not raising on error."""
        try:
            cuda.cuMemFree(ptr)
        except Exception as ex:
            logger.exception("cuMemFree failed for pointer %s: %s", hex(ptr), ex)


# ------------------------------------------------------------------
# Module-level helpers
# ------------------------------------------------------------------


def _compute_buffer_sizes(
    frame_height: int,
    frame_width: int,
    model_height: int,
    model_width: int,
) -> dict[str, int]:
    """Return ``{name: size_in_bytes}`` for the given dimensions."""
    return {
        "yuv_frame": frame_height * 3 // 2 * frame_width,
        "rgb_intermediate": model_height * model_width * 3,
        "tensor": model_height * model_width * 3 * 4,
        "output_detections": 20 * 6 * 4,
        "nms_output": 20 * 6 * 4,
    }
