"""NPP-accelerated frame preprocessing for the GPU detection pipeline."""

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# -------------------------------------------------------------------
# Lazy imports for optional CUDA / NPP dependencies
# -------------------------------------------------------------------
try:
    from cuda import cuda
except ImportError:
    cuda = None  # type: ignore[assignment]

try:
    from cuda import npp
except (ImportError, AttributeError):
    npp = None  # type: ignore[assignment]


class NppError(Exception):
    """Raised when an NPP or CUDA call fails during preprocessing.

    The caller should fall back to the CPU preprocessing path.
    """


_MAX_REGIONS = 20


class NppFramePreprocessor:
    """GPU-accelerated frame preprocessor using NPP.

    Handles the full preprocessing chain: YUV upload, crop, colour
    conversion, resize, and normalisation — all on-device, with no
    numpy allocations in the hot path.

    Buffers are obtained from a :class:`GpuBufferManager` that must
    already have a model registered under *model_name*.
    """

    def __init__(
        self,
        buffer_manager: Any,
        model_name: str,
        frame_height: int,
        frame_width: int,
        model_height: int,
        model_width: int,
    ) -> None:
        self._bm = buffer_manager
        self._model_name = model_name
        self._frame_height = frame_height
        self._frame_width = frame_width
        self._model_height = model_height
        self._model_width = model_width

        # Resolve GPU buffer pointers (may be None if OOM).
        self.yuv_ptr = buffer_manager.get_buffer(f"{model_name}:yuv_frame")
        self.rgb_ptr = buffer_manager.get_buffer(f"{model_name}:rgb_intermediate")
        self.tensor_ptr = buffer_manager.get_buffer(f"{model_name}:tensor")

        # Create a dedicated CUDA stream for preprocessing.
        self.stream = self._create_stream()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_regions(
        self, frame_np: np.ndarray, regions: list[tuple[int, int, int, int]]
    ) -> int:
        """Upload *frame_np* to the GPU YUV buffer and preprocess each
        *region*.

        Each region is ``(x1, y1, x2, y2)`` in frame coordinates.
        Returns the CUDA device pointer of the batched FP32 tensor, or
        raises :class:`NppError` on failure.

        The caller **must** synchronise ``self.stream`` before reading
        the output tensor.
        """
        if cuda is None or npp is None:
            raise NppError("CUDA or NPP is not available")

        if self.yuv_ptr is None or self.rgb_ptr is None or self.tensor_ptr is None:
            raise NppError("GPU buffers not allocated (out of memory?)")

        if not regions:
            return self.tensor_ptr

        # ------------------------------------------------------------------
        # 1. Upload the full YUV420p frame to the pre-allocated GPU buffer
        # ------------------------------------------------------------------
        self._upload_yuv_frame(frame_np)

        # ------------------------------------------------------------------
        # 2. Process each region sequentially on the same stream
        # ------------------------------------------------------------------
        for i, region in enumerate(regions):
            if i >= _MAX_REGIONS:
                logger.warning(
                    "Truncating %d regions to max %d", len(regions), _MAX_REGIONS
                )
                break
            self._process_single_region(i, region)

        return self.tensor_ptr

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _create_stream(self) -> int | None:
        """Create a CUDA stream for async preprocessing."""
        if cuda is None:
            return None
        try:
            err, stream = cuda.cuStreamCreate(0)
            if err != cuda.CUresult.CUDA_SUCCESS:
                logger.error("cuStreamCreate returned %s", err)
                return None
            return stream
        except Exception as ex:
            logger.exception("Failed to create CUDA stream: %s", ex)
            return None

    def _upload_yuv_frame(self, frame_np: np.ndarray) -> None:
        """Copy the CPU YUV420p frame to the pre-allocated GPU buffer."""
        src_pitch = self._frame_width
        dst_pitch = self._frame_width
        height = self._frame_height * 3 // 2  # Y + U + V planes

        # 2D copy of the Y plane (pitch may differ if the CPU buffer
        # has padding — we assume tight packing for now).
        try:
            err = cuda.cuMemcpy2DAsync(
                cuda.CUDA_MEMCPY2D(
                    srcXInBytes=0,
                    srcY=0,
                    srcMemoryType=cuda.CUmemorytype.CU_MEMORYTYPE_HOST,
                    srcHost=frame_np.ctypes.data,
                    srcPitch=src_pitch,
                    dstXInBytes=0,
                    dstY=0,
                    dstMemoryType=cuda.CUmemorytype.CU_MEMORYTYPE_DEVICE,
                    dstDevice=self.yuv_ptr,
                    dstPitch=dst_pitch,
                    WidthInBytes=src_pitch,
                    Height=height,
                ),
                self.stream,
            )
            if err != cuda.CUresult.CUDA_SUCCESS:
                raise NppError(f"cuMemcpy2DAsync returned {err}")
        except NppError:
            raise
        except Exception as ex:
            raise NppError(f"YUV upload failed: {ex}") from ex

    def _process_single_region(self, index: int, region: tuple) -> None:
        """Run the full NPP preprocessing chain for one *region*.

        The result is written to the FP32 output slice for this region.
        """
        x1, y1, x2, y2 = region
        region_w = x2 - x1
        region_h = y2 - y1

        clamp_w = min(region_w, self._frame_width - x1)
        clamp_h = min(region_h, self._frame_height - y1)

        if clamp_w <= 0 or clamp_h <= 0:
            logger.warning("Skipping empty region %s", region)
            return

        # --- 2a. Crop + YUV→RGB conversion ---
        self._yuv_to_rgb(x1, y1, clamp_w, clamp_h)

        # --- 2b. Resize ---
        self._resize_rgb(clamp_w, clamp_h)

        # --- 2c. Normalise uint8 → float32 ---
        self._normalize(index)

    def _yuv_to_rgb(self, x: int, y: int, w: int, h: int) -> None:
        """Convert a YUV420p region to RGB using NPP."""
        try:
            src_size = npp.NppiSize(
                nWidth=self._frame_width, nHeight=self._frame_height
            )
            src_roi = npp.NppiRect(x=x, y=y, width=w, height=h)

            err = npp.nppiYUVToRGB_8u_P3R3C4(
                # Y plane
                self.yuv_ptr,
                self._frame_width,
                # U plane (half resolution)
                self.yuv_ptr + self._frame_height * self._frame_width,
                self._frame_width // 2,
                # V plane (half resolution)
                self.yuv_ptr + self._frame_height * self._frame_width * 5 // 4,
                self._frame_width // 2,
                # Output RGB
                self.rgb_ptr,
                w * 4,  # line stride (4 bytes per pixel RGBA)
                src_size,
                src_roi,
            )
            if err != npp.NPP_SUCCESS:
                raise NppError(f"nppiYUVToRGB_8u_P3R3C4 returned {err}")
        except NppError:
            raise
        except Exception as ex:
            raise NppError(f"YUV→RGB conversion failed: {ex}") from ex

    def _resize_rgb(self, src_w: int, src_h: int) -> None:
        """Resize the RGB intermediate buffer to model dimensions."""
        try:
            src_size = npp.NppiSize(nWidth=src_w, nHeight=src_h)
            dst_size = npp.NppiSize(
                nWidth=self._model_width, nHeight=self._model_height
            )
            # Bounding rectangle for the destination
            dst_roi = npp.NppiRect(
                x=0, y=0, width=self._model_width, height=self._model_height
            )

            err = npp.nppiResize_8u_C4R(
                self.rgb_ptr,
                src_w * 4,
                src_size,
                npp.NppiRect(x=0, y=0, width=src_w, height=src_h),
                self.rgb_ptr,
                self._model_width * 4,
                dst_size,
                dst_roi,
                npp.NPPI_INTER_LINEAR,
            )
            if err != npp.NPP_SUCCESS:
                raise NppError(f"nppiResize_8u_C4R returned {err}")
        except NppError:
            raise
        except Exception as ex:
            raise NppError(f"RGB resize failed: {ex}") from ex

    def _normalize(self, region_index: int) -> None:
        """Convert the resized RGB to float32 [0, 1] in-place.

        Writes to a contiguous slice of the batched tensor.
        """
        model_pixels = self._model_height * self._model_width
        tensor_offset = region_index * model_pixels * 3 * 4  # 4 bytes per float32
        dst_ptr = self.tensor_ptr + tensor_offset

        try:
            # Stage 1: uint8 → float32 (still 4-channel RGBA)
            err = npp.nppiConvert_8u32f_C4R(
                self.rgb_ptr,
                self._model_width * 4,
                dst_ptr,
                self._model_width * 4 * 4,  # float stride: 4 × 4 bytes
                npp.NppiSize(nWidth=self._model_width, nHeight=self._model_height),
            )
            if err != npp.NPP_SUCCESS:
                raise NppError(f"nppiConvert_8u32f_C4R returned {err}")

            # Stage 2: divide by 255.0
            err = npp.nppiDivC_32f_C4R(
                dst_ptr,
                self._model_width * 4 * 4,
                dst_ptr,
                self._model_width * 4 * 4,
                npp.NppiSize(nWidth=self._model_width, nHeight=self._model_height),
                npp.Npp32f(255.0),
            )
            if err != npp.NPP_SUCCESS:
                raise NppError(f"nppiDivC_32f_C4R returned {err}")
        except NppError:
            raise
        except Exception as ex:
            raise NppError(f"Normalization failed: {ex}") from ex
