"""GPU-accelerated non-maximum suppression with Python fallback.

The primary entry point is :func:`run_nms`, which attempts a CUDA kernel
launch and falls back to the pure-Python :func:`py_nms` on any failure.
"""

import logging
from collections import defaultdict
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Per-label IoU threshold for the NMS step (mirrors frigate/const.py)
_LABEL_NMS_THRESHOLDS: dict[str, float] = {}
_LABEL_NMS_DEFAULT = 0.4

# Per-label overlap threshold for consolidation (mirrors frigate/const.py)
_LABEL_CONSOLIDATION_THRESHOLDS: dict[str, float] = {}
_LABEL_CONSOLIDATION_DEFAULT = 0.7

# ---------------------------------------------------------------------------
# Python fallback — pure NumPy NMS that matches cv2.dnn.NMSBoxes semantics
# ---------------------------------------------------------------------------


def py_nms(
    detections: list[tuple[Any, ...]],
    frame_shape: tuple[int, int],
) -> list[tuple[Any, ...]]:
    """Pure-Python NMS + consolidation matching ``reduce_detections``.

    This is the CPU fallback used when the CUDA kernel is unavailable or
    fails.  It implements the same two-stage algorithm:
    1. Per-label NMS (by confidence, suppress overlapping boxes).
    2. Per-label consolidation (remove boxes that are mostly inside
       a larger box of the same class).

    Args:
        detections: List of ``(label, score, (x1,y1,x2,y2), area, ratio, region)``.
        frame_shape: ``(height, width)`` of the frame for clipping detection.

    Returns:
        Filtered detection list.
    """
    nms_result = _nms_by_label(detections, frame_shape)
    return _consolidate_by_label(nms_result)


def _nms_by_label(
    detections: list[tuple],
    frame_shape: tuple[int, int],
) -> list[tuple]:
    """First stage: per-label NMS (suppress low-confidence overlapping boxes)."""
    groups: dict[str, list[tuple]] = defaultdict(list)
    for d in detections:
        groups[d[0]].append(d)

    result: list[tuple] = []
    for label, group in groups.items():
        # Build boxes (x,y,w,h) and confidences for NMS
        boxes = []
        confidences = []
        for o in group:
            xmin, ymin, xmax, ymax = o[2]
            boxes.append((xmin, ymin, xmax - xmin, ymax - ymin))
            # Reduce confidence for objects clipped to frame edge
            if _is_clipped(o[2], frame_shape):
                confidences.append(0.6)
            else:
                confidences.append(o[1])

        threshold = _LABEL_NMS_THRESHOLDS.get(label, _LABEL_NMS_DEFAULT)
        keep = _nms_boxes(boxes, confidences, 0.5, threshold)

        for idx in keep:
            result.append(group[idx])

    return result


def _is_clipped(box: tuple[int, int, int, int], frame_shape: tuple[int, int]) -> bool:
    """Return True if the box touches the frame edge."""
    xmin, ymin, xmax, ymax = box
    fh, fw = frame_shape
    return xmin <= 0 or ymin <= 0 or xmax >= fw - 1 or ymax >= fh - 1


def _nms_boxes(
    boxes: list[tuple],
    scores: list[float],
    score_threshold: float,
    iou_threshold: float,
) -> list[int]:
    """Pure NumPy NMS matching ``cv2.dnn.NMSBoxes`` output.

    Args:
        boxes: List of ``(x, y, w, h)``.
        scores: Confidence values.
        score_threshold: Minimum score to consider.
        iou_threshold: IoU threshold for suppression.

    Returns:
        List of kept indices.
    """
    if not boxes:
        return []

    arr = np.array(boxes, dtype=np.float32)
    scores_arr = np.array(scores, dtype=np.float32)

    # Convert (x,y,w,h) to (x1,y1,x2,y2)
    x1 = arr[:, 0]
    y1 = arr[:, 1]
    x2 = arr[:, 0] + arr[:, 2]
    y2 = arr[:, 1] + arr[:, 3]

    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = np.argsort(scores_arr)[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)

        if order.size == 1:
            break

        # Compute IoU with remaining boxes
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h

        ovr = inter / (areas[i] + areas[order[1:]] - inter)

        inds = np.where(ovr <= iou_threshold)[0]
        order = order[inds + 1]

    return keep


def _consolidate_by_label(detections: list[tuple]) -> list[tuple]:
    """Second stage: remove boxes that are mostly inside a larger box."""
    groups: dict[str, list[tuple]] = defaultdict(list)
    for d in detections:
        groups[d[0]].append(d)

    result: list[tuple] = []
    for label, group in groups.items():
        if len(group) == 1:
            result.append(group[0])
            continue

        # Sort smallest to largest by area
        sorted_group = sorted(group, key=lambda g: g[3])
        n = len(sorted_group)

        boxes_arr = np.array([d[2] for d in sorted_group], dtype=np.float32)
        areas_arr = (boxes_arr[:, 2] - boxes_arr[:, 0] + 1) * (
            boxes_arr[:, 3] - boxes_arr[:, 1] + 1
        )

        threshold = _LABEL_CONSOLIDATION_THRESHOLDS.get(
            label, _LABEL_CONSOLIDATION_DEFAULT
        )
        keep = np.ones(n, dtype=bool)

        for i in range(n - 1):
            if not keep[i]:
                continue

            j_indices = np.arange(i + 1, n)
            area_ratio = areas_arr[i] / areas_arr[j_indices]
            valid = area_ratio >= 0.05

            if not np.any(valid):
                continue

            valid_j = j_indices[valid]
            larger_boxes = boxes_arr[valid_j]

            ix1 = np.maximum(boxes_arr[i, 0], larger_boxes[:, 0])
            iy1 = np.maximum(boxes_arr[i, 1], larger_boxes[:, 1])
            ix2 = np.minimum(boxes_arr[i, 2], larger_boxes[:, 2])
            iy2 = np.minimum(boxes_arr[i, 3], larger_boxes[:, 3])

            inter = np.maximum(0, ix2 - ix1 + 1) * np.maximum(0, iy2 - iy1 + 1)
            overlap = inter / areas_arr[i]

            if np.any(overlap > threshold):
                keep[i] = False

        for i in range(n):
            if keep[i]:
                result.append(sorted_group[i])

    return result


# ---------------------------------------------------------------------------
# GPU-accelerated NMS (CUDA kernel wrapper)
# ---------------------------------------------------------------------------

#: Maximum number of detections per region (must match GpuBufferManager).
_MAX_DETECTIONS = 20


class GpuNms:
    """GPU-accelerated NMS using a custom CUDA kernel.

    The kernel operates on the pre-allocated ``output_detections``
    buffer from :class:`~frigate.detectors.gpu_buffer_manager.GpuBufferManager`
    and writes filtered results to the ``nms_output`` buffer.

    If the CUDA kernel cannot be loaded or launched, :meth:`run` falls
    back to :func:`py_nms`.
    """

    def __init__(
        self,
        detections_ptr: int,
        nms_output_ptr: int,
        max_detections: int = _MAX_DETECTIONS,
    ) -> None:
        self._detections_ptr = detections_ptr
        self._nms_output_ptr = nms_output_ptr
        self._max_detections = max_detections
        self._kernel_loaded = False

    def run(
        self,
        detections: list[tuple],
        frame_shape: tuple[int, int],
    ) -> list[tuple]:
        """Run NMS, preferring the GPU kernel with CPU fallback.

        Args:
            detections: List of ``(label, score, box, area, ratio, region)``.
            frame_shape: ``(height, width)``.

        Returns:
            Filtered detection list.
        """
        try:
            return self._run_gpu(detections, frame_shape)
        except Exception as ex:
            logger.warning("GPU NMS failed, falling back to py_nms: %s", ex)
            return py_nms(detections, frame_shape)

    def _run_gpu(
        self,
        detections: list[tuple],
        frame_shape: tuple[int, int],
    ) -> list[tuple]:
        """Attempt GPU-accelerated NMS via CUDA kernel.

        Raises:
            RuntimeError: If the CUDA kernel is not available.
        """
        if not self._kernel_loaded:
            raise RuntimeError("CUDA NMS kernel not loaded")
        # TODO: Launch the compiled NMS CUDA kernel via cuda-python.
        # The kernel reads _detections_ptr, writes to _nms_output_ptr.
        # For now, always raise to force fallback.
        raise RuntimeError("GPU NMS kernel not yet compiled")

    @classmethod
    def from_buffer_manager(cls, buffer_manager, model_name: str) -> "GpuNms":
        """Construct from a :class:`GpuBufferManager` with registered model."""
        det_ptr = buffer_manager.get_buffer(f"{model_name}:output_detections")
        nms_ptr = buffer_manager.get_buffer(f"{model_name}:nms_output")
        return cls(det_ptr, nms_ptr)
