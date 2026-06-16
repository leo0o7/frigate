"""DetectionScheduler — batched-region dispatch for the GPU pipeline."""

import logging
from typing import Any

import numpy as np

from frigate.util.object import is_object_filtered

logger = logging.getLogger(__name__)


class DetectionScheduler:
    """Collects all detection regions for a frame and dispatches them as
    a single batched GPU call.

    For fixed-batch models (the common case), each region's inference
    reads from a slice of the pre-allocated GPU tensor — no CPU re-upload.
    """

    def __init__(
        self,
        npp_preprocessor: Any,
        graph_runner: Any,
        model_config: Any,
        detect_config: Any,
    ) -> None:
        self._npp = npp_preprocessor
        self._graph = graph_runner
        self._model_config = model_config
        self._detect_config = detect_config

    def detect_batch(
        self,
        frame: np.ndarray,
        regions: list[tuple[int, int, int, int]],
        objects_to_track: list[str],
        object_filters: dict[str, Any],
    ) -> list[tuple]:
        """Process all *regions* as a batched GPU call.

        Args:
            frame: CPU YUV420p frame.
            regions: List of ``(x1, y1, x2, y2)`` tuples.
            objects_to_track: Labels to track (from config).
            object_filters: Per-label filter thresholds.

        Returns:
            Consolidated detections in the same format as
            :func:`frigate.util.object.reduce_detections`.
        """
        if not regions:
            return []

        # ------------------------------------------------------------------
        # 1. Preprocess all regions on GPU in a single call
        # ------------------------------------------------------------------
        self._npp.process_regions(frame, regions)

        # ------------------------------------------------------------------
        # 2. Run inference — per-region (fixed batch) or single call
        # ------------------------------------------------------------------
        all_raw: list[Any] = []
        for i, _ in enumerate(regions):
            self._graph.replay()
            raw = self._graph.copy_results_to_cpu()
            all_raw.append(raw)

        # ------------------------------------------------------------------
        # 3. Parse raw outputs into the standard detection tuple format
        # ------------------------------------------------------------------
        detections: list[tuple] = []
        for i, region in enumerate(regions):
            x1, y1, x2, y2 = region
            rw = x2 - x1
            rh = y2 - y1

            if i < len(all_raw):
                region_out = all_raw[i]
            else:
                continue

            output_array = region_out[0] if isinstance(region_out, list) else region_out
            if not isinstance(output_array, np.ndarray):
                continue

            # output_array shape: (1, num_detections, 6) or (num_detections, 6)
            if output_array.ndim == 3:
                batch_slice = output_array[0]
            else:
                batch_slice = output_array

            for d in batch_slice:
                result = self._parse_detection(
                    d,
                    region,
                    x1,
                    y1,
                    rw,
                    rh,
                    objects_to_track,
                    object_filters,
                )
                if result is not None:
                    detections.append(result)

        return detections

    def _parse_detection(
        self,
        detection_row: np.ndarray,
        region: tuple[int, int, int, int],
        region_x: int,
        region_y: int,
        region_w: int,
        region_h: int,
        objects_to_track: list[str],
        object_filters: dict[str, Any],
    ) -> tuple | None:
        """Parse a single raw detection row into the standard tuple format.

        *detection_row* is expected to be ``[class_id, confidence,
        x_center, y_center, width, height]`` (normalized 0-1 within
        the region).
        """
        if len(detection_row) < 6:
            return None

        class_id = int(detection_row[0])
        score = float(detection_row[1])
        label = self._model_config.labelmap.get(class_id, str(class_id))

        if objects_to_track and label not in objects_to_track:
            return None

        # Convert from normalized model coords to frame pixel coords
        cx = detection_row[2] * region_w + region_x
        cy = detection_row[3] * region_h + region_y
        bw = detection_row[4] * region_w
        bh = detection_row[5] * region_h

        x_min = int(max(0, cx - bw / 2))
        y_min = int(max(0, cy - bh / 2))
        x_max = int(min(self._detect_config.width - 1, cx + bw / 2))
        y_max = int(min(self._detect_config.height - 1, cy + bh / 2))

        if (
            x_min >= self._detect_config.width - 1
            or y_min >= self._detect_config.height - 1
        ):
            return None

        width = x_max - x_min
        height = y_max - y_min
        area = width * height
        ratio = width / max(1, height)

        det = (label, score, (x_min, y_min, x_max, y_max), area, ratio, region)

        if is_object_filtered(det, objects_to_track, object_filters):
            return None

        return det
