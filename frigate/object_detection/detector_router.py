"""Per-object-type detector routing for heterogeneous detection."""

import logging
from multiprocessing import Queue
from typing import Optional

logger = logging.getLogger(__name__)


class DetectorRouter:
    """Resolves which detector queue to use for a given detection context.

    Resolution order:
    1. Per-object-type override (objects.object_detectors[label].primary)
    2. Camera default detector (objects.detector)
    3. First configured detector (fallback)
    """

    def __init__(
        self,
        object_detectors: dict,
        default_detector: str,
        detection_queues: dict[str, Queue],
    ):
        self.object_detectors = object_detectors
        self.default_detector = default_detector
        self.queues = detection_queues

    @classmethod
    def from_camera_config(cls, camera_config, detection_queues):
        """Create a DetectorRouter from a CameraConfig instance."""
        return cls(
            object_detectors=camera_config.objects.object_detectors,
            default_detector=camera_config.objects.detector,
            detection_queues=detection_queues,
        )

    def get_queue(
        self,
        object_types: set[str],
        is_motion_region: bool = False,
    ) -> tuple[Queue, Optional[Queue]]:
        """Returns (primary_queue, optional_secondary_queue).

        For motion-driven regions with no tracked objects, uses the camera
        default detector. For regions with tracked objects, checks per-object
        overrides first.
        """
        if not is_motion_region:
            for obj_type in object_types:
                if obj_type in self.object_detectors:
                    assignment = self.object_detectors[obj_type]
                    primary = self.queues[assignment.primary]
                    secondary = (
                        self.queues[assignment.secondary]
                        if assignment.secondary
                        else None
                    )
                    logger.debug(
                        "Routing '%s' -> primary=%s secondary=%s",
                        obj_type,
                        assignment.primary,
                        assignment.secondary or "none",
                    )
                    return primary, secondary

        detector_name = self.default_detector or next(iter(self.queues))
        logger.debug("Routing (default) -> %s", detector_name)
        return self.queues[detector_name], None
