"""Secondary trigger evaluator for heterogeneous detection."""

import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class SecondaryTriggerResult:
    should_trigger: bool = False
    reason: str = ""
    regions: list = field(default_factory=list)


class SecondaryTriggerEvaluator:
    """Decides when to escalate from primary to secondary detector.

    Trigger conditions:
    1. Low confidence — primary found objects below threshold
    2. Motion spike, zero detections — motion detected but nothing found
    3. Interval-based full scan — periodic full-frame sweep
    4. Object type always — configured labels always use secondary
    """

    def __init__(
        self,
        object_detectors: dict,
        motion_trigger_threshold: float = 0.3,
        motion_trigger_enabled: bool = False,
        interval_scan_frames: int = 0,
        interval_scan_enabled: bool = False,
    ):
        self.object_detectors = object_detectors
        self.motion_trigger_threshold = motion_trigger_threshold
        self.motion_trigger_enabled = motion_trigger_enabled
        self.interval_scan_frames = interval_scan_frames
        self.interval_scan_enabled = interval_scan_enabled
        self._frame_counter = 0
        self.stats = {
            "total_evaluations": 0,
            "low_confidence_triggers": 0,
            "motion_spike_triggers": 0,
            "interval_scan_triggers": 0,
            "always_triggers": 0,
        }

    def evaluate(
        self,
        primary_detections: list,
        motion_boxes: list,
        regions: list,
        frame_time: float,
        frame_counter: int,
    ) -> SecondaryTriggerResult:
        """Evaluate whether to trigger the secondary detector.

        Args:
            primary_detections: Results from primary detector
            motion_boxes: Motion detection boxes for this frame
            regions: Detection regions processed
            frame_time: Timestamp of the current frame
            frame_counter: Sequential frame number

        Returns:
            SecondaryTriggerResult with trigger decision
        """
        self.stats["total_evaluations"] += 1
        result = SecondaryTriggerResult()

        # Check condition 4: object type "always"
        always_labels = {
            label
            for label, assignment in self.object_detectors.items()
            if assignment.secondary_trigger == "always"
        }

        if always_labels:
            matching = [d for d in primary_detections if d[0] in always_labels]
            if matching:
                self.stats["always_triggers"] += 1
                result.should_trigger = True
                result.reason = f"object_type_always:{','.join(always_labels)}"
                result.regions = regions
                logger.debug(
                    "Secondary trigger: object type 'always' for %s",
                    always_labels,
                )
                return result

        # Check condition 3: interval-based full scan
        if self.interval_scan_enabled and self.interval_scan_frames > 0:
            if frame_counter > 0 and frame_counter % self.interval_scan_frames == 0:
                self.stats["interval_scan_triggers"] += 1
                result.should_trigger = True
                result.reason = "interval_scan"
                result.regions = regions
                logger.debug(
                    "Secondary trigger: interval scan at frame %d",
                    frame_counter,
                )
                return result

        # Check condition 1: low confidence
        low_conf_objects = [d for d in primary_detections if self._is_low_confidence(d)]
        if low_conf_objects:
            self.stats["low_confidence_triggers"] += 1
            result.should_trigger = True
            result.reason = f"low_confidence:{len(low_conf_objects)}_objects"
            result.regions = regions
            logger.debug(
                "Secondary trigger: %d low-confidence objects",
                len(low_conf_objects),
            )
            return result

        # Check condition 2: motion spike, zero detections
        if (
            self.motion_trigger_enabled
            and not primary_detections
            and self._motion_area_fraction(motion_boxes, regions)
            > self.motion_trigger_threshold
        ):
            self.stats["motion_spike_triggers"] += 1
            result.should_trigger = True
            result.reason = "motion_spike_no_detections"
            result.regions = regions
            logger.debug("Secondary trigger: motion spike with no detections")
            return result

        return result

    def _is_low_confidence(self, detection) -> bool:
        """Check if a detection is below its configured threshold."""
        label = detection[0]
        confidence = detection[1]

        if label in self.object_detectors:
            assignment = self.object_detectors[label]
            threshold = getattr(assignment, "secondary_threshold", 0.5)
            return confidence < threshold

        return False

    def _motion_area_fraction(self, motion_boxes: list, regions: list) -> float:
        """Calculate fraction of region area covered by motion."""
        if not motion_boxes or not regions:
            return 0.0

        total_motion_area = sum((b[2] - b[0]) * (b[3] - b[1]) for b in motion_boxes)
        total_region_area = sum((r[2] - r[0]) * (r[3] - r[1]) for r in regions)

        if total_region_area == 0:
            return 0.0

        return total_motion_area / total_region_area

    def reset_stats(self) -> None:
        """Reset trigger statistics."""
        for key in self.stats:
            self.stats[key] = 0
