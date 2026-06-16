"""Detection result merging for heterogeneous detection."""

import logging
from dataclasses import dataclass
from typing import Literal

logger = logging.getLogger(__name__)

MergeStrategy = Literal["highest_confidence", "prefer_primary", "prefer_secondary"]


@dataclass
class MergedDetection:
    label: str
    confidence: float
    box: tuple[float, float, float, float]
    source: str = "merged"
    from_primary: bool = False
    from_secondary: bool = False


def _iou(box_a: tuple, box_b: tuple) -> float:
    """Compute IoU between two boxes in (ymin, xmin, ymax, xmax) format."""
    ymin_a, xmin_a, ymax_a, xmax_a = box_a
    ymin_b, xmin_b, ymax_b, xmax_b = box_b

    ymin_i = max(ymin_a, ymin_b)
    xmin_i = max(xmin_a, xmin_b)
    ymax_i = min(ymax_a, ymax_b)
    xmax_i = min(xmax_a, xmax_b)

    inter_w = max(0.0, xmax_i - xmin_i)
    inter_h = max(0.0, ymax_i - ymin_i)
    inter = inter_w * inter_h

    area_a = (ymax_a - ymin_a) * (xmax_a - xmin_a)
    area_b = (ymax_b - ymin_b) * (xmax_b - xmin_b)
    union = area_a + area_b - inter

    if union <= 0:
        return 0.0

    return inter / union


class DetectionMerger:
    """Merge detection lists from multiple detectors.

    Uses IoU-based deduplication and configurable confidence arbitration.
    """

    def __init__(
        self,
        iou_threshold: float = 0.5,
        strategy: MergeStrategy = "highest_confidence",
    ):
        self.iou_threshold = iou_threshold
        self.strategy = strategy
        self.stats = {
            "primary_count": 0,
            "secondary_count": 0,
            "merged_count": 0,
            "deduplications": 0,
            "confidence_upgrades": 0,
            "label_conflicts": 0,
        }

    def merge(
        self,
        primary_detections: list,
        secondary_detections: list,
    ) -> list[MergedDetection]:
        """Merge two detection lists, deduplicating by IoU.

        Args:
            primary_detections: List of (label, confidence, box) tuples
            secondary_detections: List of (label, confidence, box) tuples

        Returns:
            Deduplicated list of MergedDetection objects
        """
        self.stats["primary_count"] = len(primary_detections)
        self.stats["secondary_count"] = len(secondary_detections)

        if not secondary_detections:
            return [
                MergedDetection(
                    label=d[0],
                    confidence=d[1],
                    box=d[2],
                    source="primary",
                    from_primary=True,
                )
                for d in primary_detections
            ]

        if not primary_detections:
            return [
                MergedDetection(
                    label=d[0],
                    confidence=d[1],
                    box=d[2],
                    source="secondary",
                    from_secondary=True,
                )
                for d in secondary_detections
            ]

        matched_secondary = set()
        result = []

        for pd in primary_detections:
            p_label, p_conf, p_box = pd[0], pd[1], pd[2]
            best_match_idx = None
            best_iou = 0.0

            for si, sd in enumerate(secondary_detections):
                if si in matched_secondary:
                    continue
                iou = _iou(p_box, sd[2])
                if iou > best_iou and iou >= self.iou_threshold:
                    best_iou = iou
                    best_match_idx = si

            if best_match_idx is not None:
                matched_secondary.add(best_match_idx)
                sd = secondary_detections[best_match_idx]
                s_label, s_conf = sd[0], sd[1]

                if p_label == s_label:
                    best_conf = self._resolve_confidence(p_conf, s_conf)
                    upgraded = best_conf > p_conf
                    if upgraded:
                        self.stats["confidence_upgrades"] += 1
                    merged = MergedDetection(
                        label=p_label,
                        confidence=best_conf,
                        box=p_box,
                        source="merged",
                        from_primary=True,
                        from_secondary=True,
                    )
                    result.append(merged)
                    self.stats["merged_count"] += 1
                    self.stats["deduplications"] += 1
                else:
                    self.stats["label_conflicts"] += 1
                    winner = self._resolve_label_conflict(
                        p_label, p_conf, s_label, s_conf
                    )
                    if winner == p_label:
                        result.append(
                            MergedDetection(
                                label=p_label,
                                confidence=p_conf,
                                box=p_box,
                                source="primary",
                                from_primary=True,
                            )
                        )
                    else:
                        result.append(
                            MergedDetection(
                                label=s_label,
                                confidence=s_conf,
                                box=sd[2],
                                source="secondary",
                                from_secondary=True,
                            )
                        )
            else:
                result.append(
                    MergedDetection(
                        label=p_label,
                        confidence=p_conf,
                        box=p_box,
                        source="primary",
                        from_primary=True,
                    )
                )

        for si, sd in enumerate(secondary_detections):
            if si not in matched_secondary:
                result.append(
                    MergedDetection(
                        label=sd[0],
                        confidence=sd[1],
                        box=sd[2],
                        source="secondary",
                        from_secondary=True,
                    )
                )

        return result

    def _resolve_confidence(self, primary_conf: float, secondary_conf: float) -> float:
        """Resolve confidence based on strategy."""
        if self.strategy == "prefer_primary":
            return primary_conf
        elif self.strategy == "prefer_secondary":
            return secondary_conf
        else:
            return max(primary_conf, secondary_conf)

    def _resolve_label_conflict(
        self,
        p_label: str,
        p_conf: float,
        s_label: str,
        s_conf: float,
    ) -> str:
        """Resolve label disagreement between matched detections."""
        if self.strategy == "prefer_primary":
            return p_label
        elif self.strategy == "prefer_secondary":
            return s_label
        else:
            return p_label if p_conf >= s_conf else s_label

    def reset_stats(self) -> None:
        for key in self.stats:
            self.stats[key] = 0
