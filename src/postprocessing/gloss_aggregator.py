"""Aggregate window-level gloss predictions into a timeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence


@dataclass
class GlossSegment:
    label: str
    start_time: float
    end_time: float
    confidence: float

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time


class GlossAggregator:
    def __init__(
        self,
        min_confidence: float,
        merge_gap_seconds: float,
        min_segment_length_seconds: float,
    ) -> None:
        self.min_confidence = min_confidence
        self.merge_gap_seconds = merge_gap_seconds
        self.min_segment_length_seconds = min_segment_length_seconds

    def aggregate(self, items: Sequence[dict]) -> List[GlossSegment]:
        segments: List[GlossSegment] = []

        for item in items:
            label = item["prediction"]["best_label"]
            confidence = item["prediction"]["confidence"]
            start_time = item["segment"].start_time
            end_time = item["segment"].end_time

            if confidence < self.min_confidence:
                continue

            if segments and self._can_merge(segments[-1], label, start_time):
                prev = segments[-1]
                new_duration = end_time - prev.start_time
                merged_conf = (prev.confidence * prev.duration + confidence * (end_time - start_time)) / new_duration
                segments[-1] = GlossSegment(
                    label=label,
                    start_time=prev.start_time,
                    end_time=end_time,
                    confidence=merged_conf,
                )
            else:
                segments.append(
                    GlossSegment(
                        label=label,
                        start_time=start_time,
                        end_time=end_time,
                        confidence=confidence,
                    )
                )

        return [
            segment
            for segment in segments
            if segment.duration >= self.min_segment_length_seconds
        ]

    def _can_merge(self, previous: GlossSegment, label: str, next_start: float) -> bool:
        if previous.label != label:
            return False
        gap = next_start - previous.end_time
        return gap <= self.merge_gap_seconds

