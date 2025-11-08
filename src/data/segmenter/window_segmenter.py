"""Sliding window segmentation for long landmark sequences."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator, Optional

import numpy as np


@dataclass
class Segment:
    index: int
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float
    landmarks: np.ndarray

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time


class SlidingWindowSegmenter:
    def __init__(
        self,
        window_size: int,
        stride: int,
        fps: float,
        min_active_frames: int = 20,
        activity_threshold: float = 0.05,
    ) -> None:
        if stride <= 0:
            raise ValueError("stride must be positive")
        if window_size <= 0:
            raise ValueError("window_size must be positive")

        self.window_size = window_size
        self.stride = stride
        self.fps = fps
        self.min_active_frames = min_active_frames
        self.activity_threshold = activity_threshold

    def segment(self, landmarks: np.ndarray) -> Iterator[Segment]:
        num_frames = landmarks.shape[0]
        feature_dim = landmarks.shape[1]

        if num_frames < self.window_size:
            padded = np.zeros((self.window_size, feature_dim), dtype=landmarks.dtype)
            padded[:num_frames] = landmarks
            activity = self._activity_score(landmarks)
            if activity >= self.activity_threshold:
                yield Segment(
                    index=0,
                    start_frame=0,
                    end_frame=self.window_size,
                    start_time=0.0,
                    end_time=self.window_size / self.fps,
                    landmarks=padded,
                )
            return

        idx = 0
        window_index = 0
        while idx + self.window_size <= num_frames:
            window = landmarks[idx : idx + self.window_size]
            activity = self._activity_score(window)
            active_frames = int(activity * self.window_size)
            if active_frames >= self.min_active_frames:
                start_time = idx / self.fps
                end_time = (idx + self.window_size) / self.fps
                yield Segment(
                    index=window_index,
                    start_frame=idx,
                    end_frame=idx + self.window_size,
                    start_time=start_time,
                    end_time=end_time,
                    landmarks=window,
                )
                window_index += 1
            idx += self.stride

    def _activity_score(self, window: np.ndarray) -> float:
        if window.size == 0:
            return 0.0
        reshaped = window.reshape(window.shape[0], -1, 3)
        left = reshaped[:, :21, :]
        right = reshaped[:, 21:42, :]

        velocity_left = np.linalg.norm(np.diff(left, axis=0), axis=2).mean()
        velocity_right = np.linalg.norm(np.diff(right, axis=0), axis=2).mean()
        velocity = np.nan_to_num((velocity_left + velocity_right) / 2.0)
        return float(min(1.0, velocity))

