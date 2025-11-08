"""MediaPipe-based landmark extraction with optional caching."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np


LANDMARK_DIM = 1629


@dataclass
class LandmarkFrame:
    left_hand: np.ndarray
    right_hand: np.ndarray
    face: np.ndarray
    pose: np.ndarray

    @property
    def combined(self) -> np.ndarray:
        return np.concatenate(
            [
                self.left_hand.flatten(),
                self.right_hand.flatten(),
                self.face.flatten(),
                self.pose.flatten(),
            ]
        )


class MediaPipeExtractor:
    """Wrapper around MediaPipe Holistic for consistent landmark extraction."""

    def __init__(
        self,
        model_complexity: int = 2,
        enable_segmentation: bool = True,
        refine_face_landmarks: bool = True,
    ) -> None:
        self._mp_holistic = mp.solutions.holistic
        self._holistic = self._mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=model_complexity,
            enable_segmentation=enable_segmentation,
            refine_face_landmarks=refine_face_landmarks,
        )

        self.hand_landmarks_count = 21
        self.face_landmarks_count = 468
        self.pose_landmarks_count = 33

    def extract_from_frame(self, frame: np.ndarray) -> Optional[LandmarkFrame]:
        """Extract landmarks from a single BGR frame."""

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._holistic.process(rgb_frame)

        if not results.pose_landmarks and not results.face_landmarks and not (
            results.left_hand_landmarks or results.right_hand_landmarks
        ):
            return None

        return LandmarkFrame(
            left_hand=self._extract_hand(results.left_hand_landmarks),
            right_hand=self._extract_hand(results.right_hand_landmarks),
            face=self._extract_face(results.face_landmarks),
            pose=self._extract_pose(results.pose_landmarks),
        )

    def extract_sequence(self, video_path: Path) -> Tuple[np.ndarray, dict]:
        """Extract landmarks for every frame in a video file."""

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Unable to open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frames: List[np.ndarray] = []
        combined_landmarks: List[np.ndarray] = []

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            landmark_frame = self.extract_from_frame(frame)
            if landmark_frame is None:
                continue

            frames.append(frame)
            combined_landmarks.append(landmark_frame.combined)

        cap.release()

        if not combined_landmarks:
            raise RuntimeError(f"No landmarks extracted from {video_path}")

        sequence = np.vstack(combined_landmarks).reshape(len(combined_landmarks), -1)

        metadata = {
            "frames": len(combined_landmarks),
            "fps": fps,
            "duration_seconds": len(combined_landmarks) / fps,
            "source": str(video_path),
        }
        return sequence, metadata

    def _extract_hand(self, hand_landmarks) -> np.ndarray:
        if hand_landmarks is None:
            return np.zeros((self.hand_landmarks_count, 3), dtype=np.float32)
        coords = [
            [landmark.x, landmark.y, landmark.z]
            for landmark in hand_landmarks.landmark
        ]
        return np.asarray(coords, dtype=np.float32)

    def _extract_face(self, face_landmarks) -> np.ndarray:
        if face_landmarks is None:
            return np.zeros((self.face_landmarks_count, 3), dtype=np.float32)
        coords = [
            [landmark.x, landmark.y, landmark.z]
            for landmark in face_landmarks.landmark
        ]
        return np.asarray(coords, dtype=np.float32)

    def _extract_pose(self, pose_landmarks) -> np.ndarray:
        if pose_landmarks is None:
            return np.zeros((self.pose_landmarks_count, 3), dtype=np.float32)
        coords = [
            [landmark.x, landmark.y, landmark.z]
            for landmark in pose_landmarks.landmark
        ]
        return np.asarray(coords, dtype=np.float32)

