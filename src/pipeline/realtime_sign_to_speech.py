"""Real-time sign-to-speech pipeline for live webcam input."""

from __future__ import annotations

import time
from collections import deque
from typing import Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from ..audio.tts.service import TTSService
from ..data.landmarks import MediaPipeExtractor
from ..models.sign_recognizer import SignRecognitionService
from ..postprocessing import GlossAggregator, GlossSegment, GlossToTextConverter
from ..postprocessing.sentence_detector import SentenceBoundaryDetector


class RealtimeSignToSpeechPipeline:
    """
    Real-time pipeline that processes webcam frames and outputs speech.
    
    Processes frames continuously, maintains a sliding window buffer,
    detects sentence boundaries, and streams audio output.
    """
    
    def __init__(
        self,
        recognition_service: SignRecognitionService,
        gloss_converter: GlossToTextConverter,
        tts_service: TTSService,
        extractor: Optional[MediaPipeExtractor] = None,
        config: Optional[Dict] = None,
    ):
        self.recognition_service = recognition_service
        self.gloss_converter = gloss_converter
        self.tts_service = tts_service
        self.extractor = extractor or MediaPipeExtractor()
        
        config = config or {}
        
        # Frame buffer configuration
        self.window_size = config.get("window_size", 60)  # frames
        self.stride = config.get("stride", 15)  # frames between predictions
        self.min_frames = config.get("min_frames", 20)  # minimum frames for prediction
        
        # Recognition thresholds
        self.confidence_threshold = config.get("confidence_threshold", 0.4)
        self.min_segment_length = config.get("min_segment_length", 0.8)  # seconds
        
        # Sentence detection
        sentence_config = config.get("sentence_detection", {})
        self.sentence_detector = SentenceBoundaryDetector(
            pause_threshold=sentence_config.get("pause_threshold", 0.8),
            min_sentence_length=sentence_config.get("min_sentence_length", 2),
            activity_threshold=sentence_config.get("activity_threshold", 0.05),
        )
        
        # Aggregation
        aggregation_config = config.get("aggregation", {})
        self.aggregator = GlossAggregator(
            min_confidence=self.confidence_threshold,
            merge_gap_seconds=aggregation_config.get("merge_gap_seconds", 0.3),
            min_segment_length_seconds=self.min_segment_length,
        )
        
        # State
        self.frame_buffer: Deque[np.ndarray] = deque(maxlen=self.window_size)
        self.landmark_buffer: Deque[np.ndarray] = deque(maxlen=self.window_size)
        self.pending_signs: List[Tuple[str, float, float]] = []  # (sign, confidence, timestamp)
        self.last_prediction_time = 0.0
        self.frame_count = 0
        self.fps = 30.0  # Will be updated from actual frame rate
        
        # Callbacks
        self.on_text_callback: Optional[Callable[[str], None]] = None
        self.on_audio_callback: Optional[Callable[[bytes], None]] = None
        self.on_sign_callback: Optional[Callable[[str, float], None]] = None
        
    def set_callbacks(
        self,
        on_text: Optional[Callable[[str], None]] = None,
        on_audio: Optional[Callable[[bytes], None]] = None,
        on_sign: Optional[Callable[[str, float], None]] = None,
    ):
        """Set callbacks for text, audio, and sign events."""
        self.on_text_callback = on_text
        self.on_audio_callback = on_audio
        self.on_sign_callback = on_sign
    
    def process_frame(self, frame: np.ndarray) -> Dict:
        """
        Process a single frame from webcam.
        
        Returns:
            Dict with status and any new predictions
        """
        current_time = time.time()
        
        # Extract landmarks
        landmark_frame = self.extractor.extract_from_frame(frame)
        
        if landmark_frame is None:
            return {"status": "no_landmarks", "frame": self.frame_count}
        
        landmarks = landmark_frame.combined
        
        # Normalize landmark dimension to ensure consistency (must be 1629)
        # Some frames might have slightly different sizes if landmarks are missing
        target_dim = 1629
        landmarks_flat = landmarks.flatten() if landmarks.ndim > 1 else landmarks
        
        if len(landmarks_flat) > target_dim:
            landmarks_flat = landmarks_flat[:target_dim]
        elif len(landmarks_flat) < target_dim:
            padding = np.zeros(target_dim - len(landmarks_flat), dtype=landmarks_flat.dtype)
            landmarks_flat = np.concatenate([landmarks_flat, padding])
        
        # Ensure it's a 1D array
        landmarks = landmarks_flat.astype(np.float32)
        
        # Update buffers
        self.frame_buffer.append(frame)
        self.landmark_buffer.append(landmarks)
        self.frame_count += 1
        
        # Update FPS estimate
        if self.frame_count > 0:
            elapsed = current_time - self.last_prediction_time if self.last_prediction_time > 0 else 1.0
            if elapsed > 0:
                self.fps = self.frame_count / elapsed if self.frame_count < 30 else 30.0
        
        # Check if we should make a prediction
        should_predict = (
            len(self.landmark_buffer) >= self.min_frames
            and (self.frame_count % self.stride == 0 or len(self.landmark_buffer) >= self.window_size)
        )
        
        if not should_predict:
            return {"status": "buffering", "frames": len(self.landmark_buffer)}
        
        # Prepare landmarks tensor
        landmarks_array = np.array(list(self.landmark_buffer))
        
        # Normalize feature dimension
        if landmarks_array.shape[1] > 1629:
            landmarks_array = landmarks_array[:, :1629]
        elif landmarks_array.shape[1] < 1629:
            padding = np.zeros((landmarks_array.shape[0], 1629 - landmarks_array.shape[1]))
            landmarks_array = np.hstack([landmarks_array, padding])
        
        # Pad/truncate to window_size
        if landmarks_array.shape[0] < self.window_size:
            padding = np.zeros((self.window_size - landmarks_array.shape[0], 1629))
            landmarks_array = np.vstack([landmarks_array, padding])
        elif landmarks_array.shape[0] > self.window_size:
            landmarks_array = landmarks_array[:self.window_size]
        
        # Predict
        landmarks_tensor = torch.FloatTensor(landmarks_array).unsqueeze(0)
        
        with torch.no_grad():
            output = self.recognition_service.model(landmarks_tensor.to(self.recognition_service.device))
            
            if isinstance(output, dict):
                prediction = output['word_prediction']
            else:
                prediction = output
            
            probs = torch.softmax(prediction, dim=-1)
            pred_idx = torch.argmax(prediction, dim=-1).item()
            confidence = probs[0, pred_idx].item()
            
            if pred_idx in self.recognition_service.inv_label_map:
                sign = self.recognition_service.inv_label_map[pred_idx]
            else:
                sign = f"SIGN_{pred_idx}"
        
        # Filter by confidence
        if confidence < self.confidence_threshold:
            return {"status": "low_confidence", "sign": sign, "confidence": confidence}
        
        # Store prediction
        self.pending_signs.append((sign, confidence, current_time))
        
        # Callback for individual sign
        if self.on_sign_callback:
            self.on_sign_callback(sign, confidence)
        
        # Check for sentence boundary
        if self.sentence_detector.is_sentence_boundary(
            self.pending_signs,
            current_time,
            self.fps
        ):
            # Process sentence
            result = self._process_sentence()
            self.last_prediction_time = current_time
            return result
        
        return {
            "status": "sign_detected",
            "sign": sign,
            "confidence": confidence,
            "pending_count": len(self.pending_signs),
        }
    
    def _process_sentence(self) -> Dict:
        """Process accumulated signs into a sentence and generate speech."""
        if not self.pending_signs:
            return {"status": "no_signs"}
        
        # Convert to recognition results format
        recognition_results = []
        for i, (sign, confidence, timestamp) in enumerate(self.pending_signs):
            # Create a mock segment
            segment_start = timestamp - (len(self.pending_signs) - i) * (1.0 / self.fps)
            segment_end = timestamp
            
            recognition_results.append({
                "segment": type('obj', (object,), {
                    'start_time': segment_start,
                    'end_time': segment_end,
                    'landmarks': np.zeros((10, 1629)),  # Dummy landmarks
                })(),
                "prediction": {
                    "best_label": sign,  # Changed from "sign" to "best_label"
                    "confidence": confidence,
                    "alternatives": [],
                }
            })
        
        # Aggregate
        aggregated = self.aggregator.aggregate(recognition_results)
        
        if not aggregated:
            self.pending_signs.clear()
            return {"status": "aggregation_failed"}
        
        # Convert to text
        text_payload = self.gloss_converter.convert(aggregated)
        text = text_payload["text"]
        
        if not text or text.strip() == "":
            self.pending_signs.clear()
            return {"status": "empty_text"}
        
        # Generate speech
        audio_data = self._synthesize_speech(text)
        
        # Callbacks
        if self.on_text_callback:
            self.on_text_callback(text)
        
        if self.on_audio_callback and audio_data:
            self.on_audio_callback(audio_data)
        
        # Clear pending signs
        self.pending_signs.clear()
        
        return {
            "status": "sentence_complete",
            "text": text,
            "signs": [s[0] for s in self.pending_signs],
            "audio_length": len(audio_data) if audio_data else 0,
        }
    
    def _synthesize_speech(self, text: str) -> Optional[bytes]:
        """Synthesize speech from text and return audio bytes."""
        try:
            # Use TTS service to generate audio
            # For streaming, we'll generate in chunks if possible
            import tempfile
            import soundfile as sf
            
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
                result = self.tts_service.synthesize(
                    text=text,
                    output_path=tmp.name,
                    provider_key="coqui",  # or from config
                )
                
                if result and result.get("success"):
                    # Read audio file
                    audio, sr = sf.read(tmp.name)
                    # Convert to bytes (PCM 16-bit)
                    audio_int16 = (audio * 32767).astype(np.int16)
                    return audio_int16.tobytes()
            
            return None
        except Exception as e:
            print(f"TTS synthesis error: {e}")
            return None
    
    def reset(self):
        """Reset pipeline state."""
        self.frame_buffer.clear()
        self.landmark_buffer.clear()
        self.pending_signs.clear()
        self.frame_count = 0
        self.last_prediction_time = 0.0

