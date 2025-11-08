"""Sentence boundary detection for continuous sign recognition."""

from typing import List, Tuple


class SentenceBoundaryDetector:
    """
    Detects sentence boundaries in continuous sign recognition.
    
    Uses pause detection and activity thresholds to determine
    when a sequence of signs forms a complete sentence.
    """
    
    def __init__(
        self,
        pause_threshold: float = 0.8,  # seconds of pause
        min_sentence_length: int = 2,  # minimum signs per sentence
        activity_threshold: float = 0.05,  # minimum hand movement
    ):
        self.pause_threshold = pause_threshold
        self.min_sentence_length = min_sentence_length
        self.activity_threshold = activity_threshold
    
    def is_sentence_boundary(
        self,
        signs: List[Tuple[str, float, float]],  # (sign, confidence, timestamp)
        current_time: float,
        fps: float = 30.0,
    ) -> bool:
        """
        Check if current time represents a sentence boundary.
        
        Args:
            signs: List of (sign, confidence, timestamp) tuples
            current_time: Current timestamp
            fps: Frames per second (for time calculations)
        
        Returns:
            True if sentence boundary detected
        """
        if len(signs) < self.min_sentence_length:
            return False
        
        # Check pause since last sign
        if signs:
            last_sign_time = signs[-1][2]
            pause_duration = current_time - last_sign_time
            
            if pause_duration >= self.pause_threshold:
                return True
        
        # Check if buffer is full (force sentence)
        # This prevents infinite buffering
        max_buffer_time = 5.0  # seconds
        if signs:
            first_sign_time = signs[0][2]
            total_duration = current_time - first_sign_time
            
            if total_duration >= max_buffer_time:
                return True
        
        return False
    
    def detect_boundaries(
        self,
        signs: List[Tuple[str, float, float]],
        fps: float = 30.0,
    ) -> List[int]:
        """
        Detect all sentence boundaries in a sequence of signs.
        
        Returns:
            List of indices where sentence boundaries occur
        """
        boundaries = []
        
        if len(signs) < self.min_sentence_length:
            return boundaries
        
        for i in range(1, len(signs)):
            prev_time = signs[i - 1][2]
            curr_time = signs[i][2]
            pause = curr_time - prev_time
            
            if pause >= self.pause_threshold:
                boundaries.append(i)
        
        # Always include end boundary
        if len(signs) >= self.min_sentence_length:
            boundaries.append(len(signs))
        
        return boundaries

