"""Fallback TTS provider that writes silence."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import soundfile as sf

from .service import BaseTTSProvider


class DummyTTSProvider(BaseTTSProvider):
    name = "dummy"

    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = sample_rate

    def synthesize(self, text: str, output_path: Path, **kwargs) -> Dict:
        duration = max(1.0, len(text.split()) * 0.3)
        samples = int(duration * self.sample_rate)
        silence = np.zeros(samples, dtype=np.float32)
        sf.write(output_path, silence, self.sample_rate)
        return {
            "audio_path": str(output_path),
            "sample_rate": self.sample_rate,
            "provider": self.name,
            "note": "Generated silence placeholder.",
        }

