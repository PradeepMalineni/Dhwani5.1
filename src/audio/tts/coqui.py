"""Coqui TTS provider."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

from .service import BaseTTSProvider


class CoquiTTSProvider(BaseTTSProvider):
    name = "coqui"

    def __init__(self, model_name: str, sample_rate: int = 16000) -> None:
        from TTS.api import TTS  # type: ignore

        self.tts = TTS(model_name=model_name)
        self.sample_rate = sample_rate

    def synthesize(self, text: str, output_path: Path, **kwargs) -> Dict:
        speaker = kwargs.get("speaker")
        style = kwargs.get("style")
        self.tts.tts_to_file(
            text=text,
            speaker=speaker,
            language=kwargs.get("language"),
            style_wav=style,
            file_path=str(output_path),
        )
        return {
            "audio_path": str(output_path),
            "sample_rate": self.sample_rate,
            "provider": self.name,
        }

