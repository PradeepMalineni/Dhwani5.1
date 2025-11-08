"""TTS abstraction layer."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional


class BaseTTSProvider:
    name = "base"

    def synthesize(self, text: str, output_path: Path, **kwargs) -> Dict:
        raise NotImplementedError


class TTSService:
    def __init__(self, providers: Dict[str, BaseTTSProvider], fallback: str = "dummy") -> None:
        self.providers = providers
        self.fallback = fallback

    def synthesize(
        self,
        text: str,
        output_path: Path,
        provider_key: str,
        **kwargs,
    ) -> Dict:
        provider = self.providers.get(provider_key) or self.providers.get(self.fallback)
        if provider is None:
            raise RuntimeError("No TTS provider available")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        return provider.synthesize(text, output_path, **kwargs)

