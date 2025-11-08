"""Rule-based gloss to text conversion."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List

from .gloss_aggregator import GlossSegment


class GlossToTextConverter:
    def __init__(
        self,
        dictionary_path: Path,
        filler_tokens: Iterable[str],
        sentence_template: str = "{content}.",
    ) -> None:
        self.dictionary = self._load_dictionary(dictionary_path)
        self.filler_tokens = {token.upper() for token in filler_tokens}
        self.sentence_template = sentence_template

    def _load_dictionary(self, path: Path) -> dict:
        if not path.exists():
            return {}
        return json.loads(path.read_text())

    def convert(self, segments: List[GlossSegment]) -> dict:
        entries = []
        words: List[str] = []

        for segment in segments:
            gloss = segment.label.upper()
            if gloss in self.filler_tokens:
                continue
            spoken = self.dictionary.get(gloss, gloss.replace("-", " ").title())
            words.append(spoken)
            entries.append(
                {
                    "gloss": gloss,
                    "spoken": spoken,
                    "start": segment.start_time,
                    "end": segment.end_time,
                    "confidence": segment.confidence,
                }
            )

        text = " ".join(word.strip() for word in words if word.strip())
        if text and not text.endswith(('.', '!', '?')):
            text = self.sentence_template.format(content=text.rstrip('.'))

        return {
            "text": text.strip(),
            "entries": entries,
        }

