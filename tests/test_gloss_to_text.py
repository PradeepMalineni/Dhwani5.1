from pathlib import Path

from src.postprocessing.gloss_aggregator import GlossSegment
from src.postprocessing.gloss_to_text import GlossToTextConverter


def test_gloss_to_text(tmp_path: Path):
    dictionary = {"HELLO": "Hello"}
    dictionary_path = tmp_path / "dict.json"
    dictionary_path.write_text('{"HELLO": "Hello"}')

    converter = GlossToTextConverter(
        dictionary_path=dictionary_path,
        filler_tokens=[],
        sentence_template="{content}.",
    )

    segments = [
        GlossSegment(label="HELLO", start_time=0.0, end_time=1.0, confidence=0.9)
    ]

    result = converter.convert(segments)
    assert result["text"].startswith("Hello")

