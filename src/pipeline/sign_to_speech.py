"""End-to-end sign-to-speech pipeline."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

import torch
import yaml

from ..audio.tts.coqui import CoquiTTSProvider
from ..audio.tts.dummy import DummyTTSProvider
from ..audio.tts.service import TTSService
from ..data.landmarks import LandmarkCache, MediaPipeExtractor
from ..data.segmenter import Segment, SlidingWindowSegmenter
from ..models.sign_recognizer import SignRecognitionService
from ..postprocessing import GlossAggregator, GlossSegment, GlossToTextConverter


ProgressCallback = Callable[[str, float, Dict], None]


def _default_progress(stage: str, progress: float, payload: Dict) -> None:
    pass


class SignToSpeechPipeline:
    def __init__(self, config: dict) -> None:
        self.config = config
        project_cfg = config.get("project", {})
        cache_dir = Path(project_cfg.get("cache_dir", "data/cache"))
        outputs_dir = Path(project_cfg.get("outputs_dir", "outputs"))
        self.cache = LandmarkCache(cache_dir=cache_dir)
        self.outputs_dir = outputs_dir

        extraction_cfg = config.get("extraction", {})
        self.extractor = MediaPipeExtractor(
            model_complexity=extraction_cfg.get("model_complexity", 2),
            enable_segmentation=extraction_cfg.get("enable_segmentation", True),
            refine_face_landmarks=extraction_cfg.get("refine_face_landmarks", True),
        )

        recognition_cfg = config.get("recognition", {})
        checkpoint = Path(recognition_cfg["checkpoint"])
        label_map = recognition_cfg.get("label_map")
        device = recognition_cfg.get("device", "auto")
        batch_size = recognition_cfg.get("batch_size", 32)
        self.recognition_service = SignRecognitionService(
            checkpoint=checkpoint,
            label_map_path=Path(label_map) if label_map else None,
            device=device,
            batch_size=batch_size,
            top_k=recognition_cfg.get("top_k", 5),
        )

        segmentation_cfg = config.get("segmentation", {})
        self.segmentation_params = {
            "window_size": segmentation_cfg.get("window_size", 90),
            "stride": segmentation_cfg.get("stride", 45),
            "min_active_frames": segmentation_cfg.get("min_active_frames", 20),
            "activity_threshold": segmentation_cfg.get("activity_threshold", 0.05),
        }

        aggregation_cfg = config.get("aggregation", {})
        self.aggregator = GlossAggregator(
            min_confidence=aggregation_cfg.get("min_confidence", 0.4),
            merge_gap_seconds=aggregation_cfg.get("merge_gap_seconds", 0.6),
            min_segment_length_seconds=aggregation_cfg.get(
                "min_segment_length_seconds", 0.8
            ),
        )

        gloss_cfg = config.get("gloss_to_text", {})
        dictionary_path = Path(gloss_cfg.get("dictionary_path", "configs/gloss_dictionary.json"))
        filler_tokens = gloss_cfg.get("filler_tokens", [])
        templates = gloss_cfg.get("sentence_templates", {})
        template = templates.get("default", "{content}.")
        self.gloss_converter = GlossToTextConverter(
            dictionary_path=dictionary_path,
            filler_tokens=filler_tokens,
            sentence_template=template,
        )

        tts_cfg = config.get("tts", {})
        providers = {}
        provider_key = tts_cfg.get("provider", "coqui")
        fallback_key = tts_cfg.get("fallback_provider", "dummy")

        # Attempt to create Coqui provider, fallback silently if dependency missing
        if provider_key == "coqui":
            try:
                providers["coqui"] = CoquiTTSProvider(
                    model_name=tts_cfg.get(
                        "voice", "tts_models/en/ljspeech/tacotron2-DDC"
                    ),
                    sample_rate=tts_cfg.get("sample_rate", 16000),
                )
            except Exception:  # pragma: no cover - optional dependency
                pass

        providers["dummy"] = DummyTTSProvider(
            sample_rate=tts_cfg.get("sample_rate", 16000)
        )
        self.tts_service = TTSService(providers=providers, fallback=fallback_key)
        self.tts_provider_key = provider_key
        self.tts_kwargs = {
            "speaker": tts_cfg.get("speaker"),
            "style": tts_cfg.get("style"),
            "language": tts_cfg.get("language"),
        }

        outputs_cfg = config.get("outputs", {})
        self.default_audio_name = outputs_cfg.get("audio_filename", "speech.wav")
        self.default_transcript_json = outputs_cfg.get(
            "transcript_json", "transcript.json"
        )
        self.default_transcript_txt = outputs_cfg.get(
            "transcript_txt", "transcript.txt"
        )

    @classmethod
    def from_yaml(cls, path: Path) -> "SignToSpeechPipeline":
        config = yaml.safe_load(Path(path).read_text())
        return cls(config=config)

    def run(
        self,
        video_path: Path,
        output_dir: Optional[Path] = None,
        progress_callback: ProgressCallback = _default_progress,
        force_reextract: bool = False,
    ) -> Dict:
        output_dir = output_dir or self.outputs_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        progress_callback("start", 0.0, {"video": str(video_path)})

        sequence, metadata = self._extract_landmarks(
            video_path=video_path,
            progress=progress_callback,
            force=force_reextract,
        )

        progress_callback("segment", 0.2, metadata)
        segments = list(self._segment_landmarks(sequence, metadata["fps"]))
        if not segments:
            raise RuntimeError("No active signing segments detected")

        progress_callback("recognition", 0.4, {"segments": len(segments)})
        recognition_results = self._recognize_segments(segments)

        progress_callback("aggregate", 0.7, {})
        aggregated = self.aggregator.aggregate(recognition_results)

        progress_callback("gloss_to_text", 0.8, {"segments": len(aggregated)})
        text_payload = self.gloss_converter.convert(aggregated)

        audio_path = output_dir / self.default_audio_name
        transcript_json_path = output_dir / self.default_transcript_json
        transcript_txt_path = output_dir / self.default_transcript_txt

        progress_callback("tts", 0.9, {"text_length": len(text_payload["text"])})
        tts_result = self.tts_service.synthesize(
            text=text_payload["text"],
            output_path=audio_path,
            provider_key=self.tts_provider_key,
            **{k: v for k, v in self.tts_kwargs.items() if v},
        )

        transcript_json_path.write_text(
            json.dumps(
                {
                    "text": text_payload["text"],
                    "entries": text_payload["entries"],
                    "audio_path": str(audio_path),
                    "metadata": metadata,
                    "tts": tts_result,
                },
                indent=2,
            )
        )
        transcript_txt_path.write_text(text_payload["text"])  # type: ignore[arg-type]

        progress_callback("done", 1.0, {"audio_path": str(audio_path)})

        return {
            "audio": str(audio_path),
            "transcript_json": str(transcript_json_path),
            "transcript_txt": str(transcript_txt_path),
            "aggregated": [segment.__dict__ for segment in aggregated],
            "tts": tts_result,
        }

    def _extract_landmarks(
        self,
        video_path: Path,
        progress: ProgressCallback,
        force: bool = False,
    ) -> tuple[torch.Tensor, Dict]:
        def extractor_callable():
            array, metadata = self.extractor.extract_sequence(video_path)
            return array, metadata

        sequence, entry = self.cache.resolve_or_extract(
            video_path=video_path,
            extractor_callable=extractor_callable,
            force=force,
        )
        progress("extraction", 0.1, {"cached": entry is not None})

        tensor = torch.from_numpy(sequence).float()
        return tensor, entry.load_metadata()

    def _segment_landmarks(self, tensor: torch.Tensor, fps: float) -> Iterable[Segment]:
        numpy_seq = tensor.numpy()
        segmenter = SlidingWindowSegmenter(fps=fps, **self.segmentation_params)
        return segmenter.segment(numpy_seq)

    def _recognize_segments(self, segments: List[Segment]) -> List[dict]:
        batch_size = self.recognition_service.batch_size
        batches: List[torch.Tensor] = []
        buffer: List[torch.Tensor] = []

        for segment in segments:
            buffer.append(torch.from_numpy(segment.landmarks).float().unsqueeze(0))
            if len(buffer) == batch_size:
                batches.append(torch.cat(buffer, dim=0))
                buffer.clear()

        if buffer:
            batches.append(torch.cat(buffer, dim=0))

        predictions = self.recognition_service.predict(batches)

        results = []
        for segment, prediction in zip(segments, predictions):
            results.append({"segment": segment, "prediction": prediction})

        return results

