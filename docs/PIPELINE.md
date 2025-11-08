# Dhwani 5.1 Sign-to-Speech Pipeline

This document explains how the end-to-end pipeline converts a signing video clip into spoken audio output.

## Stage Overview
1. **Landmark Extraction** (`src/data/landmarks/extractor.py`)
   - Uses MediaPipe Holistic to produce per-frame landmarks (hands, face, pose).
   - Saves/loads cached `.npy` sequences via `LandmarkCache` to avoid redundant extraction.

2. **Segmentation** (`src/data/segmenter/window_segmenter.py`)
   - Splits long recordings into sliding windows (default 90 frames, stride 45).
   - Emits metadata (start/end timestamps, frame indices) for downstream aggregation.

3. **Recognition** (`src/models/sign_recognizer/service.py`)
   - Batches windows through a loaded `SignTransformer` checkpoint.
   - Returns top-k gloss predictions with softmax confidence scores per window.

4. **Aggregation** (`src/postprocessing/gloss_aggregator.py`)
   - Smooths overlapping window predictions using confidence-weighted voting.
   - Outputs a timeline of gloss segments with cumulative confidence and timestamps.

5. **Gloss to Text** (`src/postprocessing/gloss_to_text.py`)
   - Converts gloss sequences into readable sentences via rule-based mapping and templates.
   - Supports domain-specific overrides through a JSON dictionary.

6. **Text-to-Speech** (`src/audio/tts/service.py` + providers)
   - Wraps a pluggable TTS backend (Coqui TTS by default, with dummy fallback).
   - Creates speech waveforms and optional alignment metadata.

7. **Pipeline Orchestrator** (`src/pipeline/sign_to_speech.py`)
   - Coordinates all stages, handles progress callbacks, and writes final outputs (audio + transcript JSON).

## Configuration
Global defaults live in `configs/sign_to_speech.yaml` and include:
- Landmark extraction parameters (model complexity, cache paths)
- Segmentation window length, stride, and minimum activity thresholds
- Model checkpoint paths, batch size, device selection
- Gloss dictionary path and language normalization options
- TTS engine selection and output sampling rate

You may override any field via CLI flags or Python keyword arguments.

## Extending the Pipeline
- **Alternative models**: Implement `SignRecognitionBackend` protocol and register a factory in `service.py`.
- **Custom aggregation**: Subclass `BaseGlossAggregator` to plug in CRF/HMM-based smoothing.
- **Advanced NLG**: Swap `RuleBasedGlossConverter` with a transformer-backed converter.
- **Different TTS**: Add provider class under `src/audio/tts/` that implements `BaseTTSProvider`.

## Testing
- Unit tests in `tests/` cover segmentation boundaries, cache hits, aggregation logic, and the pipeline’s happy path.
- Integration tests (coming soon) will run the full pipeline on a short demo clip.

## Operational Notes
- Landmark extraction is CPU-heavy; schedule it on worker nodes and store caches on shared storage.
- Recognition prefers GPU inference; set `device: cuda` in config when available.
- TTS requires 16 kHz mono WAV output by default; adjust `sample_rate` in config if needed.

Happy translating! 🎯

