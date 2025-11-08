## Dhwani 5.1 — Practical Sign-to-Speech Pipeline

This version focuses on an end-to-end *signing clip → spoken audio* workflow that can operate on multi-minute recordings. It keeps the transformer-based recognition core from 5.0, but restructures the project around a production-ready pipeline with clear stages, caching, modular services, and minimal external dependencies.

### Highlights
- **Landmark extraction with caching**: `MediaPipeExtractor` plus a disk cache keyed by video hash.
- **Windowed inference**: configurable sliding-window segmenter for long clips.
- **Recognition service**: batch transformer inference with confidence tracking.
- **Gloss aggregation**: confidence-weighted voting and timeline smoothing.
- **Gloss → speech**: rule-based gloss-to-text converter feeding a TTS abstraction (Coqui or any pluggable engine).
- **Pipeline orchestrator**: single entry point that wires all stages together for CLI and API usage.

### Quick Start
```bash
cd dhwani5.1
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run pipeline on a video clip
python scripts/run_sign_to_speech.py \
  --video /path/to/clip.mp4 \
  --output-audio outputs/clip_speech.wav \
  --output-transcript outputs/clip_transcript.json
```

### Project Layout
```
dhwani5.1/
├── configs/
│   └── sign_to_speech.yaml         # Pipeline + model configuration
├── docs/
│   └── PIPELINE.md                 # Detailed stage documentation
├── scripts/
│   └── run_sign_to_speech.py       # CLI entry point
├── src/
│   ├── audio/tts/                  # Text-to-speech providers
│   ├── data/landmarks/             # Extraction + caching utilities
│   ├── data/segmenter/             # Sliding window segmentation
│   ├── models/sign_recognizer/     # Transformer model + service wrapper
│   ├── pipeline/                   # Orchestrator & pipeline interfaces
│   └── postprocessing/             # Gloss aggregation & conversion
├── tests/                          # Unit/integration tests
├── requirements.txt
└── pyproject.toml
```

### Status
- ✅ Core modules implemented for offline sign-to-speech translation
- ✅ CLI demonstrated on cached landmark arrays or raw videos
- 🟡 API integration scaffolded (FastAPI app not yet exposed)
- 🟡 Training scripts to be ported in a future sprint
- 🔜 UI build-out (web/mobile) once pipeline stabilizes

### Contributing
1. Fork & clone the repo
2. Create a feature branch under `dhwani5.1`
3. Add tests for new functionality
4. Run `pytest` and lint checks before submitting PRs

### License
Same as Dhwani 5.0 — MIT license.

# Dhwani5.1
