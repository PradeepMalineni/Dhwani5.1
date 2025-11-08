#!/usr/bin/env python3
"""WebSocket server for real-time sign-to-speech (web client support)."""

import argparse
import asyncio
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.audio.tts.service import TTSService
from src.audio.tts.coqui import CoquiTTSProvider
from src.audio.tts.dummy import DummyTTSProvider
from src.data.landmarks import MediaPipeExtractor
from src.models.sign_recognizer import SignRecognitionService
from src.pipeline.realtime_sign_to_speech import RealtimeSignToSpeechPipeline
from src.postprocessing import GlossToTextConverter
from src.services.websocket_service import serve_websocket


def main():
    parser = argparse.ArgumentParser(description="WebSocket server for real-time sign-to-speech")
    parser.add_argument("--config", type=str, default="configs/realtime_sign_to_speech.yaml")
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model", type=str, help="Override model path")
    parser.add_argument("--label-map", type=str, help="Override label map path")
    
    args = parser.parse_args()
    
    # Load config
    config_path = Path(args.config)
    if config_path.exists():
        config = yaml.safe_load(config_path.read_text())
    else:
        config = {}
    
    # Initialize pipeline
    recognition_cfg = config.get("recognition", {})
    if args.model:
        recognition_cfg["checkpoint"] = args.model
    if args.label_map:
        recognition_cfg["label_map"] = args.label_map
    
    checkpoint = Path(recognition_cfg.get("checkpoint", "best_model.pth"))
    label_map_path = recognition_cfg.get("label_map")
    
    recognition_service = SignRecognitionService(
        checkpoint=checkpoint,
        label_map_path=Path(label_map_path) if label_map_path else None,
        device=recognition_cfg.get("device", "auto"),
        batch_size=1,
        top_k=recognition_cfg.get("top_k", 5),
    )
    
    gloss_cfg = config.get("gloss_to_text", {})
    dictionary_path = Path(gloss_cfg.get("dictionary_path", "configs/gloss_dictionary.json"))
    gloss_converter = GlossToTextConverter(
        dictionary_path=dictionary_path,
        filler_tokens=gloss_cfg.get("filler_tokens", []),
        sentence_template=gloss_cfg.get("sentence_templates", {}).get("default", "{content}."),
    )
    
    tts_cfg = config.get("tts", {})
    providers = {}
    try:
        providers["coqui"] = CoquiTTSProvider(
            model_name=tts_cfg.get("voice", "tts_models/en/ljspeech/tacotron2-DDC"),
            sample_rate=tts_cfg.get("sample_rate", 16000),
        )
    except Exception:
        providers["dummy"] = DummyTTSProvider(sample_rate=tts_cfg.get("sample_rate", 16000))
    
    if "dummy" not in providers:
        providers["dummy"] = DummyTTSProvider(sample_rate=tts_cfg.get("sample_rate", 16000))
    
    tts_service = TTSService(providers=providers, fallback="dummy")
    
    realtime_config = config.get("realtime", {})
    pipeline = RealtimeSignToSpeechPipeline(
        recognition_service=recognition_service,
        gloss_converter=gloss_converter,
        tts_service=tts_service,
        config=realtime_config,
    )
    
    # Start server
    asyncio.run(serve_websocket(pipeline, host=args.host, port=args.port))


if __name__ == "__main__":
    main()

