#!/usr/bin/env python3
"""CLI script for real-time sign-to-speech from webcam."""

import argparse
import sys
from pathlib import Path

import cv2
import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.audio.tts.service import TTSService
from src.audio.tts.coqui import CoquiTTSProvider
from src.audio.tts.dummy import DummyTTSProvider
from src.data.landmarks import MediaPipeExtractor
from src.models.sign_recognizer import SignRecognitionService
from src.pipeline.realtime_sign_to_speech import RealtimeSignToSpeechPipeline
from src.postprocessing import GlossToTextConverter


def main():
    parser = argparse.ArgumentParser(description="Real-time sign-to-speech from webcam")
    parser.add_argument("--config", type=str, default="configs/realtime_sign_to_speech.yaml",
                       help="Configuration file path")
    parser.add_argument("--camera", type=int, default=0,
                       help="Camera index (default: 0)")
    parser.add_argument("--model", type=str,
                       help="Path to trained model (overrides config)")
    parser.add_argument("--label-map", type=str,
                       help="Path to label map (overrides config)")
    parser.add_argument("--output-audio", action="store_true",
                       help="Play audio output")
    parser.add_argument("--no-display", action="store_true",
                       help="Don't show video window")
    
    args = parser.parse_args()
    
    # Load config
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"❌ Config file not found: {config_path}")
        print("   Using default configuration")
        config = {}
    else:
        config = yaml.safe_load(config_path.read_text())
    
    # Override with command-line args
    if args.model:
        config.setdefault("recognition", {})["checkpoint"] = args.model
    if args.label_map:
        config.setdefault("recognition", {})["label_map"] = args.label_map
    
    # Initialize components
    print("🚀 Initializing Dhwani 5.1 Real-Time Pipeline...")
    
    # Recognition service
    recognition_cfg = config.get("recognition", {})
    checkpoint = Path(recognition_cfg.get("checkpoint", "best_model.pth"))
    label_map_path = recognition_cfg.get("label_map")
    
    if not checkpoint.exists():
        print(f"❌ Model not found: {checkpoint}")
        return 1
    
    recognition_service = SignRecognitionService(
        checkpoint=checkpoint,
        label_map_path=Path(label_map_path) if label_map_path else None,
        device=recognition_cfg.get("device", "auto"),
        batch_size=1,  # Real-time uses batch_size=1
        top_k=recognition_cfg.get("top_k", 5),
    )
    
    # Gloss converter
    gloss_cfg = config.get("gloss_to_text", {})
    dictionary_path = Path(gloss_cfg.get("dictionary_path", "configs/gloss_dictionary.json"))
    gloss_converter = GlossToTextConverter(
        dictionary_path=dictionary_path,
        filler_tokens=gloss_cfg.get("filler_tokens", []),
        sentence_template=gloss_cfg.get("sentence_templates", {}).get("default", "{content}."),
    )
    
    # TTS service
    tts_cfg = config.get("tts", {})
    providers = {}
    provider_key = tts_cfg.get("provider", "coqui")
    
    try:
        providers["coqui"] = CoquiTTSProvider(
            model_name=tts_cfg.get("voice", "tts_models/en/ljspeech/tacotron2-DDC"),
            sample_rate=tts_cfg.get("sample_rate", 16000),
        )
    except Exception:
        print("⚠️  Coqui TTS not available, using dummy provider")
        providers["dummy"] = DummyTTSProvider(sample_rate=tts_cfg.get("sample_rate", 16000))
        provider_key = "dummy"
    
    if "dummy" not in providers:
        providers["dummy"] = DummyTTSProvider(sample_rate=tts_cfg.get("sample_rate", 16000))
    
    tts_service = TTSService(providers=providers, fallback="dummy")
    
    # Create pipeline
    realtime_config = config.get("realtime", {})
    pipeline = RealtimeSignToSpeechPipeline(
        recognition_service=recognition_service,
        gloss_converter=gloss_converter,
        tts_service=tts_service,
        config=realtime_config,
    )
    
    # Set up audio playback
    audio_player = None
    if args.output_audio:
        try:
            import sounddevice as sd
            audio_player = sd
            print("✅ Audio playback enabled")
        except ImportError:
            print("⚠️  sounddevice not installed, audio playback disabled")
            print("   Install with: pip install sounddevice")
    
    # Set up callbacks
    def on_text(text: str):
        print(f"\n📝 Sentence: {text}")
    
    def on_audio(audio_bytes: bytes):
        if audio_player and args.output_audio:
            import numpy as np
            import soundfile as sf
            import io
            
            # Convert bytes to numpy array
            audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
            audio_float = audio_int16.astype(np.float32) / 32767.0
            
            # Play audio
            sd.play(audio_float, samplerate=16000)
            sd.wait()
    
    def on_sign(sign: str, confidence: float):
        print(f"✋ {sign} ({confidence:.2f})", end=" ", flush=True)
    
    pipeline.set_callbacks(on_text=on_text, on_audio=on_audio, on_sign=on_sign)
    
    # Open camera
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    if not cap.isOpened():
        print(f"❌ Failed to open camera {args.camera}")
        return 1
    
    print("\n✅ Ready! Start signing...")
    print("   Press 'q' to quit, 'r' to reset\n")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Flip for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Process frame
            result = pipeline.process_frame(frame)
            
            # Draw UI
            if not args.no_display:
                # Status overlay
                status = result.get("status", "processing")
                cv2.putText(frame, f"Status: {status}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                if result.get("sign"):
                    cv2.putText(frame, f"Sign: {result['sign']}", (10, 60),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                
                cv2.imshow('Dhwani 5.1 - Real-Time Sign-to-Speech', frame)
            
            # Handle keys
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                pipeline.reset()
                print("\n🔄 Pipeline reset\n")
    
    except KeyboardInterrupt:
        print("\n\n🛑 Interrupted by user")
    finally:
        cap.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        print("\n👋 Goodbye!")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

