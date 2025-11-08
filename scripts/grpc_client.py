#!/usr/bin/env python3
"""gRPC client example for real-time sign-to-speech."""

import argparse
import sys
import time
from pathlib import Path

import cv2
import grpc
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from src.services import realtime_sign_to_speech_pb2 as pb2
    from src.services import realtime_sign_to_speech_pb2_grpc as pb2_grpc
except ImportError:
    print("❌ Protobuf code not generated. Run:")
    print("   python scripts/generate_proto.py")
    sys.exit(1)


def encode_frame(frame: np.ndarray) -> bytes:
    """Encode frame as JPEG."""
    _, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return encoded.tobytes()


def play_audio(audio_bytes: bytes, sample_rate: int = 16000):
    """Play audio bytes."""
    try:
        import sounddevice as sd
        import numpy as np
        
        # Convert PCM 16-bit bytes to numpy array
        audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
        audio_float = audio_int16.astype(np.float32) / 32767.0
        
        sd.play(audio_float, samplerate=sample_rate)
        sd.wait()
    except ImportError:
        print("⚠️  sounddevice not installed. Audio playback disabled.")
        print("   Install with: pip install sounddevice")


def main():
    parser = argparse.ArgumentParser(description="gRPC client for real-time sign-to-speech")
    parser.add_argument("--server", type=str, default="localhost:50051",
                       help="gRPC server address")
    parser.add_argument("--camera", type=int, default=0,
                       help="Camera index")
    parser.add_argument("--fps", type=int, default=30,
                       help="Frames per second to send")
    parser.add_argument("--play-audio", action="store_true",
                       help="Play audio output")
    
    args = parser.parse_args()
    
    print(f"🚀 Connecting to gRPC server at {args.server}...")
    
    # Connect to server
    channel = grpc.insecure_channel(args.server)
    stub = pb2_grpc.RealtimeSignToSpeechStub(channel)
    
    # Check server status
    try:
        status = stub.GetStatus(pb2.Empty())
        print(f"✅ Server ready!")
        print(f"   Model version: {status.model_version}")
        print(f"   Frames processed: {status.frames_processed}")
        print(f"   Avg latency: {status.avg_latency_ms:.2f}ms")
    except grpc.RpcError as e:
        print(f"❌ Failed to connect to server: {e}")
        return 1
    
    # Open camera
    cap = cv2.VideoCapture(args.camera)
    
    # Try to set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    # Check if camera opened successfully
    if not cap.isOpened():
        print(f"❌ Failed to open camera {args.camera}")
        print("\nTroubleshooting:")
        print("1. Check camera permissions:")
        print("   System Settings → Privacy & Security → Camera")
        print("   Make sure Terminal/Python has camera access")
        print("\n2. Try different camera index:")
        print("   --camera 0  (default)")
        print("   --camera 1  (external camera)")
        print("   --camera 2  (another camera)")
        print("\n3. Check if camera is in use by another app")
        print("\n4. List available cameras:")
        print("   python -c \"import cv2; [print(f'Camera {i}: {cv2.VideoCapture(i).isOpened()}') for i in range(5)]\"")
        return 1
    
    # Test reading a frame
    ret, test_frame = cap.read()
    if not ret:
        print(f"❌ Camera opened but cannot read frames")
        print("   Camera might be in use or not working properly")
        cap.release()
        return 1
    
    print(f"✅ Camera opened successfully!")
    print(f"   Resolution: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    print(f"   FPS: {cap.get(cv2.CAP_PROP_FPS):.1f}")
    
    print(f"\n📹 Camera opened. Starting stream...")
    print("   Press Ctrl+C to stop\n")
    
    frame_interval = 1.0 / args.fps
    
    try:
        def frame_generator():
            """Generator that yields video frames."""
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Flip for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Encode frame
                frame_data = encode_frame(frame)
                
                yield pb2.VideoFrame(
                    frame_data=frame_data,
                    timestamp_ns=int(time.time() * 1e9),
                    width=frame.shape[1],
                    height=frame.shape[0],
                    encoding="jpeg"
                )
                
                time.sleep(frame_interval)
        
        # Stream frames and receive audio
        for audio_chunk in stub.StreamSignToSpeech(frame_generator()):
            if audio_chunk.audio_data:
                if args.play_audio:
                    play_audio(audio_chunk.audio_data, audio_chunk.sample_rate)
                
                if audio_chunk.text:
                    print(f"📝 Recognized: {audio_chunk.text}")
                    print(f"   Confidence: {audio_chunk.confidence:.2f}")
                    if audio_chunk.is_final:
                        print("   ✅ Sentence complete\n")
    
    except KeyboardInterrupt:
        print("\n\n🛑 Stopping...")
    except grpc.RpcError as e:
        print(f"\n❌ gRPC error: {e}")
    finally:
        cap.release()
        channel.close()
        print("👋 Disconnected")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

