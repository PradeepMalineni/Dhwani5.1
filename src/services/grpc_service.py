"""gRPC service for real-time sign-to-speech streaming."""

from __future__ import annotations

import time
from concurrent import futures
from typing import Iterator

import cv2
import grpc
import numpy as np

from ..pipeline.realtime_sign_to_speech import RealtimeSignToSpeechPipeline

# Import generated protobuf code
# Note: Run this first to generate:
# python scripts/generate_proto.py
try:
    from . import realtime_sign_to_speech_pb2 as pb2
    from . import realtime_sign_to_speech_pb2_grpc as pb2_grpc
except ImportError as e:
    print("⚠️  Protobuf code not found or import failed.")
    print(f"   Error: {e}")
    print("   Run: python scripts/generate_proto.py")
    raise


class RealtimeSignToSpeechServicer(pb2_grpc.RealtimeSignToSpeechServicer):
    """gRPC servicer for real-time sign-to-speech."""
    
    def __init__(self, pipeline: RealtimeSignToSpeechPipeline):
        self.pipeline = pipeline
        self.frames_processed = 0
        self.total_latency_ms = 0.0
        self.start_time = time.time()
    
    def StreamSignToSpeech(
        self,
        request_iterator: Iterator[pb2.VideoFrame],
        context: grpc.ServicerContext,
    ) -> Iterator[pb2.AudioChunk]:
        """
        Bidirectional streaming: receive video frames, send audio chunks.
        """
        self.pipeline.reset()
        
        # Set up callbacks
        audio_chunks = []
        
        def on_text(text: str):
            print(f"📝 Recognized: {text}")
        
        def on_audio(audio_bytes: bytes):
            audio_chunks.append(audio_bytes)
        
        def on_sign(sign: str, confidence: float):
            print(f"✋ Sign: {sign} ({confidence:.2f})")
        
        self.pipeline.set_callbacks(
            on_text=on_text,
            on_audio=on_audio,
            on_sign=on_sign,
        )
        
        try:
            for video_frame in request_iterator:
                start_time = time.time()
                
                # Decode frame
                frame = self._decode_frame(video_frame)
                if frame is None:
                    continue
                
                # Process frame
                result = self.pipeline.process_frame(frame)
                
                # Calculate latency
                latency_ms = (time.time() - start_time) * 1000
                self.frames_processed += 1
                self.total_latency_ms += latency_ms
                
                # Send audio chunks if available
                while audio_chunks:
                    chunk_data = audio_chunks.pop(0)
                    
                    audio_chunk = pb2.AudioChunk(
                        audio_data=chunk_data,
                        sample_rate=16000,
                        channels=1,
                        text=result.get("text", ""),
                        confidence=result.get("confidence", 0.0),
                        timestamp_ns=int(time.time() * 1e9),
                        is_final=result.get("status") == "sentence_complete",
                    )
                    
                    yield audio_chunk
                
                # Send status update periodically (even if no audio)
                if result.get("status") in ["sign_detected", "sentence_complete"]:
                    # Send status as empty audio chunk with text
                    yield pb2.AudioChunk(
                        audio_data=b"",
                        sample_rate=16000,
                        channels=1,
                        text=result.get("text", result.get("sign", "")),
                        confidence=result.get("confidence", 0.0),
                        timestamp_ns=int(time.time() * 1e9),
                        is_final=result.get("status") == "sentence_complete",
                    )
        
        except Exception as e:
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(f"Processing error: {str(e)}")
            raise
    
    def GetStatus(self, request: pb2.Empty, context: grpc.ServicerContext) -> pb2.ServiceStatus:
        """Get service status."""
        avg_latency = (
            self.total_latency_ms / self.frames_processed
            if self.frames_processed > 0
            else 0.0
        )
        
        return pb2.ServiceStatus(
            is_ready=True,
            model_version="5.1",
            frames_processed=self.frames_processed,
            avg_latency_ms=avg_latency,
            error_message="",
        )
    
    def Reset(self, request: pb2.Empty, context: grpc.ServicerContext) -> pb2.ResetResponse:
        """Reset pipeline state."""
        try:
            self.pipeline.reset()
            self.frames_processed = 0
            self.total_latency_ms = 0.0
            return pb2.ResetResponse(success=True, message="Pipeline reset successfully")
        except Exception as e:
            return pb2.ResetResponse(success=False, message=str(e))
    
    def _decode_frame(self, video_frame: pb2.VideoFrame) -> np.ndarray | None:
        """Decode video frame from protobuf message."""
        try:
            if video_frame.encoding == "jpeg":
                frame = cv2.imdecode(np.frombuffer(video_frame.frame_data, np.uint8), cv2.IMREAD_COLOR)
            elif video_frame.encoding == "raw":
                frame = np.frombuffer(
                    video_frame.frame_data,
                    dtype=np.uint8,
                ).reshape((video_frame.height, video_frame.width, 3))
            else:
                # Try JPEG as default
                frame = cv2.imdecode(np.frombuffer(video_frame.frame_data, np.uint8), cv2.IMREAD_COLOR)
            
            return frame
        except Exception as e:
            print(f"Frame decode error: {e}")
            return None


def serve(
    pipeline: RealtimeSignToSpeechPipeline,
    port: int = 50051,
    max_workers: int = 10,
):
    """Start gRPC server."""
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=max_workers))
    pb2_grpc.add_RealtimeSignToSpeechServicer_to_server(
        RealtimeSignToSpeechServicer(pipeline),
        server,
    )
    
    server.add_insecure_port(f"[::]:{port}")
    server.start()
    
    print(f"🚀 gRPC server started on port {port}")
    print("   Use Ctrl+C to stop")
    
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        print("\n🛑 Shutting down server...")
        server.stop(0)

