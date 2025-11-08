# Real-Time Sign-to-Speech Architecture

## Overview

Dhwani 5.1 Real-Time enables **live sign language → spoken speech** translation with sub-second latency. A muted person signs in front of a webcam, and the system converts their signs to speech in near real-time.

## Architecture

```
┌─────────────┐
│   Webcam    │
│   (Video)   │
└──────┬──────┘
       │
       ▼
┌─────────────────────────────────────┐
│  Real-Time Landmark Extractor       │
│  - MediaPipe Holistic               │
│  - Frame-by-frame processing        │
│  - Sliding window buffer (60 frames)│
└──────┬──────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────┐
│  Continuous Sign Recognizer         │
│  - Transformer inference            │
│  - Confidence thresholding          │
│  - Sentence boundary detection      │
└──────┬──────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────┐
│  Gloss Aggregator                   │
│  - Temporal smoothing               │
│  - Confidence-weighted voting       │
│  - Sentence grouping                │
└──────┬──────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────┐
│  Gloss → Text Converter             │
│  - Dictionary lookup                │
│  - Grammar rules                    │
│  - Sentence formation              │
└──────┬──────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────┐
│  Streaming TTS                      │
│  - Chunked synthesis                │
│  - Audio streaming                  │
│  - Low-latency playback             │
└──────┬──────────────────────────────┘
       │
       ▼
┌─────────────┐
│   Speaker   │
│  (Audio)    │
└─────────────┘
```

## Components

### 1. Real-Time Pipeline (`src/pipeline/realtime_sign_to_speech.py`)
- Processes webcam frames continuously
- Maintains sliding window buffer
- Triggers recognition on sentence boundaries
- Streams audio output

### 2. gRPC Streaming Service (`src/services/grpc_service.py`)
- Bidirectional streaming for video frames → audio chunks
- Protocol buffers for efficient serialization
- Low-latency communication (< 100ms overhead)

### 3. WebSocket Service (`src/services/websocket_service.py`)
- Fallback for web clients
- JSON-based messaging
- Browser-compatible

### 4. Sentence Boundary Detector (`src/postprocessing/sentence_detector.py`)
- Detects pauses in signing
- Groups signs into sentences
- Configurable pause thresholds

### 5. Streaming TTS (`src/audio/tts/streaming.py`)
- Chunked text-to-speech synthesis
- Audio buffer management
- Real-time playback

## Protocol Flow

### gRPC (Recommended for Low Latency)

**Service Definition:**
```protobuf
service RealtimeSignToSpeech {
  rpc StreamSignToSpeech(stream VideoFrame) returns (stream AudioChunk);
  rpc GetStatus(Empty) returns (ServiceStatus);
}
```

**Message Types:**
- `VideoFrame`: Raw frame bytes + timestamp
- `AudioChunk`: PCM audio data + metadata
- `ServiceStatus`: Pipeline health

### WebSocket (Fallback)

**Message Format:**
```json
{
  "type": "frame",
  "data": "<base64_encoded_frame>",
  "timestamp": 1234567890
}
```

**Response:**
```json
{
  "type": "audio",
  "data": "<base64_encoded_audio>",
  "text": "Hello, how are you?",
  "confidence": 0.95
}
```

## Performance Targets

- **Latency**: < 500ms end-to-end (frame → audio)
- **Throughput**: 30 FPS processing
- **Accuracy**: Maintains offline recognition quality
- **Memory**: < 2GB RAM usage

## Configuration

See `configs/realtime_sign_to_speech.yaml` for:
- Frame buffer size
- Recognition thresholds
- Sentence detection parameters
- TTS streaming settings
- gRPC/WebSocket ports

## Usage

### CLI (Direct Webcam)
```bash
python scripts/realtime_sign_to_speech.py \
  --camera 0 \
  --model best_model.pth \
  --output-audio
```

### gRPC Server
```bash
python scripts/grpc_server.py \
  --port 50051 \
  --model best_model.pth
```

### WebSocket Server
```bash
python scripts/websocket_server.py \
  --port 8765 \
  --model best_model.pth
```

## Implementation Details

### Frame Processing
- **Buffer**: 60-frame sliding window (2 seconds @ 30fps)
- **Stride**: Process every 15 frames (0.5 seconds)
- **Overlap**: 75% overlap for smooth transitions

### Sentence Detection
- **Pause Threshold**: 0.8 seconds of no hand movement
- **Min Sentence Length**: 2 signs minimum
- **Confidence Filter**: Only include signs > 0.4 confidence

### TTS Streaming
- **Chunk Size**: 2048 samples (~128ms @ 16kHz)
- **Pre-buffer**: 2 chunks before playback
- **Queue Management**: Max 10 chunks in buffer

## Dependencies

- `grpcio` + `grpcio-tools`: gRPC support
- `websockets`: WebSocket support
- `pyaudio` or `sounddevice`: Audio playback
- `numpy`, `torch`: Core ML stack
- `mediapipe`: Landmark extraction

## Testing

```bash
# Unit tests
pytest tests/test_realtime_pipeline.py

# Integration test (requires webcam)
pytest tests/test_realtime_integration.py -v

# Latency benchmark
python scripts/benchmark_latency.py
```

