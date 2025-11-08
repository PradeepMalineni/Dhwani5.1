# Real-Time Sign-to-Speech Usage Guide

## Overview

Dhwani 5.1 now supports **real-time sign-to-speech translation** - a muted person signs in front of a webcam, and the system converts their signs to spoken speech with sub-second latency.

## Quick Start

### 1. Install Dependencies

```bash
cd dhwani5.1
pip install -r requirements.txt

# Install gRPC tools (for protocol buffer generation)
pip install grpcio-tools

# Generate gRPC code from proto file
python -m grpc_tools.protoc \
  -I proto \
  --python_out=src/services \
  --grpc_python_out=src/services \
  proto/realtime_sign_to_speech.proto
```

### 2. Direct Webcam Usage (CLI)

```bash
python scripts/realtime_sign_to_speech.py \
  --camera 0 \
  --model ../dhwani5.0/best_model.pth \
  --label-map ../dhwani5.0/data/label_map.json \
  --output-audio
```

**Controls:**
- `q` - Quit
- `r` - Reset pipeline

### 3. gRPC Server (Low Latency)

```bash
# Start server
python scripts/grpc_server.py \
  --port 50051 \
  --model ../dhwani5.0/best_model.pth \
  --label-map ../dhwani5.0/data/label_map.json
```

**Client Example (Python):**
```python
import grpc
import cv2
from src.services import realtime_sign_to_speech_pb2 as pb2
from src.services import realtime_sign_to_speech_pb2_grpc as pb2_grpc

channel = grpc.insecure_channel('localhost:50051')
stub = pb2_grpc.RealtimeSignToSpeechStub(channel)

cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Encode frame
    _, encoded = cv2.imencode('.jpg', frame)
    
    # Send frame
    frame_msg = pb2.VideoFrame(
        frame_data=encoded.tobytes(),
        timestamp_ns=int(time.time() * 1e9),
        width=frame.shape[1],
        height=frame.shape[0],
        encoding="jpeg"
    )
    
    # Stream frames
    for audio_chunk in stub.StreamSignToSpeech(iter([frame_msg])):
        if audio_chunk.audio_data:
            # Play audio chunk
            play_audio(audio_chunk.audio_data)
        
        if audio_chunk.text:
            print(f"Recognized: {audio_chunk.text}")
```

### 4. WebSocket Server (Web Clients)

```bash
python scripts/websocket_server.py \
  --port 8765 \
  --model ../dhwani5.0/best_model.pth
```

**Web Client Example (JavaScript):**
```javascript
const ws = new WebSocket('ws://localhost:8765');

ws.onmessage = (event) => {
    const data = JSON.parse(event.data);
    
    if (data.type === 'text') {
        console.log('Recognized:', data.text);
    } else if (data.type === 'audio') {
        // Play audio
        const audio = new Audio('data:audio/wav;base64,' + data.data);
        audio.play();
    }
};

// Send video frames
const video = document.getElementById('video');
const canvas = document.createElement('canvas');
const ctx = canvas.getContext('2d');

setInterval(() => {
    ctx.drawImage(video, 0, 0);
    const frameData = canvas.toDataURL('image/jpeg');
    
    ws.send(JSON.stringify({
        type: 'frame',
        data: frameData.split(',')[1], // Remove data URL prefix
        timestamp: Date.now()
    }));
}, 33); // ~30 FPS
```

## Architecture

### Pipeline Flow

1. **Frame Capture** → Webcam captures frames at 30 FPS
2. **Landmark Extraction** → MediaPipe extracts hand/face/pose landmarks
3. **Sign Recognition** → Transformer model predicts sign from landmark sequence
4. **Sentence Detection** → Detects pauses to group signs into sentences
5. **Text Conversion** → Converts sign glosses to natural language text
6. **Speech Synthesis** → TTS converts text to audio
7. **Audio Playback** → Streams audio to speaker/headphones

### Key Components

- **RealtimeSignToSpeechPipeline**: Main processing pipeline
- **SentenceBoundaryDetector**: Detects when to form sentences
- **gRPC Service**: Low-latency bidirectional streaming
- **WebSocket Service**: Browser-compatible fallback

## Configuration

Edit `configs/realtime_sign_to_speech.yaml`:

```yaml
realtime:
  window_size: 60      # Frame buffer size
  stride: 15          # Frames between predictions
  confidence_threshold: 0.4
  
  sentence_detection:
    pause_threshold: 0.8  # Seconds of pause = sentence boundary
    min_sentence_length: 2
```

## Performance

- **Latency**: < 500ms end-to-end (frame → audio)
- **Throughput**: 30 FPS processing
- **Memory**: < 2GB RAM
- **CPU**: ~30% on modern CPU (single core)

## Troubleshooting

### No landmarks detected
- Ensure good lighting
- Keep hands visible
- Check camera permissions

### High latency
- Reduce `window_size` in config
- Use GPU if available (`device: "cuda"`)
- Lower video resolution

### Audio not playing
- Install `sounddevice`: `pip install sounddevice`
- Check audio device permissions
- Try `--no-display` to reduce CPU load

### gRPC connection errors
- Ensure port 50051 is not in use
- Check firewall settings
- Verify protocol buffer code generation

## Next Steps

1. **Fine-tune sentence detection** - Adjust `pause_threshold` for your signing style
2. **Optimize latency** - Reduce `window_size` and `stride` for faster response
3. **Add vocabulary** - Update `gloss_dictionary.json` with more signs
4. **Deploy** - Use gRPC for production, WebSocket for web apps

## API Reference

See `docs/REALTIME_ARCHITECTURE.md` for detailed API documentation.

