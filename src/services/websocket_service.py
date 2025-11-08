"""WebSocket service for real-time sign-to-speech (web client support)."""

from __future__ import annotations

import asyncio
import base64
import json
import time
from typing import Dict

import cv2
import numpy as np
import websockets
from websockets.server import WebSocketServerProtocol

from ..pipeline.realtime_sign_to_speech import RealtimeSignToSpeechPipeline


class WebSocketSignToSpeechHandler:
    """WebSocket handler for real-time sign-to-speech."""
    
    def __init__(self, pipeline: RealtimeSignToSpeechPipeline):
        self.pipeline = pipeline
        self.clients: Dict[str, WebSocketServerProtocol] = {}
    
    async def handle_client(self, websocket: WebSocketServerProtocol, path: str):
        """Handle a WebSocket client connection."""
        client_id = f"{websocket.remote_address[0]}:{websocket.remote_address[1]}"
        self.clients[client_id] = websocket
        
        print(f"✅ Client connected: {client_id}")
        
        # Set up callbacks
        def on_text(text: str):
            asyncio.create_task(self._send_text(websocket, text))
        
        def on_audio(audio_bytes: bytes):
            asyncio.create_task(self._send_audio(websocket, audio_bytes))
        
        def on_sign(sign: str, confidence: float):
            asyncio.create_task(self._send_sign(websocket, sign, confidence))
        
        self.pipeline.set_callbacks(
            on_text=on_text,
            on_audio=on_audio,
            on_sign=on_sign,
        )
        
        try:
            async for message in websocket:
                try:
                    data = json.loads(message)
                    
                    if data.get("type") == "frame":
                        # Process frame
                        frame_data = base64.b64decode(data["data"])
                        frame = cv2.imdecode(np.frombuffer(frame_data, np.uint8), cv2.IMREAD_COLOR)
                        
                        if frame is not None:
                            result = self.pipeline.process_frame(frame)
                            
                            # Send status update
                            await websocket.send(json.dumps({
                                "type": "status",
                                "status": result.get("status", "processing"),
                                "sign": result.get("sign", ""),
                                "confidence": result.get("confidence", 0.0),
                                "pending_count": result.get("pending_count", 0),
                            }))
                    
                    elif data.get("type") == "reset":
                        self.pipeline.reset()
                        await websocket.send(json.dumps({
                            "type": "reset",
                            "success": True,
                        }))
                
                except json.JSONDecodeError:
                    await websocket.send(json.dumps({
                        "type": "error",
                        "message": "Invalid JSON",
                    }))
                except Exception as e:
                    await websocket.send(json.dumps({
                        "type": "error",
                        "message": str(e),
                    }))
        
        except websockets.exceptions.ConnectionClosed:
            print(f"❌ Client disconnected: {client_id}")
        finally:
            if client_id in self.clients:
                del self.clients[client_id]
    
    async def _send_text(self, websocket: WebSocketServerProtocol, text: str):
        """Send recognized text to client."""
        await websocket.send(json.dumps({
            "type": "text",
            "text": text,
            "timestamp": time.time(),
        }))
    
    async def _send_audio(self, websocket: WebSocketServerProtocol, audio_bytes: bytes):
        """Send audio chunk to client."""
        audio_b64 = base64.b64encode(audio_bytes).decode('utf-8')
        await websocket.send(json.dumps({
            "type": "audio",
            "data": audio_b64,
            "format": "pcm16",
            "sample_rate": 16000,
            "channels": 1,
            "timestamp": time.time(),
        }))
    
    async def _send_sign(self, websocket: WebSocketServerProtocol, sign: str, confidence: float):
        """Send individual sign detection to client."""
        await websocket.send(json.dumps({
            "type": "sign",
            "sign": sign,
            "confidence": confidence,
            "timestamp": time.time(),
        }))


async def serve_websocket(
    pipeline: RealtimeSignToSpeechPipeline,
    host: str = "localhost",
    port: int = 8765,
):
    """Start WebSocket server."""
    handler = WebSocketSignToSpeechHandler(pipeline)
    
    async with websockets.serve(handler.handle_client, host, port):
        print(f"🚀 WebSocket server started on ws://{host}:{port}")
        print("   Use Ctrl+C to stop")
        
        # Keep server running
        await asyncio.Future()  # Run forever
