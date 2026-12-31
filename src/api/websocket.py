"""
WebSocket real-time frame streaming endpoint.
Module: src/api/websocket.py
"""

import time

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from src.face_recognition_system import FaceRecognitionSystem
from src.database_manager import DatabaseManager
from src.utils import format_ist_timestamp
from src.api.helpers import decode_image_bytes, decode_base64_image


def register_websocket_routes(app: FastAPI) -> None:
    # -----------------------------------------------------------------------
    # WebSocket Real-Time Frame Streaming
    # -----------------------------------------------------------------------

    @app.websocket("/ws/stream")
    async def websocket_stream_endpoint(websocket: WebSocket):
        """
        Real-time bi-directional WebSocket connection for edge streaming.
        Accepts binary JPEG frames or JSON with base64 images;
        Streams back real-time detection bounding boxes, identities, and anti-spoofing verdicts.
        """
        await websocket.accept()
        sys_instance: FaceRecognitionSystem = app.state.system
        db: DatabaseManager = app.state.db_manager

        try:
            while True:
                # Receive frame either as binary bytes or text JSON
                message = await websocket.receive()

                bgr_image = None
                if "bytes" in message and message["bytes"]:
                    bgr_image = decode_image_bytes(message["bytes"])
                elif "text" in message and message["text"]:
                    import json
                    try:
                        data = json.loads(message["text"])
                        if "image_base64" in data:
                            bgr_image = decode_base64_image(data["image_base64"])
                    except Exception:
                        await websocket.send_json({"error": "Invalid JSON frame payload"})
                        continue

                if bgr_image is None:
                    continue

                # Process frame
                start_t = time.perf_counter()
                _, telemetry = sys_instance.process_frame(bgr_image, draw_overlays=False)
                latency = (time.perf_counter() - start_t) * 1000.0

                names = telemetry.get('names', [])
                locations = telemetry.get('locations', [])
                confidences = telemetry.get('confidences', [])
                liveness_list = telemetry.get('liveness', [])

                results = []
                for idx, name in enumerate(names):
                    top_s, right_s, bottom_s, left_s = locations[idx]
                    liv = liveness_list[idx] if idx < len(liveness_list) else None

                    results.append({
                        "name": name,
                        "confidence": round(float(confidences[idx]), 1) if idx < len(confidences) else 0.0,
                        "box": {
                            "top": int(top_s * 4),
                            "right": int(right_s * 4),
                            "bottom": int(bottom_s * 4),
                            "left": int(left_s * 4)
                        },
                        "is_live": bool(liv.is_live) if liv else False,
                        "status": liv.status_text if liv else "N/A"
                    })

                await websocket.send_json({
                    "timestamp": format_ist_timestamp(),
                    "faces_detected": len(names),
                    "latency_ms": round(latency, 2),
                    "verifications": results
                })

        except WebSocketDisconnect:
            pass
        except Exception:
            pass
