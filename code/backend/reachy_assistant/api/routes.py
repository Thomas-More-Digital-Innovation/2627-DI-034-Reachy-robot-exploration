"""HTTP and WebSocket routes for reachy-assistant."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator
from typing import Any

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from reachy_assistant import __version__
from reachy_assistant.robot.types import LookRequest, NudgeRequest, RobotController, RobotState

MJPEG_MAX_FPS = 15.0
MJPEG_MIN_INTERVAL = 1.0 / MJPEG_MAX_FPS
MAX_VIDEO_WIDTH = 960
JPEG_QUALITY = 75


def _encode_jpeg(frame: np.ndarray) -> bytes:
    height, width = frame.shape[:2]
    if width > MAX_VIDEO_WIDTH:
        new_height = max(1, int(round(height * MAX_VIDEO_WIDTH / width)))
        frame = cv2.resize(frame, (MAX_VIDEO_WIDTH, new_height), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:
        raise RuntimeError("Failed to encode frame as JPEG")
    return encoded.tobytes()


def build_router(controller: RobotController, limits: dict[str, Any] | None = None) -> APIRouter:
    """Create the API router bound to a RobotController."""
    router = APIRouter()

    @router.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "robot": {"connected": controller.state().connected},
            "version": __version__,
        }

    @router.get("/api/robot/limits")
    def robot_limits() -> dict[str, Any]:
        """Allowed ranges in degrees, e.g. {"head_yaw_deg": [-45, 45]}; the GUI sizes its sliders."""
        return limits or {}

    @router.get("/api/robot/state", response_model=RobotState)
    def robot_state() -> RobotState:
        return controller.state()

    @router.post("/api/robot/wake", response_model=RobotState)
    async def robot_wake() -> RobotState:
        await run_in_threadpool(controller.wake)
        return controller.state()

    @router.post("/api/robot/sleep", response_model=RobotState)
    async def robot_sleep() -> RobotState:
        await run_in_threadpool(controller.sleep)
        return controller.state()

    @router.post("/api/robot/look", response_model=RobotState)
    def robot_look(req: LookRequest) -> RobotState:
        controller.look(req)
        return controller.state()

    @router.post("/api/robot/nudge", response_model=RobotState)
    def robot_nudge(req: NudgeRequest) -> RobotState:
        controller.nudge(req)
        return controller.state()

    @router.post("/api/robot/stop", response_model=RobotState)
    def robot_stop() -> RobotState:
        controller.stop()
        return controller.state()

    @router.get("/api/video/mjpeg")
    async def video_mjpeg(request: Request) -> StreamingResponse:
        async def frame_stream() -> AsyncGenerator[bytes, None]:
            try:
                while not await request.is_disconnected():
                    t0 = time.monotonic()
                    frame = controller.latest_frame()
                    if frame is not None:
                        jpg = _encode_jpeg(frame)
                        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                    elapsed = time.monotonic() - t0
                    delay = MJPEG_MIN_INTERVAL - elapsed
                    if delay > 0:
                        await asyncio.sleep(delay)
            except asyncio.CancelledError:
                return

        return StreamingResponse(
            frame_stream(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    @router.get("/api/video/snapshot.jpg")
    def video_snapshot() -> Response:
        frame = controller.latest_frame()
        if frame is None:
            raise HTTPException(status_code=503, detail="no frame")
        jpg = _encode_jpeg(frame)
        return Response(content=jpg, media_type="image/jpeg")

    @router.websocket("/ws/state")
    async def ws_state(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            while True:
                payload = {
                    "type": "robot_state",
                    "state": controller.state().model_dump(mode="json"),
                }
                await websocket.send_json(payload)
                await asyncio.sleep(0.1)
        except (WebSocketDisconnect, RuntimeError):
            return

    return router
