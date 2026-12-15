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
from pydantic import BaseModel, Field, field_validator

from reachy_assistant import __version__
from reachy_assistant.api.events import EventHub
from reachy_assistant.robot.types import LookRequest, NudgeRequest, RobotController, RobotState
from reachy_assistant.vision.types import FollowMode, TeacherInfo, VisionStatus
from reachy_assistant.vision.worker import EnrollmentInProgressError, VisionWorker
from reachy_assistant.voice import reference
from reachy_assistant.voice.pipeline import VoicePipeline

MJPEG_MAX_FPS = 30.0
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


def _draw_vision_overlay(frame: np.ndarray, status: VisionStatus) -> np.ndarray:
    """Draw tracked face boxes, labels, and state/mode onto a copy of `frame`."""
    out = frame.copy()
    h, w = out.shape[:2]
    sx = w / float(status.frame_size[0]) if status.frame_size and status.frame_size[0] > 0 else 1.0
    sy = h / float(status.frame_size[1]) if status.frame_size and status.frame_size[1] > 0 else 1.0

    for face in status.faces:
        fx, fy, fw, fh = face.box
        x1 = int(round(fx * sx))
        y1 = int(round(fy * sy))
        x2 = int(round((fx + fw) * sx))
        y2 = int(round((fy + fh) * sy))
        color = (0, 255, 0) if face.is_target else (255, 255, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        if face.label is not None:
            label = f"{face.label} {face.similarity:.2f}" if face.similarity is not None else face.label
        else:
            label = "?"
        text_y = max(18, y1 - 8)
        cv2.putText(out, label, (x1, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

    corner = f"{status.mode} | {status.state}"
    if status.enrolling:
        corner += f" | enrolling: {status.enrolling}"
    (tw, th), baseline = cv2.getTextSize(corner, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    pad = 6
    y_bot = h - 10
    cv2.rectangle(
        out, (8, max(0, y_bot - th - pad)), (8 + tw + 2 * pad, min(h - 1, y_bot + baseline)), (0, 0, 0), -1
    )
    cv2.putText(
        out, corner, (8 + pad, y_bot), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA
    )
    return out


class SayRequest(BaseModel):
    text: str


class ListenRequest(BaseModel):
    enabled: bool


class VolumeRequest(BaseModel):
    volume: int = Field(ge=0, le=100)


class VisionModeRequest(BaseModel):
    mode: FollowMode


class EnrollRequest(BaseModel):
    name: str = Field(min_length=1, max_length=40)
    seconds: float = Field(default=12.0, gt=0.0, allow_inf_nan=False)

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped or len(stripped) > 40:
            raise ValueError("name must be 1-40 non-empty characters")
        if not all(ch.isalpha() or ch.isdecimal() or ch in (" ", "-") for ch in value):
            raise ValueError("name may only contain letters, digits, spaces, and '-'")
        return stripped


def build_router(
    controller: RobotController,
    limits: dict[str, Any] | None = None,
    pipeline: VoicePipeline | None = None,
    hub: EventHub | None = None,
    vision: VisionWorker | None = None,
) -> APIRouter:
    """Create the API router bound to a RobotController and optional VoicePipeline / VisionWorker."""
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

    @router.get("/api/voice/reference")
    def voice_reference_info() -> dict[str, object]:
        return reference.reference_info()

    @router.post("/api/voice/reference")
    async def voice_reference_upload(request: Request) -> dict[str, object]:
        """Raw audio body (any format ffmpeg reads, e.g. audio/webm from MediaRecorder)."""
        data = await request.body()
        try:
            info = await run_in_threadpool(reference.save_reference, data)
        except reference.ReferenceError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        # a running cloned voice picks up the new recording right away
        setter = getattr(getattr(pipeline, "_tts", None), "set_reference", None)
        if callable(setter):
            await run_in_threadpool(setter, reference.USER_REFERENCE)
        return info

    @router.get("/api/voice/reference.wav")
    def voice_reference_audio() -> Response:
        if not reference.USER_REFERENCE.exists():
            raise HTTPException(status_code=404, detail="no reference recording")
        return Response(content=reference.USER_REFERENCE.read_bytes(), media_type="audio/wav")

    @router.delete("/api/voice/reference")
    def voice_reference_delete() -> dict[str, object]:
        reference.delete_reference()
        return reference.reference_info()

    @router.get("/api/robot/volume")
    def robot_volume() -> dict[str, Any]:
        return {"volume": controller.get_volume()}

    @router.post("/api/robot/volume")
    def robot_set_volume(req: VolumeRequest) -> dict[str, Any]:
        return {"volume": controller.set_volume(req.volume)}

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
                        if vision is not None:
                            status = vision.status()
                            if status.mode != "off":
                                frame = _draw_vision_overlay(frame, status)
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

    if pipeline is not None:

        @router.post("/api/voice/ptt/start")
        async def voice_ptt_start() -> dict[str, Any]:
            await pipeline.ptt_start()
            return {"state": pipeline.state}

        @router.post("/api/voice/ptt/stop")
        async def voice_ptt_stop() -> dict[str, Any]:
            turn_id = await pipeline.ptt_stop()
            return {"state": pipeline.state, "turn_id": turn_id}

        @router.post("/api/voice/cancel")
        async def voice_cancel() -> dict[str, Any]:
            await pipeline.cancel()
            return {"state": pipeline.state}

        @router.post("/api/voice/say")
        async def voice_say(req: SayRequest) -> dict[str, Any]:
            await pipeline.say(req.text)
            return {"state": pipeline.state}

        @router.get("/api/voice/state")
        def voice_state() -> dict[str, Any]:
            return {
                "state": pipeline.state,
                "history": pipeline.history(),
                "listening": pipeline.listening,
                "hands_free_available": pipeline.hands_free_available,
            }

        @router.post("/api/voice/listen")
        async def voice_listen(req: ListenRequest) -> dict[str, Any]:
            listening = await pipeline.set_listening(req.enabled)
            return {"state": pipeline.state, "listening": listening}

        @router.post("/api/voice/reset")
        def voice_reset() -> dict[str, Any]:
            pipeline.reset_history()
            return {"state": pipeline.state, "history": pipeline.history()}

    if vision is not None:

        @router.get("/api/vision/status", response_model=VisionStatus)
        def vision_status() -> VisionStatus:
            return vision.status()

        @router.post("/api/vision/mode", response_model=VisionStatus)
        def vision_set_mode(req: VisionModeRequest) -> VisionStatus:
            return vision.set_mode(req.mode)

        @router.post("/api/vision/enroll", status_code=202)
        def vision_enroll(req: EnrollRequest) -> dict[str, str]:
            try:
                vision.start_enroll(req.name, seconds=req.seconds)
            except EnrollmentInProgressError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            return {"enrolling": req.name}

        @router.post("/api/vision/enroll/cancel")
        def vision_enroll_cancel() -> dict[str, bool]:
            return {"cancelled": vision.cancel_enroll()}

        @router.get("/api/vision/teachers", response_model=list[TeacherInfo])
        def vision_teachers() -> list[TeacherInfo]:
            return vision.list_teachers()

        @router.delete("/api/vision/teachers/{name}")
        def vision_delete_teacher(name: str) -> dict[str, str]:
            if not vision.delete_teacher(name):
                raise HTTPException(status_code=404, detail=f"unknown teacher: {name}")
            return {"deleted": name}

    @router.websocket("/ws/state")
    async def ws_state(websocket: WebSocket) -> None:
        await websocket.accept()
        q = hub.subscribe() if hub is not None else None
        try:
            next_state_at = 0.0
            while True:
                now = time.monotonic()
                if now >= next_state_at:
                    payload = {
                        "type": "robot_state",
                        "state": controller.state().model_dump(mode="json"),
                    }
                    await websocket.send_json(payload)
                    next_state_at = time.monotonic() + 0.1

                if q is None:
                    await asyncio.sleep(0.1)
                    continue

                remaining = max(0.0, next_state_at - time.monotonic())
                try:
                    event = await asyncio.wait_for(q.get(), timeout=remaining)
                except TimeoutError:
                    continue
                await websocket.send_json(event)
        except (WebSocketDisconnect, RuntimeError):
            return
        finally:
            if hub is not None and q is not None:
                hub.unsubscribe(q)

    return router
