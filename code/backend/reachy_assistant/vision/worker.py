"""Background vision worker driving face detection, tracking, recognition, and enrollment."""

from __future__ import annotations

import importlib
import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from typing import Any, Protocol

import numpy as np

from reachy_assistant.api.events import EventHub
from reachy_assistant.robot.types import RobotController
from reachy_assistant.vision.tracker import FaceTracker
from reachy_assistant.vision.types import FaceEngine, FollowMode, Target, TeacherInfo, VisionStatus

logger = logging.getLogger(__name__)

_PUBLISH_MIN_INTERVAL_S = 0.2  # at most 5 vision_status events per second


class EnrollmentInProgressError(RuntimeError):
    """Raised when start_enroll is called while another enrollment is active."""


class GalleryProtocol(Protocol):
    """Structural interface matching TeacherGallery and FakeGallery."""

    def enroll(self, name: str, embeddings: list[np.ndarray]) -> TeacherInfo: ...
    def delete(self, name: str) -> bool: ...
    def list(self) -> list[TeacherInfo]: ...
    def match(self, emb: np.ndarray) -> tuple[str | None, float]: ...
    def names(self) -> Sequence[str]: ...


class EnrollerProtocol(Protocol):
    """Structural interface matching Enroller and FakeEnroller."""

    def add_frame(self, frame: np.ndarray, ts: float) -> str | None: ...
    def progress(self) -> float: ...

    @property
    def done(self) -> bool: ...

    def embeddings(self) -> Sequence[np.ndarray]: ...
    def ok(self) -> bool: ...
    def consistency(self) -> float: ...


class VisionWorker:
    """Runs face detection, tracking, recognition, and teacher enrollment on a background thread."""

    def __init__(
        self,
        controller: RobotController,
        engine: FaceEngine,
        gallery: GalleryProtocol,
        hub: EventHub | None = None,
        on_target: Callable[[Target | None, VisionStatus], None] | None = None,
        fps: float = 60.0,  # poll faster than capture; only distinct frames are processed
        *,
        tracker: FaceTracker | None = None,
        enroller_factory: Callable[[FaceEngine], EnrollerProtocol] | None = None,
    ) -> None:
        self._controller = controller
        self._engine = engine
        self._gallery = gallery
        self.hub = hub
        self.on_target = on_target
        self._fps = max(0.5, float(fps))
        self._tracker = tracker if tracker is not None else FaceTracker()
        self._enroller_factory = enroller_factory

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._last_frame: np.ndarray | None = None
        self._frame_times: deque[float] = deque(maxlen=15)
        self._measured_fps: float = 0.0
        self._last_publish_mono: float = 0.0

        self._enroll_name: str | None = None
        self._enroller: EnrollerProtocol | None = None
        self._enroll_deadline: float = 0.0

        self._status: VisionStatus = self._tracker.status(fps=0.0, ts=time.time())

    def start(self) -> None:
        """Start the background vision thread (idempotent)."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._loop,
                name="vision-worker",
                daemon=True,
            )
            self._thread.start()

    def stop(self) -> None:
        """Signal the background thread to exit and wait for it to finish."""
        self._stop_event.set()
        with self._lock:
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        with self._lock:
            if self._thread is thread and (thread is None or not thread.is_alive()):
                self._thread = None

    def set_mode(self, mode: FollowMode) -> VisionStatus:
        """Set the tracking follow mode and return the updated VisionStatus."""
        now = time.time()
        with self._lock:
            self._tracker.set_mode(mode)
            if self._enroller is None:
                self._status = self._tracker.status(
                    fps=self._measured_fps,
                    enrolling=None,
                    message=self._status.message,
                    ts=now,
                )
            else:
                self._status = self._status.model_copy(
                    update={"mode": mode, "state": "idle" if mode == "off" else "searching", "ts": now}
                )
            return self._status.model_copy(deep=True)

    def status(self) -> VisionStatus:
        """Return a snapshot of the latest VisionStatus."""
        with self._lock:
            return self._status.model_copy(deep=True)

    def list_teachers(self) -> list[TeacherInfo]:
        """List all enrolled teachers from the gallery."""
        return self._gallery.list()

    def delete_teacher(self, name: str) -> bool:
        """Delete a teacher from the gallery and clear any active tracker votes for them."""
        with self._lock:
            if not self._gallery.delete(name):
                return False
            self._tracker.clear_identity(name)
            if self._enroller is None:
                self._status = self._tracker.status(
                    fps=self._measured_fps,
                    message=self._status.message,
                    ts=time.time(),
                )
            return True

    def _create_enroller(self) -> EnrollerProtocol:
        if self._enroller_factory is not None:
            return self._enroller_factory(self._engine)
        enroll_mod = importlib.import_module("reachy_assistant.vision.enroll")
        enroller: EnrollerProtocol = enroll_mod.Enroller(self._engine)
        return enroller

    def start_enroll(self, name: str, seconds: float = 12.0) -> None:
        """Begin enrolling a teacher for up to `seconds` seconds."""
        with self._lock:
            if self._enroller is not None:
                raise EnrollmentInProgressError(f"already enrolling {self._enroll_name}")
            self._enroller = self._create_enroller()
            self._enroll_name = name
            self._enroll_deadline = time.monotonic() + float(seconds)
            self._status = VisionStatus(
                mode=self._tracker.mode,
                state="idle" if self._tracker.mode == "off" else "searching",
                frame_size=self._status.frame_size,
                fps=self._measured_fps,
                enrolling=name,
                ts=time.time(),
            )

    def cancel_enroll(self) -> bool:
        """Cancel an active enrollment, if any."""
        now = time.time()
        with self._lock:
            if self._enroller is None:
                return False
            self._enroller = None
            self._enroll_name = None
            self._enroll_deadline = 0.0
            self._status = self._tracker.status(
                fps=self._measured_fps,
                enrolling=None,
                message="Enrollment cancelled",
                ts=now,
            )
            return True

    def _record_fps(self, mono_now: float) -> float:
        self._frame_times.append(mono_now)
        if len(self._frame_times) < 2:
            self._measured_fps = 0.0
        else:
            span = self._frame_times[-1] - self._frame_times[0]
            self._measured_fps = round((len(self._frame_times) - 1) / span, 1) if span > 0.0 else 0.0
        return self._measured_fps

    def _publish(self, event: dict[str, Any]) -> None:
        if self.hub is not None:
            self.hub.publish(event)

    def _maybe_publish_status(self, status: VisionStatus, mono_now: float) -> None:
        if self.hub is None:
            return
        if (mono_now - self._last_publish_mono) >= _PUBLISH_MIN_INTERVAL_S:
            self._last_publish_mono = mono_now
            self.hub.publish({"type": "vision_status", "status": status.model_dump(mode="json")})

    def _notify_target(self, target: Target | None, status: VisionStatus) -> None:
        cb = self.on_target
        if cb is not None:
            cb(target, status)

    def _finish_enrollment(self, enroller: EnrollerProtocol, name: str, ts: float) -> VisionStatus | None:
        """Finalize enrollment if it is still active."""
        with self._lock:
            if self._enroller is not enroller:
                return None

            try:
                embs = list(enroller.embeddings())
                if enroller.ok():
                    self._gallery.enroll(name, embs)
                    self._tracker.reset_recognition()
                    message = f"Enrolled {name} ({len(embs)} samples)"
                    event = {"type": "vision_enrolled", "name": name, "samples": len(embs)}
                else:
                    cons = enroller.consistency()
                    if len(embs) >= 2 and cons < 0.5:
                        reason = f"low consistency ({cons:.2f})"
                    else:
                        reason = f"too few samples ({len(embs)})"
                    message = f"Enrollment failed for {name}: {reason}"
                    event = {"type": "vision_error", "message": message}
            except Exception:
                logger.exception("Could not finish enrollment for %s", name)
                message = f"Enrollment failed for {name}"
                event = {"type": "vision_error", "message": message}

            self._enroller = None
            self._enroll_name = None
            self._enroll_deadline = 0.0
            status = self._tracker.status(fps=self._measured_fps, message=message, ts=ts)
            self._status = status

        self._publish(event)
        return status

    def _step(self) -> None:
        mono_now = time.monotonic()
        ts = time.time()

        with self._lock:
            enroller = self._enroller
            enroll_name = self._enroll_name
            enroll_deadline = self._enroll_deadline

        if enroller is not None and enroll_name is not None and mono_now >= enroll_deadline:
            done_status = self._finish_enrollment(enroller, enroll_name, ts)
            if done_status is not None:
                self._maybe_publish_status(done_status, time.monotonic())
            return

        read_sample = getattr(self._controller, "latest_frame_sample", None)
        if callable(read_sample):
            frame, frame_ts = read_sample()
        else:
            frame, frame_ts = self._controller.latest_frame(), time.time()
        is_new_frame = frame is not None and frame is not self._last_frame

        if enroller is not None and enroll_name is not None:
            frame_size: tuple[int, int] | None = None
            hint: str | None = None
            if is_new_frame and frame is not None:
                self._last_frame = frame
                frame_size = (int(frame.shape[1]), int(frame.shape[0]))
                fps_val = self._record_fps(mono_now)
                hint = enroller.add_frame(frame, frame_ts)
            else:
                fps_val = self._measured_fps

            finished = enroller.done or time.monotonic() >= enroll_deadline
            if finished:
                done_status = self._finish_enrollment(enroller, enroll_name, ts)
                if done_status is not None:
                    self._maybe_publish_status(done_status, time.monotonic())
                return

            if is_new_frame:
                with self._lock:
                    if self._enroller is not enroller:
                        return
                    status = VisionStatus(
                        mode=self._tracker.mode,
                        state="idle" if self._tracker.mode == "off" else "searching",
                        frame_size=frame_size if frame_size is not None else self._status.frame_size,
                        fps=fps_val,
                        enrolling=enroll_name,
                        message=hint,
                        ts=ts,
                    )
                    self._status = status
                self._notify_target(None, status)
                self._maybe_publish_status(status, time.monotonic())
            return

        if not is_new_frame or frame is None:
            return

        ts = frame_ts
        self._last_frame = frame
        fps_val = self._record_fps(mono_now)
        frame_size = (int(frame.shape[1]), int(frame.shape[0]))

        dets = self._engine.detect(frame)

        with self._lock:
            if self._enroller is not None:
                return
            self._tracker.update(dets, ts, frame_size, select_target=False)
            to_recog = [
                (tid, det)
                for tid, det in self._tracker.visible_tracks()
                if self._tracker.needs_recognition(tid, ts)
            ]

        embeddings = [(tid, self._engine.embed(frame, det)) for tid, det in to_recog]

        with self._lock:
            if self._enroller is not None:
                return
            self._tracker.set_identities((tid, *self._gallery.match(emb)) for tid, emb in embeddings)
            status = self._tracker.status(
                fps=fps_val,
                enrolling=None,
                message=None,
                ts=ts,
            )
            status = status.model_copy(
                update={
                    "frame_age_ms": round(max(0.0, time.time() - frame_ts) * 1000, 1),
                    "processing_ms": round((time.monotonic() - mono_now) * 1000, 1),
                }
            )
            self._status = status
            target = self._tracker.target()

        self._notify_target(target, status)
        self._maybe_publish_status(status, time.monotonic())

    def _loop(self) -> None:
        period = 1.0 / self._fps
        while not self._stop_event.is_set():
            t0 = time.monotonic()
            try:
                self._step()
            except Exception:
                logger.exception("VisionWorker loop error")
            elapsed = time.monotonic() - t0
            wait_s = period - elapsed
            if wait_s > 0.0:
                self._stop_event.wait(timeout=wait_s)
