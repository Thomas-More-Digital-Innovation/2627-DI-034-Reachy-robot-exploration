"""Real Reachy Mini controller: the single owner of robot motion.

Safety rules (learned in Phase 0, see documents/files/phase0-results.md):
- Never cut torque outside the sleep pose: sleep sequence first, wait until no move is
  running, then disable motors. Every exit path goes through `_safe_sleep_and_disable`.
- All motion is slow and ramped: wake/sleep use long min-jerk gotos; live aiming streams
  targets from a rate/acceleration-limited PoseLimiter. No step targets.
- One motion owner: conflicting daemon apps (e.g. the conversation app, which streams a
  breathing animation) are stopped (or reported) before we move. Streaming and gotos are
  never mixed: the control loop pauses while a wake/sleep sequence runs.
- The body does the coarse aiming (accurate); the head only makes small corrections.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
from scipy.signal import resample_poly
from websockets.sync.client import connect

# The SDK's WebRTC media backend needs the GStreamer Rust webrtc plugin, built by
# code/scripts/build-gst-webrtc.sh into code/.gst-plugins. Must be set before GStreamer loads.
_GST_DIR = Path(__file__).resolve().parents[3] / ".gst-plugins"
if _GST_DIR.is_dir():
    os.environ.setdefault("GST_PLUGIN_PATH", str(_GST_DIR))

from reachy_mini import ReachyMini  # noqa: E402
from reachy_mini.utils import create_head_pose  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from reachy_assistant.config import RobotConfig  # noqa: E402
from reachy_assistant.robot.expression import SpeakingMotion  # noqa: E402
from reachy_assistant.robot.motion import PoseLimiter  # noqa: E402
from reachy_assistant.robot.types import (  # noqa: E402
    AUDIO_IN_RATE,
    Doa,
    LookRequest,
    NudgeRequest,
    Pose,
    RobotState,
)

log = logging.getLogger(__name__)

WAKE_SECONDS = 4.0
SLEEP_PREP_SECONDS = 3.0
SLEEP_WAIT_TIMEOUT = 8.0
BODY_MOTOR = "body_rotation"


class ReachyRobotController:
    """RobotController for a real Reachy Mini Wireless reached over the network."""

    def __init__(self, cfg: RobotConfig) -> None:
        self.cfg = cfg
        self.base = f"http://{cfg.host}:8000"
        self._http = requests.Session()
        self._lock = threading.RLock()
        self._mini: ReachyMini | None = None
        self._limiter = PoseLimiter(cfg)
        self._limiter_lock = threading.Lock()  # API threads + control loop share the limiter
        self._state = RobotState()
        self._stop_evt = threading.Event()
        self._threads: list[threading.Thread] = []
        self._media_ok = False
        self._frame: np.ndarray | None = None
        self._frame_received_ts = 0.0
        # The body motor hunts (shakes) around its target when standing still. The body is a
        # turntable (no gravity load), so it is safe to switch ONLY its torque off when idle.
        self._body_relaxed = False
        # audio (Phase 2)
        self._audio_lock = threading.Lock()
        self._audio_started = False
        self._in_rate = AUDIO_IN_RATE
        self._out_rate = 16000
        self._playing_until = 0.0
        self._speaking_motion = SpeakingMotion()

    # ------------------------------------------------------------------ REST helpers
    def _get(self, path: str, timeout: float = 3.0) -> Any:
        r = self._http.get(f"{self.base}{path}", timeout=timeout)
        r.raise_for_status()
        return r.json()

    def _post(self, path: str, timeout: float = 10.0, **kw: Any) -> Any:
        r = self._http.post(f"{self.base}{path}", timeout=timeout, **kw)
        r.raise_for_status()
        return r.json() if r.content else None

    def _set_msg(self, msg: str) -> None:
        log.info(msg)
        with self._lock:
            self._state.message = msg

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        self._ensure_daemon_running()
        self._resolve_conflicts()
        self._connect()
        self._stop_evt.clear()
        for name, fn in (
            ("control", self._control_loop),
            ("monitor", self._monitor_loop),
            ("video", self._video_loop),
        ):
            t = threading.Thread(target=fn, name=f"reachy-{name}", daemon=True)
            t.start()
            self._threads.append(t)

    def shutdown(self) -> None:
        try:
            if self._state.awake:
                self.sleep()
            elif self._state.motors == "enabled":
                # Torque on but we never woke it: go straight to the sleep pose, then torque off.
                self._safe_sleep_and_disable()
        finally:
            self._audio_shutdown()
            self._stop_evt.set()
            for t in self._threads:
                t.join(timeout=2.0)
            self._threads.clear()
            if self._mini is not None:
                try:
                    self._mini.__exit__(None, None, None)
                except Exception:  # noqa: BLE001 - best effort teardown
                    log.warning("error closing SDK connection", exc_info=True)
                self._mini = None

    def _ensure_daemon_running(self) -> None:
        st = self._get("/api/daemon/status")
        if st.get("state") != "running":
            self._set_msg("starting robot daemon (no wake-up)")
            self._post("/api/daemon/start?wake_up=false", timeout=30)
            deadline = time.time() + 30
            while time.time() < deadline:
                time.sleep(1.0)
                if self._get("/api/daemon/status").get("state") == "running":
                    break
            else:
                raise RuntimeError("robot daemon did not reach 'running'")

    def _resolve_conflicts(self) -> None:
        """Make sure no other app streams targets (e.g. the conversation app's breathing)."""
        app = self._get("/api/apps/current-app-status")
        if app is None:
            with self._lock:
                self._state.conflict = None
            return
        name = (app.get("info") or {}).get("name", "unknown app")
        if self.cfg.stop_conflicting_apps:
            self._set_msg(f"stopping conflicting app: {name}")
            self._post("/api/apps/stop-current-app", timeout=20)
            with self._lock:
                self._state.conflict = None
        else:
            with self._lock:
                self._state.conflict = name

    def _ensure_media_acquired(self) -> None:
        """A no-media SDK client releases the daemon's camera/mic (and its WebRTC server on
        :8443). If such a client died without re-acquiring, video stays off until we acquire."""
        st = self._get("/api/media/status")
        if st.get("no_media"):
            raise RuntimeError("robot daemon has media disabled")
        if st.get("released"):
            self._set_msg("re-acquiring robot camera/mic")
            self._post("/api/media/acquire", timeout=20)
        # The daemon can be running (or acquire can return) before the camera is ready.
        deadline = time.monotonic() + 15
        while not self._get("/api/media/status").get("available"):
            if time.monotonic() >= deadline:
                raise TimeoutError("robot camera/mic did not become available")
            time.sleep(0.5)

    def _wait_for_media_producer(self, timeout: float = 15.0) -> None:
        """Wait for the video producer, which registers AFTER media reports available.

        The SDK looks it up only once. Connecting too soon raises 'Producer reachymini
        not found', and the no_media fallback then releases the camera again.
        """
        deadline = time.monotonic() + timeout
        last_error = "no reachymini producer registered"
        while time.monotonic() < deadline:
            try:
                with connect(f"ws://{self.cfg.host}:8443", open_timeout=2, close_timeout=1) as ws:
                    ws.recv(timeout=2)  # welcome
                    ws.send(json.dumps({"type": "list"}))
                    reply = json.loads(ws.recv(timeout=2))
                if any((p.get("meta") or {}).get("name") == "reachymini" for p in reply.get("producers", [])):
                    return
            except Exception as exc:  # noqa: BLE001 - signalling starts asynchronously too
                last_error = str(exc)
            time.sleep(0.5)
        raise TimeoutError(f"robot video stream did not become ready: {last_error}")

    def _connect(self) -> None:
        kw = dict(host=self.cfg.host, connection_mode="network", timeout=20, automatic_body_yaw=False)
        try:
            self._ensure_media_acquired()
            self._wait_for_media_producer()
            self._mini = ReachyMini(media_backend="webrtc", **kw)
            self._media_ok = True
        except Exception as e:  # noqa: BLE001 - fall back to control without video
            log.warning("WebRTC media unavailable (%s); continuing without video", e)
            self._mini = ReachyMini(media_backend="no_media", **kw)
            self._media_ok = False
            self._set_msg(f"connected without video: {e}")
        # Do not delay vision to synchronize it with the audio playback clock.
        camera = self._mini.media.camera if self._media_ok else None
        sink = getattr(camera, "_appsink_video", None)
        if sink is not None:
            sink.set_property("sync", False)
        self._mini.stop_head_tracking()
        motors = self._get("/api/motors/status").get("mode", "unknown")
        with self._lock:
            self._state.connected = True
            self._state.motors = motors if motors in ("enabled", "disabled") else "unknown"
            # Torque may already be on (e.g. left by another client): treat as awake only
            # after our own wake(); until then we never stream targets.
            self._state.awake = False

    # ------------------------------------------------------------------ pose reading
    def _read_present(self) -> Pose:
        assert self._mini is not None
        body = math.degrees(self._mini.get_current_joint_positions()[0][0])
        p = self._mini.get_current_head_pose()
        roll, pitch, yaw = Rotation.from_matrix(p[:3, :3]).as_euler("xyz", degrees=True)
        return Pose(body_yaw_deg=body, head_yaw_deg=yaw - body, head_pitch_deg=pitch, head_roll_deg=roll)

    def _sdk_target(self, pose: Pose) -> tuple[np.ndarray, float]:
        head = create_head_pose(
            yaw=pose.body_yaw_deg + pose.head_yaw_deg,
            pitch=pose.head_pitch_deg,
            roll=pose.head_roll_deg,
            degrees=True,
        )
        return head, math.radians(pose.body_yaw_deg)

    # ------------------------------------------------------------------ sequences
    def wake(self) -> None:
        with self._lock:
            if self._state.busy:
                return
            self._state.busy = True
        try:
            assert self._mini is not None
            self._resolve_conflicts()
            self._mini.stop_head_tracking()
            self._mini.enable_motors()  # daemon pins targets to present pose: no snap
            self._body_relaxed = False
            with self._lock:
                self._state.motors = "enabled"
            neutral = Pose()
            head, body = self._sdk_target(neutral)
            self._mini.goto_target(
                head=head,
                body_yaw=body,
                antennas=[math.radians(-10), math.radians(10)],
                duration=WAKE_SECONDS,
            )
            self._speaking_motion = SpeakingMotion()
            with self._limiter_lock:
                self._limiter.reset(neutral)
            with self._lock:
                self._state.awake = True
                self._state.target = neutral
            self._set_msg("awake")
        finally:
            with self._lock:
                self._state.busy = False

    def sleep(self) -> None:
        with self._lock:
            if self._state.busy:
                return
            self._state.busy = True
            self._state.awake = False  # control loop stops streaming
        try:
            if self._mini is not None:
                try:
                    if self._body_relaxed:
                        self._mini.enable_motors()  # pins every target to its present position
                        self._body_relaxed = False
                    head, body = self._sdk_target(Pose())
                    self._mini.goto_target(head=head, body_yaw=body, duration=SLEEP_PREP_SECONDS)
                except Exception:  # noqa: BLE001 - still go to sleep via REST below
                    log.warning("could not centre before sleep", exc_info=True)
            self._safe_sleep_and_disable()
            with self._limiter_lock:
                self._limiter.reset(Pose())
            self._set_msg("asleep")
        finally:
            with self._lock:
                self._state.busy = False

    def _safe_sleep_and_disable(self) -> None:
        """Sleep pose FIRST, wait until finished, THEN torque off. Never the other way round."""
        try:
            self._post("/api/move/play/goto_sleep")
            deadline = time.time() + SLEEP_WAIT_TIMEOUT
            time.sleep(0.3)
            while time.time() < deadline and self._get("/api/move/running"):
                time.sleep(0.2)
            time.sleep(0.5)
        finally:
            self._post("/api/motors/set_mode/disabled")
            with self._lock:
                self._state.motors = "disabled"

    # ------------------------------------------------------------------ live aiming
    def look(self, req: LookRequest) -> None:
        if not self._accepting():
            return
        with self._limiter_lock:
            self._limiter.set_target(req)
            target = self._limiter.target()
        with self._lock:
            self._state.target = target

    def nudge(self, req: NudgeRequest) -> None:
        if not self._accepting():
            return
        with self._limiter_lock:
            self._limiter.nudge(req)
            target = self._limiter.target()
        with self._lock:
            self._state.target = target

    def stop(self) -> None:
        with self._limiter_lock:
            self._limiter.freeze()
            target = self._limiter.target()
        with self._lock:
            self._state.target = target
        self._set_msg("stopped")

    def _accepting(self) -> bool:
        with self._lock:
            if self._state.busy:
                self._state.message = "ignored: robot is busy"
                return False
            if not self._state.awake:
                self._state.message = "ignored: robot is asleep"
                return False
            if self._state.conflict:
                self._state.message = f"ignored: {self._state.conflict} controls the robot"
                return False
            return True

    def _control_loop(self) -> None:
        period = 1.0 / self.cfg.control_hz
        # A late iteration must not make the target jump: the limiter advances at most this much
        # per tick, so a hiccup slows the motion down a little instead of producing a jerk.
        max_dt = 2.0 * period
        last = time.perf_counter()
        next_tick = last
        last_sent: Pose | None = None
        last_antennas: tuple[float, float] | None = None
        relax_after = self.cfg.body_relax_after_s
        idle_since: float | None = None
        read_every = max(1, self.cfg.control_hz // 30)
        i = 0
        # timing stats, logged every 10 s while streaming
        stats_t0, n_ticks, worst_dt, worst_send, late = time.perf_counter(), 0, 0.0, 0.0, 0
        while not self._stop_evt.is_set():
            now = time.perf_counter()
            raw_dt, last = now - last, now
            dt = min(raw_dt, max_dt)
            try:
                with self._lock:
                    streaming = self._state.awake and not self._state.busy and not self._state.conflict
                if streaming and self._mini is not None:
                    expression = self._speaking_motion.step(self.audio_playing(), dt)
                    with self._limiter_lock:
                        pose = self._limiter.step_with_expression(
                            dt, expression.head_yaw_deg, expression.head_pitch_deg
                        )
                    if last_sent is None or pose != last_sent:
                        if self._body_relaxed:
                            # Re-torque without a jump: the limp body may have been nudged, so
                            # first move its target to where it really is, then enable, then
                            # continue the ramp from there.
                            pose = self._unrelax_body(pose)
                        head, body = self._sdk_target(pose)
                        t_send = time.perf_counter()
                        self._mini.set_target(head=head, body_yaw=body, antennas=list(expression.antennas))
                        last_antennas = expression.antennas
                        worst_send = max(worst_send, time.perf_counter() - t_send)
                        last_sent = pose
                        idle_since = None
                    else:
                        if expression.antennas != last_antennas:
                            self._mini.set_target(antennas=list(expression.antennas))
                            last_antennas = expression.antennas
                        if relax_after > 0 and not self._body_relaxed:
                            idle_since = idle_since if idle_since is not None else now
                            if now - idle_since >= relax_after:
                                self._mini.disable_motors(ids=[BODY_MOTOR])
                                self._body_relaxed = True
                                log.info("body idle: body motor relaxed (head stays powered)")
                    n_ticks += 1
                    worst_dt = max(worst_dt, raw_dt)
                    late += raw_dt > 1.5 * period
                    if now - stats_t0 > 10.0:
                        log.info(
                            "control loop: %.1f Hz, worst dt %.0f ms, late ticks %d, worst send %.1f ms",
                            n_ticks / (now - stats_t0),
                            worst_dt * 1e3,
                            late,
                            worst_send * 1e3,
                        )
                        stats_t0, n_ticks, worst_dt, worst_send, late = now, 0, 0.0, 0.0, 0
                else:
                    last_sent = None
                    last_antennas = None
                    idle_since = None
                if i % read_every == 0 and self._mini is not None:
                    present = self._read_present()
                    with self._lock:
                        self._state.present = present
                        self._state.connected = True
                        self._state.ts = time.time()
            except Exception as e:  # noqa: BLE001 - keep the loop alive, report
                with self._lock:
                    self._state.connected = False
                    self._state.message = f"robot connection problem: {e}"
                time.sleep(0.5)
            i += 1
            # fixed-rate schedule (no drift); if we fell far behind, resync instead of bursting
            next_tick += period
            delay = next_tick - time.perf_counter()
            if delay < -period:
                next_tick = time.perf_counter()
                delay = 0.0
            time.sleep(max(0.0, delay))

    def _unrelax_body(self, pose: Pose) -> Pose:
        """Switch the body motor back on at its present angle; return the pose to send now."""
        assert self._mini is not None
        present_body = math.degrees(self._mini.get_current_joint_positions()[0][0])
        with self._limiter_lock:
            axis = self._limiter.body_yaw
            axis.value = present_body  # ramp continues from the real angle
            axis.velocity = 0.0
        start = pose.model_copy(update={"body_yaw_deg": present_body})
        head, body = self._sdk_target(start)
        self._mini.set_target(head=head, body_yaw=body)  # daemon target := present (no snap)
        self._mini.enable_motors(ids=[BODY_MOTOR])
        self._body_relaxed = False
        log.info("moving: body motor re-enabled at %.1f deg", present_body)
        return start

    def _monitor_loop(self) -> None:
        """Slow REST polling: DOA, motor mode and app conflicts."""
        n = 0
        while not self._stop_evt.wait(0.5):
            try:
                d = self._get("/api/state/doa", timeout=2)
                doa = (
                    Doa(angle_deg=math.degrees(d["angle"]), speech=bool(d["speech_detected"])) if d else None
                )
                with self._lock:
                    self._state.doa = doa
                if n % 4 == 0:
                    mode = self._get("/api/motors/status", timeout=2).get("mode", "unknown")
                    app = self._get("/api/apps/current-app-status", timeout=2)
                    name = (app.get("info") or {}).get("name") if app else None
                    with self._lock:
                        self._state.motors = mode if mode in ("enabled", "disabled") else "unknown"
                        if name and not self._state.conflict:
                            # Another app grabbed the robot: stop streaming, freeze our target.
                            self._state.conflict = name
                            self._state.message = f"{name} started and controls the robot"
                        elif not name and self._state.conflict:
                            self._state.conflict = None
                    if name:
                        with self._limiter_lock:
                            self._limiter.freeze()
            except Exception:  # noqa: BLE001 - monitoring is best effort
                log.debug("monitor poll failed", exc_info=True)
            n += 1

    # ------------------------------------------------------------------ audio
    # Mic and speaker go through the SDK's WebRTC session (same one as the video). The robot's
    # XMOS mic array does hardware echo cancellation, so it doesn't hear its own speech.
    def _resample(self, pcm: np.ndarray, src: int, dst: int) -> np.ndarray:
        if src == dst:
            return pcm
        g = math.gcd(src, dst)
        return np.asarray(resample_poly(pcm, dst // g, src // g), dtype=np.float32)

    def audio_start(self) -> None:
        if not self._media_ok or self._mini is None:
            return
        with self._audio_lock:
            if self._audio_started:
                return
            media = self._mini.media
            media.start_recording()
            media.start_playing()
            self._in_rate = int(media.get_input_audio_samplerate() or AUDIO_IN_RATE)
            self._out_rate = int(media.get_output_audio_samplerate() or 16000)
            self._audio_started = True
            log.info("audio started: mic %d Hz, speaker %d Hz", self._in_rate, self._out_rate)

    def audio_read(self) -> np.ndarray | None:
        if not self._audio_started or self._mini is None:
            return None
        try:
            chunk = self._mini.media.get_audio_sample()
        except Exception:  # noqa: BLE001
            return None
        if chunk is None or len(chunk) == 0:
            return None
        mono = chunk.mean(axis=1) if chunk.ndim == 2 else chunk
        return self._resample(np.asarray(mono, dtype=np.float32), self._in_rate, AUDIO_IN_RATE)

    def audio_play(self, pcm: np.ndarray, sample_rate: int) -> None:
        if self._mini is None or not self._media_ok:
            return
        if not self._audio_started:
            self.audio_start()
        out = np.clip(self._resample(np.asarray(pcm, dtype=np.float32), sample_rate, self._out_rate), -1, 1)
        self._mini.media.push_audio_sample(out)
        dur = len(out) / self._out_rate
        now = time.time()
        with self._audio_lock:
            # the daemon buffers ~0.3 s before the speaker; count it so "playing" lasts until heard
            self._playing_until = max(now + 0.3, self._playing_until) + dur

    def audio_stop_playback(self) -> None:
        with self._audio_lock:
            self._playing_until = 0.0
        if self._mini is None or not self._media_ok:
            return
        client = getattr(self._mini.media, "audio", None)
        try:
            if client is not None and hasattr(client, "clear_player"):
                client.clear_player()  # flush local send chain + daemon speaker queue
            else:
                self._mini.media.stop_playing()
                self._mini.media.start_playing()
        except Exception:  # noqa: BLE001
            log.warning("could not flush speaker audio", exc_info=True)

    def audio_playing(self) -> bool:
        with self._audio_lock:
            return time.time() < self._playing_until

    def _audio_shutdown(self) -> None:
        if not self._audio_started or self._mini is None:
            return
        try:
            self._mini.media.stop_recording()
            self._mini.media.stop_playing()
        except Exception:  # noqa: BLE001
            log.debug("audio shutdown failed", exc_info=True)
        self._audio_started = False

    # ------------------------------------------------------------------ speaker volume
    def get_volume(self) -> int | None:
        try:
            return int(self._get("/api/volume/current")["volume"])
        except Exception:  # noqa: BLE001
            return None

    def set_volume(self, volume: int) -> int | None:
        v = max(0, min(100, int(volume)))
        try:
            return int(self._post("/api/volume/set", json={"volume": v})["volume"])
        except Exception:  # noqa: BLE001
            log.warning("could not set volume", exc_info=True)
            return None

    # ------------------------------------------------------------------ accessors
    def state(self) -> RobotState:
        with self._lock:
            return self._state.model_copy(deep=True)

    def _video_loop(self) -> None:
        """The only camera reader; GUI and vision share the newest complete frame."""
        while not self._stop_evt.is_set():
            if not self._media_ok or self._mini is None:
                self._stop_evt.wait(0.1)
                continue
            try:
                frame = self._mini.media.get_frame()
                if frame is not None:
                    received_ts = time.time()
                    width = self.cfg.video_width
                    if width > 0 and frame.shape[1] > width:
                        height = max(1, round(frame.shape[0] * width / frame.shape[1]))
                        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                    with self._lock:
                        self._frame, self._frame_received_ts = frame, received_ts
                else:
                    self._stop_evt.wait(0.005)
            except Exception:
                log.debug("camera read failed", exc_info=True)
                self._stop_evt.wait(0.1)

    def latest_frame_sample(self) -> tuple[np.ndarray | None, float]:
        """Frame and local reception time (not sensor exposure time), without blocking."""
        with self._lock:
            if time.time() - self._frame_received_ts > 0.5:
                return None, self._frame_received_ts
            return self._frame, self._frame_received_ts

    def latest_frame(self) -> np.ndarray | None:
        return self.latest_frame_sample()[0]
