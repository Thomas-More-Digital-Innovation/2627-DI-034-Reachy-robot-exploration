"""FastAPI application factory and CLI entry point."""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import logging
import os
import sys
import threading
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any, Protocol

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from reachy_assistant import __version__
from reachy_assistant.api.events import EventHub
from reachy_assistant.api.routes import build_router
from reachy_assistant.config import REPO_ROOT, Settings, load_settings
from reachy_assistant.robot.fake import FakeRobotController
from reachy_assistant.robot.types import RobotController
from reachy_assistant.vision.fakes import FakeEnroller, FakeFaceEngine, FakeGallery
from reachy_assistant.vision.worker import VisionWorker
from reachy_assistant.voice.fakes import FakeLLM, FakeSTT, FakeTTS
from reachy_assistant.voice.pipeline import VoicePipeline

logger = logging.getLogger(__name__)


class _FollowLifecycle(Protocol):
    def start(self) -> None: ...
    def stop(self) -> None: ...


def create_app(
    controller: RobotController,
    settings: Settings,
    pipeline: VoicePipeline | None = None,
    hub: EventHub | None = None,
    vision: VisionWorker | None = None,
    *,
    follow: _FollowLifecycle | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    if hub is not None:
        effective_hub: EventHub | None = hub
    elif pipeline is not None:
        effective_hub = pipeline.hub
    elif vision is not None:
        effective_hub = vision.hub
    else:
        effective_hub = None

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
        controller.start()
        if effective_hub is not None:
            effective_hub.bind(asyncio.get_running_loop())
        if follow is not None:
            follow.start()
        if vision is not None:
            vision.start()

        warmup_task: asyncio.Task[None] | None = None
        if pipeline is not None:
            warmup = getattr(pipeline.stt, "warmup", None)
            if callable(warmup):

                async def _run_warmup() -> None:
                    try:
                        await asyncio.to_thread(warmup)
                        if effective_hub is not None:
                            effective_hub.publish({"type": "voice_ready"})
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        logger.exception("STT warmup failed")

                warmup_task = asyncio.create_task(_run_warmup())
            if settings.voice.listen.hands_free:
                await pipeline.set_listening(True)

        try:
            yield
        finally:
            if warmup_task is not None and not warmup_task.done():
                warmup_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await warmup_task
            if pipeline is not None:
                await pipeline.close()
            if vision is not None:
                vision.stop()
            if follow is not None:
                follow.stop()
            controller.shutdown()

    app = FastAPI(title="Reachy Assistant", version=__version__, lifespan=lifespan)
    app.state.vision = vision

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(
        build_router(
            controller,
            settings.robot.limits.model_dump(),
            pipeline=pipeline,
            hub=effective_hub,
            vision=vision,
        )
    )

    frontend_dist = REPO_ROOT / "code" / "frontend" / "dist"
    if frontend_dist.is_dir():
        app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")

    return app


def _build_voice_pipeline(
    controller: RobotController,
    settings: Settings,
    hub: EventHub,
) -> VoicePipeline | None:
    if os.environ.get("REACHY_FAKE_VOICE") == "1":
        logger.info("Using fake voice engines (REACHY_FAKE_VOICE=1)")
        return VoicePipeline(
            controller=controller,
            stt=FakeSTT(),
            llm=FakeLLM(),
            tts=FakeTTS(),
            voice_cfg=settings.voice,
            hub=hub,
        )

    try:
        stt = _build_stt(settings)
        llm_mod = importlib.import_module("reachy_assistant.voice.llm")
        llm = llm_mod.ChatLLM(
            settings.endpoints["llm"],
            settings.endpoints.get("llm_fallback"),
            settings.voice.llm,
        )
        tts, reply_tts = _build_tts(settings)
    except Exception as exc:
        logger.error("Could not load voice engines (%s); running without voice routes.", exc)
        return None

    detector, ptt_denoiser = _build_listener(settings)
    return VoicePipeline(
        controller=controller,
        stt=stt,
        llm=llm,
        tts=tts,
        voice_cfg=settings.voice,
        hub=hub,
        detector=detector,
        ptt_denoiser=ptt_denoiser,
        reply_tts=reply_tts,
    )


def _speaches_url(settings: Settings) -> str:
    if "speaches" not in settings.endpoints:
        raise KeyError("endpoint 'speaches' missing in endpoints.yaml")
    return settings.endpoints["speaches"].url


def _build_stt(settings: Settings) -> Any:
    cfg = settings.voice.stt
    if cfg.engine == "speaches":
        from reachy_assistant.voice.speaches import SpeachesSTT

        url = _speaches_url(settings)
        logger.info("STT: %s on Speaches (%s)", cfg.model, url)
        return SpeachesSTT(
            url, cfg.model, language=cfg.language, prompt=cfg.initial_prompt, languages=cfg.languages
        )
    stt_mod = importlib.import_module("reachy_assistant.voice.stt")
    return stt_mod.WhisperSTT(cfg)


def _build_tts(settings: Settings) -> tuple[Any, dict[str, Any]]:
    """The answer voice, and the voices for replies in another language ({"en": Kokoro})."""
    from reachy_assistant.voice.bilingual import BilingualTTS, Glossary

    tts_cfg = settings.voice.tts
    glossary = Glossary.load(settings.config_dir / tts_cfg.glossary)
    tagger = None
    if tts_cfg.semantic_tagger and "tagger" in settings.endpoints:
        from reachy_assistant.voice.tagger import SemanticTagger

        tagger = SemanticTagger(settings.endpoints["tagger"], timeout_s=tts_cfg.tagger_timeout_s)
        threading.Thread(target=tagger.warmup, name="tagger-warmup", daemon=True).start()

    kokoro: Any = None
    if "speaches" in settings.endpoints and tts_cfg.engine in ("supertonic", "speaches"):
        from reachy_assistant.voice.speaches import SpeachesTTS

        kokoro = SpeachesTTS(
            _speaches_url(settings), tts_cfg.en_model, tts_cfg.en_voice, sample_rate=tts_cfg.sample_rate
        )
        threading.Thread(target=kokoro.warmup, name="tts-en-warmup", daemon=True).start()
    reply_tts = {"en": kokoro} if kokoro is not None else {}

    if tts_cfg.engine == "supertonic":
        from reachy_assistant.voice.supertonic import SupertonicTTS

        if "supertonic" not in settings.endpoints:
            raise KeyError("endpoint 'supertonic' missing in endpoints.yaml")
        url = settings.endpoints["supertonic"].url
        st_nl = SupertonicTTS(url, tts_cfg.supertonic_voice, "nl", sample_rate=tts_cfg.sample_rate)
        threading.Thread(target=st_nl.warmup, name="tts-nl-warmup", daemon=True).start()
        logger.info(
            "TTS: Supertonic %s nl + en terms (%s); English replies: %s/%s",
            tts_cfg.supertonic_voice,
            url,
            tts_cfg.en_model,
            tts_cfg.en_voice,
        )
        return BilingualTTS(st_nl, st_nl.for_lang("en"), glossary, tagger), reply_tts

    if tts_cfg.engine == "speaches":
        from reachy_assistant.voice.speaches import SpeachesTTS

        url = _speaches_url(settings)
        nl = SpeachesTTS(url, tts_cfg.nl_model, tts_cfg.nl_voice, sample_rate=tts_cfg.sample_rate)
        threading.Thread(target=nl.warmup, name="tts-nl-warmup", daemon=True).start()
        logger.info(
            "TTS: %s (nl) + %s/%s (en) on Speaches (%s)",
            tts_cfg.nl_model,
            tts_cfg.en_model,
            tts_cfg.en_voice,
            url,
        )
        return BilingualTTS(nl, kokoro, glossary, tagger), reply_tts

    tts_mod = importlib.import_module("reachy_assistant.voice.tts")
    tts: Any = tts_mod.PiperTTS(tts_cfg)
    if tts_cfg.voice_en:
        tts_en = tts_mod.PiperTTS(tts_cfg.model_copy(update={"voice": tts_cfg.voice_en}))
        logger.info("bilingual TTS: %d English terms, voice %s", len(glossary.terms), tts_cfg.voice_en)
        tts = BilingualTTS(tts, tts_en, glossary, tagger)
    if tts_cfg.engine == "xtts":
        tts = _maybe_cloned_tts(settings, glossary, tagger) or tts
    return tts, {"en": tts.en} if getattr(tts, "en", None) is not None else {}


def _build_listener(settings: Settings) -> tuple[Any, Any]:
    """Hands-free turn detector (DeepFilterNet3 -> Silero VAD -> Smart Turn v3.2) and the PTT denoiser.
    Missing pieces degrade gracefully: no denoiser -> raw audio; no VAD/turn model -> push-to-talk only."""
    cfg = settings.voice.listen
    from reachy_assistant.voice.denoise import load_denoiser

    ptt_denoiser = load_denoiser(cfg.denoise.enabled, cfg.denoise.atten_lim_db)
    try:
        from reachy_assistant.voice.listener import ListenParams, TurnDetector
        from reachy_assistant.voice.turn import SmartTurn
        from reachy_assistant.voice.vad import SileroVAD

        turn_model = (settings.config_dir / cfg.turn.model).resolve()
        params = ListenParams(
            vad_threshold=cfg.vad.threshold,
            vad_neg_threshold=cfg.vad.neg_threshold,
            min_speech_ms=cfg.vad.min_speech_ms,
            pre_roll_ms=cfg.vad.pre_roll_ms,
            silence_ms=cfg.turn.silence_ms,
            turn_threshold=cfg.turn.threshold,
            max_silence_ms=cfg.turn.max_silence_ms,
            max_turn_s=cfg.turn.max_turn_s,
        )
        smart_turn = SmartTurn(turn_model)
        threading.Thread(target=smart_turn.warmup, name="smart-turn-warmup", daemon=True).start()
        detector = TurnDetector(
            SileroVAD(),
            smart_turn,
            params,
            denoiser=load_denoiser(cfg.denoise.enabled, cfg.denoise.atten_lim_db),
        )
        logger.info("hands-free: denoise=%s, Silero VAD, Smart Turn %s", cfg.denoise.enabled, turn_model.name)
    except Exception as exc:
        logger.error("hands-free listening unavailable (%s); push-to-talk only", exc)
        detector = None
    return detector, ptt_denoiser


def _maybe_cloned_tts(settings: Settings, glossary: Any, tagger: Any) -> Any:
    """The teacher's cloned voice, or None (-> Piper) if XTTS or the recording is missing."""
    tts_cfg = settings.voice.tts
    ref = (settings.config_dir / tts_cfg.reference).resolve()
    if not ref.exists():
        logger.warning("voice clone: no recording at %s yet; using Piper (record one in the GUI)", ref)
        return None
    try:
        import TTS  # noqa: F401  (coqui-tts, the `xtts` extra)
    except ImportError:
        logger.warning("voice clone: coqui-tts not installed (uv sync --extra xtts); using Piper")
        return None
    from reachy_assistant.voice.clone import XTTSClone
    from reachy_assistant.voice.clone_bilingual import ClonedBilingualTTS, Pronunciations

    cloned = ClonedBilingualTTS(
        XTTSClone(ref),
        glossary,
        Pronunciations(settings.config_dir / tts_cfg.pronunciations),
        tagger,
        suggester=settings.endpoints.get("tagger"),
    )
    # load the model now (~10 s) so the first answer isn't slow
    threading.Thread(target=cloned.warmup, name="xtts-warmup", daemon=True).start()
    logger.info("voice clone: XTTS-v2 with reference %s", ref)
    return cloned


def _build_vision_worker(
    controller: RobotController,
    hub: EventHub,
) -> VisionWorker | None:
    if os.environ.get("REACHY_FAKE_VISION") == "1":
        logger.info("Using fake vision engines (REACHY_FAKE_VISION=1)")
        return VisionWorker(
            controller=controller,
            engine=FakeFaceEngine(),
            gallery=FakeGallery(),
            hub=hub,
            on_target=None,
            enroller_factory=FakeEnroller,
        )

    try:
        faces_mod = importlib.import_module("reachy_assistant.vision.faces")
        gallery_mod = importlib.import_module("reachy_assistant.vision.gallery")
        enroll_mod = importlib.import_module("reachy_assistant.vision.enroll")
        engine = faces_mod.OpenCVFaceEngine()
        gallery = gallery_mod.TeacherGallery()
    except Exception as exc:
        logger.error("Could not load vision engines (%s); running without vision routes.", exc)
        return None

    return VisionWorker(
        controller=controller,
        engine=engine,
        gallery=gallery,
        hub=hub,
        enroller_factory=enroll_mod.Enroller,
    )


def main() -> None:
    """CLI entry point for reachy-assistant."""
    logging.basicConfig(level=logging.INFO)
    settings = load_settings()

    controller: RobotController
    if settings.use_fake_robot:
        controller = FakeRobotController(settings.robot)
    else:
        try:
            reachy_mod = importlib.import_module("reachy_assistant.robot.reachy")
            controller = reachy_mod.ReachyRobotController(settings.robot)
        except (ImportError, AttributeError) as exc:
            logger.error(
                "Could not load real robot controller (reachy_assistant.robot.reachy): %s. "
                "Set REACHY_FAKE=1 to run with FakeRobotController.",
                exc,
            )
            sys.exit(2)

    hub = EventHub()
    pipeline = _build_voice_pipeline(controller, settings, hub)
    vision = _build_vision_worker(controller, hub)
    follow: _FollowLifecycle | None = None
    if vision is not None:
        try:
            follow_mod = importlib.import_module("reachy_assistant.vision.follow")
        except ImportError as exc:
            logger.warning(
                "Could not load follow controller (%s); running vision without follow motion.", exc
            )
        else:
            follow_controller = follow_mod.FollowController(controller, limits=settings.robot.limits)
            vision.on_target = follow_controller.on_target
            follow = follow_controller
    app = create_app(controller, settings, pipeline=pipeline, hub=hub, vision=vision, follow=follow)
    # Open browser connections (state WebSocket, MJPEG) never close by themselves. Without a
    # timeout uvicorn waits forever and the lifespan shutdown (safe sleep, then motors off)
    # never runs. After 2 s the connections are cancelled and the controller shuts down safely.
    uvicorn.run(app, host="0.0.0.0", port=settings.port, timeout_graceful_shutdown=2)
