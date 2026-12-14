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
from reachy_assistant.voice.fakes import FakeLLM, FakeSTT, FakeTTS
from reachy_assistant.voice.pipeline import VoicePipeline

logger = logging.getLogger(__name__)


def create_app(
    controller: RobotController,
    settings: Settings,
    pipeline: VoicePipeline | None = None,
    hub: EventHub | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    effective_hub = hub if hub is not None else (pipeline.hub if pipeline is not None else None)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
        controller.start()
        if effective_hub is not None:
            effective_hub.bind(asyncio.get_running_loop())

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

        try:
            yield
        finally:
            if warmup_task is not None and not warmup_task.done():
                warmup_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await warmup_task
            if pipeline is not None:
                await pipeline.cancel()
            controller.shutdown()

    app = FastAPI(title="Reachy Assistant", version=__version__, lifespan=lifespan)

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
        stt_mod = importlib.import_module("reachy_assistant.voice.stt")
        llm_mod = importlib.import_module("reachy_assistant.voice.llm")
        tts_mod = importlib.import_module("reachy_assistant.voice.tts")
        stt = stt_mod.WhisperSTT(settings.voice.stt)
        llm = llm_mod.ChatLLM(
            settings.endpoints["llm"],
            settings.endpoints.get("llm_fallback"),
            settings.voice.llm,
        )
        tts = tts_mod.PiperTTS(settings.voice.tts)
        if settings.voice.tts.voice_en:
            from reachy_assistant.voice.bilingual import BilingualTTS, Glossary

            tts_cfg = settings.voice.tts
            tts_en = tts_mod.PiperTTS(tts_cfg.model_copy(update={"voice": tts_cfg.voice_en}))
            glossary = Glossary.load(settings.config_dir / tts_cfg.glossary)
            logger.info("bilingual TTS: %d English terms, voice %s", len(glossary.terms), tts_cfg.voice_en)
            tagger = None
            if tts_cfg.semantic_tagger and "tagger" in settings.endpoints:
                from reachy_assistant.voice.tagger import SemanticTagger

                tagger = SemanticTagger(settings.endpoints["tagger"], timeout_s=tts_cfg.tagger_timeout_s)
                threading.Thread(target=tagger.warmup, name="tagger-warmup", daemon=True).start()
            tts = BilingualTTS(tts, tts_en, glossary, tagger)
    except Exception as exc:
        logger.error("Could not load voice engines (%s); running without voice routes.", exc)
        return None

    return VoicePipeline(
        controller=controller,
        stt=stt,
        llm=llm,
        tts=tts,
        voice_cfg=settings.voice,
        hub=hub,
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
    app = create_app(controller, settings, pipeline=pipeline, hub=hub)
    # Open browser connections (state WebSocket, MJPEG) never close by themselves. Without a
    # timeout uvicorn waits forever and the lifespan shutdown (safe sleep, then motors off)
    # never runs. After 2 s the connections are cancelled and the controller shuts down safely.
    uvicorn.run(app, host="0.0.0.0", port=settings.port, timeout_graceful_shutdown=2)
