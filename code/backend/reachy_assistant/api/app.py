"""FastAPI application factory and CLI entry point."""

from __future__ import annotations

import importlib
import logging
import sys
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from reachy_assistant import __version__
from reachy_assistant.api.routes import build_router
from reachy_assistant.config import REPO_ROOT, Settings, load_settings
from reachy_assistant.robot.fake import FakeRobotController
from reachy_assistant.robot.types import RobotController

logger = logging.getLogger(__name__)


def create_app(controller: RobotController, settings: Settings) -> FastAPI:
    """Create and configure the FastAPI application."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
        controller.start()
        try:
            yield
        finally:
            controller.shutdown()

    app = FastAPI(title="Reachy Assistant", version=__version__, lifespan=lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(build_router(controller, settings.robot.limits.model_dump()))

    frontend_dist = REPO_ROOT / "code" / "frontend" / "dist"
    if frontend_dist.is_dir():
        app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")

    return app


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

    app = create_app(controller, settings)
    # Open browser connections (state WebSocket, MJPEG) never close by themselves. Without a
    # timeout uvicorn waits forever and the lifespan shutdown (safe sleep, then motors off)
    # never runs. After 2 s the connections are cancelled and the controller shuts down safely.
    uvicorn.run(app, host="0.0.0.0", port=settings.port, timeout_graceful_shutdown=2)
