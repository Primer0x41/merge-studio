"""FastAPI application entrypoint and lifespan wiring for MergeStudio."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.preview import preview_router
from app.api.routes import router as api_router
from app.api.ws import ws_router
from app.config import Settings, get_settings
from app.jobs.manager import JobManager
from app.preview.comfy_bridge import ComfyBridge


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create a configured FastAPI app bound to `settings` (or environment defaults)."""
    cfg = settings if settings is not None else get_settings()
    job_manager = JobManager(cfg)
    comfy_bridge = ComfyBridge(cfg)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.job_manager.start()
        try:
            yield
        finally:
            application.state.job_manager.shutdown()

    application = FastAPI(
        title="MergeStudio API",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.settings = cfg
    application.state.job_manager = job_manager
    application.state.comfy_bridge = comfy_bridge
    application.state.models_cache = None

    cors_origins = [
        "http://localhost:7870",
        "http://127.0.0.1:7870",
    ]
    if cfg.frontend_origin:
        origin = cfg.frontend_origin.strip().rstrip("/")
        if origin and origin not in cors_origins:
            cors_origins.append(origin)
        alt = (
            origin.replace("http://127.0.0.1", "http://localhost")
            if origin.startswith("http://127.0.0.1")
            else origin.replace("http://localhost", "http://127.0.0.1")
            if origin.startswith("http://localhost")
            else ""
        )
        if alt and alt not in cors_origins:
            cors_origins.append(alt)

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    application.include_router(api_router)
    application.include_router(preview_router)
    application.include_router(ws_router)
    return application


app = create_app()
