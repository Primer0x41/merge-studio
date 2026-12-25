"""Optional ComfyUI preview comparison REST endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.jobs.manager import JobManager
from app.preview.comfy_bridge import (
    ComfyBridge,
    ComfyBridgeError,
    LoaderMode,
    PreviewCompareResult,
    PreviewStatus,
)

preview_router = APIRouter(prefix="/api/preview")


class PreviewCompareRequest(BaseModel):
    """Input payload for sequential A / B / Merged ComfyUI preview generation."""

    architecture_id: str = "sdxl"
    prompt: str = Field(..., min_length=1)
    negative_prompt: str = ""
    model_a_path: str | None = None
    model_b_path: str | None = None
    merged_path: str | None = None
    seed: int = 42
    steps: int = Field(default=20, ge=1, le=150)
    cfg: float = Field(default=7.0, ge=0.0, le=30.0)
    width: int | None = Field(default=None, ge=64, le=4096)
    height: int | None = Field(default=None, ge=64, le=4096)
    loader_mode: LoaderMode = "auto"
    clip_name: str | None = None
    clip_type: str | None = None
    vae_name: str | None = None


def _get_bridge(request: Request) -> ComfyBridge:
    bridge: ComfyBridge = request.app.state.comfy_bridge
    return bridge


def _get_job_manager(request: Request) -> JobManager:
    manager: JobManager = request.app.state.job_manager
    return manager


@preview_router.get("/status", response_model=PreviewStatus)
async def get_preview_status(request: Request) -> PreviewStatus:
    bridge = _get_bridge(request)
    return await bridge.status()


@preview_router.post("/compare", response_model=PreviewCompareResult)
async def compare_previews(
    request: Request,
    payload: PreviewCompareRequest,
) -> PreviewCompareResult:
    manager = _get_job_manager(request)
    if manager.has_active_cuda_job():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot run ComfyUI preview comparison while a CUDA merge job is active.",
        )

    bridge = _get_bridge(request)
    if not bridge.base_url:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ComfyUI URL is not configured (set MERGESTUDIO_COMFYUI_URL).",
        )

    try:
        return await bridge.compare(
            architecture_id=payload.architecture_id,
            prompt=payload.prompt,
            negative_prompt=payload.negative_prompt,
            model_a_path=payload.model_a_path,
            model_b_path=payload.model_b_path,
            merged_path=payload.merged_path,
            seed=payload.seed,
            steps=payload.steps,
            cfg=payload.cfg,
            width=payload.width,
            height=payload.height,
            loader_mode=payload.loader_mode,
            clip_name=payload.clip_name,
            clip_type=payload.clip_type,
            vae_name=payload.vae_name,
        )
    except ComfyBridgeError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc


@preview_router.get("/image/{preview_id}/{filename}")
async def get_preview_image(
    request: Request,
    preview_id: str,
    filename: str,
) -> FileResponse:
    bridge = _get_bridge(request)
    image_path = bridge.resolve_cached_image(preview_id, filename)
    if image_path is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Preview image '{preview_id}/{filename}' not found.",
        )
    return FileResponse(path=str(image_path))
