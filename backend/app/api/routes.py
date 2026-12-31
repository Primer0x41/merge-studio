"""MergeStudio REST API endpoints."""

from __future__ import annotations

import asyncio
import importlib.metadata
import sqlite3
from pathlib import Path
from typing import Any, Literal

import torch
from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel

from app.config import Settings
from app.diagnostics.analyzer import analyze_models
from app.diagnostics.dry_run import run_dry_run
from app.engine.compiler import mecha_to_recipe, recipe_to_mecha
from app.engine.methods import MethodSpec, list_methods
from app.jobs.manager import JobManager
from app.registry import load_profiles
from app.registry.validator import validate_recipe
from app.scanner.indexer import CACHE_SCHEMA_VERSION, scan_model_roots
from app.schemas.architecture import ArchProfile, CompatibilityReport, ModelInspectionResult
from app.schemas.diagnostics import DiagnosticsReport, DryRunReport
from app.schemas.jobs import JobRecord
from app.schemas.recipe import RecipeDocument

router = APIRouter(prefix="/api")


class HealthResponse(BaseModel):
    """Backend health, GPU readiness, package version, and active storage paths."""

    status: str = "ok"
    cuda_available: bool
    gpu_name: str | None = None
    sd_mecha_version: str
    output_dir: str
    temp_dir: str
    data_dir: str
    default_device: Literal["auto", "cuda", "cpu"] = "auto"
    default_threads: int | None = None


class ScanStatsResponse(BaseModel):
    """Summary counters from the most recent read-only model scan."""

    cache_hits: int
    cache_misses: int
    sharded_groups: int
    total_models: int


class ScanModelsResponse(BaseModel):
    """Result payload returned by `POST /api/models/scan`."""

    models: list[ModelInspectionResult]
    stats: ScanStatsResponse


class DiagnosticsRequest(BaseModel):
    """Input paths and architecture for streaming pre-merge diagnostics."""

    base_path: str
    model_a_path: str
    model_b_path: str
    architecture_id: str


class ExportMechaResponse(BaseModel):
    """Serialized `.mecha` text representation of a recipe."""

    mecha: str


class ImportMechaRequest(BaseModel):
    """Raw `.mecha` text to deserialize into a canonical `RecipeDocument`."""

    mecha: str
    architecture_id: str | None = None


def _get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def _get_job_manager(request: Request) -> JobManager:
    manager: JobManager = request.app.state.job_manager
    return manager


def _load_cached_models_from_sqlite(cache_path: Path) -> list[ModelInspectionResult]:
    if not cache_path.exists():
        return []
    try:
        with sqlite3.connect(str(cache_path)) as conn:
            conn.row_factory = sqlite3.Row
            meta_exists = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='cache_meta'"
            ).fetchone()
            if meta_exists is None:
                return []
            ver_row = conn.execute(
                "SELECT value FROM cache_meta WHERE key = 'schema_version'"
            ).fetchone()
            if ver_row is None or str(ver_row["value"]) != CACHE_SCHEMA_VERSION:
                return []
            rows = conn.execute("SELECT payload_json FROM model_cache").fetchall()
        models = [ModelInspectionResult.model_validate_json(str(r["payload_json"])) for r in rows]
        latest: dict[str, ModelInspectionResult] = {}
        for item in models:
            if not Path(item.path).is_file():
                continue
            prev = latest.get(item.path)
            if prev is None or item.mtime_ns >= prev.mtime_ns:
                latest[item.path] = item
        return sorted(latest.values(), key=lambda m: m.path.lower())
    except sqlite3.Error:
        return []


@router.get("/health", response_model=HealthResponse)
async def get_health(request: Request) -> HealthResponse:
    settings = _get_settings(request)
    cuda_available = bool(torch.cuda.is_available())
    gpu_name: str | None = None
    if cuda_available:
        try:
            gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            gpu_name = None
    return HealthResponse(
        status="ok",
        cuda_available=cuda_available,
        gpu_name=gpu_name,
        sd_mecha_version=importlib.metadata.version("sd-mecha"),
        output_dir=str(settings.output_dir),
        temp_dir=str(settings.temp_dir),
        data_dir=str(settings.data_dir),
        default_device=settings.default_device,
        default_threads=settings.default_threads,
    )


@router.get("/architectures", response_model=list[ArchProfile])
async def get_architectures() -> list[ArchProfile]:
    return list(load_profiles().values())


@router.get("/methods", response_model=list[MethodSpec])
async def get_methods() -> list[MethodSpec]:
    return list_methods()


@router.get("/models", response_model=list[ModelInspectionResult])
async def get_models(request: Request) -> list[ModelInspectionResult]:
    cached: list[ModelInspectionResult] | None = request.app.state.models_cache
    if cached is not None:
        return cached
    settings = _get_settings(request)
    loaded = _load_cached_models_from_sqlite(settings.data_dir / "models.sqlite")
    request.app.state.models_cache = loaded
    return loaded


@router.post("/models/scan", response_model=ScanModelsResponse)
async def scan_models(request: Request) -> ScanModelsResponse:
    settings = _get_settings(request)
    cache_path = settings.data_dir / "models.sqlite"
    models, stats = await asyncio.to_thread(scan_model_roots, settings.model_roots, cache_path)
    request.app.state.models_cache = models
    return ScanModelsResponse(
        models=models,
        stats=ScanStatsResponse(
            cache_hits=stats.cache_hits,
            cache_misses=stats.cache_misses,
            sharded_groups=stats.sharded_groups,
            total_models=stats.total_models,
        ),
    )


def _api_allowed_roots(settings: Settings) -> list[Path] | None:
    return None if settings.allow_external_paths else settings.allowed_input_roots()


@router.post("/recipes/validate", response_model=CompatibilityReport)
async def validate_recipe_endpoint(
    request: Request,
    recipe: RecipeDocument,
) -> CompatibilityReport:
    settings = _get_settings(request)
    return await asyncio.to_thread(
        validate_recipe,
        recipe,
        allowed_roots=_api_allowed_roots(settings),
    )


@router.post("/recipes/dry-run", response_model=DryRunReport)
async def dry_run_endpoint(request: Request, recipe: RecipeDocument) -> DryRunReport:
    settings = _get_settings(request)
    return await asyncio.to_thread(run_dry_run, recipe, settings, enforce_path_roots=True)


@router.post("/recipes/export-mecha", response_model=ExportMechaResponse)
async def export_mecha_endpoint(recipe: RecipeDocument) -> ExportMechaResponse:
    try:
        mecha_text = await asyncio.to_thread(recipe_to_mecha, recipe)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    return ExportMechaResponse(mecha=mecha_text)


@router.post("/recipes/import-mecha", response_model=RecipeDocument)
async def import_mecha_endpoint(payload: ImportMechaRequest) -> RecipeDocument:
    try:
        return await asyncio.to_thread(
            mecha_to_recipe,
            payload.mecha,
            architecture_id=payload.architecture_id,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.post("/diagnostics/analyze", response_model=DiagnosticsReport)
async def analyze_diagnostics_endpoint(
    request: Request,
    payload: DiagnosticsRequest,
) -> DiagnosticsReport:
    settings = _get_settings(request)
    for label, raw_path in (
        ("base_path", payload.base_path),
        ("model_a_path", payload.model_a_path),
        ("model_b_path", payload.model_b_path),
    ):
        p = Path(raw_path)
        if not settings.is_input_path_allowed(p) or not p.exists() or not p.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"{label} not found or outside allowed roots: {p.name}",
            )
    try:
        return await asyncio.to_thread(
            analyze_models,
            payload.base_path,
            payload.model_a_path,
            payload.model_b_path,
            payload.architecture_id,
        )
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.post("/jobs", response_model=JobRecord, status_code=status.HTTP_201_CREATED)
async def create_job(request: Request, recipe: RecipeDocument) -> JobRecord:
    settings = _get_settings(request)
    report = await asyncio.to_thread(
        validate_recipe,
        recipe,
        allowed_roots=_api_allowed_roots(settings),
    )
    if report.status == "blocked":
        detail: dict[str, Any] = report.model_dump()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=detail)
    manager = _get_job_manager(request)
    return manager.submit(recipe)


@router.get("/jobs", response_model=list[JobRecord])
async def list_jobs(request: Request) -> list[JobRecord]:
    manager = _get_job_manager(request)
    return manager.list_jobs()


@router.get("/jobs/{job_id}", response_model=JobRecord)
async def get_job(request: Request, job_id: str) -> JobRecord:
    manager = _get_job_manager(request)
    record = manager.get_job(job_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found.",
        )
    return record


@router.post("/jobs/{job_id}/cancel", response_model=JobRecord)
async def cancel_job(request: Request, job_id: str) -> JobRecord:
    manager = _get_job_manager(request)
    try:
        return manager.cancel(job_id)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found.",
        ) from exc
