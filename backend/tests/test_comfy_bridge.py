"""Phase 6 tests for decoupled ComfyUI preview bridge, API, and single-root config parsing."""

from __future__ import annotations

import ast
import asyncio
import json
import os
import socket
import subprocess
import threading
import time
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from fastapi.testclient import TestClient
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket

from app.config import Settings
from app.main import create_app
from app.preview.comfy_bridge import ComfyBridge, build_workflow, list_supported_templates

# Minimal valid 1x1 PNG header + IDAT + IEND bytes for mock ComfyUI /view responses.
_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _find_free_port() -> int:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _MockComfyServer:
    """In-process Starlette + uvicorn HTTP/WS mock mimicking ComfyUI's preview protocol."""

    def __init__(self) -> None:
        self.port = _find_free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.submitted_prompts: list[dict[str, Any]] = []
        self.history: dict[str, dict[str, Any]] = {}
        self.images: dict[str, bytes] = {}
        self.ws_clients: dict[str, WebSocket] = {}
        self.force_error: bool = False
        self._counter = 0
        self._lock = threading.Lock()
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None

        app = Starlette(
            routes=[
                Route("/system_stats", self._system_stats, methods=["GET"]),
                Route("/prompt", self._prompt, methods=["POST"]),
                Route("/history/{prompt_id}", self._history, methods=["GET"]),
                Route("/view", self._view, methods=["GET"]),
                WebSocketRoute("/ws", self._ws),
            ]
        )
        self.app = app

    async def _system_stats(self, _request: Request) -> JSONResponse:
        return JSONResponse({"system": {"os": "windows", "python_version": "3.13"}})

    async def _ws(self, websocket: WebSocket) -> None:
        await websocket.accept()
        client_id = websocket.query_params.get("clientId", "")
        self.ws_clients[client_id] = websocket
        try:
            while True:
                await websocket.receive_text()
        except Exception:
            pass
        finally:
            self.ws_clients.pop(client_id, None)

    async def _prompt(self, request: Request) -> JSONResponse:
        body = await request.json()
        client_id = str(body.get("client_id", ""))
        workflow = body.get("prompt", {})
        with self._lock:
            self._counter += 1
            prompt_id = f"mock-prompt-{self._counter}"
            self.submitted_prompts.append(
                {
                    "prompt_id": prompt_id,
                    "client_id": client_id,
                    "workflow": workflow,
                }
            )
            filename = f"out_{self._counter}.png"
            self.images[filename] = _TINY_PNG + str(self._counter).encode("ascii")
            self.history[prompt_id] = {
                "outputs": {
                    "8": {
                        "images": [
                            {"filename": filename, "subfolder": "", "type": "output"},
                        ]
                    }
                }
            }

        ws = self.ws_clients.get(client_id)
        if ws is None and client_id:
            # Avoid race where POST /prompt arrives before _ws resumes from accept().
            deadline = time.monotonic() + 2.0
            while ws is None and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
                ws = self.ws_clients.get(client_id)
        if ws is not None:
            if self.force_error:
                await ws.send_json(
                    {
                        "type": "execution_error",
                        "data": {
                            "prompt_id": prompt_id,
                            "exception_message": "Simulated ComfyUI OOM",
                        },
                    }
                )
            else:
                await ws.send_bytes(b"\x00\x00\x00\x01PREVIEW")
                await ws.send_json(
                    {
                        "type": "executing",
                        "data": {"prompt_id": prompt_id, "node": "6"},
                    }
                )
                await ws.send_json(
                    {
                        "type": "executing",
                        "data": {"prompt_id": prompt_id, "node": None},
                    }
                )
        return JSONResponse({"prompt_id": prompt_id})

    async def _history(self, request: Request) -> JSONResponse:
        prompt_id = request.path_params["prompt_id"]
        entry = self.history.get(prompt_id)
        if entry is None:
            return JSONResponse({})
        return JSONResponse({prompt_id: entry})

    async def _view(self, request: Request) -> Response:
        filename = request.query_params.get("filename", "")
        data = self.images.get(filename)
        if data is None:
            return Response(status_code=404)
        return Response(content=data, media_type="image/png")

    def start(self) -> None:
        config = uvicorn.Config(
            self.app,
            host="127.0.0.1",
            port=self.port,
            log_level="error",
            lifespan="off",
            timeout_graceful_shutdown=1,
        )
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()
        deadline = time.monotonic() + 5.0
        while not self._server.started:
            if time.monotonic() > deadline:
                raise RuntimeError("Mock ComfyUI server failed to start in time.")
            time.sleep(0.02)

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=5.0)


@pytest.fixture
def mock_comfy() -> Iterator[_MockComfyServer]:
    server = _MockComfyServer()
    server.start()
    try:
        yield server
    finally:
        server.stop()


def _make_settings(tmp_path: Path, comfyui_url: str | None = None) -> Settings:
    roots = tmp_path / "models"
    roots.mkdir(parents=True, exist_ok=True)
    return Settings(
        model_roots=[roots],
        output_dir=tmp_path / "outputs",
        temp_dir=tmp_path / "tmp",
        data_dir=tmp_path / "data",
        comfyui_url=comfyui_url,
    )


def test_comfy_bridge_has_no_heavy_inference_imports() -> None:
    source_path = Path(__file__).resolve().parents[1] / "app" / "preview" / "comfy_bridge.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    forbidden = {"torch", "safetensors", "diffusers", "PIL", "transformers"}
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
    assert found.isdisjoint(forbidden), f"Unexpected heavy imports in comfy_bridge.py: {found}"


def test_workflow_templates_cover_all_architectures_and_special_nodes() -> None:
    assert set(list_supported_templates()) == {"sd15", "sdxl", "flux1", "anima", "moss_image"}

    sd15 = build_workflow("sd15", "D:/Models/a.safetensors", prompt="cat")
    assert sd15["1"]["inputs"]["ckpt_name"] == "a.safetensors"
    assert sd15["4"]["inputs"]["width"] == 512

    sdxl = build_workflow("sdxl", "D:/Models/b.safetensors", prompt="cat")
    assert sdxl["4"]["inputs"]["width"] == 1024

    flux = build_workflow("flux1", "D:/Models/f.safetensors", prompt="cat")
    assert flux["5"]["class_type"] == "FluxGuidance"
    assert flux["6"]["inputs"]["cfg"] == 1.0

    anima = build_workflow("anima_29b", "D:/Models/an.safetensors", prompt="cat")
    assert anima["5"]["class_type"] == "ModelSamplingAuraFlow"
    assert anima["5"]["inputs"]["shift"] == 3.0

    moss = build_workflow("moss_image_5b", "D:/Models/mo.safetensors", prompt="cat")
    assert moss["5"]["class_type"] == "SkipLayerGuidanceDiT"
    assert moss["5"]["inputs"]["skip_layer"] == 22
    assert moss["5"]["inputs"]["single_layers"] == "22"


def test_preview_status_disabled_and_unreachable(tmp_path: Path) -> None:
    disabled_settings = _make_settings(tmp_path / "disabled", comfyui_url=None)
    with TestClient(create_app(disabled_settings)) as client:
        resp = client.get("/api/preview/status")
        assert resp.status_code == 200
        body = resp.json()
        assert body["enabled"] is False
        assert body["reachable"] is False

        compare_resp = client.post(
            "/api/preview/compare",
            json={"architecture_id": "sdxl", "prompt": "test", "model_a_path": "a.safetensors"},
        )
        assert compare_resp.status_code == 503

    unused_port = _find_free_port()
    offline_settings = _make_settings(
        tmp_path / "offline",
        comfyui_url=f"http://127.0.0.1:{unused_port}",
    )
    bridge = ComfyBridge(offline_settings, status_timeout=0.5)
    with TestClient(create_app(offline_settings)) as client:
        client.app.state.comfy_bridge = bridge
        resp = client.get("/api/preview/status")
        assert resp.status_code == 200
        body = resp.json()
        assert body["enabled"] is True
        assert body["reachable"] is False


def test_preview_status_reachable_and_409_during_active_cuda_merge(
    tmp_path: Path,
    mock_comfy: _MockComfyServer,
) -> None:
    settings = _make_settings(tmp_path, comfyui_url=mock_comfy.url)
    with TestClient(create_app(settings)) as client:
        status_resp = client.get("/api/preview/status")
        assert status_resp.status_code == 200
        assert status_resp.json()["enabled"] is True
        assert status_resp.json()["reachable"] is True

        # Simulate active CUDA job slot held by JobManager and verify HTTP 409 guard.
        manager = client.app.state.job_manager
        manager._active_cuda_job_id = "cuda-job-guard-test"
        try:
            blocked = client.post(
                "/api/preview/compare",
                json={
                    "architecture_id": "sdxl",
                    "prompt": "portrait",
                    "model_a_path": "a.safetensors",
                    "model_b_path": "b.safetensors",
                    "merged_path": "m.safetensors",
                },
            )
            assert blocked.status_code == 409
            assert "CUDA" in blocked.json()["detail"]
        finally:
            manager._active_cuda_job_id = None


def test_sequential_compare_caches_images_and_serves_safely(
    tmp_path: Path,
    mock_comfy: _MockComfyServer,
) -> None:
    settings = _make_settings(tmp_path, comfyui_url=mock_comfy.url)
    with TestClient(create_app(settings)) as client:
        resp = client.post(
            "/api/preview/compare",
            json={
                "architecture_id": "anima_29b",
                "prompt": "neon botanical greenhouse",
                "negative_prompt": "watermark",
                "model_a_path": "D:/Models/alpha.safetensors",
                "model_b_path": "D:/Models/beta.safetensors",
                "merged_path": "D:/Outputs/merged.safetensors",
                "seed": 123,
                "steps": 12,
                "cfg": 5.5,
            },
        )
        assert resp.status_code == 200
        payload = resp.json()
        preview_id = payload["preview_id"]
        items = payload["items"]

        # Exact sequential order: A -> B -> Merged
        assert [item["slot"] for item in items] == ["a", "b", "merged"]
        ckpt_order = [
            entry["workflow"]["1"]["inputs"]["ckpt_name"]
            for entry in mock_comfy.submitted_prompts
        ]
        assert ckpt_order == ["alpha.safetensors", "beta.safetensors", "merged.safetensors"]
        for entry in mock_comfy.submitted_prompts:
            assert entry["workflow"]["5"]["class_type"] == "ModelSamplingAuraFlow"
            assert entry["workflow"]["5"]["inputs"]["shift"] == 3.0

        # Manifest + PNGs cached inside settings.data_dir / "previews" / preview_id
        cache_dir = settings.data_dir / "previews" / preview_id
        assert (cache_dir / "manifest.json").is_file()
        manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["preview_id"] == preview_id
        assert len(manifest["items"]) == 3

        for idx, item in enumerate(items, start=1):
            img_resp = client.get(item["url"])
            assert img_resp.status_code == 200
            assert img_resp.content == _TINY_PNG + str(idx).encode("ascii")

        # Missing & path-traversal attempts must return 404.
        assert client.get(f"/api/preview/image/{preview_id}/missing.png").status_code == 404
        assert client.get("/api/preview/image/bad..id/a.png").status_code == 404
        assert client.get(f"/api/preview/image/{preview_id}/../manifest.json").status_code == 404


def test_comfy_execution_error_returns_502_without_tmp_leaks(
    tmp_path: Path,
    mock_comfy: _MockComfyServer,
) -> None:
    mock_comfy.force_error = True
    settings = _make_settings(tmp_path, comfyui_url=mock_comfy.url)
    with TestClient(create_app(settings)) as client:
        resp = client.post(
            "/api/preview/compare",
            json={
                "architecture_id": "sdxl",
                "prompt": "trigger error",
                "model_a_path": "a.safetensors",
            },
        )
        assert resp.status_code == 502
        assert "Simulated ComfyUI OOM" in resp.json()["detail"]

    tmp_files = list(settings.data_dir.rglob("*.tmp"))
    assert tmp_files == []


def test_settings_parses_single_root_json_array_from_start_dev_ps1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    single_root = tmp_path / "SingleModelRoot"
    single_root.mkdir(parents=True, exist_ok=True)
    forward_root = str(single_root.resolve()).replace("\\", "/")

    # Run the exact PowerShell serialization logic used by scripts/start-dev.ps1.
    ps_cmd = (
        f"$normalized = @('{forward_root}'); "
        "if ((Get-Command ConvertTo-Json).Parameters.ContainsKey('AsArray')) { "
        "ConvertTo-Json -InputObject @($normalized) -AsArray -Compress "
        "} else { "
        "ConvertTo-Json -InputObject @($normalized) -Compress }"
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_cmd],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    serialized = proc.stdout.strip()
    assert serialized.startswith('["') and serialized.endswith('"]')

    monkeypatch.setenv("MERGESTUDIO_MODEL_ROOTS", serialized)
    monkeypatch.setenv("MERGESTUDIO_OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("MERGESTUDIO_TEMP_DIR", str(tmp_path / "tmp"))
    monkeypatch.setenv("MERGESTUDIO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("MERGESTUDIO_COMFYUI_URL", raising=False)

    loaded = Settings(_env_file=None)
    assert loaded.model_roots == [single_root.resolve()]
    assert os.environ["MERGESTUDIO_MODEL_ROOTS"] == serialized
