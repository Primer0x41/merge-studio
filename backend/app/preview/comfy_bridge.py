"""Decoupled ComfyUI HTTP/WebSocket client using strictly `httpx` and `websockets`."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse, urlunparse

import httpx
from pydantic import BaseModel, Field
from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import WebSocketException

from app.config import Settings

PreviewSlot = Literal["a", "b", "merged"]
LoaderMode = Literal["auto", "checkpoint", "diffusion"]
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

_DIT_FAMILIES: frozenset[str] = frozenset({"flux1", "anima", "moss_image"})

_DEFAULT_CLIP_TYPE: dict[str, str] = {
    "flux1": "flux",
    "anima": "qwen_image",
    "moss_image": "qwen_image",
}


class ComfyBridgeError(RuntimeError):
    """Raised when ComfyUI preview submission, streaming, or retrieval fails."""


class PreviewStatus(BaseModel):
    """Live availability status for the optional ComfyUI preview backend."""

    enabled: bool
    reachable: bool
    url: str | None = None
    message: str | None = None


class PreviewSlotResult(BaseModel):
    """Metadata for a single rendered preview image within a comparison run."""

    slot: PreviewSlot
    label: str
    model_path: str
    filename: str
    url: str


class PreviewCompareResult(BaseModel):
    """Complete A / B / Merged comparison output persisted in `data_dir/previews`."""

    preview_id: str
    architecture_id: str
    prompt: str
    negative_prompt: str
    seed: int
    steps: int
    cfg: float
    width: int
    height: int
    items: list[PreviewSlotResult] = Field(default_factory=list)
    created_at: str


def _normalize_base_url(raw_url: str | None) -> str | None:
    if raw_url is None:
        return None
    stripped = raw_url.strip().rstrip("/")
    return stripped or None


def _to_ws_url(http_base: str, client_id: str) -> str:
    parsed = urlparse(http_base)
    scheme = "wss" if parsed.scheme == "https" else "ws"
    path = f"{parsed.path.rstrip('/')}/ws"
    return urlunparse((scheme, parsed.netloc, path, "", f"clientId={client_id}", ""))


def _resolve_template_family(architecture_id: str) -> str:
    arch = architecture_id.strip().lower()
    if arch == "sd15":
        return "sd15"
    if arch == "sdxl":
        return "sdxl"
    if arch.startswith("flux"):
        return "flux1"
    if arch.startswith("anima"):
        return "anima"
    if arch.startswith("moss_image") or arch == "moss":
        return "moss_image"
    return "sdxl"


def list_supported_templates() -> tuple[str, ...]:
    """Return the canonical architecture preview workflow template families."""
    return ("sd15", "sdxl", "flux1", "anima", "moss_image")


def build_workflow(
    architecture_id: str,
    model_path: str,
    *,
    prompt: str,
    negative_prompt: str = "",
    seed: int = 42,
    steps: int = 20,
    cfg: float = 7.0,
    width: int | None = None,
    height: int | None = None,
    filename_prefix: str = "mergestudio_preview",
    loader_mode: LoaderMode = "auto",
    clip_name: str | None = None,
    clip_type: str | None = None,
    vae_name: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Build a ComfyUI API-format prompt graph for bundled checkpoints or standalone DiTs."""
    family = _resolve_template_family(architecture_id)
    ckpt_name = Path(model_path).name

    default_dim = 512 if family == "sd15" else 1024
    w = int(width) if width is not None else default_dim
    h = int(height) if height is not None else default_dim

    clean_clip = clip_name.strip() if clip_name else ""
    clean_vae = vae_name.strip() if vae_name else ""
    use_diffusion_loader = (
        loader_mode == "diffusion"
        or (loader_mode == "auto" and family in _DIT_FAMILIES and bool(clean_clip and clean_vae))
    )

    if use_diffusion_loader:
        if not clean_clip or not clean_vae:
            raise ComfyBridgeError(
                f"Standalone DiT preview for '{architecture_id}' requires both CLIP and VAE "
                "filenames configured in the Preview Grid modal."
            )
        resolved_clip_type = (clip_type or "").strip() or _DEFAULT_CLIP_TYPE.get(family, "sd3")
        base_graph: dict[str, dict[str, Any]] = {
            "1": {
                "class_type": "UNETLoader",
                "inputs": {"unet_name": ckpt_name, "weight_dtype": "default"},
            },
            "10": {
                "class_type": "CLIPLoader",
                "inputs": {"clip_name": clean_clip, "type": resolved_clip_type},
            },
            "11": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": clean_vae},
            },
            "2": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": prompt, "clip": ["10", 0]},
            },
            "3": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": negative_prompt, "clip": ["10", 0]},
            },
        }
        vae_ref: list[Any] = ["11", 0]
    else:
        base_graph = {
            "1": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": ckpt_name},
            },
            "2": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": prompt, "clip": ["1", 1]},
            },
            "3": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": negative_prompt, "clip": ["1", 1]},
            },
        }
        vae_ref = ["1", 2]

    if family == "flux1":
        base_graph["4"] = {
            "class_type": "EmptySD3LatentImage",
            "inputs": {"width": w, "height": h, "batch_size": 1},
        }
        base_graph["5"] = {
            "class_type": "FluxGuidance",
            "inputs": {"conditioning": ["2", 0], "guidance": 3.5},
        }
        base_graph["6"] = {
            "class_type": "KSampler",
            "inputs": {
                "seed": int(seed),
                "steps": int(steps),
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
                "model": ["1", 0],
                "positive": ["5", 0],
                "negative": ["3", 0],
                "latent_image": ["4", 0],
            },
        }
    elif family == "anima":
        base_graph["4"] = {
            "class_type": "EmptySD3LatentImage",
            "inputs": {"width": w, "height": h, "batch_size": 1},
        }
        base_graph["5"] = {
            "class_type": "ModelSamplingAuraFlow",
            "inputs": {"model": ["1", 0], "shift": 3.0},
        }
        base_graph["6"] = {
            "class_type": "KSampler",
            "inputs": {
                "seed": int(seed),
                "steps": int(steps),
                "cfg": float(cfg),
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
                "model": ["5", 0],
                "positive": ["2", 0],
                "negative": ["3", 0],
                "latent_image": ["4", 0],
            },
        }
    elif family == "moss_image":
        base_graph["4"] = {
            "class_type": "EmptySD3LatentImage",
            "inputs": {"width": w, "height": h, "batch_size": 1},
        }
        base_graph["5"] = {
            "class_type": "SkipLayerGuidanceDiT",
            "inputs": {
                "model": ["1", 0],
                "double_layers": "",
                "single_layers": "22",
                "skip_layer": 22,
                "scale": 3.0,
                "start_percent": 0.01,
                "end_percent": 0.15,
                "rescaling_scale": 0.0,
            },
        }
        base_graph["6"] = {
            "class_type": "KSampler",
            "inputs": {
                "seed": int(seed),
                "steps": int(steps),
                "cfg": float(cfg),
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
                "model": ["5", 0],
                "positive": ["2", 0],
                "negative": ["3", 0],
                "latent_image": ["4", 0],
            },
        }
    else:
        sampler = "euler" if family == "sd15" else "dpmpp_2m"
        scheduler = "normal" if family == "sd15" else "karras"
        base_graph["4"] = {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": w, "height": h, "batch_size": 1},
        }
        base_graph["6"] = {
            "class_type": "KSampler",
            "inputs": {
                "seed": int(seed),
                "steps": int(steps),
                "cfg": float(cfg),
                "sampler_name": sampler,
                "scheduler": scheduler,
                "denoise": 1.0,
                "model": ["1", 0],
                "positive": ["2", 0],
                "negative": ["3", 0],
                "latent_image": ["4", 0],
            },
        }

    base_graph["7"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["6", 0], "vae": vae_ref},
    }
    base_graph["8"] = {
        "class_type": "SaveImage",
        "inputs": {"filename_prefix": filename_prefix, "images": ["7", 0]},
    }
    return base_graph


def _extract_first_image(history_entry: dict[str, Any]) -> dict[str, str]:
    outputs = history_entry.get("outputs")
    if not isinstance(outputs, dict):
        raise ComfyBridgeError("ComfyUI history response is missing 'outputs'.")
    for node_output in outputs.values():
        if not isinstance(node_output, dict):
            continue
        images = node_output.get("images")
        if not isinstance(images, list):
            continue
        for item in images:
            if isinstance(item, dict) and isinstance(item.get("filename"), str):
                return {
                    "filename": str(item["filename"]),
                    "subfolder": str(item.get("subfolder", "")),
                    "type": str(item.get("type", "output")),
                }
    raise ComfyBridgeError("ComfyUI completed execution but produced no output images.")


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp_path.write_bytes(data)
        os.replace(tmp_path, target)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


class ComfyBridge:
    """Async ComfyUI preview client managing sequential A/B/Merged renders and disk cache."""

    def __init__(
        self,
        settings: Settings,
        *,
        status_timeout: float = 3.0,
        render_timeout: float = 180.0,
    ) -> None:
        self.settings = settings
        self.status_timeout = status_timeout
        self.render_timeout = render_timeout

    @property
    def base_url(self) -> str | None:
        return _normalize_base_url(self.settings.comfyui_url)

    @property
    def previews_root(self) -> Path:
        return self.settings.data_dir / "previews"

    async def status(self) -> PreviewStatus:
        url = self.base_url
        if not url:
            return PreviewStatus(
                enabled=False,
                reachable=False,
                url=None,
                message="ComfyUI URL is not configured (set MERGESTUDIO_COMFYUI_URL).",
            )
        try:
            async with httpx.AsyncClient(timeout=self.status_timeout, trust_env=False) as client:
                response = await client.get(f"{url}/system_stats")
        except httpx.HTTPError as exc:
            return PreviewStatus(
                enabled=True,
                reachable=False,
                url=url,
                message=f"ComfyUI unreachable at {url}: {exc}",
            )

        if response.status_code == 200:
            return PreviewStatus(
                enabled=True,
                reachable=True,
                url=url,
                message="Connected to ComfyUI.",
            )
        return PreviewStatus(
            enabled=True,
            reachable=False,
            url=url,
            message=f"ComfyUI returned HTTP {response.status_code} at {url}.",
        )

    async def _render_single(
        self,
        client: httpx.AsyncClient,
        http_base: str,
        workflow: dict[str, dict[str, Any]],
        slot_label: str,
    ) -> bytes:
        client_id = uuid.uuid4().hex
        ws_url = _to_ws_url(http_base, client_id)

        try:
            async with ws_connect(ws_url, proxy=None, open_timeout=10) as ws:
                try:
                    submit_resp = await client.post(
                        f"{http_base}/prompt",
                        json={"prompt": workflow, "client_id": client_id},
                    )
                except httpx.HTTPError as exc:
                    raise ComfyBridgeError(
                        f"Failed to submit {slot_label} workflow to ComfyUI: {exc}"
                    ) from exc

                if submit_resp.status_code != 200:
                    raise ComfyBridgeError(
                        f"ComfyUI rejected {slot_label} workflow "
                        f"(HTTP {submit_resp.status_code}): {submit_resp.text}"
                    )

                prompt_payload = submit_resp.json()
                prompt_id = prompt_payload.get("prompt_id")
                if not isinstance(prompt_id, str) or not prompt_id:
                    raise ComfyBridgeError(
                        f"ComfyUI response for {slot_label} did not include a prompt_id."
                    )

                while True:
                    raw_msg = await asyncio.wait_for(ws.recv(), timeout=self.render_timeout)
                    if isinstance(raw_msg, bytes):
                        continue
                    try:
                        message = json.loads(raw_msg)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(message, dict):
                        continue
                    msg_type = message.get("type")
                    data = message.get("data")
                    if not isinstance(data, dict):
                        continue
                    msg_prompt_id = data.get("prompt_id")
                    if msg_prompt_id is not None and msg_prompt_id != prompt_id:
                        continue
                    if msg_type == "execution_error":
                        detail = data.get("exception_message") or str(data)
                        raise ComfyBridgeError(f"ComfyUI error rendering {slot_label}: {detail}")
                    if msg_type == "executing" and msg_prompt_id == prompt_id:
                        if data.get("node") is None:
                            break
                    elif msg_type == "execution_success" and msg_prompt_id == prompt_id:
                        break
        except (TimeoutError, WebSocketException, OSError) as exc:
            raise ComfyBridgeError(
                f"ComfyUI WebSocket error while rendering {slot_label}: {exc}"
            ) from exc

        try:
            history_resp = await client.get(f"{http_base}/history/{prompt_id}")
        except httpx.HTTPError as exc:
            raise ComfyBridgeError(
                f"Failed to fetch ComfyUI history for {slot_label}: {exc}"
            ) from exc
        if history_resp.status_code != 200:
            raise ComfyBridgeError(
                f"ComfyUI history returned HTTP {history_resp.status_code} for {slot_label}."
            )

        history_json = history_resp.json()
        entry = history_json.get(prompt_id) if isinstance(history_json, dict) else None
        if not isinstance(entry, dict):
            raise ComfyBridgeError(f"ComfyUI history missing entry for prompt {prompt_id}.")

        image_ref = _extract_first_image(entry)

        try:
            view_resp = await client.get(f"{http_base}/view", params=image_ref)
        except httpx.HTTPError as exc:
            raise ComfyBridgeError(
                f"Failed to download ComfyUI image for {slot_label}: {exc}"
            ) from exc
        if view_resp.status_code != 200:
            raise ComfyBridgeError(
                f"ComfyUI /view returned HTTP {view_resp.status_code} for {slot_label}."
            )
        return view_resp.content

    async def compare(
        self,
        *,
        architecture_id: str,
        prompt: str,
        model_a_path: str | None = None,
        model_b_path: str | None = None,
        merged_path: str | None = None,
        negative_prompt: str = "",
        seed: int = 42,
        steps: int = 20,
        cfg: float = 7.0,
        width: int | None = None,
        height: int | None = None,
        loader_mode: LoaderMode = "auto",
        clip_name: str | None = None,
        clip_type: str | None = None,
        vae_name: str | None = None,
    ) -> PreviewCompareResult:
        http_base = self.base_url
        if not http_base:
            raise ComfyBridgeError("ComfyUI URL is not configured (set MERGESTUDIO_COMFYUI_URL).")

        targets: list[tuple[PreviewSlot, str, str]] = []
        if model_a_path and model_a_path.strip():
            targets.append(("a", "Model A", model_a_path.strip()))
        if model_b_path and model_b_path.strip():
            targets.append(("b", "Model B", model_b_path.strip()))
        if merged_path and merged_path.strip():
            targets.append(("merged", "Merged", merged_path.strip()))
        if not targets:
            raise ComfyBridgeError("At least one model path (A, B, or Merged) is required.")

        family = _resolve_template_family(architecture_id)
        default_dim = 512 if family == "sd15" else 1024
        resolved_w = int(width) if width is not None else default_dim
        resolved_h = int(height) if height is not None else default_dim

        preview_id = uuid.uuid4().hex[:12]
        preview_dir = self.previews_root / preview_id
        preview_dir.mkdir(parents=True, exist_ok=True)

        items: list[PreviewSlotResult] = []
        async with httpx.AsyncClient(timeout=self.render_timeout, trust_env=False) as client:
            for slot, label, model_path in targets:
                workflow = build_workflow(
                    architecture_id,
                    model_path,
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    seed=seed,
                    steps=steps,
                    cfg=cfg,
                    width=resolved_w,
                    height=resolved_h,
                    filename_prefix=f"mergestudio_{preview_id}_{slot}",
                    loader_mode=loader_mode,
                    clip_name=clip_name,
                    clip_type=clip_type,
                    vae_name=vae_name,
                )
                image_bytes = await self._render_single(client, http_base, workflow, label)
                filename = f"{slot}.png"
                _atomic_write_bytes(preview_dir / filename, image_bytes)
                items.append(
                    PreviewSlotResult(
                        slot=slot,
                        label=label,
                        model_path=model_path,
                        filename=filename,
                        url=f"/api/preview/image/{preview_id}/{filename}",
                    )
                )

        result = PreviewCompareResult(
            preview_id=preview_id,
            architecture_id=architecture_id,
            prompt=prompt,
            negative_prompt=negative_prompt,
            seed=seed,
            steps=steps,
            cfg=cfg,
            width=resolved_w,
            height=resolved_h,
            items=items,
            created_at=datetime.now(UTC).isoformat(),
        )
        _atomic_write_bytes(
            preview_dir / "manifest.json",
            result.model_dump_json(indent=2).encode("utf-8"),
        )
        return result

    def resolve_cached_image(self, preview_id: str, filename: str) -> Path | None:
        """Resolve a cached preview image safely within `data_dir/previews`."""
        if not _SAFE_ID_RE.match(preview_id):
            return None
        if (
            not filename
            or "/" in filename
            or "\\" in filename
            or ".." in filename
            or Path(filename).suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}
        ):
            return None
        root = self.previews_root.resolve()
        candidate = (root / preview_id / filename).resolve()
        if root not in candidate.parents or not candidate.is_file():
            return None
        return candidate
