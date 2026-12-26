"""Phase 4 Exit Gate suite: Tier-2 spectral/alignment ops, async job queue, and FastAPI API."""

from __future__ import annotations

import importlib.metadata
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from safetensors import safe_open

from app.config import Settings
from app.engine.methods import (
    METHOD_REGISTRY,
    get_method_callable,
    get_method_spec,
    list_methods,
)
from app.engine.methods.tier2_spectral import (
    LazyAttentionAlignmentCache,
    align_attention_group,
    balance_attention_tensor,
    crossover_tensor,
    extract_lora_checkpoint,
    extract_lora_factors,
    extract_lora_tensor,
)
from app.engine.runner import run_merge
from app.jobs.manager import JobManager
from app.main import create_app
from app.registry.detector import read_safetensors_header
from app.schemas.jobs import JobStatus
from app.schemas.recipe import MergeNode, ModelNode, RecipeDocument
from tests.fixtures.synth_factory import (
    ControlledSuite,
    create_arch_fixture,
    create_controlled_suite,
)


def _make_settings(tmp_path: Path, model_roots: list[Path]) -> Settings:
    return Settings(
        model_roots=model_roots,
        output_dir=tmp_path / "outputs",
        temp_dir=tmp_path / "tmp",
        data_dir=tmp_path / "data",
    )


def _simple_sdxl_recipe(
    path_a: Path,
    path_b: Path,
    *,
    method: str = "weighted_sum",
    alpha: float = 0.5,
    params: dict[str, float | int | str | bool] | None = None,
    filename: str = "merged.safetensors",
    device: str = "cpu",
    override_protected_keys: bool = False,
) -> RecipeDocument:
    return RecipeDocument(
        architecture_id="sdxl",
        nodes=[
            ModelNode(id="a", path=str(path_a)),
            ModelNode(id="b", path=str(path_b)),
            MergeNode(
                id="m",
                method=method,
                inputs=["a", "b"],
                params=params or {},
                schedule={"default_alpha": alpha},
            ),
        ],
        output_node_id="m",
        safety={"override_protected_keys": override_protected_keys},
        compute={"device": device},
        output={"filename": filename, "dtype": "fp32", "embed_recipe_metadata": True},
    )


def _load_tensor(path: Path, key: str) -> torch.Tensor:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return f.get_tensor(key).to(torch.float32)


@pytest.fixture
def suite(tmp_path: Path) -> ControlledSuite:
    return create_controlled_suite(tmp_path / "models")


# ---------------------------------------------------------------------------
# 1. Tier-2 method registry
# ---------------------------------------------------------------------------


def test_tier2_methods_registered_with_categories() -> None:
    expected_tier2 = {"extract_lora", "crossover", "balance_attention"}
    ids = {spec.id for spec in list_methods()}
    assert expected_tier2.issubset(ids)
    assert len(METHOD_REGISTRY) == 17

    assert get_method_spec("extract_lora").category == "Adapter"
    assert get_method_spec("crossover").category == "Spectral / Frequency"
    assert get_method_spec("balance_attention").category == "Spectral / Frequency"

    for method_id in expected_tier2:
        assert callable(get_method_callable(method_id))


# ---------------------------------------------------------------------------
# 2. extract_lora exact rank-4 recovery
# ---------------------------------------------------------------------------


def test_extract_lora_recovers_exact_rank4_delta(suite: ControlledSuite, tmp_path: Path) -> None:
    k_rank4 = "model.diffusion_model.input_blocks.3.0.weight"
    base_t = _load_tensor(suite.model_base, k_rank4)
    tuned_t = _load_tensor(suite.model_rank4, k_rank4)
    delta = tuned_t - base_t

    lora_down, lora_up, lora_alpha = extract_lora_factors(delta, rank=4)
    assert lora_down.shape == (4, 16)
    assert lora_up.shape == (16, 4)
    assert lora_alpha == 4.0

    recon = (lora_up @ lora_down) * (lora_alpha / 4.0)
    rank4_err = float((recon - delta).abs().max().item())
    assert rank4_err < 1e-5

    # Verify rank-2 truncation strictly loses accuracy compared with rank-4.
    d2, u2, a2 = extract_lora_factors(delta, rank=2)
    recon2 = (u2 @ d2) * (a2 / 2.0)
    rank2_err = float((recon2 - delta).abs().max().item())
    assert rank2_err > 1e-2

    # Tensor helper boundary & full recovery.
    same_base = extract_lora_tensor(base_t, tuned_t, alpha=0.0, rank=4)
    assert torch.allclose(same_base, base_t, atol=1e-6)
    recovered = extract_lora_tensor(base_t, tuned_t, alpha=1.0, rank=4)
    assert torch.allclose(recovered, tuned_t, atol=1e-5)

    # Streaming checkpoint extractor round-trip.
    out_lora = tmp_path / "outputs" / "extracted_rank4.safetensors"
    summary = extract_lora_checkpoint(suite.model_base, suite.model_rank4, out_lora, rank=4)
    assert summary["keys_extracted"] == 1
    assert out_lora.exists()
    with safe_open(str(out_lora), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        down_k = next(k for k in keys if k.endswith(".lora_down.weight"))
        up_k = next(k for k in keys if k.endswith(".lora_up.weight"))
        alpha_k = next(k for k in keys if k.endswith(".alpha"))
        sd = f.get_tensor(down_k).to(torch.float32)
        su = f.get_tensor(up_k).to(torch.float32)
        sa = float(f.get_tensor(alpha_k).item())
    assert torch.allclose((su @ sd) * (sa / float(sd.shape[0])), delta, atol=1e-5)


def test_extract_lora_runs_via_real_runner(suite: ControlledSuite, tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, [suite.model_base.parent])
    recipe = _simple_sdxl_recipe(
        suite.model_base,
        suite.model_rank4,
        method="extract_lora",
        alpha=1.0,
        params={"rank": 4},
        filename="extract_lora_out.safetensors",
    )
    result = run_merge(recipe, settings=settings)
    k_rank4 = "model.diffusion_model.input_blocks.3.0.weight"
    merged_t = _load_tensor(result.output_path, k_rank4)
    tuned_t = _load_tensor(suite.model_rank4, k_rank4)
    assert torch.allclose(merged_t, tuned_t, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. crossover strict boundary and spectral-band assertions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["dct", "fft"])
def test_crossover_strict_boundaries_and_band_split(mode: str) -> None:
    gen = torch.Generator().manual_seed(123)
    a = torch.randn((16, 16), generator=gen, dtype=torch.float32)
    b = torch.randn((16, 16), generator=gen, dtype=torch.float32)

    # Strict alpha=0 -> exact A regardless of cutoff.
    out_a0 = crossover_tensor(a, b, alpha=0.0, cutoff=0.3, mode=mode)
    assert torch.allclose(out_a0, a, atol=1e-6)

    # Strict cutoff=0.0 -> exact B (0% low-pass).
    out_c0 = crossover_tensor(a, b, alpha=1.0, cutoff=0.0, mode=mode)
    assert torch.allclose(out_c0, b, atol=1e-6)

    # Strict cutoff=1.0 -> exact A (100% low-pass).
    out_c1 = crossover_tensor(a, b, alpha=1.0, cutoff=1.0, mode=mode)
    assert torch.allclose(out_c1, a, atol=1e-6)

    # Identity.
    out_id = crossover_tensor(a, a, alpha=0.6, cutoff=0.4, mode=mode)
    assert torch.allclose(out_id, a, atol=1e-5)

    # Spectral separation proof: A = constant DC (+3.0), B = high-frequency checkerboard (+1/-1).
    ys = torch.arange(16, dtype=torch.float32).view(16, 1)
    xs = torch.arange(16, dtype=torch.float32).view(1, 16)
    checker = ((ys + xs) % 2) * 2.0 - 1.0
    dc_a = torch.full((16, 16), 3.0, dtype=torch.float32)
    hf_b = checker * 2.0

    hybrid = crossover_tensor(dc_a, hf_b, alpha=1.0, cutoff=0.25, mode=mode)
    # Output preserves A's DC mean and retains B's high-frequency checkerboard energy.
    assert abs(float(hybrid.mean().item()) - 3.0) < 1e-4
    hf_corr = float((hybrid - hybrid.mean()).mul(checker).mean().item())
    assert hf_corr > 1.8

    # Validation guards.
    with pytest.raises(ValueError, match="mode"):
        crossover_tensor(a, b, alpha=1.0, cutoff=0.5, mode="invalid")
    with pytest.raises(ValueError, match="cutoff"):
        crossover_tensor(a, b, alpha=1.0, cutoff=1.2, mode=mode)
    with pytest.raises(ValueError, match="tilt"):
        crossover_tensor(a, b, alpha=1.0, cutoff=0.5, mode=mode, tilt=-0.1)


def test_crossover_runs_via_real_runner(suite: ControlledSuite, tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, [suite.model_base.parent])
    recipe = _simple_sdxl_recipe(
        suite.model_a,
        suite.model_b,
        method="crossover",
        alpha=1.0,
        params={"cutoff": 0.5, "mode": "dct", "tilt": 0.1},
        filename="crossover_out.safetensors",
    )
    result = run_merge(recipe, settings=settings)
    assert result.output_path.exists()
    assert result.keys_written > 0


# ---------------------------------------------------------------------------
# 4. balance_attention head-permutation recovery
# ---------------------------------------------------------------------------


def test_balance_attention_recovers_permuted_heads(suite: ControlledSuite) -> None:
    q_key = "model.diffusion_model.middle_block.0.attn.to_q.weight"
    k_key = "model.diffusion_model.middle_block.0.attn.to_k.weight"
    v_key = "model.diffusion_model.middle_block.0.attn.to_v.weight"
    o_key = "model.diffusion_model.middle_block.0.attn.to_out.0.weight"
    group_keys = (q_key, k_key, v_key, o_key)

    ref_group = {k: _load_tensor(suite.model_base, k) for k in group_keys}
    cand_group = {k: _load_tensor(suite.model_permuted_attn, k) for k in group_keys}

    # Confirm the fixture really is permuted before alignment.
    assert not torch.allclose(ref_group[q_key], cand_group[q_key], atol=1e-3)

    aligned, recovered_perm = align_attention_group(
        ref_group,
        cand_group,
        num_heads=suite.num_heads,
    )
    # Composing original perm with recovered inverse perm must yield identity (0, 1, 2, 3).
    composed = tuple(suite.permutation[i] for i in recovered_perm)
    assert composed == tuple(range(suite.num_heads))
    for k in group_keys:
        assert torch.allclose(aligned[k], ref_group[k], atol=1e-5)

    # Direct tensor API for both Q/K/V row projections and O column projections.
    q_rec = balance_attention_tensor(
        ref_group[q_key], cand_group[q_key], alpha=1.0, num_heads=suite.num_heads
    )
    assert torch.allclose(q_rec, ref_group[q_key], atol=1e-5)
    o_rec = balance_attention_tensor(
        ref_group[o_key],
        cand_group[o_key],
        alpha=1.0,
        num_heads=suite.num_heads,
        is_output_proj=True,
    )
    assert torch.allclose(o_rec, ref_group[o_key], atol=1e-5)

    # Streaming lazy alignment cache recovers the shared Q/K/V/O permutation without full loads.
    cache = LazyAttentionAlignmentCache(
        suite.model_base,
        suite.model_permuted_attn,
        num_heads=suite.num_heads,
    )
    try:
        cached_perm = cache.get_group_permutation(
            "model.diffusion_model.middle_block.0.attn",
            "diffusers_to",
        )
        assert cached_perm == recovered_perm
    finally:
        cache.close()


def test_balance_attention_runs_via_real_runner(suite: ControlledSuite, tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, [suite.model_base.parent])
    recipe = _simple_sdxl_recipe(
        suite.model_base,
        suite.model_permuted_attn,
        method="balance_attention",
        alpha=1.0,
        params={"num_heads": suite.num_heads},
        filename="balance_attn_out.safetensors",
    )
    result = run_merge(recipe, settings=settings)
    for k in (
        "model.diffusion_model.middle_block.0.attn.to_q.weight",
        "model.diffusion_model.middle_block.0.attn.to_k.weight",
        "model.diffusion_model.middle_block.0.attn.to_v.weight",
        "model.diffusion_model.middle_block.0.attn.to_out.0.weight",
    ):
        assert torch.allclose(
            _load_tensor(result.output_path, k),
            _load_tensor(suite.model_base, k),
            atol=1e-5,
        )


# ---------------------------------------------------------------------------
# 5. FastAPI REST endpoints
# ---------------------------------------------------------------------------


def test_api_health_architectures_methods_models_and_analysis(
    suite: ControlledSuite,
    tmp_path: Path,
) -> None:
    models_root = suite.model_base.parent
    # Also place a non-SDXL checkpoint to test cross-family blocking.
    flux_path = create_arch_fixture(models_root, "flux1", filename="flux1_check.safetensors")
    settings = _make_settings(tmp_path, [models_root])
    app = create_app(settings)

    with TestClient(app) as client:
        # /api/health
        health = client.get("/api/health")
        assert health.status_code == 200
        h_body = health.json()
        assert h_body["status"] == "ok"
        assert h_body["sd_mecha_version"] == importlib.metadata.version("sd-mecha")
        assert isinstance(h_body["cuda_available"], bool)
        assert h_body["output_dir"] == str(settings.output_dir)
        assert h_body["temp_dir"] == str(settings.temp_dir)
        assert h_body["data_dir"] == str(settings.data_dir)
        assert h_body["default_device"] == settings.default_device
        assert h_body["default_threads"] == settings.default_threads

        # /api/architectures
        archs = client.get("/api/architectures")
        assert archs.status_code == 200
        arch_list = archs.json()
        assert len(arch_list) == 8
        for arch in arch_list:
            assert len(arch["blocks"]) > 0
            for rule in arch["protected_keys"]:
                assert bool(rule["label"])

        # /api/methods
        methods = client.get("/api/methods")
        assert methods.status_code == 200
        method_ids = {m["id"] for m in methods.json()}
        assert len(method_ids) == 17
        assert {"extract_lora", "crossover", "balance_attention"}.issubset(method_ids)

        # /api/models/scan & /api/models
        scan = client.post("/api/models/scan")
        assert scan.status_code == 200
        scan_body = scan.json()
        assert scan_body["stats"]["total_models"] >= 7
        cached = client.get("/api/models")
        assert cached.status_code == 200
        assert len(cached.json()) == scan_body["stats"]["total_models"]

        # /api/recipes/validate (valid + blocked cross-arch)
        ok_recipe = _simple_sdxl_recipe(suite.model_a, suite.model_b)
        val_ok = client.post("/api/recipes/validate", json=ok_recipe.model_dump())
        assert val_ok.status_code == 200
        assert val_ok.json()["status"] == "ok"

        bad_recipe = _simple_sdxl_recipe(suite.model_a, flux_path)
        val_bad = client.post("/api/recipes/validate", json=bad_recipe.model_dump())
        assert val_bad.status_code == 200
        assert val_bad.json()["status"] == "blocked"

        # /api/recipes/dry-run
        dry = client.post("/api/recipes/dry-run", json=ok_recipe.model_dump())
        assert dry.status_code == 200
        dry_body = dry.json()
        assert dry_body["matched_keys"] > 0
        assert dry_body["protected_keys_count"] > 0
        assert len(dry_body["key_plan"]) == dry_body["matched_keys"]
        assert dry_body["has_sufficient_disk"] is True

        # /api/diagnostics/analyze
        diag = client.post(
            "/api/diagnostics/analyze",
            json={
                "base_path": str(suite.model_base),
                "model_a_path": str(suite.model_a),
                "model_b_path": str(suite.model_b),
                "architecture_id": "sdxl",
            },
        )
        assert diag.status_code == 200
        diag_body = diag.json()
        assert diag_body["total_keys_analyzed"] > 0
        by_block = {b["block_id"]: b for b in diag_body["block_metrics"]}
        assert abs(by_block["IN00"]["cosine_mean"]) < 1e-4
        assert abs(by_block["IN01"]["cosine_mean"] - 1.0) < 1e-4
        assert abs(by_block["IN02"]["cosine_mean"] + 1.0) < 1e-4

        missing_diag = client.post(
            "/api/diagnostics/analyze",
            json={
                "base_path": str(tmp_path / "missing.safetensors"),
                "model_a_path": str(suite.model_a),
                "model_b_path": str(suite.model_b),
                "architecture_id": "sdxl",
            },
        )
        assert missing_diag.status_code == 404


# ---------------------------------------------------------------------------
# 6. Async Job Queue, REST + WebSocket progress streaming & cancellation
# ---------------------------------------------------------------------------


def test_api_jobs_rest_and_websocket_execution(suite: ControlledSuite, tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, [suite.model_base.parent])
    app = create_app(settings)
    recipe = _simple_sdxl_recipe(
        suite.model_a,
        suite.model_b,
        method="weighted_sum",
        alpha=0.5,
        filename="ws_e2e_merged.safetensors",
    )

    with TestClient(app) as client:
        assert app.state.job_manager.has_active_cuda_job() is False

        # Blocked recipe rejected immediately with 400.
        flux_path = create_arch_fixture(
            suite.model_base.parent, "flux1", filename="flux_bad.safetensors"
        )
        blocked = client.post(
            "/api/jobs",
            json=_simple_sdxl_recipe(suite.model_a, flux_path).model_dump(),
        )
        assert blocked.status_code == 400

        # Unknown job returns 404 on REST and close code 4404 on WS.
        assert client.get("/api/jobs/nonexistent").status_code == 404
        assert client.post("/api/jobs/nonexistent/cancel").status_code == 404

        create_res = client.post("/api/jobs", json=recipe.model_dump())
        assert create_res.status_code == 201
        job = create_res.json()
        job_id = job["id"]

        events: list[dict[str, Any]] = []
        with client.websocket_connect(f"/ws/jobs/{job_id}") as ws:
            while True:
                msg = ws.receive_json()
                events.append(msg)
                if msg["status"] in ("succeeded", "failed", "cancelled"):
                    break

        assert events[-1]["status"] == "succeeded"
        assert events[-1]["percent"] == 100.0
        assert all(
            key in events[-1]
            for key in (
                "current_key",
                "completed_keys",
                "total_keys",
                "percent",
                "eta_seconds",
                "status",
            )
        )
        assert any(ev["completed_keys"] > 0 for ev in events)

        listed = client.get("/api/jobs")
        assert listed.status_code == 200
        assert any(j["id"] == job_id and j["status"] == "succeeded" for j in listed.json())

        fetched = client.get(f"/api/jobs/{job_id}")
        assert fetched.status_code == 200
        assert fetched.json()["status"] == "succeeded"
        out_path = Path(fetched.json()["output_path"])
        assert out_path.exists()
        tensors, meta, _bytes = read_safetensors_header(out_path)
        assert len(tensors) > 0
        assert "mergestudio_recipe" in meta
        assert "mecha_recipe" in meta

        assert list(settings.output_dir.glob("*.tmp")) == []
        assert app.state.job_manager.has_active_cuda_job() is False

    # Job history persists across JobManager restarts.
    reloaded = JobManager(settings)
    persisted = reloaded.get_job(job_id)
    assert persisted is not None
    assert persisted.status == JobStatus.SUCCEEDED


def test_api_job_cooperative_cancellation_queued_and_running(
    suite: ControlledSuite,
    tmp_path: Path,
) -> None:
    # Build a larger deterministic SDXL tensor pair so cancellation reliably intercepts mid-merge.
    big_dir = tmp_path / "big_models"
    big_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(999)
    from safetensors.numpy import save_file

    def _build_big_sdxl(seed: int) -> dict[str, np.ndarray]:
        r = np.random.default_rng(seed)

        def _f32(*shape: int) -> np.ndarray:
            return r.standard_normal(shape).astype(np.float32)

        t: dict[str, np.ndarray] = {
            "model.diffusion_model.time_embed.0.weight": _f32(16, 16),
            "model.diffusion_model.label_emb.0.0.weight": _f32(16, 16),
            "model.diffusion_model.label_emb.0.0.bias": _f32(1280),
            "model.diffusion_model.out.2.weight": _f32(4, 16),
            "model.diffusion_model.middle_block.0.weight": _f32(16, 16),
            "conditioner.embedders.0.transformer.text_model.final_layer_norm.weight": _f32(16),
            "conditioner.embedders.1.model.ln_final.weight": _f32(16),
            "first_stage_model.decoder.conv_out.weight": _f32(4, 16),
        }
        for i in range(9):
            t[f"model.diffusion_model.input_blocks.{i}.0.weight"] = _f32(16, 16)
            t[f"model.diffusion_model.output_blocks.{i}.0.weight"] = _f32(16, 16)
        for i in range(180):
            t[f"model.diffusion_model.input_blocks.{i % 9}.extra.{i}.weight"] = (
                rng.standard_normal((32, 32)).astype(np.float32) + float(seed) * 0.01
            )
        return t

    p_a = big_dir / "big_a.safetensors"
    p_b = big_dir / "big_b.safetensors"
    save_file(_build_big_sdxl(1), str(p_a), metadata={"format": "pt"})
    save_file(_build_big_sdxl(2), str(p_b), metadata={"format": "pt"})

    settings = _make_settings(tmp_path, [big_dir])
    app = create_app(settings)

    with TestClient(app) as client:
        # Cancel a queued job behind a running DCT crossover job.
        r1 = _simple_sdxl_recipe(
            p_a,
            p_b,
            method="crossover",
            alpha=1.0,
            params={"cutoff": 0.5, "mode": "dct"},
            filename="first_running.safetensors",
        )
        r2 = _simple_sdxl_recipe(
            p_a,
            p_b,
            method="weighted_sum",
            alpha=0.5,
            filename="second_queued.safetensors",
        )
        job1_id = client.post("/api/jobs", json=r1.model_dump()).json()["id"]
        job2_id = client.post("/api/jobs", json=r2.model_dump()).json()["id"]

        cancel2 = client.post(f"/api/jobs/{job2_id}/cancel")
        assert cancel2.status_code == 200
        assert cancel2.json()["status"] == "cancelled"

        # Cancel job1 mid-merge as soon as WebSocket reports progress.
        cancel_sent = threading.Event()
        with client.websocket_connect(f"/ws/jobs/{job1_id}") as ws:
            while True:
                msg = ws.receive_json()
                if not cancel_sent.is_set() and msg["status"] in ("queued", "running"):
                    cancel_sent.set()
                    client.post(f"/api/jobs/{job1_id}/cancel")
                if msg["status"] in ("succeeded", "failed", "cancelled"):
                    final_status = msg["status"]
                    break

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            cur = client.get(f"/api/jobs/{job1_id}").json()
            if cur["status"] in ("succeeded", "failed", "cancelled"):
                break
            time.sleep(0.05)

        assert final_status == "cancelled"
        assert client.get(f"/api/jobs/{job1_id}").json()["status"] == "cancelled"
        assert list(settings.output_dir.glob("*.tmp")) == []
        assert not (settings.output_dir / "first_running.safetensors").exists()
        assert not (settings.output_dir / "second_queued.safetensors").exists()
