"""Phase 3 Exit Gate suite: streaming sd-mecha engine, all 14 Tier-1 methods, LoRA/LoKr, DAGs."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import json
import sys
import threading
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import sd_mecha
import torch
from safetensors import safe_open
from safetensors.numpy import save_file

from app.config import Settings
from app.engine import (
    CancelledError,
    MergeProgress,
    NonFiniteTensorError,
    RecipeBlockedError,
    compile_recipe,
    is_tensor_finite,
    mecha_to_recipe,
    recipe_to_mecha,
    resolve_output_dtype,
    run_merge,
    select_device,
    to_math_tensor,
)
from app.engine.methods import (
    METHOD_REGISTRY,
    get_method_callable,
    list_methods,
)
from app.engine.runner import _make_progress_tqdm
from app.registry.detector import read_safetensors_header
from app.schemas.recipe import (
    ComputeConfig,
    LoraNode,
    MergeNode,
    ModelNode,
    OutputConfig,
    RecipeDocument,
    RegexOverride,
    SafetyConfig,
    WeightSchedule,
)
from tests.fixtures.synth_factory import (
    create_adapter_fixtures,
    create_arch_fixture,
    create_controlled_suite,
)

EXPECTED_TIER1_METHODS = frozenset(
    {
        "weighted_sum",
        "slerp",
        "nuslerp",
        "add_difference",
        "task_arithmetic",
        "model_stock",
        "clamp",
        "ties",
        "dare_linear",
        "dare_ties",
        "della",
        "breadcrumbs_ties",
        "sce",
        "lora_merge",
    }
)


def _make_settings(tmp_path: Path, model_root: Path) -> Settings:
    return Settings(
        model_roots=[model_root],
        output_dir=tmp_path / "outputs",
        temp_dir=tmp_path / "tmp",
        data_dir=tmp_path / "data",
    )


def _read_tensor(path: Path, key: str) -> torch.Tensor:
    with safe_open(str(path), framework="pt", device="cpu") as fh:
        return fh.get_tensor(key)


def _get_process_rss_bytes() -> int:
    if sys.platform == "win32":
        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.K32GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_ProcessMemoryCounters),
            ctypes.wintypes.DWORD,
        ]
        kernel32.K32GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        if kernel32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return int(counters.WorkingSetSize)
        raise RuntimeError("Failed to query Windows process working set size.")
    import resource

    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def _assert_no_tmp_files(output_dir: Path) -> None:
    tmps = list(output_dir.glob("*.tmp")) + list(output_dir.glob(".*.tmp"))
    assert tmps == [], f"Leftover temp files found: {tmps}"


# ---------------------------------------------------------------------------
# 1. Precision, device selection, and registry completeness
# ---------------------------------------------------------------------------


def test_precision_device_and_dtype_helpers() -> None:
    assert select_device("cpu") == torch.device("cpu")
    auto_dev = select_device("auto")
    expected_auto = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    assert auto_dev == expected_auto

    with patch("torch.cuda.is_available", return_value=False):
        assert select_device("cuda") == torch.device("cpu")
        assert select_device("auto") == torch.device("cpu")

    t_bf16 = torch.randn(4, 4, dtype=torch.bfloat16)
    t_math = to_math_tensor(t_bf16)
    assert t_math.dtype == torch.float32
    assert t_math.device == t_bf16.device

    assert resolve_output_dtype("bf16") == torch.bfloat16
    assert resolve_output_dtype("fp16") == torch.float16
    assert resolve_output_dtype("fp32") == torch.float32
    assert resolve_output_dtype("fp8_e4m3fn") == torch.float8_e4m3fn
    assert resolve_output_dtype("fp8_e5m2") == torch.float8_e5m2

    with pytest.raises(ValueError, match="Unsupported output dtype"):
        resolve_output_dtype("int4_bogus")

    assert is_tensor_finite(torch.ones(4, 4, dtype=torch.float8_e4m3fn))
    bad = torch.ones(4, 4, dtype=torch.float32)
    bad[1, 2] = float("nan")
    assert not is_tensor_finite(bad)
    inf_t = torch.ones(4, 4, dtype=torch.float32)
    inf_t[0, 0] = float("inf")
    assert not is_tensor_finite(inf_t)


def test_registry_contains_all_14_tier1_methods() -> None:
    specs = list_methods()
    ids = {s.id for s in specs}
    assert EXPECTED_TIER1_METHODS.issubset(ids)
    assert len(METHOD_REGISTRY) >= 14
    for method_id in EXPECTED_TIER1_METHODS:
        fn = get_method_callable(method_id)
        assert callable(fn)


def test_progress_tqdm_handles_non_dict_postfix() -> None:
    seen: list[MergeProgress] = []
    cancel = threading.Event()
    tqdm_cls = _make_progress_tqdm(cancel_event=cancel, progress_callback=seen.append)
    bar = tqdm_cls(total=3, desc="test")
    bar.set_postfix(None)
    bar.set_postfix("raw-string-postfix")  # type: ignore[arg-type]
    bar.set_postfix({"key": "layer.0.weight"})
    bar.update(1)
    assert len(seen) == 1
    assert seen[0].current_key == "layer.0.weight"
    assert seen[0].completed_keys == 1
    assert seen[0].total_keys == 3
    bar.close()


# ---------------------------------------------------------------------------
# 2. Math identity proofs for all 14 Tier-1 methods
# ---------------------------------------------------------------------------


def test_tier1_core_math_identities() -> None:
    gen = torch.Generator().manual_seed(123)
    base = torch.randn(16, 16, generator=gen, dtype=torch.float32)
    a = base + 0.3 * torch.randn(16, 16, generator=gen, dtype=torch.float32)
    b = base + 0.3 * torch.randn(16, 16, generator=gen, dtype=torch.float32)
    c = base + 0.3 * torch.randn(16, 16, generator=gen, dtype=torch.float32)

    # weighted_sum
    ws = get_method_callable("weighted_sum")
    assert torch.allclose(ws(a, b, alpha=0.0), a)
    assert torch.allclose(ws(a, b, alpha=1.0), b)
    assert torch.allclose(ws(a, b, alpha=0.25), 0.75 * a + 0.25 * b, atol=1e-6)

    # slerp
    sl = get_method_callable("slerp")
    assert torch.allclose(sl(a, b, alpha=0.0), a)
    assert torch.allclose(sl(a, b, alpha=1.0), b)
    assert torch.allclose(sl(a, a, alpha=0.5), a, atol=1e-6)
    zero = torch.zeros_like(a)
    assert torch.allclose(sl(zero, b, alpha=0.5), 0.5 * b, atol=1e-6)
    # Orthogonal norm preservation
    u = torch.tensor([3.0, 0.0])
    v = torch.tensor([0.0, 5.0])
    mid = sl(u, v, alpha=0.5)
    assert torch.isclose(torch.linalg.vector_norm(mid), torch.tensor(4.0), atol=1e-5)

    # nuslerp
    nu = get_method_callable("nuslerp")
    assert torch.allclose(nu(a, b, alpha=0.0), a)
    assert torch.allclose(nu(a, b, alpha=1.0), b)
    assert torch.allclose(nu(a, b, alpha=0.0, base=base), a)
    assert torch.allclose(nu(a, b, alpha=1.0, base=base), b)
    assert torch.isfinite(nu(a, b, alpha=0.5, base=base)).all()

    # add_difference
    ad = get_method_callable("add_difference")
    assert torch.allclose(ad(a, b, c, alpha=0.0), a)
    assert torch.allclose(ad(a, b, a, alpha=1.0), b, atol=1e-6)
    assert torch.allclose(ad(a, b, c, alpha=0.4), a + 0.4 * (b - c), atol=1e-6)

    # task_arithmetic
    ta = get_method_callable("task_arithmetic")
    assert torch.allclose(ta(base, a, b, alpha=0.0), base)
    assert torch.allclose(ta(base, a, alpha=1.0), a, atol=1e-6)
    assert torch.allclose(
        ta(base, a, b, alpha=0.5, normalize=False),
        base + 0.5 * ((a - base) + (b - base)),
        atol=1e-6,
    )
    assert torch.allclose(ta(base, a, b, alpha=1.0, normalize=True), 0.5 * (a + b), atol=1e-6)

    # model_stock
    ms = get_method_callable("model_stock")
    assert torch.allclose(ms(base, a, b, alpha=0.0), base)
    assert torch.allclose(ms(base, a, a, alpha=1.0), a, atol=1e-5)
    # Opposite deltas (cos = -1) must remain finite with safe denominator floor
    opp = base - (a - base)
    ms_opp = ms(base, a, opp, alpha=1.0)
    assert torch.isfinite(ms_opp).all()

    # clamp
    cl = get_method_callable("clamp")
    assert torch.allclose(cl(a, b, c, alpha=0.0), a)
    lo = torch.minimum(b, c)
    hi = torch.maximum(b, c)
    clamped = cl(a, b, c, alpha=1.0)
    assert torch.all(clamped >= lo - 1e-6)
    assert torch.all(clamped <= hi + 1e-6)
    assert torch.allclose(cl(0.5 * (lo + hi), b, c, alpha=1.0), 0.5 * (lo + hi), atol=1e-6)


def test_tier1_sparse_and_adapter_math_identities() -> None:
    gen = torch.Generator().manual_seed(456)
    base = torch.randn(24, 24, generator=gen, dtype=torch.float32)
    m1 = base + 0.5 * torch.randn(24, 24, generator=gen, dtype=torch.float32)
    m2 = base + 0.5 * torch.randn(24, 24, generator=gen, dtype=torch.float32)

    # ties
    ties = get_method_callable("ties")
    assert torch.allclose(ties(base, m1, m2, alpha=0.0, density=0.3), base)
    assert torch.allclose(ties(base, m1, m2, alpha=1.0, density=0.0), base)
    assert torch.allclose(ties(base, m1, alpha=1.0, density=1.0), m1, atol=1e-6)
    assert torch.isfinite(ties(base, m1, m2, alpha=0.7, density=0.4, vote_sign="count")).all()

    # dare_linear
    dl = get_method_callable("dare_linear")
    assert torch.allclose(dl(base, m1, m2, alpha=0.0, density=0.5, seed=7), base)
    assert torch.allclose(dl(base, m1, m2, alpha=1.0, density=0.0, seed=7), base)
    assert torch.allclose(dl(base, m1, alpha=1.0, density=1.0, seed=7), m1, atol=1e-6)
    dl_a = dl(base, m1, m2, alpha=0.8, density=0.5, seed=99)
    dl_b = dl(base, m1, m2, alpha=0.8, density=0.5, seed=99)
    dl_c = dl(base, m1, m2, alpha=0.8, density=0.5, seed=100)
    assert torch.equal(dl_a, dl_b)
    assert not torch.allclose(dl_a, dl_c)

    # dare_ties
    dt = get_method_callable("dare_ties")
    assert torch.allclose(dt(base, m1, m2, alpha=0.0, density=0.5, ties_density=0.5, seed=7), base)
    assert torch.allclose(dt(base, m1, m2, alpha=1.0, density=0.0, ties_density=0.5, seed=7), base)
    assert torch.allclose(dt(base, m1, m2, alpha=1.0, density=0.5, ties_density=0.0, seed=7), base)
    assert torch.allclose(
        dt(base, m1, alpha=1.0, density=1.0, ties_density=1.0, seed=7), m1, atol=1e-6
    )
    dt_a = dt(base, m1, m2, alpha=0.8, density=0.5, ties_density=0.5, seed=11)
    dt_b = dt(base, m1, m2, alpha=0.8, density=0.5, ties_density=0.5, seed=11)
    dt_c = dt(base, m1, m2, alpha=0.8, density=0.5, ties_density=0.5, seed=12)
    assert torch.equal(dt_a, dt_b)
    assert not torch.allclose(dt_a, dt_c)

    # della
    della = get_method_callable("della")
    assert torch.allclose(della(base, m1, m2, alpha=0.0, density=0.5, epsilon=0.1, seed=7), base)
    assert torch.allclose(della(base, m1, m2, alpha=1.0, density=0.0, epsilon=0.1, seed=7), base)
    assert torch.allclose(
        della(base, m1, alpha=1.0, density=1.0, epsilon=0.0, seed=7), m1, atol=1e-6
    )
    de_a = della(base, m1, m2, alpha=0.8, density=0.5, epsilon=0.2, seed=21)
    de_b = della(base, m1, m2, alpha=0.8, density=0.5, epsilon=0.2, seed=21)
    de_c = della(base, m1, m2, alpha=0.8, density=0.5, epsilon=0.2, seed=22)
    assert torch.equal(de_a, de_b)
    assert not torch.allclose(de_a, de_c)

    # breadcrumbs_ties
    bc = get_method_callable("breadcrumbs_ties")
    assert torch.allclose(bc(base, m1, m2, alpha=0.0, density=0.8, gamma=0.05), base)
    assert torch.allclose(bc(base, m1, m2, alpha=1.0, density=0.0, gamma=0.05), base)
    assert torch.allclose(bc(base, m1, alpha=1.0, density=1.0, gamma=0.0), m1, atol=1e-6)
    spike = base.clone()
    spike[0, 0] += 100.0
    bc_out = bc(base, spike, alpha=1.0, density=0.9, gamma=0.1)
    assert torch.isclose(bc_out[0, 0], base[0, 0])

    # sce
    sce = get_method_callable("sce")
    assert torch.allclose(sce(base, m1, m2, alpha=0.0, top_k=0.5), base)
    assert torch.allclose(sce(base, m1, m2, alpha=1.0, top_k=0.0), base)
    assert torch.allclose(sce(base, m1, alpha=1.0, top_k=1.0), m1, atol=1e-6)
    assert torch.isfinite(sce(base, m1, m2, alpha=0.6, top_k=0.5)).all()

    # lora_merge
    lm = get_method_callable("lora_merge")
    delta = torch.randn(24, 24, generator=gen, dtype=torch.float32) * 0.1
    assert torch.allclose(lm(base, delta, alpha=0.0), base)
    assert torch.allclose(lm(base, delta, alpha=0.5), base + 0.5 * delta, atol=1e-6)
    dora_scale = torch.ones(24, dtype=torch.float32) * 2.0
    dora_out = lm(base, delta, alpha=1.0, dora_scale=dora_scale)
    row_norms = torch.linalg.vector_norm(dora_out, dim=1)
    assert torch.allclose(row_norms, dora_scale, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. Streaming LoRA and LoKr folding across sdxl and anima_2b
# ---------------------------------------------------------------------------


def test_streaming_lora_and_lokr_folding(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    sdxl_base = create_arch_fixture(models_dir, "sdxl", filename="sdxl_base.safetensors", seed=10)
    anima_base = create_arch_fixture(
        models_dir, "anima_2b", filename="anima_base.safetensors", seed=20
    )
    adapters = create_adapter_fixtures(models_dir)
    settings = _make_settings(tmp_path, models_dir)

    # SDXL LoRA fold
    lora_recipe = RecipeDocument(
        architecture_id="sdxl",
        nodes=[
            ModelNode(id="base", path=str(sdxl_base)),
            LoraNode(id="lora", path=str(adapters["sdxl_lora"]), weight=0.75),
            MergeNode(
                id="out",
                method="lora_merge",
                inputs=["base", "lora"],
                schedule=WeightSchedule(default_alpha=1.0),
            ),
        ],
        output_node_id="out",
        compute=ComputeConfig(device="cpu", threads=1),
        output=OutputConfig(filename="sdxl_lora_out.safetensors", dtype="fp32"),
    )
    res_lora = run_merge(lora_recipe, settings=settings, job_id="lora_sdxl")
    assert res_lora.output_path.exists()
    _assert_no_tmp_files(settings.output_dir)

    k_in0 = "model.diffusion_model.input_blocks.0.0.weight"
    k_mid = "model.diffusion_model.middle_block.0.weight"
    k_unadapted = "model.diffusion_model.input_blocks.1.0.weight"
    base_in0 = _read_tensor(sdxl_base, k_in0)
    down = _read_tensor(adapters["sdxl_lora"], "lora_unet_input_blocks_0_0.lora_down.weight")
    up = _read_tensor(adapters["sdxl_lora"], "lora_unet_input_blocks_0_0.lora_up.weight")
    alpha_val = float(
        _read_tensor(adapters["sdxl_lora"], "lora_unet_input_blocks_0_0.alpha").item()
    )
    expected_in0 = base_in0 + (up @ down) * (alpha_val / down.shape[0]) * 0.75
    assert torch.allclose(_read_tensor(res_lora.output_path, k_in0), expected_in0, atol=1e-5)
    assert not torch.allclose(
        _read_tensor(res_lora.output_path, k_mid), _read_tensor(sdxl_base, k_mid)
    )
    assert torch.equal(
        _read_tensor(res_lora.output_path, k_unadapted), _read_tensor(sdxl_base, k_unadapted)
    )

    # SDXL LoKr fold
    lokr_recipe = RecipeDocument(
        architecture_id="sdxl",
        nodes=[
            ModelNode(id="base", path=str(sdxl_base)),
            LoraNode(id="lokr", path=str(adapters["sdxl_lokr"]), weight=0.5),
            MergeNode(
                id="out",
                method="lora_merge",
                inputs=["base", "lokr"],
                schedule=WeightSchedule(default_alpha=1.0),
            ),
        ],
        output_node_id="out",
        compute=ComputeConfig(device="cpu", threads=1),
        output=OutputConfig(filename="sdxl_lokr_out.safetensors", dtype="fp32"),
    )
    res_lokr = run_merge(lokr_recipe, settings=settings, job_id="lokr_sdxl")
    w1 = _read_tensor(adapters["sdxl_lokr"], "lycoris_input_blocks_0_0.lokr_w1")
    w2 = _read_tensor(adapters["sdxl_lokr"], "lycoris_input_blocks_0_0.lokr_w2")
    lokr_alpha = float(
        _read_tensor(adapters["sdxl_lokr"], "lycoris_input_blocks_0_0.alpha").item()
    )
    expected_lokr = base_in0 + torch.kron(w1, w2) * (lokr_alpha / w2.shape[0]) * 0.5
    assert torch.allclose(_read_tensor(res_lokr.output_path, k_in0), expected_lokr, atol=1e-5)
    assert torch.equal(
        _read_tensor(res_lokr.output_path, k_unadapted), _read_tensor(sdxl_base, k_unadapted)
    )

    # Anima 2B LoRA fold
    anima_recipe = RecipeDocument(
        architecture_id="anima_2b",
        nodes=[
            ModelNode(id="base", path=str(anima_base)),
            LoraNode(id="lora", path=str(adapters["anima_lora"]), weight=1.0),
            MergeNode(
                id="out",
                method="lora_merge",
                inputs=["base", "lora"],
                schedule=WeightSchedule(default_alpha=1.0),
            ),
        ],
        output_node_id="out",
        compute=ComputeConfig(device="cpu", threads=1),
        output=OutputConfig(filename="anima_lora_out.safetensors", dtype="fp32"),
    )
    res_anima = run_merge(anima_recipe, settings=settings, job_id="lora_anima")
    k_q = "net.blocks.0.self_attn.q_proj.weight"
    k_llm = "net.llm_adapter.proj.weight"
    a_down = _read_tensor(
        adapters["anima_lora"], "lora_unet_blocks_0_self_attn_q_proj.lora_down.weight"
    )
    a_up = _read_tensor(
        adapters["anima_lora"], "lora_unet_blocks_0_self_attn_q_proj.lora_up.weight"
    )
    a_alpha = float(
        _read_tensor(adapters["anima_lora"], "lora_unet_blocks_0_self_attn_q_proj.alpha").item()
    )
    expected_q = _read_tensor(anima_base, k_q) + (a_up @ a_down) * (a_alpha / a_down.shape[0])
    assert torch.allclose(_read_tensor(res_anima.output_path, k_q), expected_q, atol=1e-5)
    assert torch.equal(_read_tensor(res_anima.output_path, k_llm), _read_tensor(anima_base, k_llm))


# ---------------------------------------------------------------------------
# 4. Multi-stage DAGs across sdxl, flux1, anima_2b, moss_image_5b + dtypes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch_id", ["sdxl", "flux1", "anima_2b", "moss_image_5b"])
def test_multistage_dag_execution_across_architectures(tmp_path: Path, arch_id: str) -> None:
    models_dir = tmp_path / "models"
    m_a = create_arch_fixture(models_dir, arch_id, filename=f"{arch_id}_a.safetensors", seed=101)
    m_b = create_arch_fixture(models_dir, arch_id, filename=f"{arch_id}_b.safetensors", seed=202)
    m_c = create_arch_fixture(models_dir, arch_id, filename=f"{arch_id}_c.safetensors", seed=303)
    settings = _make_settings(tmp_path, models_dir)

    recipe = RecipeDocument(
        architecture_id=arch_id,
        nodes=[
            ModelNode(id="a", path=str(m_a)),
            ModelNode(id="b", path=str(m_b)),
            ModelNode(id="c", path=str(m_c)),
            MergeNode(
                id="stage1",
                method="weighted_sum",
                inputs=["a", "b"],
                schedule=WeightSchedule(default_alpha=0.5),
            ),
            MergeNode(
                id="stage2",
                method="slerp",
                inputs=["stage1", "c"],
                schedule=WeightSchedule(default_alpha=0.4),
            ),
        ],
        output_node_id="stage2",
        compute=ComputeConfig(device="auto", threads=1),
        output=OutputConfig(
            filename=f"{arch_id}_dag.safetensors",
            dtype="bf16",
            embed_recipe_metadata=True,
        ),
    )

    progress_events: list[MergeProgress] = []
    result = run_merge(
        recipe,
        settings=settings,
        job_id=f"dag_{arch_id}",
        progress_callback=progress_events.append,
    )
    assert result.output_path.exists()
    assert result.keys_written > 0
    assert result.dtype == "bf16"
    assert len(progress_events) == result.keys_written
    assert progress_events[-1].percent == pytest.approx(100.0)
    _assert_no_tmp_files(settings.output_dir)

    header_tensors, meta, _ = read_safetensors_header(result.output_path)
    assert len(header_tensors) == result.keys_written
    assert all(info["dtype"] == "BF16" for info in header_tensors.values())
    assert "mergestudio_recipe" in meta
    assert "mecha_recipe" in meta
    decoded = RecipeDocument.model_validate(json.loads(meta["mergestudio_recipe"]))
    assert decoded.architecture_id == arch_id


def test_output_dtype_casting_variants(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    m_a = create_arch_fixture(models_dir, "sdxl", filename="a.safetensors", seed=11)
    m_b = create_arch_fixture(models_dir, "sdxl", filename="b.safetensors", seed=22)
    settings = _make_settings(tmp_path, models_dir)

    for dtype_name, expected_st in (
        ("fp32", "F32"),
        ("fp16", "F16"),
        ("bf16", "BF16"),
        ("fp8_e4m3fn", "F8_E4M3"),
        ("fp8_e5m2", "F8_E5M2"),
    ):
        recipe = RecipeDocument(
            architecture_id="sdxl",
            nodes=[
                ModelNode(id="a", path=str(m_a)),
                ModelNode(id="b", path=str(m_b)),
                MergeNode(id="m", method="weighted_sum", inputs=["a", "b"]),
            ],
            output_node_id="m",
            compute=ComputeConfig(device="cpu", threads=1),
            output=OutputConfig(
                filename=f"out_{dtype_name}.safetensors",
                dtype=dtype_name,  # type: ignore[arg-type]
            ),
        )
        res = run_merge(recipe, settings=settings, job_id=f"dt_{dtype_name}")
        tensors, _meta, _ = read_safetensors_header(res.output_path)
        assert all(info["dtype"] == expected_st for info in tensors.values())


# ---------------------------------------------------------------------------
# 5. Protected-key locks and explicit override
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("arch_id", "protected_key", "normal_key"),
    [
        ("anima_2b", "net.llm_adapter.proj.weight", "net.blocks.0.self_attn.q_proj.weight"),
        ("moss_image_5b", "rope.bands", "blocks.0.attn.qkv.weight"),
    ],
)
def test_protected_keys_honored_by_default_and_overrideable(
    tmp_path: Path,
    arch_id: str,
    protected_key: str,
    normal_key: str,
) -> None:
    models_dir = tmp_path / "models"
    m_a = create_arch_fixture(models_dir, arch_id, filename=f"{arch_id}_a.safetensors", seed=50)
    m_b = create_arch_fixture(models_dir, arch_id, filename=f"{arch_id}_b.safetensors", seed=60)
    settings = _make_settings(tmp_path, models_dir)

    base_recipe = RecipeDocument(
        architecture_id=arch_id,
        nodes=[
            ModelNode(id="a", path=str(m_a)),
            ModelNode(id="b", path=str(m_b)),
            MergeNode(
                id="m",
                method="weighted_sum",
                inputs=["a", "b"],
                schedule=WeightSchedule(
                    default_alpha=0.6,
                    regex_overrides=[RegexOverride(pattern=protected_key, alpha=0.8)],
                ),
            ),
        ],
        output_node_id="m",
        compute=ComputeConfig(device="cpu", threads=1),
        output=OutputConfig(filename=f"{arch_id}_safe.safetensors", dtype="fp32"),
        safety=SafetyConfig(override_protected_keys=False),
    )

    safe_res = run_merge(base_recipe, settings=settings, job_id=f"{arch_id}_safe")
    assert torch.equal(
        _read_tensor(safe_res.output_path, protected_key),
        _read_tensor(m_a, protected_key),
    )
    assert not torch.equal(
        _read_tensor(safe_res.output_path, normal_key),
        _read_tensor(m_a, normal_key),
    )

    override_recipe = base_recipe.model_copy(
        update={
            "safety": SafetyConfig(override_protected_keys=True),
            "output": OutputConfig(filename=f"{arch_id}_override.safetensors", dtype="fp32"),
        }
    )
    ovr_res = run_merge(override_recipe, settings=settings, job_id=f"{arch_id}_ovr")
    expected_prot = 0.2 * _read_tensor(m_a, protected_key) + 0.8 * _read_tensor(m_b, protected_key)
    assert torch.allclose(
        _read_tensor(ovr_res.output_path, protected_key), expected_prot, atol=1e-6
    )


# ---------------------------------------------------------------------------
# 6. Safety block, cooperative cancel, NaN kill switch, RSS bound, .mecha RT
# ---------------------------------------------------------------------------


def test_blocked_recipe_raises_without_writing_files(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    sdxl = create_arch_fixture(models_dir, "sdxl", seed=1)
    flux = create_arch_fixture(models_dir, "flux1", seed=2)
    settings = _make_settings(tmp_path, models_dir)

    recipe = RecipeDocument(
        architecture_id="sdxl",
        nodes=[
            ModelNode(id="a", path=str(sdxl)),
            ModelNode(id="b", path=str(flux)),
            MergeNode(id="m", method="weighted_sum", inputs=["a", "b"]),
        ],
        output_node_id="m",
        output=OutputConfig(filename="should_not_exist.safetensors"),
    )

    with pytest.raises(RecipeBlockedError):
        run_merge(recipe, settings=settings)

    assert not (settings.output_dir / "should_not_exist.safetensors").exists()
    _assert_no_tmp_files(settings.output_dir)


def test_mid_merge_cancel_leaves_zero_tmp_or_partial_files(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    m_a = create_arch_fixture(models_dir, "sdxl", filename="a.safetensors", seed=71)
    m_b = create_arch_fixture(models_dir, "sdxl", filename="b.safetensors", seed=72)
    settings = _make_settings(tmp_path, models_dir)

    cancel_event = threading.Event()
    calls = 0

    def _cancel_after_one(prog: MergeProgress) -> None:
        nonlocal calls
        calls += 1
        if calls >= 2:
            cancel_event.set()

    recipe = RecipeDocument(
        architecture_id="sdxl",
        nodes=[
            ModelNode(id="a", path=str(m_a)),
            ModelNode(id="b", path=str(m_b)),
            MergeNode(id="m", method="weighted_sum", inputs=["a", "b"]),
        ],
        output_node_id="m",
        compute=ComputeConfig(device="cpu", threads=1),
        output=OutputConfig(filename="cancelled.safetensors", dtype="fp32"),
    )

    with pytest.raises(CancelledError):
        run_merge(
            recipe,
            settings=settings,
            job_id="cancel_job",
            cancel_event=cancel_event,
            progress_callback=_cancel_after_one,
        )

    assert not (settings.output_dir / "cancelled.safetensors").exists()
    _assert_no_tmp_files(settings.output_dir)


def test_nan_injection_aborts_naming_offending_key(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    suite = create_controlled_suite(models_dir)
    settings = _make_settings(tmp_path, models_dir)

    recipe = RecipeDocument(
        architecture_id="sdxl",
        nodes=[
            ModelNode(id="a", path=str(suite.model_base)),
            ModelNode(id="b", path=str(suite.model_nan)),
            MergeNode(id="m", method="weighted_sum", inputs=["a", "b"]),
        ],
        output_node_id="m",
        compute=ComputeConfig(device="cpu", threads=1),
        output=OutputConfig(filename="nan_should_abort.safetensors", dtype="fp32"),
    )

    with pytest.raises(NonFiniteTensorError) as exc_info:
        run_merge(recipe, settings=settings, job_id="nan_job")

    assert "model.diffusion_model.middle_block.0.weight" in str(exc_info.value)
    assert exc_info.value.key == "model.diffusion_model.middle_block.0.weight"
    assert not (settings.output_dir / "nan_should_abort.safetensors").exists()
    _assert_no_tmp_files(settings.output_dir)


def test_streaming_rss_growth_under_150mb(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    rng = np.random.default_rng(909)
    # Two ~24 MB synthetic SDXL checkpoints (still fast, meaningful streaming test).
    def _rn(*shape: int) -> np.ndarray:
        return rng.standard_normal(shape).astype(np.float32)

    tensors_a: dict[str, np.ndarray] = {
        "model.diffusion_model.time_embed.0.weight": _rn(8, 8),
        "model.diffusion_model.label_emb.0.0.weight": _rn(8, 8),
        "model.diffusion_model.label_emb.0.0.bias": _rn(1280),
        "model.diffusion_model.out.2.weight": _rn(4, 8),
        "model.diffusion_model.middle_block.0.weight": _rn(512, 512),
        "conditioner.embedders.0.transformer.text_model.final_layer_norm.weight": _rn(8),
        "conditioner.embedders.1.model.ln_final.weight": _rn(8),
        "first_stage_model.decoder.conv_out.weight": _rn(4, 8),
    }
    for i in range(9):
        tensors_a[f"model.diffusion_model.input_blocks.{i}.0.weight"] = _rn(512, 512)
        tensors_a[f"model.diffusion_model.output_blocks.{i}.0.weight"] = _rn(512, 512)
    tensors_b = {k: (v * 0.9).astype(np.float32) for k, v in tensors_a.items()}

    m_a = models_dir / "big_a.safetensors"
    m_b = models_dir / "big_b.safetensors"
    models_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors_a, str(m_a), metadata={"format": "pt"})
    save_file(tensors_b, str(m_b), metadata={"format": "pt"})
    del tensors_a, tensors_b

    settings = _make_settings(tmp_path, models_dir)
    recipe = RecipeDocument(
        architecture_id="sdxl",
        nodes=[
            ModelNode(id="a", path=str(m_a)),
            ModelNode(id="b", path=str(m_b)),
            MergeNode(id="m", method="weighted_sum", inputs=["a", "b"]),
        ],
        output_node_id="m",
        compute=ComputeConfig(device="cpu", threads=1),
        output=OutputConfig(filename="rss_check.safetensors", dtype="fp32"),
    )

    rss_before = _get_process_rss_bytes()
    res = run_merge(recipe, settings=settings, job_id="rss_job", total_buffer_size=8 * 1024 * 1024)
    rss_after = _get_process_rss_bytes()
    delta_mb = (rss_after - rss_before) / (1024 * 1024)

    assert res.output_path.exists()
    assert delta_mb < 150.0, f"RSS grew by {delta_mb:.2f} MB (limit: 150 MB)"


def test_mecha_serialization_round_trip(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    m_a = create_arch_fixture(models_dir, "sdxl", filename="a.safetensors", seed=31)
    m_b = create_arch_fixture(models_dir, "sdxl", filename="b.safetensors", seed=32)

    original = RecipeDocument(
        architecture_id="sdxl",
        nodes=[
            ModelNode(id="a", path=str(m_a), label="Model A"),
            ModelNode(id="b", path=str(m_b), label="Model B"),
            MergeNode(
                id="m",
                method="slerp",
                inputs=["a", "b"],
                params={"dot_threshold": 0.999},
                schedule=WeightSchedule(
                    default_alpha=0.35,
                    component_weights={"unet": 0.6},
                    block_weights={"in_00": 0.25},
                    regex_overrides=[RegexOverride(pattern="middle_block", alpha=0.8)],
                ),
            ),
        ],
        output_node_id="m",
        safety=SafetyConfig(override_protected_keys=False),
        compute=ComputeConfig(device="auto", threads=2),
        output=OutputConfig(filename="rt.safetensors", dtype="bf16", embed_recipe_metadata=True),
    )

    mecha_text = recipe_to_mecha(original)
    assert mecha_text.startswith("version ")
    assert "ms_slerp" in mecha_text

    # Confirm raw `.mecha` graph parses cleanly through `sd_mecha.deserialize`.
    compiled = compile_recipe(original)
    try:
        parsed_graph = sd_mecha.deserialize(mecha_text)
        assert parsed_graph is not None
    finally:
        compiled.close()

    # Confirm lossless MergeStudio RecipeDocument round-trip.
    restored = mecha_to_recipe(mecha_text)
    assert restored == original
