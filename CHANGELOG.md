# Changelog

All notable changes to **MergeStudio** are documented in this file.

## 2026-12-31 — Audit & DAG Remediation

### Added
- **Shared Backend DAG Module (`backend/app/schemas/dag.py`):** Unified topological post-order traversal, cycle detection, reachable adapter extraction, and canonical anchor checkpoint resolution across validation, dry-run, compilation, and execution.
- **Frontend DAG Graph Engine (`frontend/src/lib/dagGraph.ts`):** Added `wouldCreateCycle`, `validateDagConnection` (cycle, method arity, input-type, and `targetHandle` slot semantics), `computeTopologicalDagLayout` (non-overlapping layered columns), and `normalizeRecipeDocument` (safe JSON recipe hydration).
- **Per-Edge & Per-Node DAG Controls (`DagNodeInspector.tsx`, `BlockWeightEditor.tsx`):** Added edge-level weight and density sliders inside each Merge node's **Input Order** list (supporting diamond DAGs and upstream `MergeNode` task inputs), plus a per-node **Block & Component Schedule** editor for any selected Merge node.
- **Regression Test Suites:** Added `backend/tests/test_dag_and_audit_remediations.py` and `frontend/src/test/dagRemediation.test.ts` covering DAG integrity, anchor parity, math/adapter fixes, API path containment, and store sync.

### Changed
- **DAG & Validation Hardening (`validator.py`, `dry_run.py`, `compiler.py`, `runner.py`):**
  - Enforced that `output_node_id` references a `MergeNode`, rejected duplicate IDs in `MergeNode.inputs`, validated `regex_overrides` patterns at preflight, blocked upstream `MergeNode` inputs to `balance_attention` (preventing broken Q/K/V/O head alignment), and blocked `output_prefix_mode` key collisions.
  - Updated SDXL lineage isolation (`_are_text_encoders_isolated`) to require locking all profile text encoders (`clip_l` and `clip_g`) across all reachable checkpoint merges.
- **Workbench ↔ DAG Sync (`recipeStore.ts`):** Preserved upstream merge input order during Workbench slot edits, scoped `lora_merge` auto-wiring so LoRAs attached to other stages are not stolen, pruned displaced slot nodes, and cleared block/component schedules across *all* merge nodes on architecture switch.
- **Engine Performance & `.mecha` Import (`compiler.py`, `schedules.py`, `jobs/manager.py`, `recipeStore.ts`):**
  - Pre-filtered stripped `model_ema.*` and omitted DiT transformer keys in `compiler.py` before `sd_mecha.merge()` runs.
  - Pre-compiled `ArchProfile` regex matchers in `schedules.py`.
  - Replaced line-splitting plain `.mecha` import with a `sd_mecha.deserialize` AST walker.
  - Throttled WebSocket progress broadcasts (~12 Hz, always flushing start/end events) and coalesced rapid slider drags in undo history.
- **Local API Security & Async Hygiene (`config.py`, `main.py`, `routes.py`, `scripts/start-dev.ps1`):**
  - Enforced input path containment against configured `model_roots` and `output_dir` (with opt-in `MERGESTUDIO_ALLOW_EXTERNAL_PATHS`).
  - Tightened CORS to explicit frontend origins (`MERGESTUDIO_FRONTEND_ORIGIN` propagated from `start-dev.ps1`) with `allow_credentials=False`.
  - Offloaded synchronous `validate_recipe` calls in `/api/recipes/validate` and `/api/jobs` via `asyncio.to_thread`.
- **Packaging, Tooling & Docs (`pyproject.toml`, `requirements*.txt`, `vite.config.ts`, `start-dev.ps1`, `docs/`):**
  - Pinned `sd-mecha>=1.0.0,<2.0.0` and added `httpx2>=2.0.0` to dev dependencies (eliminating the Starlette `TestClient` deprecation warning).
  - Passed `--no-experimental-webstorage` to Vitest workers on Node builds supporting the flag (eliminating Node's `--localstorage-file` experimental warning).
  - Added a dependency freshness stamp (`.mergestudio-deps.stamp`) for `uv sync` in `scripts/start-dev.ps1` and updated UI labels (`Optics`, `Connected`, `Netscan`, `Queue`, `Run Compare`) in `docs/USER_GUIDE.md` and `docs/COMFYUI_AND_TROUBLESHOOTING.md`.

### Fixed
- **Clamp Stiffness (`tier1_core.py`):** Fixed `clamp_tensor` `stiffness` so it contracts bounds toward the midpoint `0.5 * (b1 + b2)` instead of acting as a no-op.
- **Anima Partial-Block LoRAs & LyCORIS Shapes (`tier1_adapters.py`):** Fixed cross-depth inference so native partial-block Anima LoRAs (e.g., blocks `20..39` on 2.9B) are not misclassified and dropped; extended header shape validation to LoHa, LoKr, DoRA, and 4D Conv2D adapters.
- **FP8 Non-Finite Healing & Metadata Hygiene (`runner.py`):** Clamped `_heal_nonfinite_tensor` to `torch.finfo(output_dtype)` bounds (preventing FP8 overflow) with a post-heal finiteness check; restricted `modelspec.baked_loras` to reachable `LoraNode`s only.
- **DAG Canvas Integrity (`DagEditor.tsx`, `nodes.tsx`, `recipeStore.ts`):** Prevented keyboard deletion of the active `output_node_id` from removing it from React Flow while leaving it in Zustand state; fixed canvas click-away deselection, multi-node drag position persistence, atomic node+edge delete undo, and undoable `autoLayoutDag`.
- **Recipe Import, Job Queue & Preview Defaults (`TopHeader.tsx`, `catalogStore.ts`, `useJobStream.ts`, `jobs/manager.py`, `PreviewGridModal.tsx`):**
  - Hydrated partial JSON recipe imports safely via `normalizeRecipeDocument` instead of crashing React.
  - Closed the queued-job CUDA VRAM guard race window in `JobManager.has_active_cuda_job()`, cleared stale `activeJobId` on terminal REST updates (such as job cancellation), and added a 2-second REST polling fallback in `useJobStream` if a WebSocket disconnects early.
  - Made `PreviewGridModal` default `cfg` and `clipType` reactive when switching architectures.

### Removed
- Deleted 6 duplicated legacy backend test files (`test_phase1_fixtures.py`, `test_phase2_registry_diag.py`, `test_phase3_tier1_engine.py`, `test_phase4_tier2_api.py`, `test_phase6_comfy_bridge.py`, `test_phase8_v8_features.py`).
- Removed unused `rebuildPrimaryInputs` export from `frontend/src/store/recipeStore.ts`.

---

## 2026-12-26 — Launcher & UI Fixes

### Added
- **Windows Kernel Job Object Cleanup (`scripts/start-dev.ps1`):** Added `New-KillOnCloseJobObject` (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) so closing the launcher console via the `X` button terminates spawned `python.exe` and `node.exe` process trees via the OS kernel without leaving orphaned servers or `.venv` locks.
- **Bindable Port Probing & Automatic Fallback (`scripts/start-dev.ps1`, `frontend/vite.config.ts`):** Added `Test-TcpPortOpen`, `Test-TcpPortBindable`, `Get-EphemeralBindablePort`, and `Resolve-BindablePort` to detect busy (`WinError 10048`) or Windows Hyper-V/WSL2/WinNAT excluded (`WinError 10013`) ports and automatically switch to an available port unless explicitly pinned; wired `MERGESTUDIO_BACKEND_URL` into Vite's `/api` and `/ws` proxies.
- **Backend Compute Defaults Hydration (`routes.py`, `types.ts`, `App.tsx`, `recipeStore.ts`):** Exposed `default_device` and `default_threads` on `GET /api/health` and hydrated them into the frontend store on startup and workspace reset without overwriting user overrides or loaded recipes.
- **Test Storage Polyfill & Regression Coverage (`setup.ts`, `workstationUi.test.tsx`, `test_spectral_and_api.py`, `test_requirements_sync.py`):** Added an in-memory `localStorage` fallback for Vitest/jsdom, plus tests for 100% wide-screen default UI scale, compute-default hydration, health fields, and launcher Job Object / port contracts.

### Changed
- **Default Local Ports (`7870` / `7871`):** Moved defaults from `5173`/`8000` (`localhost`) to `7870` (frontend) and `7871` (backend) on `127.0.0.1` across launchers, Vite config, FastAPI CORS, and documentation.
- **Direct Managed Process Launcher (`scripts/start-dev.ps1`):** Replaced PowerShell `Start-Job` wrappers with `Start-ManagedProcess` (`System.Diagnostics.Process` with async UTF-8 output flushing), added `--no-access-log` to Uvicorn, `--strictPort` to Vite, `PYTHONUNBUFFERED=1`/`PYTHONUTF8=1`, `taskkill.exe /T /F` child-tree shutdown, faster `importlib.util.find_spec` import probing (avoiding double PyTorch/CUDA DLL loads), and a 20s cold-start notice with a 120s startup timeout.
- **Documentation & Branding (`README.md`, `CONTRIBUTING.md`, `docs/assets/banner.svg`, `.gitignore`):** Refreshed `docs/assets/banner.svg`, set README banner width to `880` with a `[!TIP]` callout, and updated docs for the new default ports.

### Fixed
- **Wide-Screen Default UI Scale (`TopHeader.tsx`):** Fixed `readInitialUiScale()` to default to `100%` rather than auto-scaling to `115%` on viewports `>= 2100px`.
- **Test Suite Stability (`test_comfy_bridge.py`, `test_fixtures_and_profiles.py`, `pyproject.toml`):** Added a WebSocket `accept()` wait loop and graceful shutdown timeout in `_MockComfyServer`, added `stdin=subprocess.DEVNULL` and a 30s timeout to the PowerShell subprocess test, and removed a stale Ruff per-file ignore.

---

## 2026-12-25 — Initial Release

### Added
- **Streaming Merge Engine (`backend/app/engine/`):** `sd-mecha`-backed FP32 streaming checkpoint merger with 17 methods across Core (`weighted_sum`, `slerp`, `nuslerp`, `add_difference`, `task_arithmetic`, `model_stock`, `clamp`), Sparse/Task Vector (`ties`, `dare_linear`, `dare_ties`, `della`, `breadcrumbs_ties`, `sce`), Spectral/Frequency (`crossover`, `balance_attention`), and Adapters (`lora_merge`, `extract_lora`), plus automatic root-prefix alignment, hierarchical block/component/regex weight schedules, standalone VAE baking with cosine-similarity safety checks, EMA stripping, opt-in NaN healing, ModelSpec metadata embedding, and atomic `.tmp` → `os.replace` commits.
- **Registry, Scanner & Pre-Merge Diagnostics (`backend/app/registry/`, `scanner/`, `diagnostics/`):** 8 YAML architecture profiles (`sd15`, `sdxl`, `flux1`, `flux2`, `anima_2b`, `anima_29b`, `anima_38b`, `moss_image_5b`), header-only `.safetensors`/`.gguf` inspection with hard pickle rejection, read-only multi-root SQLite model indexer with shard grouping, key-level compatibility validator, dry-run RAM/VRAM/disk planner, and streaming block-cosine conflict analyzer.
- **FastAPI Backend, Job Queue & ComfyUI Bridge (`backend/app/api/`, `jobs/`, `preview/`):** Local REST + WebSocket API, single-worker serialized async job queue with JSON history persistence and cooperative cancellation, and decoupled HTTP/WebSocket ComfyUI 3-way comparison preview bridge with CUDA VRAM contention protection (`HTTP 409`).
- **React Workstation & Visual DAG Editor (`frontend/`):** React 19 + TypeScript + Vite + Tailwind v4 + Radix UI + Zustand + React Flow workstation featuring synchronized Guided Workbench and visual DAG views, interactive Graphic EQ block equalizer, filterable Model Library, Netscan diagnostics drawer, live Queue panel, `.json`/`.mecha` recipe import/export, Web Audio feedback cues, and optional ComfyUI preview modal.
- **Windows Launchers, Docs & Test Suites:** Double-click `run.bat` and `scripts/start-dev.ps1` with dual `uv`/standard Python `venv` + `pip` auto-setup, full user/method/recipe/troubleshooting guides in `docs/`, and synthetic-fixture backend + Vitest frontend test suites.