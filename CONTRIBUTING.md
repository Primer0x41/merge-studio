# Contributing to MergeStudio

Thank you for considering contributing to **MergeStudio**! Contributions of all kinds are welcome — from bug reports and documentation improvements to new architecture profiles, merge algorithms, and UI enhancements.

---

## Ways to Contribute

- **Report bugs** or edge cases on real checkpoints.
- **Add architecture YAML profiles** (`backend/app/registry/profiles/*.yaml`) for new UNet / DiT diffusion families.
- **Improve merge methods, diagnostics, or UI controls** with accompanying unit tests.
- **Polish guides &amp; recipes** in `docs/` so beginners can understand new options without ML jargon.

---

## Local Development Setup

### Prerequisites
- **Python 3.12+** — either via **[`uv`](https://docs.astral.sh/uv/getting-started/installation/)** *(recommended)* or standard **[Python 3.12+](https://www.python.org/downloads/)** (`venv` + `pip`)
- **Node.js LTS** (includes `npm`)
- **Git**

### Install Dependencies
```powershell
git clone https://github.com/Primer0x41/merge-studio.git
cd MergeStudio

# Backend dependencies — Option A: uv (recommended)
cd backend
uv sync --all-groups

# Backend dependencies — Option B: standard Python venv + pip (no uv)
# python -m venv .venv
# .\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements-dev.txt
# (Omit --extra-index-url for CPU-only machines)

# Frontend dependencies (includes TypeScript, ESLint, Vitest, Vite)
cd ..\frontend
npm install
```

### Run Locally
Use `run.bat` from the repository root (auto-detects `uv` or falls back to standard Python `venv` + `pip`), or start the two dev servers in separate terminals:
```powershell
# Terminal 1 — Backend API (http://127.0.0.1:8000)
cd backend
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
# Or with standard venv:
# .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2 — Frontend UI (http://localhost:5173)
cd frontend
npm run dev
```

---

## Verification Gate (Run Before Opening a PR)

Every pull request must pass **all** backend and frontend checks cleanly with zero warnings:

```powershell
# Backend gate (uv)
cd backend
uv run ruff check .
uv run pytest

# Backend gate (standard venv, without uv)
# .\.venv\Scripts\python.exe -m ruff check .
# .\.venv\Scripts\python.exe -m pytest

# Frontend gate
cd ..\frontend
npm run typecheck
npm run lint
npm run test
npm run build
```

---

## Core Engineering Invariants

Please preserve these safety guarantees in every change:

1. **Strictly Read-Only Model Roots:** Never create, modify, rename, or delete files inside any configured `MERGESTUDIO_MODEL_ROOTS` directory. All caches, job histories, and temporary staging files belong in `data_dir` / `temp_dir`.
2. **Header-Only Inspection:** Model scanning and recipe validation must inspect `.safetensors` / `.gguf` headers only — never deserialize full checkpoint payloads into RAM during indexing or validation.
3. **FP32 Math Floor &amp; Atomic Writes:** All merge math executes in `torch.float32`, verifies finiteness before committing, writes to a hidden `.tmp` file, and promotes to the final output path atomically via `os.replace`.
4. **No Pickle Deserialization:** Legacy `.ckpt`, `.pt`, `.pth`, and `.bin` files remain permanently blocked from loading.
5. **Strict Frontend Typing &amp; UI Primitives:** Keep `strict: true` TypeScript with zero explicit `any`. Use the shared Radix-backed primitives in `frontend/src/components/ui/` (`StudioSelect`, `StudioSlider`, `StudioSwitch`, `ScrubNumber`, `StudioPopover`, `StudioTooltip`) rather than unstyled native `<select>`, `<input type="checkbox">`, or `<input type="number">` controls.

---

## Adding a New Architecture Profile

1. Add a YAML file under `backend/app/registry/profiles/<arch_id>.yaml` matching the `ArchProfile` schema (`fingerprint`, `components`, `blocks`, `protected_keys`, `variant_detectors`).
2. Add a tiny synthetic fixture (`< 300 KB`) in `backend/tests/fixtures/synth_factory.py` and register its ID in `ALL_ARCH_IDS`.
3. Confirm the new fixture matches **only** its own profile in `backend/tests/test_fixtures_and_profiles.py` and `test_registry_and_diagnostics.py`.
4. Add display labels in `frontend/src/utils/formatters.ts` and document the architecture in `README.md`.

---

## Pull Request Process

1. Fork the repository and create a focused feature/fix branch from `main`.
2. Keep changes scoped and include tests for new behavior or bug fixes.
3. Run both the backend and frontend verification gates listed above.
4. Open a Pull Request filling out the PR template clearly (attach screenshots for UI changes).

By submitting a pull request, you agree that your contributions will be licensed under the project's [MIT License](LICENSE).
