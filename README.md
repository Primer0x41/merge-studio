<p align="center">
  <img src="docs/assets/banner.svg" alt="MergeStudio — Local Streaming AI Model Merger and Pre-Merge Analyzer" width="880" />
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-10b981?style=for-the-badge" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/Platform-Windows%2010%20%2F%2011-ff4d54?style=for-the-badge&logo=windows&logoColor=white" alt="Windows 10/11" />
  <img src="https://img.shields.io/badge/Precision-FP32%20Math%20Floor-5ef6ff?style=for-the-badge" alt="FP32 Math Floor" />
  <a href="https://github.com/ljleb/sd-mecha"><img src="https://img.shields.io/badge/Engine-sd--mecha%20Streaming-ff4d54?style=for-the-badge" alt="sd-mecha Streaming" /></a>
  <img src="https://img.shields.io/badge/Architectures-8%20Supported-fcee0a?style=for-the-badge" alt="8 Supported Architectures" />
</p>

<p align="center">
  <strong>MergeStudio</strong> is a local, browser-based workbench for inspecting, analyzing, and merging AI image models (<code>.safetensors</code> checkpoints, LoRAs, and VAEs) one tensor at a time — keeping RAM usage low, model folders strictly read-only, and every merge verifiable before execution.
</p>

<p align="center">
  <a href="#quick-start"><b>Quick Start</b></a> ·
  <a href="#screenshots"><b>Screenshots</b></a> ·
  <a href="docs/USER_GUIDE.md"><b>User Guide</b></a> ·
  <a href="docs/METHODS_AND_PARAMETERS.md"><b>17 Methods</b></a> ·
  <a href="docs/PRACTICAL_RECIPES.md"><b>Recipes</b></a> ·
  <a href="CONTRIBUTING.md"><b>Contributing</b></a>
</p>

---

## Highlights

| Capability | What MergeStudio Does |
| :--- | :--- |
| **Streaming Low-RAM Engine** | Scans hundreds of `.safetensors` files in seconds using header-only reads and streams merges tensor-by-tensor in **FP32** precision powered by [`sd-mecha`](https://github.com/ljleb/sd-mecha). |
| **Read-Only Safety &amp; Atomic Writes** | Never writes inside your model folders. Blocks legacy pickle files (`.ckpt`/`.pt`/`.pth`), validates every layer for `NaN`/`Inf`, and commits finished files atomically into `outputs/`. |
| **Workbench + Visual DAG Sync** | Blend quickly with guided slots and sliders in **Workbench** mode, or switch to the **DAG** node graph for multi-stage pipelines (e.g., SLERP two checkpoints, then bake multiple LoRAs in one pass). |
| **Interactive Block Equalizer** | Paint per-block weight curves directly on the **Graphic EQ** canvas, apply 1-click curve presets, override individual components, and protect sensitive layers with **Safety Locks**. |
| **17 Merge Methods + Fine Control** | Covers Core (`Weighted Sum`, `SLERP`, `NuSLERP`, `Add Difference`, `Task Arithmetic`, `Model Stock`, `Clamp`), Sparse (`TIES`, `DARE-Linear`, `DARE-TIES`, `DELLA`, `Breadcrumbs + TIES`, `SCE`), Spectral (`Frequency Crossover`, `Balance Attention`), and Adapters (`LoRA / Adapter Fold`, `Extract LoRA`). |
| **Multi-LoRA &amp; Cross-Depth Anima** | Bake multiple **LoRA, LoHa, LoKr, or DoRA** adapters with per-adapter strength, component targeting, and bidirectional Anima cross-depth mapping (`Exact` or `Interpolate`). |
| **Standalone VAE Baking &amp; Metadata** | Replace bundled checkpoint VAEs (`SD 1.5`, `SDXL`, `MOSS 5B`) with shape + cosine-similarity verification, strip `model_ema.*` bloat, choose output prefixes (`Auto` / `ComfyUI` / `RAW`), and embed clean `modelspec.*` headers. |
| **Pre-Merge Diagnostics &amp; Previews** | Run **Dry-Run** (key alignment, estimated size, peak RAM, free disk), stream block-by-block **Cosine Analysis** with **Auto-Suggest**, and optionally render side-by-side **ComfyUI** comparison grids. |

---

## Screenshots

<table>
  <tr>
    <td width="50%">
      <img src="docs/assets/screenshots/workbench.png" alt="MergeStudio Workbench View" width="100%" />
      <p align="center"><sub><b>Guided Workbench</b> — Input slots, per-model weight/density sliders, signal mix bar, and bottom status bar</sub></p>
    </td>
    <td width="50%">
      <img src="docs/assets/screenshots/block-equalizer.png" alt="MergeStudio Interactive Block Equalizer" width="100%" />
      <p align="center"><sub><b>Interactive Graphic EQ</b> — Paint per-block schedules directly with curve presets and Safety Locks</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="docs/assets/screenshots/dag-editor.png" alt="MergeStudio Visual DAG Node Graph" width="100%" />
      <p align="center"><sub><b>Visual DAG Editor</b> — Multi-stage checkpoint + multi-LoRA pipelines synchronized with Workbench</sub></p>
    </td>
    <td width="50%">
      <img src="docs/assets/screenshots/diagnostics.png" alt="MergeStudio Dry-Run and Cosine Diagnostics" width="100%" />
      <p align="center"><sub><b>Pre-Merge Diagnostics</b> — Dry-run resource planning and per-block cosine conflict heatmap</sub></p>
    </td>
  </tr>
</table>

---

## Supported Architectures

| Architecture | Model Family | Blocks | Protected by Default (Safety Locks) | Standalone VAE Bake |
| :--- | :--- | :---: | :--- | :---: |
| **Stable Diffusion 1.5** (`SD 1.5`) | SD 1.5 UNet | 26 | VAE (`first_stage_model.*`) | Yes |
| **SDXL 1.0** (`SDXL`) | SDXL Base / Refiner | 20 | VAE (`first_stage_model.*`) | Yes |
| **FLUX.1** (`FLUX.1`) | 19 Double + 38 Single DiT | 57 | Input, Guidance &amp; Final Embedders | External VAE |
| **FLUX.2** (`FLUX.2`) | 8 Double + 48 Single DiT | 56 | Input &amp; Final Projections | External VAE |
| **Anima 2B** (`Anima 2B`) | 28-Block Cosmos-Predict2 DiT | 28 | LLM Adapter, AdaLN, Patch/Time/Pos Embedders | External VAE |
| **Anima 2.9B** (`Anima 2.9B`) | 40-Block Cosmos-Predict2 DiT | 40 | LLM Adapter, AdaLN, Patch/Time/Pos Embedders | External VAE |
| **Anima 3.8B** (`Anima 3.8B`) | 52-Block Cosmos-Predict2 DiT | 52 | LLM Adapter, AdaLN, Patch/Time/Pos Embedders | External VAE |
| **MOSS-Image 5B** (`MOSS 5B`) | 42-Block DiT | 42 | RoPE Buffers, Embedders &amp; Bundled VAE | Yes *(if bundled)* |

> [!TIP]
> **Smart Library Classification:** Point MergeStudio at a single root directory containing checkpoints, LoRAs, VAEs, text encoders, upscalers, and ControlNets. The library automatically separates them into **Ckpts**, **LoRAs**, and **Other**, tags **`V-Pred`** and fine-tune lineages (`Pony`, `Illustrious`, `NoobAI`, `Animagine`), and filters by architecture, precision (`BF16`/`FP16`/`FP8`), and folder.

---

## Quick Start

### Prerequisites
- **Windows 10 or 11**
- **Python 3.12+** — choose **either**:
  - **[uv](https://docs.astral.sh/uv/getting-started/installation/)** *(recommended — installs Python 3.12+ and backend packages fastest)*, **or**
  - **[Standard Python 3.12+](https://www.python.org/downloads/)** *(no `uv` required — launcher automatically creates `backend\.venv` and installs via `pip`)*
- **[Node.js LTS](https://nodejs.org/)** *(includes `npm`)*
- *(Optional)* NVIDIA GPU with CUDA for faster merging (automatically detected for CUDA PyTorch wheels; falls back to CPU otherwise)

### 3-Step Launch
1. **Clone the repository:**
   ```powershell
   git clone https://github.com/Primer0x41/merge-studio.git MergeStudio
   cd MergeStudio
   ```
2. **Configure your read-only model folder(s)** using any of these options:
   - Edit `COMMANDLINE_ARGS` at the top of `run.bat`, **or**
   - Copy `.env.example` to `.env` and set `MERGESTUDIO_MODEL_ROOTS`, **or**
   - Pass `-ModelRoots` directly on the command line.
3. **Run `run.bat`** (double-click or run from PowerShell):
   ```bat
   run.bat -ModelRoots "D:\Models\Checkpoints;D:\Models\LoRAs;D:\Models\VAE"
   ```
   First launch installs backend dependencies (`uv sync` if `uv` is installed, or `python -m venv` + `pip` automatically if `uv` is absent) and frontend packages (`npm install`), then opens **`http://127.0.0.1:7870`**.

<details>
<summary><b>Click to expand: Common Launch Examples &amp; All Launcher Flags</b></summary>

#### Terminal / Shortcut Examples
```bat
:: Load settings from .env (uses .\outputs and .\.runtime by default)
run.bat

:: Point to one or more read-only model folders (separate multiple folders with ;)
run.bat -ModelRoots "D:\Models\Checkpoints"
run.bat -ModelRoots "D:\Models\SDXL;D:\Models\LoRAs;D:\Models\VAE" -OutputDir "D:\Merged"

:: Enable optional ComfyUI Preview Grid
run.bat -ModelRoots "D:\Models" -ComfyUrl "http://127.0.0.1:8188"

:: Custom UI port without auto-opening a browser tab
run.bat -ModelRoots "D:\Models" -Port 7872 -NoBrowser

:: Force standard Python venv + pip (even if uv is installed)
run.bat -UsePip -ModelRoots "D:\Models\Checkpoints"

:: Reuse an existing Python / Conda environment directly (skip creating backend\.venv)
run.bat -Python "C:\Python312\python.exe" -NoVenv -ModelRoots "D:\Models"

:: Display all flags and help
run.bat -Help
```

#### Persistent Setup Inside `run.bat`
Open `run.bat` in Notepad and edit the line near the top:
```bat
set "COMMANDLINE_ARGS=-ModelRoots "D:\Models\Checkpoints;D:\Models\LoRAs;D:\Models\VAE" -OutputDir "D:\Merged""
```

#### Supported Flags
| Flag | What It Sets | Default |
| :--- | :--- | :--- |
| `-ModelRoots <paths>` | One or more read-only model folders (`;` separated; quote paths with spaces) | `.env` or empty |
| `-OutputDir <path>` | Folder where finished merged `.safetensors` files are saved | `.\outputs` |
| `-TempDir <path>` | Temporary staging folder (must stay outside OS Temp &amp; model roots) | `.\.runtime\tmp` |
| `-DataDir <path>` | Local SQLite scan cache, job history, and preview cache | `.\.runtime\data` |
| `-ComfyUrl <url>` | Optional ComfyUI server URL (e.g. `http://127.0.0.1:8188`) | Disabled |
| `-Port <number>` | Shortcut for `-FrontendPort` | `7870` |
| `-FrontendPort <number>` | Web UI port | `7870` |
| `-BackendPort <number>` | API server port | `7871` |
| `-NoBrowser` | Do not open a browser tab automatically on startup | Auto-open enabled |
| `-UsePip` | Force standard Python `venv` + `pip` even when `uv` is installed | Auto (`uv` → `pip`) |
| `-Python <path>` | Explicit Python 3.12+ executable (creates `backend\.venv`, or runs directly with `-NoVenv`) | Auto-detected |
| `-NoVenv` | Run directly in the selected/active Python or Conda environment without creating `backend\.venv` | Disabled |
| `-CpuOnly` | Install CPU-only PyTorch wheels when bootstrapping with `pip` | Auto-detect GPU |
| `-TorchIndexUrl <url>` | Override the PyTorch wheel index URL for `pip` installs (e.g. `cu126`) | `cu128` on NVIDIA |
| `-Help` / `--help` / `-h` | Print CLI help and exit | — |

</details>

---

## Documentation Hub

| Guide | Best For |
| :--- | :--- |
| **[1. Beginner User Guide](docs/USER_GUIDE.md)** | Plain-English merging concepts, setup, full UI tour (Workbench, DAG, Library, Diagnostics, Status Bar, VAE &amp; Metadata), and your first 5-minute merge. |
| **[2. Methods &amp; Parameters Reference](docs/METHODS_AND_PARAMETERS.md)** | Complete reference for all **17 merge algorithms**, **Lambda ($\lambda$)**, every slider/toggle, cross-depth Anima LoRAs, VAE baking, and Safety Locks. |
| **[3. Practical Recipes &amp; Playbooks](docs/PRACTICAL_RECIPES.md)** | Step-by-step recipes: 2-model SLERP, 3-model DARE-TIES, multi-LoRA &amp; cross-depth 2B+2.9B baking, VAE replacement, multi-stage DAGs, and task negation. |
| **[4. UI vs. Engine Explained](docs/UI_VS_ENGINE_EXPLAINED.md)** | Exact mapping from UI controls to the streaming engine: **Lambda ($\lambda$) vs. Alpha ($\alpha$)**, `Normalize`, `Exact` vs. `Interpolate` depth mapping, VAE cosine guard, and preflight checks. |
| **[5. ComfyUI Preview &amp; Troubleshooting](docs/COMFYUI_AND_TROUBLESHOOTING.md)** | Connecting ComfyUI for bundled &amp; standalone DiT previews (`UNET + CLIP + VAE`), plus an FAQ for warnings, blocking errors, and UI scaling. |

---

## Tech Stack

- **Backend:** Python 3.12+, FastAPI, Pydantic v2, PyTorch, Safetensors, SciPy, [`sd-mecha`](https://github.com/ljleb/sd-mecha)
- **Frontend:** React 19, TypeScript, Vite, Tailwind CSS v4, Radix UI, Lucide Icons, `react-resizable-panels`, Zustand, React Flow (`@xyflow/react`)

---

## Contributing &amp; License

- **Contributing:** New architecture YAML profiles, merge methods, documentation, and UI improvements are welcome — see **[CONTRIBUTING.md](CONTRIBUTING.md)**.
- **Local-Only Safety:** MergeStudio binds to localhost (`127.0.0.1`), blocks legacy pickle files (`.ckpt`/`.pt`/`.pth`/`.bin`), and never writes inside your model roots.
- **License:** Released under the **[MIT License](LICENSE)** © 2026 [Primer0x41](https://github.com/Primer0x41).
