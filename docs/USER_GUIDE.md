# MergeStudio Beginner User Guide

> **Navigation:** **User Guide (You are here)** · [Methods &amp; Parameters](./METHODS_AND_PARAMETERS.md) · [Practical Recipes](./PRACTICAL_RECIPES.md) · [UI vs. Engine Explained](./UI_VS_ENGINE_EXPLAINED.md) · [ComfyUI &amp; FAQ](./COMFYUI_AND_TROUBLESHOOTING.md)

Welcome to **MergeStudio**! This guide assumes **zero coding or machine-learning background**. Everything is explained in plain English so you can start safely blending checkpoints, baking LoRAs, and swapping VAEs right away.

---

## 1. Model Merging in Plain English

If you have never merged AI models before, these seven concepts explain 95% of what happens behind the scenes:

### 1. What is a Checkpoint?
An AI image model (checkpoint) is a `.safetensors` file filled with millions of numbers called **weights**, organized into stacked layers called **blocks** (early blocks handle big shapes and composition; later blocks handle textures, colors, and brushwork). Merging blends these weights to combine strengths from multiple models into one new `.safetensors` file.

### 2. What is a Base Model vs. a Fine-Tune (and a "Task Vector")?
- A **Base model** is the common parent (for example, `Base_Model.safetensors`).
- **Fine-tunes** are models trained on top of that base (for example, one trained on painterly styles and another trained on crisp lighting).
- A **Task Vector** (or **Delta**) is the difference between a fine-tune and its Base (`Fine-Tune − Base`) — everything the fine-tune learned. Smart multi-model methods like **TIES** and **DARE-TIES** trim noise and resolve clashes across deltas before adding them back onto Base.

### 3. Why FP32 Math Precision?
Checkpoints are usually stored in compact 16-bit (`BF16` / `FP16`) or 8-bit (`FP8`) formats to save disk space. Doing blend math directly in low precision can introduce rounding noise or invalid (`NaN` / `Inf`) numbers that ruin images. MergeStudio automatically promotes every tensor to **32-bit floating point (`FP32`)** during math, checks finiteness on every key, and only converts to your chosen output format when writing the file.

### 4. What is Streaming RAM Safety?
Instead of loading three 6 GB models into RAM at once, MergeStudio:
- Reads **only tiny file headers** when scanning your library.
- Computes diagnostics and merges **one tensor key at a time**.
- Writes to a hidden `.tmp` file first and renames it to your final filename only after the last tensor succeeds — so a cancelled or failed merge never leaves a corrupt file behind.

### 5. Why Are Some Layers Locked ("Safety Locks")?
Every architecture has sensitive interface layers:
- **VAE** (`SD 1.5`, `SDXL`, bundled `MOSS 5B`) — converts latents into pixels; blending two VAEs causes washed-out colors or black/NaN images. *(If you want a different VAE, use the **VAE** picker in the Execution Dock to bake a clean standalone VAE instead of blending two VAEs.)*
- **LLM Adapter &amp; AdaLN** (`Anima 2B / 2.9B / 3.8B`) — connects your text prompt to the image transformer; blending it hurts prompt adherence.
- **RoPE Buffers** (`MOSS 5B`) — positional frequency buffers; blending collapses geometry.
- **Input / Output / Time / Guidance Embedders** (`FLUX`, `Anima`, `MOSS`) — model entry/exit projections.

MergeStudio automatically locks these **Protected Keys** so they copy cleanly from your anchor model.

### 6. Automatic Key-Prefix Alignment &amp; Cross-Depth Anima LoRAs
- **Prefix Alignment:** If one checkpoint uses `net.blocks.0...` and a fine-tune uses `model.diffusion_model.blocks.0...`, MergeStudio detects and aligns them automatically on the fly.
- **Cross-Depth Anima LoRAs:** Anima 2B (28 blocks), 2.9B (40 blocks), and 3.8B (52 blocks) share compatible hidden dimensions. You can bake Anima LoRAs across depths (for example, 2B LoRAs into 2.9B/3.8B, or 2.9B LoRAs into 2B) using either **`Exact`** (applies bottom-up blocks `0..N-1`) or **`Interpolate`** (stretches or compresses adapter blocks evenly across all target blocks).

### 7. Prediction Objectives (`Epsilon` vs. `V-Pred`) &amp; Lineages
Checkpoints trained with **epsilon-prediction** cannot be merged with **v-prediction** checkpoints — doing so mathematically breaks the model. MergeStudio inspects headers automatically, tags **`V-Pred`** and fine-tune lineages (**`Pony`**, **`Illustrious`**, **`NoobAI`**, **`Animagine`**) in the Model Library, blocks incompatible prediction mixes during validation, and warns when blending Pony + Illustrious text encoders.

---

## 2. Installation &amp; Launching

### One-Time Prerequisites (Windows 10 / 11)
1. **Python 3.12+ — choose EITHER `uv` (recommended) OR standard Python:**
   - **Option 1 — `uv` *(Recommended, fastest first-run setup)*:** Automatically downloads Python 3.12+ and backend packages. Open PowerShell and run:
     ```powershell
     powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
     ```
   - **Option 2 — Standard Python 3.12+ *(No `uv` needed)*:** Already have Python 3.12+ installed, or prefer standard `venv` + `pip`? Download from [python.org](https://www.python.org/downloads/) (check **"Add python.exe to PATH"**) or run:
     ```powershell
     winget install Python.Python.3.12
     ```
     When `uv` is not installed, `run.bat` automatically creates `backend\.venv` with your system Python and installs packages via `pip` (automatically selecting CUDA PyTorch wheels if an NVIDIA GPU is detected).
2. **Install Node.js LTS** (includes `npm` for the web UI):
   Download from [nodejs.org](https://nodejs.org/) or run in PowerShell:
   ```powershell
   winget install OpenJS.NodeJS.LTS
   ```
3. *(Optional)* An **NVIDIA CUDA GPU** accelerates merges. CPU mode works automatically if no CUDA GPU is found.

### Three Ways to Launch MergeStudio

<details open>
<summary><b>Option A — Edit <code>run.bat</code> once, then double-click anytime (Easiest)</b></summary>

1. Right-click **`run.bat`** in your MergeStudio folder → **Edit** (Notepad).
2. Set `COMMANDLINE_ARGS` near the top to your model folder(s) (separate multiple folders with `;`):
   ```bat
   set "COMMANDLINE_ARGS=-ModelRoots "D:\Models\Checkpoints;D:\Models\LoRAs;D:\Models\VAE" -OutputDir "D:\Merged""
   ```
3. Save and double-click **`run.bat`**.
4. Wait for first-run setup to finish (`uv sync` — or automatic `venv` + `pip` if using standard Python — plus `npm install`). Your browser opens **`http://127.0.0.1:7870`**.
5. Keep the launcher console open while merging. Press **`Ctrl+C`** or close it when finished.

</details>

<details>
<summary><b>Option B — Configure with a <code>.env</code> file</b></summary>

1. Copy **`.env.example`** and rename the copy to **`.env`** in the MergeStudio root folder.
2. Edit `.env` with your paths:
   ```env
   MERGESTUDIO_MODEL_ROOTS="D:/Models/Checkpoints;D:/Models/LoRAs;D:/Models/VAE"
   MERGESTUDIO_OUTPUT_DIR="./outputs"
   MERGESTUDIO_TEMP_DIR="./.runtime/tmp"
   MERGESTUDIO_DATA_DIR="./.runtime/data"
   MERGESTUDIO_DEFAULT_DEVICE="auto"
   MERGESTUDIO_COMFYUI_URL="http://127.0.0.1:8188"
   ```
3. Double-click **`run.bat`** with no extra arguments.

</details>

<details>
<summary><b>Option C — Command Line or Windows Shortcut</b></summary>

Pass flags directly from PowerShell / Command Prompt (or append them to a Windows Shortcut's **Target** field). Direct CLI flags override `COMMANDLINE_ARGS` and `.env`:
```bat
run.bat -ModelRoots "D:\My Models\Checkpoints" -OutputDir "D:\Merged" -ComfyUrl "http://127.0.0.1:8188"
run.bat -ModelRoots "D:\Models" -Port 7872 -NoBrowser

:: Optional Python runtime overrides (standard pip, custom Python/Conda, or CPU-only)
run.bat -UsePip -ModelRoots "D:\Models"
run.bat -Python "C:\Python312\python.exe" -NoVenv -ModelRoots "D:\Models"
run.bat -UsePip -CpuOnly -ModelRoots "D:\Models"
```

</details>

---

## 3. Complete Interface Tour

MergeStudio uses a responsive 3-pane workstation layout with a **Top Header**, a bottom **Execution Dock**, and a compact **Status Bar** along the bottom edge. Both sidebars toggle open/closed, switch automatically to slide-over drawers on narrow windows (`< 1180px`), and all menus/popovers close cleanly with **`Escape`** or clicking outside.

### A. Top Header
| Control | What It Does |
| :--- | :--- |
| **Library Toggle** (left icon) | Shows or hides the left model library sidebar. |
| **ARCH Selector** | Picks the target architecture (`SD 1.5`, `SDXL`, `FLUX.1`, `FLUX.2`, `Anima 2B / 2.9B / 3.8B`, `MOSS 5B`). Automatically filters compatible models, loads the right block count, and activates the right Safety Locks. |
| **Workbench \| DAG Switch** | Switches between the guided **Workbench** form and the visual **DAG** node graph on the exact same live recipe. |
| **UI Scale** (`90%`–`140%`) | Tunes text and layout size for 1080p, 1440p (2K), or 4K monitors without distorting mouse coordinates. Saved automatically. |
| **Import / Export** | Save your recipe as **Recipe JSON** (`.mergestudio.json`) or **`sd-mecha` Text** (`.mecha`), or reload a saved recipe later. |
| **Undo / Redo / Reset** (`Ctrl+Z` / `Ctrl+Shift+Z`) | Steps backward/forward through up to 60 recipe changes, or resets the entire workspace (both DAG and Workbench) in one click — fully undoable via `Ctrl+Z` — without touching your scanned Model Library or Job Queue. |
| **Sound Toggle** (speaker icon) | Mutes or unmutes the subtle Web Audio UI feedback sounds (saved across sessions). |
| **Optics** | Opens the optional **ComfyUI Preview Grid** modal. |
| **Inspector Toggle** (right icon) | Shows or hides the right **Node / Netscan / Queue** panel (with live error/warning/job count badges when collapsed). |

### B. Left Sidebar — Model Library
- **Rescan:** Re-indexes your configured read-only folders into the local SQLite header cache and automatically prunes deleted files.
- **Asset Type Tabs:** **Ckpts** (mergeable checkpoints), **LoRAs** (LoRA/LoHa/LoKr/DoRA adapters), **Other** (standalone VAEs, Text Encoders, Upscalers, ControlNets, blocked pickle files), and **All**.
- **Match vs. All Toggle:** **Match** shows checkpoints for the active architecture *and* all same-family Anima LoRAs (marking cross-depth LoRAs with a cyan **`2B → 2.9B`** badge).
- **Badges:** Checkpoints display architecture (`Anima 2.9B`, `SDXL`, `SD 1.5`, `FLUX.1`, `MOSS 5B`), precision (`BF16`/`FP16`/`FP8`), **`V-Pred`** (when v-prediction), and lineage tags (`Pony`, `Illustrious`, `NoobAI`, `Animagine`).
- **Facet Dropdowns (`Arch`, `Dtype`, `Folder`):** Narrow large libraries quickly.
- **Quick-Assign Buttons:** In **Workbench** mode, click **`Base`**, **`A`**, **`B`**, **`+`**, or **`+ LoRA`** (or drag cards onto slots). In **DAG** mode, click **`+ Add to DAG`** or drag cards directly onto the canvas.

### C. Center Stage — Workbench Mode vs. DAG Mode

#### Workbench Mode (Fastest for Standard Merges &amp; LoRA Baking)
1. **Input Slots:** Cards for **Base**, **Model A**, **Model B** (or **Adapter 1** in LoRA Fold mode), plus **`+ Add Task Model`** / **`+ Add LoRA`**.
   - Task-model cards reveal inline **Weight** (`-2.0` to `+2.0`, bipolar center-zero slider) and **Density** (`0.0` to `1.0`) sliders on multi-model methods.
   - LoRA cards reveal **Strength** (`-2.0` to `+2.0`), an automatic **`Depth Map` (`Exact` | `Interpolate`)** toggle whenever an Anima LoRA's block depth differs from the checkpoint, and a collapsible **`Targets`** selector to restrict which components that LoRA touches.
2. **Merge Algorithm Card:** Four color-coded category tabs — **Core** (Indigo), **Sparse** (Cyan), **Spectral** (Magenta), and **Adapters** (Amber) — plus method parameters. When every task model has its own Density set, `Default Density` displays an **`all models overridden`** badge.
3. **Block Equalizer Card:**
   - **Contextual Master Slider:** Automatically adapts to your method — **`Global Weight (α)`** (`0.00–1.00`, default `0.50`) on 2-model interpolation, **`Lambda (λ)`** (`0.00–2.00`, default `1.00`) on task-vector/sparse methods, and **`Global Strength (α)`** (`0.00–2.00`, default `1.00`) on `LoRA / Adapter Fold`.
   - **Curve Presets &amp; Live Preview:** 1-click curves (`Flat`, `Ramp Up`, `Ramp Down`, `U-Curve`, `Preserve Early`, `Style Late`) with a live curve preview even while collapsed.
   - **Components &amp; Interactive Graphic EQ:** Expand to paint per-block schedules directly by dragging across the **Graphic EQ** canvas (hold `Shift` for `0.05` snapping, `Alt+Click` a bar to reset) or switch to **Sliders** mode for individual block tuning.
   - **Safety Locks Row:** Shows protected layers plus **Preserve Base LLM Adapter** *(Anima)*, **Allow rescaled FP16**, and **Override locks**.

#### DAG Mode (Best for Multi-Stage Pipelines)
- **Floating Toolbar:** **`+ Model`**, **`+ LoRA`**, **`+ Merge Node`**, and **`Auto Layout`**.
- **Color-Coded Role Cards:** Wired models automatically display their role (`BASE ANCHOR`, `TASK 1`, `TASK 2`, `MODEL A`, `MODEL B`), and cross-depth LoRAs show `2B → 2.9B` + `exact`/`interp` tags.
- **Aligned Input Ports:** Every Merge node has dedicated per-row left ports plus `+ CONNECT INPUT`. Checkpoints automatically sort ahead of adapters when wired into a `LoRA / Adapter Fold` node.
- **Docked Node Tab:** Click any node to open the **Node** tab in the right sidebar for full weight/density, depth-mapping, target-component, input-order (`↑` / `↓` / `×`), and parameter editing.

### D. Right Sidebar — Node, Netscan &amp; Queue
- **Node Tab** *(DAG mode)*: Full inspector for the selected Checkpoint, LoRA, or Merge node.
- **Netscan Tab (Diagnostics):** **Run Dry-Run** (matched keys, output size, peak RAM, locked keys, free disk), **Analyze Cosine** (block-by-block cosine similarity heatmap + **`Auto-Suggest`**), and all validation errors/warnings using friendly filenames.
- **Queue Tab (Job Queue):** Live key progress bar, percentage, ETA, current key, **Cancel**, and recent job history with **Copy error**.

### E. Bottom Bar — Execution Dock &amp; Status Bar
- **Out:** Output filename (saved to `outputs/`; `.safetensors` appended automatically if omitted).
- **Output Dtype:** `BF16`, `FP16`, `FP32`, `FP8_E4M3FN`, or `FP8_E5M2`. *(Recommended: **`BF16`** for Anima/FLUX/MOSS and modern SDXL; **`FP16`** for SD 1.5 and classic SDXL.)*
- **VAE Popover:** Select any indexed `.safetensors` VAE to bake into bundled architectures (`SD 1.5`, `SDXL`, bundled `MOSS 5B`), plus an **Override VAE cosine similarity guard** toggle when needed. *(Disabled automatically on standalone DiT architectures like Anima/FLUX.)*
- **Meta Popover:** Toggle **Strip EMA weights (`model_ema.*`)**, **Embed recipe metadata**, **Heal NaN/Inf values (opt-in)**, **Output Prefix (`Auto` / `ComfyUI` / `RAW`)**, **DiT Transformer (`Merge` / `Omit`)** *(on DiT architectures)*, and optional ModelSpec header fields (**Title**, **Author**, **Version**, **License**, **Description**).
- **Device (`AUTO` / `CUDA` / `CPU`), Status Pill, Validate &amp; Execute Merge:** Busy guards prevent overlapping Validate / Dry-Run / Cosine / Merge actions while work is in flight.
- **Bottom Status Bar:** Displays live backend status, detected GPU (or CPU), installed `sd-mecha` version, active architecture, and output folder path.

---

## 4. Your First Merge in 5 Minutes

1. **Launch MergeStudio** via **`run.bat`** and wait for `http://127.0.0.1:7870`.
2. **Pick Your Architecture** in the top **Arch** dropdown (e.g., `SDXL 1.0` or `Anima 2.9B`).
3. **Rescan &amp; Assign Two Checkpoints:** Click **Rescan** in **Model Library**, ensure **Ckpts** + **Match** are active, then click **`A`** on your primary checkpoint and **`B`** on your secondary checkpoint.
4. **Choose a Clean Starter Method:** Under **Merge Algorithm → Core**, pick **SLERP**. Under **Block Equalizer**, set **Global Weight ($\alpha$) = `0.50`** (or click **Style Late** to keep Model A's composition while pulling Model B's style).
5. **Validate &amp; Dry-Run:** Click **Validate**, then **Run Dry-Run** in Diagnostics to confirm matched keys and free disk space.
6. **Execute:** Enter an output name in **Out** (e.g., `my_first_slerp.safetensors`), choose **`BF16`** (or `FP16`), leave Device on **`AUTO`**, and click **Execute Merge**.
7. Once **Job Queue** reports **`SUCCEEDED`**, load your new `.safetensors` file from `outputs/` in ComfyUI, Forge, or Automatic1111!

---

## Where to Go Next

- Every algorithm &amp; parameter in detail → **[Methods &amp; Parameters Reference](./METHODS_AND_PARAMETERS.md)**
- Copy-ready recipes (DARE-TIES, 2B+2.9B LoRA baking, VAE baking, multi-stage DAGs) → **[Practical Recipes &amp; Playbooks](./PRACTICAL_RECIPES.md)**
- How UI controls map to the streaming engine → **[UI vs. Engine Explained](./UI_VS_ENGINE_EXPLAINED.md)**
- ComfyUI Preview Grid &amp; troubleshooting → **[ComfyUI &amp; Troubleshooting FAQ](./COMFYUI_AND_TROUBLESHOOTING.md)**
