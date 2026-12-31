# ComfyUI Preview Grid &amp; Troubleshooting FAQ

> **Navigation:** [User Guide](./USER_GUIDE.md) · [Methods &amp; Parameters](./METHODS_AND_PARAMETERS.md) · [Practical Recipes](./PRACTICAL_RECIPES.md) · [UI vs. Engine Explained](./UI_VS_ENGINE_EXPLAINED.md) · **ComfyUI &amp; FAQ (You are here)**

---

## 1. Optional ComfyUI Preview Grid Setup

MergeStudio works 100% offline without ComfyUI. If you run a local **ComfyUI** server, you can connect it to render side-by-side **Model A vs. Model B vs. Merged** comparison grids inside MergeStudio using the exact same prompt, seed, sampler, and resolution.

### Step 1 — Connect ComfyUI
Launch MergeStudio with `-ComfyUrl` (or set `MERGESTUDIO_COMFYUI_URL` in `.env`):
```bat
run.bat -ModelRoots "D:\Models" -ComfyUrl "http://127.0.0.1:8188"
```
Ensure ComfyUI is running and can see both your input checkpoints and MergeStudio's `outputs/` folder (e.g., via ComfyUI's `extra_model_paths.yaml`).

### Step 2 — Choose the Right Loader Mode Inside the Preview Modal
Click **Optics** in the top header. The status badge shows **`Connected`** when ComfyUI responds.

| Architecture Type | Loader Mode to Select | What Else to Fill In |
| :--- | :--- | :--- |
| **SD 1.5**, **SDXL** *(bundled checkpoints)* | **Standard Checkpoint** (`CheckpointLoaderSimple`) | Prompt, negative prompt, steps, CFG, sampler, seed, and resolution. |
| **Anima 2B / 2.9B / 3.8B**, **FLUX.1 / FLUX.2**, **MOSS 5B** *(standalone diffusion weights)* | **UNET + CLIP + VAE** (`UNETLoader` + `CLIPLoader` + `VAELoader`) | Exact **CLIP Filename**, **CLIP Type**, and **VAE Filename** as listed in ComfyUI's `text_encoders/` and `vae/` folders. |

### Step 3 — Inspect Results
- Click **Run Compare** and use `Fit`, `100%`, `150%`, or `200%` zoom to inspect fine details.
- **Automatic VRAM Protection:** While a CUDA merge job is running, MergeStudio temporarily blocks preview requests (`HTTP 409`) so ComfyUI and the merger never fight over GPU VRAM.

---

## 2. Troubleshooting FAQ

<details open>
<summary><b>My merge shows "Auto-aligning key prefix" and "3 key(s) are not shared" — is that an error?</b></summary>

No — both are normal **amber informational warnings** and do not block merging.
- **Auto-aligning key prefix (`'model.diffusion_model.' -> 'net.'`):** Your checkpoints use different internal key prefixes, and MergeStudio aligned them automatically so every shared layer blends properly.
- **3 unshared keys (`pos_embedder.*`):** Fixed positional-encoding buffers present in 928-key Anima bases and omitted in 925-key fine-tunes. They pass through safely untouched from Base.

</details>

<details>
<summary><b>Can I bake a 2B Anima LoRA and a 2.9B Anima LoRA together into a 2.9B checkpoint?</b></summary>

Yes! Under **Anima 2.9B**, the **Match** filter automatically displays both native 2.9B LoRAs and cross-depth 2B LoRAs (tagged **`2B → 2.9B`**). Add both to **LoRA / Adapter Fold** and pick **`Exact`** (bottom-up blocks `0..27`) or **`Interpolate`** (stretch across all 40 blocks) on the 2B LoRA card or DAG **Node** inspector. Validation displays an informational `anima_depth_mapping` notice and lets you merge normally.

</details>

<details>
<summary><b>How do I push TIES / DARE-TIES strength above 1.0 (Lambda &gt; 1.0)?</b></summary>

Drag the **`Lambda (λ)`** slider in the **Block Equalizer** (or the `λ` slider on your DAG Merge node) directly above **`1.00`** — it supports **`0.00` to `2.00`** natively. Values between `1.05` and `1.35` gently amplify fine-tune character; extreme values near `2.00` can over-bake.

</details>

<details>
<summary><b>Why did changing Per-Model Weights from <code>1.0 / 1.0</code> to <code>2.0 / 2.0</code> make no difference?</b></summary>

Because **`Normalize`** is **`ON`** by default in TIES / DARE / DELLA / Breadcrumbs. With `Normalize ON`, weights act as relative shares (`2.0 : 2.0` is the same 50/50 split as `1.0 : 1.0`). To adjust the balance between models, give them *different* weights (e.g., `1.00` vs. `0.50`); to scale total intensity up or down, adjust **`Lambda (λ)`**.

</details>

<details>
<summary><b>Why is the <code>VAE</code> button disabled or why did VAE validation block my merge?</b></summary>

- **Button disabled (`vae_not_bundled`):** Architectures like **Anima 2B / 2.9B / 3.8B** and **FLUX.1 / FLUX.2** are standalone diffusion transformers without a bundled VAE — load your VAE externally in ComfyUI/Forge instead.
- **`vae_cosine_mismatch` (Blocked):** On SDXL and SD 1.5, MergeStudio compares weight cosine similarity (`>= 0.80` floor) to stop you from accidentally baking an SD 1.5 VAE into an SDXL checkpoint (which have identical tensor shapes). If you are deliberately baking an unusual custom VAE, open the **`VAE`** popover and check **Override VAE cosine similarity guard**.

</details>

<details>
<summary><b>Validation says "Blocked" — what do the most common blocking errors mean?</b></summary>

| Blocking Error | Cause &amp; Fix |
| :--- | :--- |
| **`prediction_type_mismatch`** | You mixed an `epsilon`-prediction checkpoint with a `v-prediction` (`V-Pred`) checkpoint. Blending incompatible noise objectives produces broken images; keep all inputs on the same prediction objective. |
| **`adapter_shape_mismatch`** | Selected LoRA has tensor dimensions that do not match the target checkpoint (e.g., an SDXL LoRA wired onto an Anima checkpoint). |
| **`cross_family_mismatch` / `cross_size_anima_mismatch`** | You mixed incompatible checkpoints (e.g., Anima 2B checkpoint with Anima 2.9B checkpoint, or SDXL with SD 1.5). *(Note: cross-depth Anima **LoRAs** are allowed, but checkpoints must match exact depth.)* |
| **`vae_cosine_mismatch` / `vae_shape_mismatch`** | Selected standalone replacement VAE doesn't match the checkpoint's VAE architecture. |
| **`pickle_blocked` (`.ckpt`/`.pt`/`.pth`)** | Legacy PyTorch pickle files are blocked for security and RAM safety. Convert to `.safetensors` first. |
| **`gguf_blocked` / `sharded_checkpoint_unsupported`** | Convert GGUF or consolidate multi-part safetensors shards into a single `.safetensors` file before merging. |
| **`rescaled_fp16_blocked`** | Checkpoint header carries `modelspec.fp16_rescaled`. Check **Allow rescaled FP16** in the Safety Locks bar only if you intentionally want to merge it (avoid chaining rescaled FP16 through multi-hop merges). |
| **`zero_overlapping_keys`** | The selected checkpoints have incompatible internal structures even after prefix alignment. |

</details>

<details>
<summary><b>What do the informational amber warnings mean (Pony + Illustrious, Anima FP16, LLM Adapter, DiT Omit, Output Prefix)?</b></summary>

- **`lineage_tag_interference`:** Pony and Illustrious use incompatible text-encoder tag spaces. Open **Block Equalizer → Components** and set **CLIP-L** and **OpenCLIP-G** to **`0.00`** so only the UNet merges while text conditioning stays clean.
- **`anima_fp16_risk`:** Anima DiT activations can overflow FP16's dynamic range during inference/saving and produce NaNs. Switch **Output Dtype** in the Execution Dock to **`BF16`**.
- **`llm_adapter_merge_enabled`:** You unchecked **Preserve Base LLM Adapter** on an Anima recipe, so `llm_adapter.*` weights will blend instead of staying locked to Base.
- **`dit_transformer_omitted`:** **DiT Transformer** is set to **`Omit`** (in Execution Dock → **Meta** or the DAG Output Merge inspector), so DiT transformer block weights will be excluded from the output file.
- **`output_prefix_override`:** **Output Prefix** is set to **`ComfyUI`** (`model.diffusion_model.*`) or **`RAW`** (bare stripped keys) instead of **`Auto`**. Use **`ComfyUI`** if your loader expects `model.diffusion_model.` prefixes on a bare or `net.`-prefixed Anima/DiT checkpoint.

</details>

<details>
<summary><b>My newly downloaded checkpoints, LoRAs, or VAEs don't appear.</b></summary>

1. Click **Rescan** at the top of **Model Library**. *(Cache updates automatically when new metadata fields are introduced.)*
2. Check the **Ckpts / LoRAs / Other / All** tabs and the **Match | All** toggle. Standalone VAEs appear under **Other** and inside the Execution Dock **`VAE`** picker.
3. Verify the folder is listed in `-ModelRoots` (or `MERGESTUDIO_MODEL_ROOTS` in `.env`).

</details>

<details>
<summary><b>The interface text looks too small (2K / 4K) or cramped on a smaller window.</b></summary>

- Use the **UI** scale dropdown in the top header (`90%`, `100%`, `115%`, `125%`, `140%`).
- Toggle either sidebar closed via the left/right sidebar icons in the top header. On narrower windows (`< 1180px`), both sidebars automatically act as slide-over drawers. Press **`Escape`** or click outside to close any open picker or popover.

</details>

<details>
<summary><b>How do I clear old Job Queue history or reset the Model Library cache?</b></summary>

1. Close `run.bat`.
2. Open `.runtime\data\` inside your MergeStudio folder:
   - Delete **`jobs.json`** to clear Job Queue history.
   - Delete **`models.sqlite`** (then click **Rescan** after restarting) to rebuild the scan index from scratch.
3. Relaunch `run.bat`. *(Your models and finished checkpoints in `outputs/` are never affected.)*

</details>

<details>
<summary><b>Launcher says port <code>7870</code> or <code>7871</code> is unavailable or in use.</b></summary>

By default, `run.bat` automatically switches to the next available local port if `7870` or `7871` is busy or reserved by Windows. You can also close any previous `run.bat` console window or pick explicit ports:
```bat
run.bat -FrontendPort 7872 -BackendPort 7873
```

</details>

<details>
<summary><b>I already have Python installed and don't want to use <code>uv</code> (or I use Conda / a custom venv / CPU-only PyTorch).</b></summary>

`uv` is optional — MergeStudio works natively with standard **Python 3.12+ (`venv` + `pip`)**:
- **Automatic fallback:** If `uv` is not installed, `run.bat` automatically finds Python 3.12+ (skipping Microsoft Store stubs), creates `backend\.venv`, and installs `backend\requirements.txt` via `pip` with CUDA 12.8 PyTorch wheels when an NVIDIA GPU is detected.
- **Force standard `pip` even if `uv` is installed:**
  ```bat
  run.bat -UsePip -ModelRoots "D:\Models"
  ```
- **Reuse an existing Python or Conda environment without creating `backend\.venv`:**
  ```bat
  run.bat -Python "C:\Path\To\python.exe" -NoVenv -ModelRoots "D:\Models"
  ```
- **CPU-only or custom CUDA wheel index (e.g. older drivers needing `cu126`):**
  ```bat
  run.bat -UsePip -CpuOnly -ModelRoots "D:\Models"
  run.bat -UsePip -TorchIndexUrl "https://download.pytorch.org/whl/cu126" -ModelRoots "D:\Models"
  ```
- You can also set `MERGESTUDIO_USE_PIP`, `MERGESTUDIO_PYTHON`, `MERGESTUDIO_NO_VENV`, `MERGESTUDIO_CPU_ONLY`, or `MERGESTUDIO_TORCH_INDEX_URL` in `.env` (see `.env.example`). If you ever want to switch Python versions inside `backend\.venv`, delete the `backend\.venv` folder and relaunch `run.bat`.

</details>
