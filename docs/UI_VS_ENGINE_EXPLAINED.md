# How the UI Maps to the Engine (Clarifying Common Confusions)

> **Navigation:** [User Guide](./USER_GUIDE.md) · [Methods &amp; Parameters](./METHODS_AND_PARAMETERS.md) · [Practical Recipes](./PRACTICAL_RECIPES.md) · **UI vs. Engine Explained (You are here)** · [ComfyUI &amp; FAQ](./COMFYUI_AND_TROUBLESHOOTING.md)

This page explains **exactly how every MergeStudio UI control translates into the streaming backend engine** so there is zero guesswork when coming from MergeKit, OmniMerge, or ComfyUI merge nodes.

---

## 1. Lambda ($\lambda$) vs. Global Weight ($\alpha$) vs. Global Strength ($\alpha$)

Internally, the streaming schedule engine stores a per-key multiplier called `alpha` (built from the master slider, Block Equalizer, Component Overrides, and Safety Locks). Because that number means different things across algorithm families, the UI adapts its **label, range, and default** automatically:

| Method Family | UI Label | Default &amp; Range | Exact Engine Formula |
| :--- | :--- | :---: | :--- |
| **2-Model Interpolation** (`Weighted Sum`, `SLERP`, `NuSLERP`, `Add Difference`, `Clamp`, `Crossover`, `Balance Attention`, `Extract LoRA`) | **Global Weight ($\alpha$)** | `0.50` (`0.00–1.00`) | `(1 - α) * A + α * B` (or spherical/transfer equivalent) |
| **Task-Vector &amp; Sparse** (`TIES`, `DARE-Linear`, `DARE-TIES`, `DELLA`, `Breadcrumbs + TIES`, `SCE`, `Task Arithmetic`, `Model Stock`) | **Lambda ($\lambda$)** | `1.00` (`0.00–2.00`) | `Base + λ_block * Δ_merged` |
| **Adapter Baking** (`LoRA / Adapter Fold`) | **Global Strength ($\alpha$)** | `1.00` (`0.00–2.00`) | `Base + α_block * sum(w_lora * Δ_lora)` |

- **Smart Switching:** Switching from `SLERP` (still at its `0.50` default) to `TIES` or `DARE-TIES` automatically upgrades the slider to **`Lambda (λ) = 1.00`** so your sparse merge isn't accidentally cut in half. Switching back to `SLERP` from `1.00` restores `0.50`.
- **Per-Block Lambda:** Every block slider in the **Block Equalizer** also expands to `0.00–2.00` when a Lambda or LoRA Fold method is selected, while **Safety Locks** still force `0.00` on protected layers.

---

## 2. How `Per-Model Weight` Interacts With `Normalize`

| Setting | `Model A = 1.0, Model B = 1.0` vs. `Model A = 2.0, Model B = 2.0` |
| :--- | :--- |
| **`Normalize = ON`** *(Default for TIES, DARE, DELLA, Breadcrumbs)* | **Identical output.** Dividing by the sum of agreeing weights ($\sum \|w_i\|$) means only the **ratio** between task models matters (`2.0 : 2.0` is the same 50/50 split as `1.0 : 1.0`). Use **Lambda ($\lambda$)** to scale overall intensity! |
| **`Normalize = OFF`** *(Default for Task Arithmetic)* | **Doubles the strength.** Agreeing deltas sum directly without dividing, so weights act as raw multipliers. |

---

## 3. Default Density vs. Per-Model Density

In `TIES-Merging`, `DARE-Linear`, `DARE-TIES`, `DELLA`, and `Breadcrumbs + TIES`:
- **Algorithm Card (`Default Density` / `Default Keep Density`):** Used as the fallback for any task model whose card says `(default)`.
- **Model Card (`Density`):** Overrides `Default Density` **for that model only** (click **`reset`** to return to inheriting the default).
- When every wired task model has an explicit density set, the UI marks `Default Density` with **`all models overridden`** so you can see immediately that per-model densities are in full control.
- **Note on `DARE-TIES`:** Per-model Density controls each model's **DARE Keep Density**, while **TIES Trim Density** runs afterward across the post-DARE tensors (set `TIES Trim Density = 1.00` to skip double-trimming).

---

## 4. Exact Slot Order Mapping (Workbench ↔ DAG ↔ Engine)

Workbench and DAG share **one live recipe graph**. Wired inputs on the active **Output Merge** node always define what appears in Workbench (so DAG edits, LoRA additions, and disconnects stay 1:1 synced):

| Method(s) | Exact Backend Input Order | What Happens to the `Base` Slot? |
| :--- | :--- | :--- |
| **Weighted Sum**, **SLERP**, **Frequency Crossover**, **Balance Attention**, **Extract LoRA** | `[Model A, Model B]` | **Ignored during merge** (used only for **Analyze Cosine**). |
| **NuSLERP** | `[Model A, Model B]` or `[Model A, Model B, Base]` | Optional — enables task-vector NuSLERP when assigned. |
| **Add Difference** | `[Model A, Model B, Base]` | Subtracted from `Model B` (`A + α * (B - Base)`). |
| **Clamp** | `[Model A, Base, Model B]` | Reference 1 (`A` is clamped between `Base` and `B`). |
| **TIES**, **DARE-Linear**, **DARE-TIES**, **DELLA**, **Breadcrumbs + TIES**, **SCE**, **Task Arithmetic**, **Model Stock** | `[Base, Model A, Model B, Model C, ...]` | **Required Anchor.** Per-model Weight and Density are ignored on `Base` and applied only to task models. |
| **LoRA / Adapter Fold** | `[Base Checkpoint / Merge, Adapter 1, Adapter 2, ...]` | Uses `Model A` (or an upstream Merge node) as the checkpoint; adapters always sort after the checkpoint automatically. |

---

## 5. Anima Cross-Depth LoRA Mapping &amp; Component Targeting

Because Anima 2B (28 blocks), Anima 2.9B (40 blocks), and Anima 3.8B (52 blocks) share compatible hidden dimensions, MergeStudio supports bidirectional cross-depth Anima LoRA baking directly inside `LazyAdapterDeltaMapping`:
- **`Exact` (Default):** Maps `blocks.0..N-1` 1:1 from the bottom up and leaves unmatched upper target blocks untouched. Lowest risk of over-stylizing late layers.
- **`Interpolate`:** Maps each target block `i` in `0..M-1` to `round(i / (M - 1) * (N - 1))` so all target blocks receive adapter deltas smoothly from early structure through late detail (works both upward e.g. `2B → 2.9B/3.8B` and downward e.g. `2.9B → 2B`).
- **Per-LoRA Target Components:** Restricts which architecture component patterns (e.g., `dit_blocks`, `unet`, `clip_l`, `clip_g`) a specific LoRA can touch. Global **Safety Locks** still take precedence (for example, `LLM Adapter` stays locked to Base unless **Override locks** is explicitly checked).
- **Preflight Shape Validation:** During **Validate**, MergeStudio checks LoRA linear/conv input-output dimensions directly from headers and hard-blocks mismatched dimensions (`adapter_shape_mismatch`) before execution.

---

## 6. Standalone VAE Baking, Preflight Checks &amp; Output Hygiene

- **Standalone VAE Baking (`VAE` popover):**
  - Maps both `first_stage_model.*` / `vae.*` prefixed VAEs and bare standalone VAE files (`encoder.conv_in.weight`, etc.) onto the checkpoint's bundled VAE keys during streaming write.
  - On **SDXL** and **SD 1.5**, compares weight cosine similarity against the anchor checkpoint's VAE (`>= 0.80` floor) so an SD 1.5 VAE (which has identical shapes to SDXL's VAE!) cannot be baked into an SDXL checkpoint by accident unless you explicitly check **Override VAE cosine similarity guard**.
  - On standalone DiT checkpoints (**Anima**, **FLUX**), VAE baking is disabled/blocked because those checkpoints do not bundle a VAE. Switching architectures automatically clears any previously selected replacement VAE.
- **Prediction-Type &amp; Lineage Preflight:**
  - **Blocked (`prediction_type_mismatch`):** Mixing `epsilon` and `v_prediction` checkpoints is hard-blocked before execution.
  - **Warning (`lineage_tag_interference`):** Mixing `Pony` + `Illustrious` SDXL checkpoints warns unless `CLIP-L` and `OpenCLIP-G` Component Overrides are set to `0.00`.
  - **Warning (`anima_fp16_risk`):** Selecting `FP16` output on Anima warns about GELU overflow and recommends `BF16`.
- **Automatic Key-Prefix Alignment (`net.` ↔ `model.diffusion_model.`):**
  - Transparently aligns matching keys across differing prefixes at zero extra RAM cost. Small unshared fixed buffers (such as the 3 `pos_embedder.*` buffers in 928-key Anima bases vs. 925-key fine-tunes) pass through untouched from Base.
- **EMA Stripping, Output Prefix, DiT Omit, LLM Adapter &amp; NaN Healing:**
  - **`Preserve Base LLM Adapter`** (`ON` by default on Anima) keeps `llm_adapter_lock` keys at `alpha = 0.0` (Base pass-through) inside `schedules.py`. Unchecking it selectively unlocks `llm_adapter.*` while keeping AdaLN and Embedders locked; enabling global **Override locks** unlocks all protected layers.
  - **`DARE-TIES Rescale Mode`** switches post-dropout rescaling inside `tier1_sparse.py` between **`analytical`** (`1 / density`) and **`l1_norm`** (`‖Δ‖₁ / ‖Δ_kept‖₁` mergekit-style magnitude preservation).
  - **`DiT Transformer (Merge / Omit)`** (`Merge` by default) filters out DiT transformer component keys (`dit_blocks`, `double_stream`, `single_stream`) inside `_StreamingSafetensorsWriter` when set to **`Omit`**.
  - **`Output Prefix (Auto / ComfyUI / RAW)`** rewrites diffusion root prefixes on output keys during streaming write on top of `prefix_remap.split_root_prefix` (`ComfyUI` → `model.diffusion_model.*`, `RAW` → bare stripped keys, `Auto` → anchor's native prefix).
  - **`Strip EMA`** (`ON` by default) skips `model_ema.*` weights during streaming write.
  - **`Heal NaN/Inf`** (`OFF` by default) replaces any non-finite merged positions with the anchor checkpoint's values and clamps to FP16 bounds instead of aborting.
  - Clean source metadata is preserved (skipping bloated `prompt`/`workflow` graphs), `modelspec.baked_loras` and `modelspec.baked_vae` are recorded automatically, and user `Meta` fields overlay `modelspec.*`.

---

## 7. Asset Classification &amp; Blocked Formats

| Library Tab | Asset Types Included | Can Be Used In MergeStudio? |
| :--- | :--- | :--- |
| **Ckpts** | Valid `.safetensors` checkpoints matching one of the 8 profiles | Yes — Checkpoint merge slots &amp; DAG |
| **LoRAs** | Valid `.safetensors` LoRA, LoHa, LoKr, and DoRA adapters | Yes — **LoRA / Adapter Fold** (including cross-depth Anima) |
| **Other** | Standalone **VAEs**, Text Encoders, Upscalers, ControlNets, blocked files | **VAEs:** Yes, via Execution Dock **`VAE`** picker for bundled checkpoints. Others: filtered safely out of merge slots. |

### Blocked Formats (By Design)
- **Pickle files (`.ckpt`, `.pt`, `.pth`, `.bin`):** Permanently blocked for security and RAM safety — convert to `.safetensors` first.
- **GGUF quantized models (`.gguf`):** Indexed for visibility, blocked from direct streaming merge.
- **Multi-shard checkpoints (`model-00001-of-00003.safetensors`):** Consolidate shards into a single `.safetensors` file before merging.
- **INT8 ConvRot &amp; mixed Fused/Unfused QKV layouts:** Blocked during validation to prevent silent weight corruption.
