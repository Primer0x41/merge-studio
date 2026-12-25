# Merge Methods &amp; Parameters Reference

> **Navigation:** [User Guide](./USER_GUIDE.md) · **Methods &amp; Parameters (You are here)** · [Practical Recipes](./PRACTICAL_RECIPES.md) · [UI vs. Engine Explained](./UI_VS_ENGINE_EXPLAINED.md) · [ComfyUI &amp; FAQ](./COMFYUI_AND_TROUBLESHOOTING.md)

This reference explains **every slider, toggle, curve preset, output option, and merge algorithm** in MergeStudio in plain English — including defaults, valid ranges, what happens when you turn each control up or down, and when to use each method.

---

## 1. Quick Decision Matrix: Which Method Should I Pick?

| What You Want to Do | Best Method(s) | Inputs Needed |
| :--- | :--- | :--- |
| Blend **2 checkpoints** smoothly while keeping crispness &amp; contrast | **SLERP** (or **NuSLERP**) | Model A + Model B *(+ optional Base for NuSLERP)* |
| Fast, classic 2-model blend | **Weighted Sum** | Model A + Model B |
| Combine **2 or more fine-tunes** derived from the same Base without muddying them | **TIES-Merging** or **DARE-TIES** | Base + 2 or more Task Models |
| Combine **3+ diverse fine-tunes** with minimal destructive interference | **DARE-TIES**, **DELLA**, or **Breadcrumbs + TIES** | Base + 2 or more Task Models |
| Automatic conservative merge that dials down conflicting layers on its own | **Model Stock** or **SCE** | Base + 2 or more Task Models |
| Copy *just the style/training* of Model B (relative to Base) onto an unrelated Model A | **Add Difference** | Base + Model A + Model B |
| Fix an over-baked, noisy, or fried checkpoint by keeping it inside safe boundaries | **Clamp** | Model A (to fix) + Base (Ref 1) + Model B (Ref 2) |
| Permanently bake **1 or more LoRAs / LoHa / LoKr / DoRA** (including cross-depth Anima LoRAs) | **LoRA / Adapter Fold** | Base Checkpoint + 1 or more Adapters |
| Extract a clean low-rank style difference between two checkpoints and apply it gently | **Extract LoRA (SVD)** | Model A + Model B |
| Keep composition/shapes from Model A and fine textures/details from Model B | **Frequency Crossover** (or **SLERP + Style Late**) | Model A + Model B |
| Merge two heavily diverged models whose attention heads drifted out of order | **Balance Attention** | Model A + Model B |

---

## 2. Universal Controls Explained

### A. Master Weight Slider: `Global Weight (α)` vs. `Lambda (λ)` vs. `Global Strength (α)`
The master slider in the **Block Equalizer** (and on DAG Merge nodes) automatically adapts its label, default, and range to match your selected algorithm:

| Algorithm Group | UI Label | Range | Default | What It Controls |
| :--- | :--- | :---: | :---: | :--- |
| **2-Model Interpolation &amp; Spectral** (`Weighted Sum`, `SLERP`, `NuSLERP`, `Add Difference`, `Clamp`, `Frequency Crossover`, `Balance Attention`, `Extract LoRA`) | **Global Weight ($\alpha$)** | `0.00` – `1.00` | `0.50` | Blend fraction between Model A (`0.00`) and Model B (`1.00`), or transfer strength on `Add Difference` / `Clamp` / `Crossover`. |
| **Task-Vector &amp; Sparse** (`TIES`, `DARE-Linear`, `DARE-TIES`, `DELLA`, `Breadcrumbs + TIES`, `SCE`, `Task Arithmetic`, `Model Stock`) | **Lambda ($\lambda$)** | `0.00` – `2.00` | `1.00` | Multiplier applied to the combined fine-tune delta added onto Base (`Base + λ * Δ_merged`). `1.00` = full strength; `0.70–0.90` = subtle pullback toward Base; `1.10–1.40` = amplified style/detail. |
| **Adapter Baking** (`LoRA / Adapter Fold`) | **Global Strength ($\alpha$)** | `0.00` – `2.00` | `1.00` | Global multiplier applied on top of every adapter card's individual Strength (`1.00` = bake every LoRA at its exact card Strength). |

### B. Per-Model Weight ($w$) &amp; Negative Weights (Task Negation)
- **Available on:** `Task Arithmetic`, `Model Stock`, `TIES-Merging`, `DARE-Linear`, `DARE-TIES`, `DELLA`, `Breadcrumbs + TIES`
- **Range:** `-2.00` to `+2.00` · **Default:** `1.00` (bipolar slider filling outward from the center `0` tick)
- **Positive values (`0.01` to `2.00`):** Controls each task model's relative share and sign-voting power. For example, `Model A = 1.00` and `Model B = 0.50` gives Model A twice the weight of Model B.
- **Zero (`0.00`):** Mutes that task model.
- **Negative values (`-0.01` to `-2.00` — Task Negation):** Flips the delta (`Fine-Tune − Base`) and actively **subtracts** that model's learned traits from Base.
  - *Practical caution:* For full checkpoints, stick to gentle negative weights (**`-0.10` to `-0.35`**); extreme negative values near `-1.0` can push weights out of distribution and cause artifacts.
- **Base Anchor:** Weight and Density do **not** apply to the Base Anchor — only to task models.

### C. Per-Model Density ($d$) vs. Default Density
- **Available on:** `TIES-Merging`, `DARE-Linear`, `DARE-TIES`, `DELLA`, `Breadcrumbs + TIES`
- **Range:** `0.00` to `1.00` · **Default:** Inherits the algorithm's **Default Density**
- Dragging a task model's **Density** slider overrides `Default Density` **for that model only** (click **`reset`** to return to inheriting the default).
- When every wired task model has an explicit density set, `Default Density` shows an **`all models overridden`** badge so you know it is currently acting only as a fallback for newly added models.

### D. Block Equalizer, Curve Presets &amp; Component Overrides
Shape the master weight (`α` or `λ`) across the network from early layers (composition/anatomy) to late layers (textures/colors/style):

| Curve Preset | Shape | What It Does Visually |
| :--- | :--- | :--- |
| **Flat** | Uniform across all blocks | Clears custom block overrides so every block uses the master slider (`α` / `λ`). |
| **Ramp Up** | `0.10` (early) → `0.90` (late) | Keeps early structure/poses close to Model A / Base while bringing in Model B / task models for rendering &amp; style. |
| **Ramp Down** | `0.90` (early) → `0.10` (late) | Pulls composition/structure from Model B / task models while preserving Model A / Base's surface rendering. |
| **U-Curve** | High outer (`~0.90`), soft middle (`0.20`) | Emphasizes outer input/output blocks while keeping middle semantic blocks conservative. |
| **Preserve Early** | First 30% pinned at `0.15`, rises to `0.60` | Protects base anatomy and composition while blending mid-to-late features. |
| **Style Late** | First 55% at `0.25`, final 45% ramps up to `0.85` | Borrows colors, lighting, and brushwork without breaking anatomy or prompt adherence. |

- **Components (`Components (N)`):** Overrides weights per major section (e.g., `UNet`, `CLIP-L`, `OpenCLIP-G`, `Double-Stream`, `Single-Stream`, `VAE`). Setting `CLIP-L = 0.00` and `OpenCLIP-G = 0.00` isolates text encoders cleanly when mixing Pony and Illustrious UNets.
- **Priority Order:** Protected Safety Lock (`0.0`, unless overridden) → Individual Block Slider → Component Override → Master Slider (`α` / `λ`).

### E. Safety Locks &amp; Compatibility Checkboxes
- **Protected Key Pills (Green = Locked, Amber = Overridden):** Automatically force `0.0` pass-through from the anchor model on sensitive layers (VAE, LLM Adapter, AdaLN, RoPE buffers, embedders).
- **Preserve Base LLM Adapter *(Anima only, ON by default)*:** Keeps the base checkpoint's `llm_adapter.*` weights untouched (pass-through from Base) so donor fine-tunes do not drift text-conditioning alignment. Unchecking it unlocks `llm_adapter.*` to merge normally and triggers an informational `llm_adapter_merge_enabled` warning during validation.
- **Allow rescaled FP16 *(OFF by default)*:** Permits checkpoints flagged with `modelspec.fp16_rescaled` (amplitude-rescaled FP16 weights) past the `rescaled_fp16_blocked` safety gate. *Trade-off:* Useful when deliberately merging rescaled FP16 SD 1.5 / SDXL checkpoints, but rescaled FP16 carries narrower dynamic range and higher rounding risk if chained across multi-hop merges.
- **Override locks *(OFF by default)*:** Master override that bypasses all Protected Key safety locks (VAE, LLM Adapter, AdaLN, RoPE buffers, embedders) so those layers blend using your schedule instead of passing through from Base. *(To unlock only the Anima LLM Adapter while keeping AdaLN and Embedders locked, leave Override locks OFF and uncheck **Preserve Base LLM Adapter**.)*

### F. Output Precision (`Dtype`), VAE Baking &amp; Output Options (`Meta`)
| Output Dtype | Size (approx. vs FP32) | When to Use |
| :--- | :---: | :--- |
| **`BF16`** *(Recommended)* | 50% | Best default for **Anima 2B / 2.9B / 3.8B**, **FLUX**, **MOSS 5B**, and modern **SDXL**. Prevents FP16 GELU overflow on DiT models. |
| **`FP16`** | 50% | Standard for **SD 1.5** and classic **SDXL** checkpoints. *(MergeStudio warns if you select `FP16` for Anima.)* |
| **`FP32`** | 100% | Archival master (double file size). |
| **`FP8_E4M3FN`** / **`FP8_E5M2`** | 25% | Compact 8-bit export for low-VRAM inference (`E4M3FN` = finer detail; `E5M2` = wider range). |

- **`VAE` Popover (Execution Dock):** Pick any indexed `.safetensors` VAE to bake into bundled checkpoints (`SD 1.5`, `SDXL`, bundled `MOSS 5B`). Automatically checks key overlap, tensor shapes, and cosine similarity (`>= 0.80` safety floor on SDXL/SD 1.5 to block accidental SD 1.5 ↔ SDXL VAE mixups; includes an explicit override toggle if needed).
- **`Meta` Popover (Execution Dock) &amp; DAG Output Overrides:**
  - **Strip EMA weights (`model_ema.*`):** Enabled (`ON`) by default to drop bloated training-only EMA shadows and keep output files lean.
  - **Embed recipe metadata:** Enabled (`ON`) by default to embed `mergestudio_recipe` and `mecha_recipe` inside the output header alongside `modelspec.baked_loras` and `modelspec.baked_vae`.
  - **Heal NaN/Inf values (opt-in):** Off by default (strict abort on any non-finite value). Turn `ON` only if you want any invalid merged positions repaired from the anchor checkpoint and clamped to the output dtype range.
  - **Output Prefix (`Auto` / `ComfyUI` / `RAW`):** Default **`Auto`** preserves the anchor checkpoint's native key prefix. **`ComfyUI`** normalizes diffusion keys under `model.diffusion_model.*` for ComfyUI `UNETLoader` / checkpoint loaders. **`RAW`** strips root prefixes (`model.diffusion_model.`, `diffusion_model.`, `net.`, `transformer.`) to emit bare tensor keys.
  - **DiT Transformer (`Merge` / `Omit`) *(Anima, FLUX, MOSS only)*:** Default **`Merge`** writes merged DiT transformer blocks normally. **`Omit`** excludes DiT transformer block tensors (`dit_blocks`, `double_stream`, `single_stream`) from the output file—useful for specialized non-transformer or adapter-only export passes (emits `dit_transformer_omitted` warning).
  - **ModelSpec Header Fields:** Optional `Title`, `Author`, `Version`, `License`, and `Description` written as standard `modelspec.*` tags.

---

## 3. Core Methods (`Core` Tab)

<details open>
<summary><b>Weighted Sum</b> · <i>Fast · 2 inputs (Model A, Model B)</i></summary>

- **Plain English:** Classic linear blend between Model A and Model B.
- **Formula:** `Output = (1 - α) * A + α * B`
- **Inputs:** `Model A` (`0.00`), `Model B` (`1.00`). *(Base slot is ignored for the merge, used only for Analyze Cosine.)*
- **Parameters:** None — controlled by **Global Weight ($\alpha$)** and the **Block Equalizer**.
- **When to use:** Fast baseline blends between two closely related fine-tunes.

</details>

<details>
<summary><b>SLERP (Spherical Linear Interpolation)</b> · <i>Fast · 2 inputs (Model A, Model B)</i></summary>

- **Plain English:** Curves along a spherical arc between Model A and Model B so blended weights preserve original magnitude, contrast, and sharpness.
- **Inputs:** `Model A`, `Model B`. *(Base slot is ignored for the merge.)*
- **Parameters:**
  | UI Label | Default | Range | What It Does |
  | :--- | :---: | :---: | :--- |
  | **Dot Threshold** | `0.9995` | `0.90` – `0.99999` | Switches smoothly to linear lerp when two tensors are nearly parallel (`|cos(θ)| > threshold`). Leave at default. |
- **When to use:** Best all-around starting method for blending any 2 same-architecture checkpoints.

</details>

<details>
<summary><b>NuSLERP</b> · <i>Fast · 2 or 3 inputs (Model A, Model B, optional Base)</i></summary>

- **Plain English:** Normalized spherical interpolation. With 2 inputs it blends A and B directly; with an optional **Base** (3 inputs), it computes both deltas (`A − Base` and `B − Base`), SLERPs the deltas, and adds the result back onto Base.
- **Parameters:** **Dot Threshold** (`0.9995`, range `0.90–0.99999`).
- **When to use:** Blending two fine-tunes that share a known Base without TIES's aggressive trimming.

</details>

<details>
<summary><b>Add Difference</b> · <i>Fast · 3 inputs (Base, Model A, Model B)</i></summary>

- **Plain English:** Extracts what Model B learned relative to Base (`B − Base`) and transplants it onto Model A.
- **Formula:** `Output = A + α * (B - Base)`
- **Inputs:** `Model A` (target), `Model B` (style/skill source), `Base` (parent of Model B).
- **Parameters:** None — controlled by **Global Weight ($\alpha$)** (`0.30–0.70` recommended start) and Block Equalizer.

</details>

<details>
<summary><b>Task Arithmetic</b> · <i>Fast · 2+ inputs (Base + Task Models)</i></summary>

- **Plain English:** Adds weighted task vectors (`w_i * (M_i - Base)`) onto Base scaled by **Lambda ($\lambda$)**.
- **Formula:** `Output = Base + λ * sum(w_i * (M_i - Base))` *(divided by `sum(|w_i|)` if **Normalize Mean** is ON)*
- **Supports:** Per-model **Weight** (`-2.0` to `+2.0`, including negative task negation).
- **Parameters:**
  | UI Label | Default | What It Does |
  | :--- | :---: | :--- |
  | **Normalize Mean** | `OFF` | When `OFF`, weighted deltas sum directly. When `ON`, divides by total absolute weight so output remains a normalized average. |

</details>

<details>
<summary><b>Model Stock</b> · <i>Balanced · 2+ inputs (Base + Task Models)</i></summary>

- **Plain English:** Measures geometric cosine agreement across fine-tunes per layer — moving further from Base where models agree and pulling back safely toward Base where they conflict.
- **Supports:** Per-model **Weight** (`-2.0` to `+2.0`).
- **Parameters:** **Cosine Epsilon** (`1e-6`, range `1e-8–1e-2`) — numerical safety floor; leave at default.
- **Tip:** Keep **Lambda ($\lambda$) = `1.00`** so Model Stock's automatic geometric scaling does the work.

</details>

<details>
<summary><b>Clamp</b> · <i>Fast · 3 inputs (Model A, Base, Model B)</i></summary>

- **Plain English:** Clamps every weight in **Model A** inside the `[min, max]` range defined by **Base** (Ref 1) and **Model B** (Ref 2), rescuing over-baked or unstable checkpoints.
- **Parameters:**
  | UI Label | Default | Range | What It Does |
  | :--- | :---: | :---: | :--- |
  | **Stiffness** | `0.00` | `0.00` – `1.00` | Tightens clamp bounds toward the midpoint (`0.00` = full `[min, max]` band; `0.10–0.25` = gently stricter). |

</details>

---

## 4. Sparse / Task Vector Methods (`Sparse` Tab)

Designed for combining **2 or more fine-tunes** that share a common **Base**. All sparse methods expose **Lambda ($\lambda$)** (`0.00–2.00`, default **`1.00`**).

<details open>
<summary><b>TIES-Merging (Trim, Elect Sign, Merge)</b> · <i>Balanced · 2+ inputs (Base + Task Models)</i></summary>

- **Plain English:** Trims small noisy deltas per model (keeping top `Density`), elects a winning sign direction per weight position, and merges only agreeing models so opposing fine-tunes don't cancel out.
- **Supports:** Per-model **Weight** (`-2.0` to `+2.0`) and per-model **Density** (`0.0` to `1.0`).
- **Parameters:**
  | UI Label | Default | Range / Choices | What It Does |
  | :--- | :---: | :---: | :--- |
  | **Default Density** | `0.20` | `0.00` – `1.00` | Fallback fraction of largest-magnitude deltas kept per model (overridden per model card). Use `0.40–0.70` for 2 fine-tunes, `0.20–0.35` for 3–5 fine-tunes. |
  | **Sign Election** | `sum` | `sum` / `count` | `sum` weights votes by magnitude × Weight (best default); `count` gives each non-zero model an equal vote scaled by Weight. |
  | **Normalize** | `ON` | `ON` / `OFF` | `ON` divides agreeing deltas by agreeing weight sum (keeps weights acting as relative shares); `OFF` sums agreeing deltas directly. |

</details>

<details>
<summary><b>DARE-Linear</b> · <i>Balanced · 2+ inputs (Base + Task Models)</i></summary>

- **Plain English:** Randomly drops a fraction of each model's deltas and rescales survivors before taking a weighted average. Smooth, natural blending when TIES feels slightly harsh.
- **Supports:** Per-model **Weight** and per-model **Density**.
- **Parameters:**
  | UI Label | Default | Range | What It Does |
  | :--- | :---: | :---: | :--- |
  | **Default Keep Density** | `0.50` | `0.00` – `1.00` | Fallback probability that each delta survives dropout. |
  | **RNG Seed** | `42` | `0` – `2147483647` | Deterministic random seed for reproducible results. |
  | **Rescale** | `ON` | `ON` / `OFF` | Divides surviving deltas by keep density (`1 / d`) to preserve magnitude. Turn `OFF` if very low densities look noisy. |
  | **Normalize** | `ON` | `ON` / `OFF` | Divides weighted sum by total absolute model weight. |

</details>

<details>
<summary><b>DARE-TIES</b> · <i>Balanced · 2+ inputs (Base + Task Models)</i></summary>

- **Plain English:** Runs **DARE** drop-and-rescale on each task model first, then applies **TIES** trim, sign election, and disjoint merge. Ideal for combining 2–4 strong fine-tunes on Anima DiT or SDXL.
- **Supports:** Per-model **Weight** and per-model **Density** (controls the DARE keep probability for that model).
- **Parameters:**
  | UI Label | Default | Range / Choices | What It Does |
  | :--- | :---: | :---: | :--- |
  | **Default Keep Density** | `0.50` | `0.00` – `1.00` | Default DARE keep probability (overridable per model card). |
  | **TIES Trim Density** | `0.50` | `0.00` – `1.00` | Fraction kept during the TIES trim step after DARE. Set to `0.50–1.00` (`1.00` skips double-trimming so per-model DARE densities do all sparsity control). |
  | **RNG Seed** | `42` | `0` – `2147483647` | Deterministic DARE mask seed. |
  | **Rescale** | `ON` | `ON` / `OFF` | Enables post-dropout rescaling on surviving DARE deltas. |
  | **Rescale Mode** | `analytical` | `analytical` / `l1_norm` | **`Analytical (1/d)`** divides surviving deltas by keep density (`1 / density`). **`L1 Norm`** (mergekit-style) scales survivors by `‖Δ‖₁ / ‖Δ_kept‖₁` to preserve exact per-tensor L1 magnitude. *(Disabled when Rescale is OFF.)* |
  | **Sign Election** | `sum` | `sum` / `count` | Weighted magnitude sum vs. weighted vote count. |
  | **Normalize** | `ON` | `ON` / `OFF` | Divides agreeing weighted deltas by agreeing weight sum. |

</details>

<details>
<summary><b>DELLA</b> · <i>Heavy · 2+ inputs (Base + Task Models)</i></summary>

- **Plain English:** Magnitude-ranked adaptive dropout — drops small noisy deltas more frequently while keeping larger, meaningful deltas at higher probability, then rescales survivors accurately.
- **Supports:** Per-model **Weight** and per-model **Density**.
- **Parameters:** **Default Mean Density** (`0.50`), **Rank Spread (`epsilon`)** (`0.10`, range `0.00–0.50`), **RNG Seed** (`42`), **Rescale** (`ON`), **Normalize** (`ON`).

</details>

<details>
<summary><b>Breadcrumbs + TIES</b> · <i>Balanced · 2+ inputs (Base + Task Models)</i></summary>

- **Plain English:** Prunes *both* tiny bottom-end noise and extreme top-end outlier spikes (`gamma`) before TIES sign election — great for taming over-trained or high-contrast fine-tunes.
- **Supports:** Per-model **Weight** and per-model **Density**.
- **Parameters:** **Default Band Density** (`0.80`), **Outlier Cutoff (`gamma`)** (`0.01`, range `0.00–0.50`), **Sign Election** (`sum`), **Normalize** (`ON`).

</details>

<details>
<summary><b>SCE (Select-Calculate-Erase)</b> · <i>Balanced · 2+ inputs (Base + Task Models)</i></summary>

- **Plain English:** Automated variance-based merge: selects the `Top-K` highest-variance positions, calculates L1 weights automatically, and erases opposing signs.
- **Parameters:** **Top-K Fraction** (`0.50`, range `0.00–1.00`).

</details>

---

## 5. Spectral / Frequency Methods (`Spectral` Tab)

<details>
<summary><b>Frequency Crossover</b> · <i>Balanced · 2 inputs (Model A, Model B)</i></summary>

- **Plain English:** Takes low-frequency structure from **Model A** and high-frequency textures/details from **Model B** in frequency space.
- **Parameters:** **Cutoff Frequency** (`0.50`), **Transform** (`dct` smooth default vs. `fft` sharp), **Transition Width (`tilt`)** (`0.00`, cosine roll-off band `0.10–0.25` recommended to avoid sharp jumps). Set **Global Weight ($\alpha$) = `1.00`** for full crossover.

</details>

<details>
<summary><b>Balance Attention</b> · <i>Heavy · 2 inputs (Model A, Model B)</i></summary>

- **Plain English:** Uses Hungarian assignment to align Model B's Q/K/V/O attention heads onto Model A's head ordering before blending — useful when two heavily diverged fine-tunes blur under normal SLERP.
- **Parameters:** **Attention Heads (`num_heads`)** (`4` default, range `1–128`; match the checkpoint's head count, e.g., `16` for Anima 2048-dim or `24` for FLUX/MOSS).

</details>

---

## 6. Adapter Methods (`Adapters` Tab)

<details open>
<summary><b>LoRA / Adapter Fold</b> · <i>Fast · 2+ inputs (Base Checkpoint + 1 or more Adapters)</i></summary>

- **Plain English:** Permanently bakes one or more **LoRA, LoHa, LoKr, or DoRA** adapters into a checkpoint in a single streaming pass.
- **Inputs:** `Model A` (Base Checkpoint) + `Adapter 1` (`Model B` slot) + any number of extra adapters via **`+ Add LoRA`** (or **`+ LoRA`** in Model Library / **`+ LoRA`** in DAG).
- **Per-Adapter Controls:**
  - **Strength (`-2.00` to `+2.00`):** Individual multiplier (negative strength subtracts the LoRA).
  - **Anima Cross-Depth Map (`Exact` | `Interpolate`):** Shown automatically whenever an Anima LoRA's block depth differs from the target Anima checkpoint (works bidirectionally across 2B, 2.9B, and 3.8B):
    - **`Exact`** *(default)*: Applies blocks bottom-up (`0..N-1`) and leaves unmatched upper blocks untouched.
    - **`Interpolate`**: Stretches or compresses the adapter's blocks proportionally across all target blocks (`0..M-1`) so upper style/detail layers also receive deltas.
  - **Target Components:** Toggle individual components (e.g., `dit_blocks`, `llm_adapter`, `unet`, `clip_l`, `clip_g`) on/off per LoRA. *(Global Safety Locks still protect locked components like `LLM Adapter` unless **Override locks** is checked.)*
- **Master Control:** **Global Strength ($\alpha$)** defaults to **`1.00`** (`0.00–2.00`) so every adapter folds at its exact card Strength (or shape it block-by-block with the Block Equalizer).

</details>

<details>
<summary><b>Extract LoRA (SVD)</b> · <i>Heavy · 2 inputs (Model A, Model B)</i></summary>

- **Plain English:** Compresses `(B − A)` down to its top `Rank` principal directions via truncated SVD (filtering noise) and applies that clean delta back onto Model A (`A + α * low_rank(B - A)`).
- **Parameters:** **Rank** (`16`, range `1–256`), **Skip 1D Tensors** (`OFF` — enable to keep biases/norms untouched).
- **Note:** Outputs a full merged checkpoint, not a standalone small LoRA file.

</details>
