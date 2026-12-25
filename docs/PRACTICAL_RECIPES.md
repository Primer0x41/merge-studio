# Practical Merge Recipes &amp; Real-World Playbooks

> **Navigation:** [User Guide](./USER_GUIDE.md) · [Methods &amp; Parameters](./METHODS_AND_PARAMETERS.md) · **Practical Recipes (You are here)** · [UI vs. Engine Explained](./UI_VS_ENGINE_EXPLAINED.md) · [ComfyUI &amp; FAQ](./COMFYUI_AND_TROUBLESHOOTING.md)

Every recipe below gives exact, copy-ready clicks and slider values using real MergeStudio workflows — from simple 2-model blends to cross-depth Anima LoRA baking, VAE replacement, and multi-stage DAG pipelines.

---

## Recipe 1: Clean 2-Model Blend (Style + Realism / Anime Mix)
**Goal:** Combine two checkpoints (SDXL, SD 1.5, Anima, FLUX, or MOSS) without losing sharpness or contrast.

1. Set **Arch** in the top header to match your checkpoints (e.g., `SDXL` or `Anima 2.9B`).
2. In **Workbench**, assign:
   - **Model A:** Your primary model (preferred anatomy, composition, and prompt behavior).
   - **Model B:** Your secondary model (colors, brushwork, or lighting to mix in).
   - **Base:** Optional — assign their shared Base only if you want to run **Analyze Cosine**.
3. Under **Merge Algorithm → Core**, choose **SLERP** (`Dot Threshold = 0.9995`).
4. Under **Block Equalizer**:
   - Even mix: keep **Flat** and set **Global Weight ($\alpha$) = `0.45`–`0.55`**.
   - Structure from A + style from B: click **Style Late**.
5. Leave **Safety Locks** active, click **Validate**, then **Execute Merge** (`BF16`).

---

## Recipe 2: 3-Model Anima 2.9B Merge (Base + Two Fine-Tunes via DARE-TIES)
**Goal:** Combine two strong fine-tunes (e.g., a painterly fine-tune and a stylized fine-tune) on top of a common base checkpoint with per-model weights and densities.

1. Set **Arch** to **`Anima 2.9B (40-Block Cosmos-Predict2 DiT)`**.
2. Assign your three checkpoints:
   - **Base (Anchor):** `Base_Model.safetensors` *(your common parent checkpoint)*
   - **Model A (Task 1):** `FineTune_A` — **Weight = `1.00`**, **Density = `0.75`**
   - **Model B (Task 2):** `FineTune_B` — **Weight = `0.80`**, **Density = `0.50`**
3. Under **Merge Algorithm → Sparse**, select **DARE-TIES**:
   - **TIES Trim Density:** `0.75` *(or `1.00` to let per-model DARE densities handle all sparsity)*
   - **RNG Seed:** `42` · **Rescale:** `ON` · **Sign Election:** `sum` · **Normalize:** `ON`
   - *(Notice `Default Keep Density` shows **`all models overridden`** because both Task 1 and Task 2 have explicit densities.)*
4. Under **Block Equalizer**:
   - **Lambda ($\lambda$)** automatically defaults to **`1.00`** (full strength; adjust to `0.80–0.90` to lean slightly back toward Base, or `1.10–1.25` to amplify fine-tune character).
   - Keep **Safety Locks** active (`LLM Adapter`, `AdaLN Modulation`, `Patch &amp; Time Embedders`).
5. Click **Validate** → **Run Dry-Run** (prefix alignment like `model.diffusion_model. -> net.` is handled automatically).
6. Optional: Click **Analyze Cosine** → **Auto-Suggest** to soften blocks where the fine-tunes conflict.
7. Set **Out** to `my_anima_merge.safetensors`, dtype **`BF16`**, and click **Execute Merge**.

---

## Recipe 3: Baking Multiple LoRAs Permanently Into One Checkpoint
**Goal:** Fold 2–5 LoRA / LoHa / LoKr / DoRA adapters into a checkpoint in a single streaming pass.

1. Select your **Arch** (e.g., `Anima 2.9B`, `SDXL`, or `MOSS 5B`).
2. Assign your target checkpoint to **Model A**.
3. Click **`+ LoRA`** on your first adapter in **Model Library** (or choose **Adapters → LoRA / Adapter Fold** and select **Adapter 1**).
4. Add additional adapters with **`+ Add LoRA`** (or **`+ LoRA`** in the Library).
5. Tune each adapter's **Strength** slider (e.g., `0.70`, `0.45`, `0.35`) and optionally expand **`Targets`** on any LoRA card to limit which components it affects.
6. Confirm **Global Strength ($\alpha$)** in the Block Equalizer is **`1.00`** (default for LoRA Fold) so each LoRA bakes at its exact card Strength.
7. Click **Validate**, pick `BF16` (or `FP16`), and click **Execute Merge**.

---

## Recipe 4: Baking a 2B LoRA + 2.9B LoRA Together Into an Anima 2.9B Checkpoint
**Goal:** Combine an older **Anima 2B** (28-block) LoRA and a native **Anima 2.9B** (40-block) LoRA into one **Anima 2.9B** checkpoint.

1. Set **Arch** to **`Anima 2.9B`**.
2. Assign your 2.9B checkpoint to **Model A**.
3. Open **Model Library → LoRAs** with **Match (`Anima 2.9B`)** active — both native 2.9B LoRAs *and* 2B LoRAs (tagged with a cyan **`2B → 2.9B`** badge) appear automatically.
4. Click **`+ LoRA`** on your 2.9B LoRA (`Strength = 0.80`) and **`+ LoRA`** on your 2B LoRA (`Strength = 0.65`).
5. On the 2B LoRA card (or in the DAG **Node** inspector), choose its **`Depth Map`** strategy:
   - **`Exact`** *(conservative default)*: Applies the 2B LoRA bottom-up to blocks `0..27` and leaves upper blocks `28..39` untouched.
   - **`Interpolate`** *(full-depth)*: Stretches the 28 LoRA blocks evenly across all 40 blocks (`0..39`) so late style/detail layers also pick up the 2B LoRA.
6. Leave **Safety Locks** active so `LLM Adapter` remains protected, click **Validate** (you'll see a helpful `anima_depth_mapping` info notice confirming block count and strategy), select **`BF16`**, and click **Execute Merge**.

---

## Recipe 5: Multi-Stage Pipeline in DAG Mode (SLERP Checkpoints → Bake 2 LoRAs)
**Goal:** SLERP two checkpoints first, then bake two LoRAs into the blended result in **one streaming pass** without writing an intermediate file.

1. Switch to **DAG** mode in the top header.
2. Add **Checkpoint A**, **Checkpoint B**, **LoRA 1**, **LoRA 2**, and a second **`+ Merge Node`**.
3. Wire **Stage 1** (first Merge node): select **SLERP**, set `α = 0.50`, and wire Checkpoint A (`A`) and Checkpoint B (`B`).
4. Wire **Stage 2** (second Merge node): click **`Set Output`**, select **LoRA / Adapter Fold** (`α = 1.00`), wire Stage 1's green output handle into Stage 2 (`BASE`), then wire LoRA 1 and LoRA 2.
5. Click **`Auto Layout`**, adjust each LoRA's strength (and `Depth Map` / `Targets` in the **Node** tab if needed), then **Validate** → **Execute Merge**.

---

## Recipe 6: Replacing a Bundled VAE + Embedding Clean ModelSpec Metadata (SDXL / SD 1.5)
**Goal:** Merge two SDXL checkpoints (or bake a LoRA) while replacing the bundled VAE with a clean standalone FP16-fix VAE, stripping bloated EMA weights, and writing release metadata.

1. Set **Arch** to **`SDXL`** and configure your merge (for example, SLERP or TIES).
2. In the bottom **Execution Dock**:
   - Click **`VAE`**, search for your standalone SDXL VAE `.safetensors` (e.g., `sdxl_vae_fp16fix.safetensors`), and select it. The `VAE` button lights up violet.
   - Click **`Meta`**, confirm **Strip EMA weights** is checked, and fill in **Title**, **Author**, **Version**, **License**, and **Description**.
3. Click **Validate**:
   - MergeStudio automatically verifies VAE key/shape alignment *and* cosine similarity (`>= 0.80`) against your anchor checkpoint's VAE so an incompatible SD 1.5 VAE can never be baked by mistake.
4. Click **Execute Merge** — your output checkpoint includes the new VAE, zero `model_ema.*` bloat, and full `modelspec.*` headers.

---

## Recipe 7: Style Transfer Onto an Unrelated Model (`Add Difference`)
**Goal:** Transplant a style learned by `Model B` (relative to `Base`) onto a different `Model A`.

1. Assign **Base** (parent of Model B), **Model A** (target), and **Model B** (style source).
2. Choose **Core → Add Difference** and set **Global Weight ($\alpha$) = `0.40`–`0.70`**.
3. Optional: Click **Style Late** in the Block Equalizer to transfer surface style while preserving Model A's anatomy and prompt adherence.
4. **Validate** and **Execute Merge**.

---

## Recipe 8: Removing an Unwanted Style or Bias (Negative Weight / Task Negation)
**Goal:** Push a merge *away* from an unwanted trait using negative weights.

- **With a LoRA (Safest):** Under **LoRA / Adapter Fold**, assign your checkpoint to **Model A**, the unwanted-trait LoRA to **Adapter 1**, drag its **Strength** left of the center zero tick to **`-0.30` to `-0.60`** (rose-red bar), keep **Global Strength ($\alpha$) = `1.00`**, and merge.
- **With a Full Checkpoint (TIES / DARE-TIES / Task Arithmetic):** Assign **Base**, desired **Model A** (`Weight = +1.00`), and the checkpoint to push away from as **Model B** with a gentle negative weight (**`-0.15` to `-0.30`**). Keep **Lambda ($\lambda$) = `1.00`**.

---

## Recipe 9: Merging Pony + Illustrious SDXL Checkpoints Safely
**Goal:** Blend UNet visuals from a Pony checkpoint and an Illustrious checkpoint without breaking tag/prompt adherence.

1. Assign your checkpoints (ensure both are **epsilon** — MergeStudio blocks mixing `epsilon` with `V-Pred`).
2. If you click **Validate**, MergeStudio warns (`lineage_tag_interference`) that Pony and Illustrious text encoders use conflicting tag systems.
3. Under **Block Equalizer**, open **Components (4)** and drag **CLIP-L Text Encoder** and **OpenCLIP-G Text Encoder** down to **`0.00`** so text conditioning stays 100% anchored to Model A / Base while only the UNet blends.
4. Click **Validate** again — the lineage warning clears cleanly — and **Execute Merge**.

---

## Recipe 10: Rescuing an Over-Baked Checkpoint (`Clamp`) or Using `Analyze Cosine`
- **To tame artifacts (`Clamp`):** Assign the over-baked model to **Model A** and two clean reference models to **Base** and **Model B**, pick **Core → Clamp**, start with **Stiffness = `0.00`** and **Global Weight ($\alpha$) = `0.75`–`1.00`**.
- **To stop guessing block curves (`Analyze Cosine`):** Assign **Base**, **Model A**, and **Model B**, open **Diagnostics → Analyze Cosine**, inspect the block conflict heatmap, and click **`Auto-Suggest`** to write conflict-aware block weights automatically.
