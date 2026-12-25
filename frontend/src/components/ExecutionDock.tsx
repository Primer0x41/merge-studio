import { Database, Play, ShieldCheck, SlidersHorizontal } from "lucide-react";
import { useMemo, useState } from "react";
import type {
  ArchProfile,
  ComputeDevice,
  DitTransformerMode,
  MethodSpec,
  OutputDtype,
  OutputPrefixMode,
} from "../api/types.ts";
import { useCatalogStore } from "../store/catalogStore.ts";
import {
  canExecuteRecipe,
  countRequiredInputsMissing,
  useRecipeStore,
} from "../store/recipeStore.ts";
import { getBasename, getPrimaryDtype } from "../utils/formatters.ts";
import { SegmentedControl, StudioPopover, StudioSelect, StudioSwitch } from "./ui/index.ts";

export interface ExecutionDockProps {
  activeArch?: ArchProfile | undefined;
  activeMethod: MethodSpec | undefined;
  submitting: boolean;
  onValidate: () => void;
  onExecute: () => void;
  onShowDiagnostics?: () => void;
}

const OUTPUT_DTYPES: readonly OutputDtype[] = [
  "bf16",
  "fp16",
  "fp32",
  "fp8_e4m3fn",
  "fp8_e5m2",
] as const;

const COMPUTE_DEVICES: readonly ComputeDevice[] = ["auto", "cuda", "cpu"] as const;

export function ExecutionDock({
  activeArch,
  activeMethod,
  submitting,
  onValidate,
  onExecute,
  onShowDiagnostics,
}: ExecutionDockProps) {
  const models = useCatalogStore((s) => s.models);
  const hasActiveJob = useCatalogStore((s) =>
    s.jobs.some((j) => j.status === "queued" || j.status === "running" || j.status === "validating"),
  );
  const recipe = useRecipeStore((s) => s.recipe);
  const compatibility = useRecipeStore((s) => s.compatibilityReport);
  const validating = useRecipeStore((s) => s.validating);
  const dryRunning = useRecipeStore((s) => s.dryRunning);
  const analyzing = useRecipeStore((s) => s.analyzing);
  const setOutputConfig = useRecipeStore((s) => s.setOutputConfig);
  const setReplacementVae = useRecipeStore((s) => s.setReplacementVae);
  const setOutputMetadata = useRecipeStore((s) => s.setOutputMetadata);
  const setStripEma = useRecipeStore((s) => s.setStripEma);
  const setSafetyFlag = useRecipeStore((s) => s.setSafetyFlag);
  const setComputeConfig = useRecipeStore((s) => s.setComputeConfig);

  const [vaeMenuOpen, setVaeMenuOpen] = useState(false);
  const [vaeSearch, setVaeSearch] = useState("");
  const [optionsOpen, setOptionsOpen] = useState(false);

  const supportsBundledVae = useMemo(() => {
    if (!activeArch) {
      return (
        recipe.architecture_id === "sdxl" ||
        recipe.architecture_id === "sd15" ||
        recipe.architecture_id === "moss_image_5b"
      );
    }
    return activeArch.components.some((c) => c.id === "vae");
  }, [activeArch, recipe.architecture_id]);

  const vaeAssets = useMemo(() => {
    const q = vaeSearch.trim().toLowerCase();
    return models
      .filter((m) => {
        if (!m.is_valid || m.file_format !== "safetensors" || m.model_kind !== "vae") {
          return false;
        }
        if (!q) return true;
        return m.filename.toLowerCase().includes(q) || m.path.toLowerCase().includes(q);
      })
      .slice(0, 60);
  }, [models, vaeSearch]);

  const isDitArch = useMemo(() => {
    if (activeArch) {
      return (
        activeArch.family === "anima" ||
        activeArch.family === "flux" ||
        activeArch.family === "moss_image"
      );
    }
    return (
      recipe.architecture_id.startsWith("anima") ||
      recipe.architecture_id.startsWith("flux") ||
      recipe.architecture_id.startsWith("moss")
    );
  }, [activeArch, recipe.architecture_id]);

  const replacementVaePath = recipe.output.replacement_vae_path ?? null;
  const allowVaeOverride = recipe.output.allow_vae_cosine_override ?? false;
  const stripEma = recipe.output.strip_ema ?? true;
  const healNonfinite = recipe.safety.heal_nonfinite ?? false;
  const ditTransformerMode: DitTransformerMode = recipe.output.dit_transformer_mode ?? "merge";
  const outputPrefixMode: OutputPrefixMode = recipe.output.output_prefix_mode ?? "auto";
  const meta = recipe.output.metadata ?? {};
  const hasCustomOptions = Boolean(
    !stripEma ||
      healNonfinite ||
      ditTransformerMode !== "merge" ||
      outputPrefixMode !== "auto" ||
      meta.title?.trim() ||
      meta.author?.trim() ||
      meta.version?.trim() ||
      meta.license?.trim() ||
      meta.description?.trim(),
  );

  const missingInputs = countRequiredInputsMissing(recipe, activeMethod);
  const validateDisabled = validating || dryRunning;
  const executeBusyReason = submitting
    ? "Submitting merge job…"
    : hasActiveJob
      ? "A merge job is currently active — wait for it to finish or abort it in Queue"
      : analyzing
        ? "Wait for Cosine Analysis to finish before starting a merge"
        : validating || dryRunning
          ? "Wait for recipe validation / dry-run to finish"
          : null;
  const executable =
    executeBusyReason === null && canExecuteRecipe(recipe, activeMethod, compatibility, validating);

  let statusTone = "border-[#ff4d54]/40 bg-[#180a11] text-[#e2b0b8]";
  let statusLed = "bg-[#ff4d54]/60";
  let statusText = "Assign inputs";

  if (validating) {
    statusTone = "border-[#5ef6ff]/75 bg-[#5ef6ff]/12 text-[#5ef6ff]";
    statusLed = "ms-led-cyan animate-pulse";
    statusText = "Scanning…";
  } else if (missingInputs > 0) {
    statusTone = "border-[#ff4d54]/40 bg-[#180a11] text-[#e2b0b8]";
    statusLed = "bg-[#ff4d54]/60";
    statusText = `Need ${String(missingInputs)} more input${missingInputs === 1 ? "" : "s"}`;
  } else if (compatibility?.status === "blocked") {
    statusTone =
      "border-[#ff3b5c]/80 bg-[#ff3b5c]/20 text-[#ffb3c0] shadow-[0_0_12px_rgba(255,59,92,0.28)]";
    statusLed = "ms-led-rose";
    statusText = "ICE Blocked";
  } else if (compatibility?.status === "warning") {
    statusTone =
      "border-amber-400/75 bg-amber-500/18 text-amber-100 shadow-[0_0_12px_rgba(245,158,11,0.22)]";
    statusLed = "ms-led-amber";
    statusText = `${String(compatibility.warnings.length)} warning${compatibility.warnings.length === 1 ? "" : "s"}`;
  } else if (compatibility?.status === "ok") {
    statusTone =
      "border-emerald-400/75 bg-emerald-500/16 text-emerald-200 shadow-[0_0_12px_rgba(52,211,153,0.24)]";
    statusLed = "ms-led-emerald";
    statusText = "Ready to Breach";
  } else {
    statusTone = "border-[#fcee0a]/50 bg-[#1c1608] text-[#fcee0a]";
    statusLed = "ms-led-yellow";
    statusText = "Unvalidated";
  }

  return (
    <footer
      data-testid="execution-dock"
      className="relative z-20 flex min-h-[3.75rem] shrink-0 flex-wrap items-center justify-between gap-x-3 gap-y-2 border-t border-[#ff4d54]/40 bg-[#11070c]/96 px-4 py-2 shadow-[0_-8px_24px_-10px_rgba(0,0,0,0.92)] backdrop-blur-md"
    >
      <div
        className="pointer-events-none absolute inset-x-0 top-0 h-px bg-gradient-to-r from-[#5ef6ff]/65 via-[#ff4d54]/50 to-[#fcee0a]/75"
        aria-hidden="true"
      />

      <div className="flex min-w-0 flex-1 flex-wrap items-center gap-2">
        <div className="ms-input flex min-w-[11rem] max-w-xs flex-1 items-center gap-2 rounded-[1px] px-2.5 py-1.5">
          <span className="shrink-0 font-mono text-[0.6875rem] font-bold uppercase tracking-[0.12em] text-[#ff6b70]">
            OUT //
          </span>
          <input
            type="text"
            aria-label="Output filename"
            data-testid="output-filename-input"
            value={recipe.output.filename}
            onChange={(evt) => {
              setOutputConfig({ filename: evt.target.value });
            }}
            className="min-w-0 flex-1 bg-transparent font-mono text-[0.8125rem] text-white outline-none placeholder:text-[#8c5d69]"
            placeholder="merged.safetensors"
          />
        </div>

        <StudioSelect
          ariaLabel="Output dtype"
          dataTestId="output-dtype-select"
          size="md"
          mono
          side="top"
          value={recipe.output.dtype}
          onValueChange={(next) => {
            setOutputConfig({ dtype: next as OutputDtype });
          }}
          options={OUTPUT_DTYPES.map((dtype) => ({
            value: dtype,
            label: dtype.toUpperCase(),
          }))}
          triggerClassName="w-[7.25rem] font-semibold uppercase text-[#5ef6ff]"
        />

        <StudioPopover
          open={vaeMenuOpen}
          onOpenChange={(open) => {
            setVaeMenuOpen(open);
            if (open) {
              setOptionsOpen(false);
              setVaeSearch("");
            }
          }}
          side="top"
          align="start"
          contentClassName="w-80 max-w-[90vw] space-y-2.5"
          trigger={
            <button
              type="button"
              data-testid="dock-vae-button"
              disabled={!supportsBundledVae && !replacementVaePath}
              title={
                replacementVaePath
                  ? `Replacement VAE: ${getBasename(replacementVaePath)}`
                  : supportsBundledVae
                    ? "Bake a standalone VAE into bundled checkpoint"
                    : "Standalone DiT checkpoints do not bundle a VAE (use external VAE loader)"
              }
              className={`ms-chamfer-br-sm flex h-8 cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-[1px] border px-2.5 font-display text-[0.75rem] font-bold uppercase tracking-[0.08em] transition-all disabled:cursor-not-allowed disabled:opacity-40 ${
                replacementVaePath
                  ? "border-[#fcee0a]/80 bg-[#fcee0a]/14 text-[#fcee0a]"
                  : "ms-btn-secondary"
              }`}
            >
              <Database className="h-3.5 w-3.5" />
              <span>VAE</span>
              {replacementVaePath && (
                <span className="ms-led-yellow h-1.5 w-1.5" aria-hidden="true" />
              )}
            </button>
          }
        >
          <div data-testid="dock-vae-popover" className="space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <span className="font-display text-[0.8125rem] font-bold uppercase tracking-[0.1em] text-[#5ef6ff]">
                Bake Standalone VAE
              </span>
              {replacementVaePath && (
                <button
                  type="button"
                  onClick={() => {
                    setReplacementVae(null);
                  }}
                  className="cursor-pointer font-mono text-[0.6875rem] font-semibold uppercase text-[#ff6b81] hover:underline"
                >
                  Clear
                </button>
              )}
            </div>

            <input
              type="search"
              autoFocus
              value={vaeSearch}
              onChange={(evt) => {
                setVaeSearch(evt.target.value);
              }}
              placeholder="Search indexed VAEs…"
              className="ms-input w-full rounded-[1px] px-2 py-1 text-[0.8125rem] placeholder:text-[#8c5d69]"
            />

            <div className="studio-scroll max-h-48 space-y-1 overflow-y-auto">
              <button
                type="button"
                onClick={() => {
                  setReplacementVae(null);
                  setVaeMenuOpen(false);
                }}
                className={`flex w-full cursor-pointer items-center justify-between rounded-[1px] px-2 py-1.5 text-left text-[0.8125rem] transition-colors ${
                  !replacementVaePath
                    ? "border border-[#5ef6ff]/55 bg-[#5ef6ff]/14 font-semibold text-[#5ef6ff]"
                    : "ms-cp-hover-beam text-[#e6cbd2]"
                }`}
              >
                <span>Keep Checkpoint VAE (Default)</span>
              </button>
              {vaeAssets.length === 0 ? (
                <div className="px-2 py-2 text-center text-[0.75rem] text-[#b58994]">
                  No .safetensors VAEs indexed in your model roots.
                </div>
              ) : (
                vaeAssets.map((vae) => {
                  const selected = replacementVaePath === vae.path;
                  return (
                    <button
                      key={vae.path}
                      type="button"
                      onClick={() => {
                        setReplacementVae(vae.path);
                        setVaeMenuOpen(false);
                      }}
                      className={`flex w-full cursor-pointer items-center justify-between gap-2 rounded-[1px] px-2 py-1.5 text-left transition-colors ${
                        selected
                          ? "border border-[#fcee0a]/65 bg-[#fcee0a]/14 font-semibold text-white"
                          : "ms-cp-hover-beam text-[#eef4f8]"
                      }`}
                    >
                      <span className="truncate text-[0.8125rem]">{vae.filename}</span>
                      <span className="shrink-0 font-mono text-[0.6875rem] text-[#5ef6ff]">
                        {getPrimaryDtype(vae)}
                      </span>
                    </button>
                  );
                })
              )}
            </div>

            {replacementVaePath && (
              <div className="border-t border-[#ff4d54]/25 pt-2">
                <StudioSwitch
                  size="xs"
                  tone="amber"
                  dataTestId="vae-cosine-override-toggle"
                  checked={allowVaeOverride}
                  onCheckedChange={(checked) => {
                    setOutputConfig({ allow_vae_cosine_override: checked });
                  }}
                  label="Override VAE cosine similarity guard"
                />
              </div>
            )}
          </div>
        </StudioPopover>

        <StudioPopover
          open={optionsOpen}
          onOpenChange={(open) => {
            setOptionsOpen(open);
            if (open) setVaeMenuOpen(false);
          }}
          side="top"
          align="start"
          contentClassName="w-80 max-w-[90vw] space-y-3"
          trigger={
            <button
              type="button"
              data-testid="dock-options-button"
              title="Output options & ModelSpec metadata"
              className={`ms-chamfer-br-sm flex h-8 cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-[1px] border px-2.5 font-display text-[0.75rem] font-bold uppercase tracking-[0.08em] transition-all ${
                hasCustomOptions
                  ? "border-[#5ef6ff]/80 bg-[#5ef6ff]/14 text-[#5ef6ff]"
                  : "ms-btn-secondary"
              }`}
            >
              <SlidersHorizontal className="h-3.5 w-3.5" />
              <span>Meta</span>
              {hasCustomOptions && (
                <span className="ms-led-cyan h-1.5 w-1.5" aria-hidden="true" />
              )}
            </button>
          }
        >
          <div data-testid="dock-options-popover" className="space-y-3">
            <div className="font-display text-[0.8125rem] font-bold uppercase tracking-[0.1em] text-[#5ef6ff]">
              Output Options &amp; Metadata
            </div>

            <div className="ms-well space-y-2 rounded-[1px] p-2.5 text-[0.75rem]">
              <StudioSwitch
                size="xs"
                tone="cyan"
                labelPosition="left"
                dataTestId="strip-ema-toggle"
                checked={stripEma}
                onCheckedChange={setStripEma}
                label="Strip EMA weights (model_ema.*)"
              />
              <StudioSwitch
                size="xs"
                tone="cyan"
                labelPosition="left"
                checked={recipe.output.embed_recipe_metadata}
                onCheckedChange={(checked) => {
                  setOutputConfig({ embed_recipe_metadata: checked });
                }}
                label="Embed recipe metadata"
              />
              <StudioSwitch
                size="xs"
                tone="amber"
                labelPosition="left"
                dataTestId="heal-nonfinite-toggle"
                checked={healNonfinite}
                onCheckedChange={(checked) => {
                  setSafetyFlag("heal_nonfinite", checked);
                }}
                label="Heal NaN/Inf values (opt-in)"
                title="Replace any NaN/Inf output positions from base fallback instead of aborting"
              />

              <div className="flex items-center justify-between gap-2 border-t border-[#ff4d54]/25 pt-2">
                <span
                  className="text-[#e9d5db]"
                  title="Auto keeps anchor key prefix; ComfyUI writes model.diffusion_model.*; RAW strips diffusion root prefixes"
                >
                  Output Prefix
                </span>
                <StudioSelect
                  ariaLabel="Output Prefix"
                  dataTestId="output-prefix-mode-select"
                  size="xs"
                  mono
                  side="top"
                  align="end"
                  value={outputPrefixMode}
                  onValueChange={(next) => {
                    setOutputConfig({ output_prefix_mode: next as OutputPrefixMode });
                  }}
                  options={[
                    { value: "auto", label: "Auto" },
                    { value: "comfyui", label: "ComfyUI" },
                    { value: "raw", label: "RAW" },
                  ]}
                  triggerClassName="w-[6.25rem] text-[#5ef6ff]"
                />
              </div>

              {isDitArch && (
                <div className="flex items-center justify-between gap-2 border-t border-[#ff4d54]/25 pt-2">
                  <span
                    className="text-[#e9d5db]"
                    title="Merge writes DiT transformer blocks normally; Omit excludes DiT transformer blocks from the output file"
                  >
                    DiT Transformer
                  </span>
                  <SegmentedControl
                    ariaLabel="DiT transformer output mode"
                    size="xs"
                    value={ditTransformerMode}
                    onValueChange={(mode: DitTransformerMode) => {
                      setOutputConfig({ dit_transformer_mode: mode });
                    }}
                    options={[
                      {
                        value: "merge",
                        label: "Merge",
                        tone: "cyan",
                        dataTestId: "dit-transformer-mode-merge",
                      },
                      {
                        value: "omit",
                        label: "Omit",
                        tone: "amber",
                        dataTestId: "dit-transformer-mode-omit",
                      },
                    ]}
                  />
                </div>
              )}
            </div>

            <div className="space-y-2">
              <div className="font-mono text-[0.6875rem] font-bold uppercase tracking-[0.12em] text-[#ff6b70]">
                ModelSpec Header Fields
              </div>
              <div className="grid grid-cols-2 gap-1.5">
                <input
                  type="text"
                  value={meta.title ?? ""}
                  onChange={(evt) => {
                    setOutputMetadata({ title: evt.target.value || null });
                  }}
                  placeholder="Title"
                  className="ms-input rounded-[1px] px-2 py-1 text-[0.75rem] placeholder:text-[#8c5d69]"
                />
                <input
                  type="text"
                  value={meta.author ?? ""}
                  onChange={(evt) => {
                    setOutputMetadata({ author: evt.target.value || null });
                  }}
                  placeholder="Author"
                  className="ms-input rounded-[1px] px-2 py-1 text-[0.75rem] placeholder:text-[#8c5d69]"
                />
                <input
                  type="text"
                  value={meta.version ?? ""}
                  onChange={(evt) => {
                    setOutputMetadata({ version: evt.target.value || null });
                  }}
                  placeholder="Version (e.g. 1.0)"
                  className="ms-input rounded-[1px] px-2 py-1 text-[0.75rem] placeholder:text-[#8c5d69]"
                />
                <input
                  type="text"
                  value={meta.license ?? ""}
                  onChange={(evt) => {
                    setOutputMetadata({ license: evt.target.value || null });
                  }}
                  placeholder="License"
                  className="ms-input rounded-[1px] px-2 py-1 text-[0.75rem] placeholder:text-[#8c5d69]"
                />
              </div>
              <textarea
                rows={2}
                value={meta.description ?? ""}
                onChange={(evt) => {
                  setOutputMetadata({ description: evt.target.value || null });
                }}
                placeholder="Optional description embedded in safetensors header…"
                className="ms-input w-full resize-none rounded-[1px] px-2 py-1 text-[0.75rem] placeholder:text-[#8c5d69]"
              />
            </div>
          </div>
        </StudioPopover>

        <SegmentedControl
          ariaLabel="Compute device"
          size="sm"
          value={recipe.compute.device}
          onValueChange={(device) => {
            setComputeConfig({ device });
          }}
          options={COMPUTE_DEVICES.map((device) => ({
            value: device,
            label: device.toUpperCase(),
            tone: "cyan",
            dataTestId: `device-toggle-${device}`,
          }))}
          className="font-mono"
        />
      </div>

      <div className="flex shrink-0 flex-wrap items-center gap-2">
        <button
          type="button"
          data-testid="dock-status-pill"
          onClick={() => {
            onShowDiagnostics?.();
          }}
          title={
            compatibility && (compatibility.errors.length > 0 || compatibility.warnings.length > 0)
              ? [...compatibility.errors, ...compatibility.warnings].join("\n")
              : "Open Netscan Diagnostics panel"
          }
          className={`ms-chamfer-br-sm inline-flex h-8 cursor-pointer items-center gap-2 whitespace-nowrap rounded-[1px] border px-3 font-mono text-[0.6875rem] font-semibold uppercase tracking-[0.08em] transition hover:brightness-115 ${statusTone}`}
        >
          <span className={`h-1.5 w-1.5 ${statusLed}`} aria-hidden="true" />
          <span>{statusText}</span>
        </button>

        <button
          type="button"
          data-testid="validate-recipe-button"
          disabled={validateDisabled}
          onClick={onValidate}
          title={
            dryRunning
              ? "Wait for the in-flight dry-run check to finish"
              : validating
                ? "Validating recipe…"
                : "Run key-level compatibility validation"
          }
          className="ms-btn-cyan flex h-9 cursor-pointer items-center gap-1.5 whitespace-nowrap px-3.5 text-[0.8125rem] font-bold uppercase disabled:cursor-wait disabled:opacity-50"
        >
          <ShieldCheck className="h-3.5 w-3.5" />
          {validating ? "Validating…" : "Validate"}
        </button>

        <button
          type="button"
          data-testid="execute-merge-button"
          disabled={!executable}
          onClick={onExecute}
          title={
            executeBusyReason
              ? executeBusyReason
              : executable
                ? "Queue streaming FP32 merge job"
                : compatibility?.status === "blocked"
                  ? "Resolve blocking compatibility errors before merging"
                  : "Assign required inputs and pass validation to execute"
          }
          className="ms-btn-primary flex h-9 cursor-pointer items-center gap-1.5 whitespace-nowrap px-5 text-[0.875rem] font-bold"
        >
          <Play className="h-3.5 w-3.5 fill-current" />
          {submitting ? "Starting…" : hasActiveJob ? "Merge Active" : "Execute Merge"}
        </button>
      </div>
    </footer>
  );
}
