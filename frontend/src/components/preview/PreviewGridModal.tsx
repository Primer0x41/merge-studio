import { RefreshCw, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { ApiError, comparePreviews, fetchPreviewStatus } from "../../api/client.ts";
import type {
  PreviewCompareResult,
  PreviewLoaderMode,
  PreviewSlot,
  PreviewSlotResult,
  PreviewStatus,
} from "../../api/types.ts";
import { useCatalogStore } from "../../store/catalogStore.ts";
import { getSlotNode, useRecipeStore } from "../../store/recipeStore.ts";
import { getBasename } from "../../utils/formatters.ts";
import { ScrubNumber, SegmentedControl, StudioSelect } from "../ui/index.ts";

export interface PreviewGridModalProps {
  open: boolean;
  onClose: () => void;
}

type ZoomMode = "fit" | "100" | "150" | "200";

const ZOOM_OPTIONS: Array<{ id: ZoomMode; label: string }> = [
  { id: "fit", label: "Fit" },
  { id: "100", label: "100%" },
  { id: "150", label: "150%" },
  { id: "200", label: "200%" },
];

const SLOT_DEFS: Array<{ slot: PreviewSlot; label: string; badgeClass: string }> = [
  {
    slot: "a",
    label: "Model A",
    badgeClass: "bg-[#ff4d54]/14 text-[#ff8388] border-[#ff4d54]/65",
  },
  {
    slot: "b",
    label: "Model B",
    badgeClass: "bg-[#5ef6ff]/12 text-[#5ef6ff] border-[#5ef6ff]/65",
  },
  {
    slot: "merged",
    label: "Merged",
    badgeClass: "bg-emerald-500/16 text-emerald-300 border-emerald-400/60",
  },
];

export function PreviewGridModal({ open, onClose }: PreviewGridModalProps) {
  const recipe = useRecipeStore((s) => s.recipe);
  const models = useCatalogStore((s) => s.models);
  const jobs = useCatalogStore((s) => s.jobs);

  const [status, setStatus] = useState<PreviewStatus | null>(null);
  const [statusLoading, setStatusLoading] = useState(false);
  const [statusError, setStatusError] = useState<string | null>(null);

  const [prompt, setPrompt] = useState(
    "editorial studio portrait, soft volumetric rim light, crisp fine detail",
  );
  const [negativePrompt, setNegativePrompt] = useState("blurry, lowres, watermark");
  const [seed, setSeed] = useState(42);
  const [steps, setSteps] = useState(20);
  const defaultCfgForArch = recipe.architecture_id.startsWith("flux") ? 1.0 : 7.0;
  const defaultClipTypeForArch = recipe.architecture_id.startsWith("flux")
    ? "flux"
    : "qwen_image";
  const [cfg, setCfg] = useState(defaultCfgForArch);
  const [cfgUserEdited, setCfgUserEdited] = useState(false);
  const [zoom, setZoom] = useState<ZoomMode>("fit");
  const [focusedSlot, setFocusedSlot] = useState<PreviewSlot | null>(null);
  const [loaderMode, setLoaderMode] = useState<PreviewLoaderMode>("auto");
  const [clipName, setClipName] = useState("");
  const [clipType, setClipType] = useState(defaultClipTypeForArch);
  const [clipTypeUserEdited, setClipTypeUserEdited] = useState(false);
  const [vaeName, setVaeName] = useState("");

  useEffect(() => {
    if (!cfgUserEdited) {
      setCfg(defaultCfgForArch);
    }
    if (!clipTypeUserEdited) {
      setClipType(defaultClipTypeForArch);
    }
  }, [defaultCfgForArch, defaultClipTypeForArch, cfgUserEdited, clipTypeUserEdited]);

  const [comparing, setComparing] = useState(false);
  const [compareError, setCompareError] = useState<string | null>(null);
  const [result, setResult] = useState<PreviewCompareResult | null>(null);

  const latestMergedPath = useMemo(() => {
    const succeeded = jobs.find(
      (job) => job.status === "succeeded" && job.output_path && job.output_path.trim().length > 0,
    );
    return succeeded?.output_path ?? null;
  }, [jobs]);

  const modelAPath = useMemo(() => getSlotNode(recipe, "a")?.path ?? null, [recipe]);
  const modelBPath = useMemo(() => getSlotNode(recipe, "b")?.path ?? null, [recipe]);
  const defaultDim = recipe.architecture_id === "sd15" ? 512 : 1024;
  const isStandaloneDit =
    recipe.architecture_id.startsWith("anima") ||
    recipe.architecture_id.startsWith("flux") ||
    recipe.architecture_id.startsWith("moss");
  const textEncoderSuggestions = useMemo(
    () => models.filter((m) => m.model_kind === "text_encoder").map((m) => m.filename).slice(0, 30),
    [models],
  );
  const vaeSuggestions = useMemo(
    () => models.filter((m) => m.model_kind === "vae").map((m) => m.filename).slice(0, 30),
    [models],
  );

  const slotPaths: Record<PreviewSlot, string | null> = useMemo(
    () => ({
      a: modelAPath,
      b: modelBPath,
      merged: latestMergedPath,
    }),
    [modelAPath, modelBPath, latestMergedPath],
  );

  const refreshStatus = useCallback(async (signal?: AbortSignal) => {
    setStatusLoading(true);
    setStatusError(null);
    try {
      const next = await fetchPreviewStatus(signal);
      setStatus(next);
    } catch (err: unknown) {
      if (signal?.aborted) return;
      setStatus(null);
      setStatusError(err instanceof Error ? err.message : "Failed to query ComfyUI status.");
    } finally {
      if (!signal?.aborted) {
        setStatusLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    void refreshStatus(controller.signal);
    return () => {
      controller.abort();
    };
  }, [open, refreshStatus]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (evt: KeyboardEvent) => {
      if (evt.key === "Escape") {
        evt.preventDefault();
        if (focusedSlot) {
          setFocusedSlot(null);
        } else {
          onClose();
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [open, focusedSlot, onClose]);

  const isOnline = Boolean(status?.enabled && status.reachable);
  const hasAnyModel = Boolean(modelAPath || modelBPath || latestMergedPath);

  const handleCompare = useCallback(async () => {
    setComparing(true);
    setCompareError(null);
    try {
      const data = await comparePreviews({
        architecture_id: recipe.architecture_id,
        prompt: prompt.trim(),
        negative_prompt: negativePrompt.trim(),
        model_a_path: modelAPath,
        model_b_path: modelBPath,
        merged_path: latestMergedPath,
        seed,
        steps,
        cfg,
        width: defaultDim,
        height: defaultDim,
        loader_mode: loaderMode,
        clip_name: clipName.trim() || null,
        clip_type: clipType.trim() || null,
        vae_name: vaeName.trim() || null,
      });
      setResult(data);
    } catch (err: unknown) {
      if (err instanceof ApiError && err.status === 409) {
        setCompareError(`CUDA merge in progress (HTTP 409): ${err.message}`);
      } else {
        setCompareError(err instanceof Error ? err.message : "Preview generation failed.");
      }
    } finally {
      setComparing(false);
    }
  }, [
    recipe.architecture_id,
    prompt,
    negativePrompt,
    modelAPath,
    modelBPath,
    latestMergedPath,
    seed,
    steps,
    cfg,
    defaultDim,
    loaderMode,
    clipName,
    clipType,
    vaeName,
  ]);

  if (!open) {
    return null;
  }

  const resultBySlot = new Map<PreviewSlot, PreviewSlotResult>();
  if (result) {
    for (const item of result.items) {
      resultBySlot.set(item.slot, item);
    }
  }

  const imageStyleClass =
    zoom === "fit"
      ? "h-full w-full object-contain"
      : zoom === "100"
        ? "h-auto max-w-none w-full"
        : zoom === "150"
          ? "h-auto max-w-none w-[150%]"
          : "h-auto max-w-none w-[200%]";

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/82 p-4 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-labelledby="preview-grid-title"
      data-testid="preview-grid-modal"
      onClick={(evt) => {
        if (evt.target === evt.currentTarget) {
          onClose();
        }
      }}
    >
      <div className="ms-modal-pop ms-deck ms-hud-brackets flex max-h-[90vh] w-full max-w-5xl flex-col overflow-hidden border-[#ff4d54]/45">
        <div className="relative flex shrink-0 items-center justify-between border-b border-[#ff4d54]/35 bg-[#11070c] px-4 py-3">
          <div
            className="pointer-events-none absolute inset-x-0 top-0 h-[2px] bg-gradient-to-r from-[#ff4d54] via-[#5ef6ff]/75 to-transparent"
            aria-hidden="true"
          />
          <div className="flex items-center gap-3">
            <span className="ms-hud-index">OPTICS //</span>
            <h2
              id="preview-grid-title"
              className="font-display text-sm font-bold uppercase tracking-[0.12em] text-white"
            >
              ComfyUI Preview Grid
            </h2>
            <span className="ms-oled rounded-[1px] px-2 py-0.5 font-mono text-[0.75rem] uppercase text-[#5ef6ff]">
              {recipe.architecture_id}
            </span>
            {statusLoading && (
              <span className="font-mono text-[0.75rem] text-[#d69ba4]">Checking ComfyUI…</span>
            )}
            {!statusLoading && isOnline && (
              <span
                data-testid="preview-status-badge"
                className="flex items-center gap-1.5 rounded-[1px] border border-emerald-400/60 bg-emerald-500/14 px-2 py-0.5 font-mono text-[0.6875rem] font-semibold uppercase text-emerald-300"
              >
                <span className="ms-led-emerald h-1.5 w-1.5" />
                Connected
              </span>
            )}
            {!statusLoading && !isOnline && (
              <span
                data-testid="preview-status-badge"
                className="flex items-center gap-1.5 rounded-[1px] border border-amber-400/60 bg-amber-500/14 px-2 py-0.5 font-mono text-[0.6875rem] font-semibold uppercase text-amber-300"
              >
                <span className="ms-led-amber h-1.5 w-1.5" />
                Offline
              </span>
            )}
          </div>

          <div className="flex items-center gap-2">
            <SegmentedControl
              ariaLabel="Preview zoom"
              size="xs"
              value={zoom}
              onValueChange={setZoom}
              options={ZOOM_OPTIONS.map((opt) => ({
                value: opt.id,
                label: opt.label,
                tone: "cyan",
                dataTestId: `preview-zoom-${opt.id}`,
              }))}
              className="font-mono"
            />

            <button
              type="button"
              onClick={() => {
                void refreshStatus();
              }}
              className="ms-btn-secondary inline-flex h-7 cursor-pointer items-center gap-1.5 px-2.5 text-[0.75rem] font-bold uppercase"
            >
              <RefreshCw className="h-3 w-3" />
              Retry Status
            </button>
            <button
              type="button"
              data-testid="preview-modal-close"
              onClick={onClose}
              className="flex h-7 w-7 cursor-pointer items-center justify-center rounded-[1px] text-[#e28489] transition hover:bg-[#5ef6ff]/15 hover:text-[#5ef6ff]"
              aria-label="Close Preview Grid"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        <div className="studio-scroll flex-1 space-y-4 overflow-y-auto p-4">
          {!statusLoading && !isOnline && (
            <div
              data-testid="preview-offline-fallback"
              className="rounded-[1px] border border-amber-400/45 border-l-2 border-l-amber-400 bg-amber-500/[0.06] p-4"
            >
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="space-y-1">
                  <h3 className="font-display text-xs font-bold uppercase tracking-wider text-amber-200">
                    Configure ComfyUI URL
                  </h3>
                  <p className="text-[0.8125rem] leading-relaxed text-[#e6cbd2]">
                    {statusError ??
                      status?.message ??
                      "ComfyUI preview bridge is optional and currently offline."}
                  </p>
                </div>
                <span className="ms-oled rounded-[1px] px-2 py-1 font-mono text-[0.75rem] text-[#d4a5af]">
                  {status?.url ?? "Not configured"}
                </span>
              </div>
              <div className="ms-oled mt-3 rounded-[1px] px-3 py-2 font-mono text-[0.8125rem] text-[#5ef6ff]">
                .\scripts\start-dev.ps1 -ModelRoots &quot;&lt;models-dir&gt;&quot; -ComfyUrl &quot;http://127.0.0.1:8188&quot;
              </div>
              <p className="mt-2 text-[0.75rem] text-[#b58994]">
                Or set <code className="font-mono text-[#e6cbd2]">MERGESTUDIO_COMFYUI_URL</code> in
                your backend environment. Previews run sequentially (A → B → Merged) and pause
                automatically during CUDA merges (HTTP 409).
              </p>
            </div>
          )}

          {compareError && (
            <div
              data-testid="preview-compare-error"
              className="rounded-[1px] border border-[#ff3b5c]/65 border-l-2 border-l-[#ff3b5c] bg-[#ff3b5c]/16 px-3 py-2 text-[0.8125rem] text-[#ffd0d8]"
            >
              {compareError}
            </div>
          )}

          <div className="ms-well grid gap-3 rounded-[1px] p-3.5 lg:grid-cols-[1fr_auto]">
            <div className="grid gap-2 sm:grid-cols-2">
              <label className="flex flex-col gap-1 sm:col-span-2">
                <span className="font-display text-[0.75rem] font-bold uppercase tracking-[0.1em] text-[#ff8388]">
                  Prompt
                </span>
                <input
                  type="text"
                  value={prompt}
                  onChange={(evt) => {
                    setPrompt(evt.target.value);
                  }}
                  className="ms-input rounded-[1px] px-2.5 py-1.5 text-xs text-[#eef4f8]"
                />
              </label>

              <label className="flex flex-col gap-1">
                <span className="font-display text-[0.75rem] font-bold uppercase tracking-[0.1em] text-[#ff8388]">
                  Negative Prompt
                </span>
                <input
                  type="text"
                  value={negativePrompt}
                  onChange={(evt) => {
                    setNegativePrompt(evt.target.value);
                  }}
                  className="ms-input rounded-[1px] px-2.5 py-1.5 text-xs text-[#eef4f8]"
                />
              </label>

              <div className="grid grid-cols-3 gap-2">
                <div className="flex flex-col gap-1">
                  <span className="font-display text-[0.75rem] font-bold uppercase tracking-[0.1em] text-[#ff8388]">
                    Seed
                  </span>
                  <ScrubNumber
                    ariaLabel="Preview seed"
                    value={seed}
                    min={0}
                    max={2147483647}
                    step={1}
                    decimals={0}
                    defaultValue={42}
                    accent="yellow"
                    onChange={(next) => {
                      setSeed(Math.max(0, Math.round(next)));
                    }}
                    className="w-full"
                  />
                </div>
                <div className="flex flex-col gap-1">
                  <span className="font-display text-[0.75rem] font-bold uppercase tracking-[0.1em] text-[#ff8388]">
                    Steps
                  </span>
                  <ScrubNumber
                    ariaLabel="Preview steps"
                    value={steps}
                    min={1}
                    max={150}
                    step={1}
                    decimals={0}
                    defaultValue={20}
                    accent="cyan"
                    onChange={(next) => {
                      setSteps(Math.max(1, Math.min(150, Math.round(next))));
                    }}
                    className="w-full"
                  />
                </div>
                <div className="flex flex-col gap-1">
                  <span className="font-display text-[0.75rem] font-bold uppercase tracking-[0.1em] text-[#ff8388]">
                    CFG
                  </span>
                  <ScrubNumber
                    ariaLabel="Preview CFG scale"
                    value={cfg}
                    min={0}
                    max={30}
                    step={0.5}
                    fineStep={0.1}
                    decimals={1}
                    defaultValue={7.0}
                    accent="cyan"
                    onChange={(next) => {
                      setCfgUserEdited(true);
                      setCfg(Math.max(0, Math.min(30, next)));
                    }}
                    className="w-full"
                  />
                </div>
              </div>
            </div>

            {isStandaloneDit && (
              <div className="grid gap-2 border-t border-[#ff4d54]/25 pt-2.5 sm:grid-cols-4 lg:col-span-2">
                <div className="flex flex-col gap-1">
                  <span className="font-display text-[0.75rem] font-bold uppercase tracking-[0.1em] text-[#ff8388]">
                    Loader Mode
                  </span>
                  <StudioSelect
                    ariaLabel="ComfyUI loader mode"
                    size="sm"
                    value={loaderMode}
                    onValueChange={(next) => {
                      setLoaderMode(next as PreviewLoaderMode);
                    }}
                    options={[
                      { value: "auto", label: "Auto" },
                      { value: "diffusion", label: "UNET + CLIP + VAE" },
                      { value: "checkpoint", label: "Bundled Checkpoint" },
                    ]}
                    triggerClassName="w-full"
                  />
                </div>

                <label className="flex flex-col gap-1">
                  <span className="font-display text-[0.75rem] font-bold uppercase tracking-[0.1em] text-[#ff8388]">
                    CLIP / Text Encoder
                  </span>
                  <input
                    type="text"
                    list="preview-clip-list"
                    value={clipName}
                    onChange={(evt) => {
                      setClipName(evt.target.value);
                    }}
                    placeholder="e.g. qwen_3_06b.safetensors"
                    className="ms-input rounded-[1px] px-2 py-1.5 font-mono text-[0.8125rem] text-[#eef4f8] placeholder:text-[#7c4d5a]"
                  />
                  <datalist id="preview-clip-list">
                    {textEncoderSuggestions.map((name) => (
                      <option key={name} value={name} />
                    ))}
                  </datalist>
                </label>

                <label className="flex flex-col gap-1">
                  <span className="font-display text-[0.75rem] font-bold uppercase tracking-[0.1em] text-[#ff8388]">
                    CLIP Type
                  </span>
                  <input
                    type="text"
                    value={clipType}
                    onChange={(evt) => {
                      setClipTypeUserEdited(true);
                      setClipType(evt.target.value);
                    }}
                    placeholder="qwen_image / flux"
                    className="ms-input rounded-[1px] px-2 py-1.5 font-mono text-[0.8125rem] text-[#eef4f8]"
                  />
                </label>

                <label className="flex flex-col gap-1">
                  <span className="font-display text-[0.75rem] font-bold uppercase tracking-[0.1em] text-[#ff8388]">
                    VAE Filename
                  </span>
                  <input
                    type="text"
                    list="preview-vae-list"
                    value={vaeName}
                    onChange={(evt) => {
                      setVaeName(evt.target.value);
                    }}
                    placeholder="e.g. qwen_image_vae.safetensors"
                    className="ms-input rounded-[1px] px-2 py-1.5 font-mono text-[0.8125rem] text-[#eef4f8] placeholder:text-[#7c4d5a]"
                  />
                  <datalist id="preview-vae-list">
                    {vaeSuggestions.map((name) => (
                      <option key={name} value={name} />
                    ))}
                  </datalist>
                </label>
              </div>
            )}

            <div className="flex flex-col justify-end gap-1.5">
              <div className="text-right font-mono text-[0.75rem] tabular-nums text-[#b58994]">
                {String(defaultDim)}×{String(defaultDim)} // {String(models.length)} INDEXED
              </div>
              <button
                type="button"
                data-testid="preview-run-compare"
                disabled={!isOnline || !hasAnyModel || prompt.trim().length === 0 || comparing}
                onClick={() => {
                  void handleCompare();
                }}
                title={
                  !isOnline
                    ? "Connect ComfyUI to run comparisons"
                    : !hasAnyModel
                      ? "Assign Model A, Model B, or complete a merge first"
                      : "Render A, B, and Merged sequentially"
                }
                className="ms-btn-primary cursor-pointer px-4 py-2 text-xs font-bold"
              >
                {comparing ? "Rendering A → B → Merged…" : "Run Compare"}
              </button>
            </div>
          </div>

          <div className="grid gap-3 md:grid-cols-3">
            {SLOT_DEFS.map(({ slot, label, badgeClass }) => {
              const rendered = resultBySlot.get(slot);
              const targetPath = slotPaths[slot];
              const displayName = targetPath ? getBasename(targetPath) : "Not assigned";
              return (
                <div
                  key={slot}
                  className="ms-deck flex flex-col overflow-hidden"
                >
                  <div className="flex items-center justify-between gap-2 border-b border-[#ff4d54]/25 px-3 py-2">
                    <span
                      className={`rounded-[1px] border px-1.5 py-0.5 font-display text-[0.75rem] font-bold uppercase tracking-[0.08em] ${badgeClass}`}
                    >
                      {label}
                    </span>
                    <span
                      className="truncate font-mono text-[0.75rem] text-[#e6cbd2]"
                      title={targetPath ?? "No model assigned to this slot"}
                    >
                      {displayName}
                    </span>
                  </div>

                  <div className="studio-scroll relative flex h-64 items-center justify-center overflow-auto bg-[#090407]">
                    {rendered ? (
                      <img
                        src={rendered.url}
                        alt={`${label} preview`}
                        onClick={() => {
                          setFocusedSlot(focusedSlot === slot ? null : slot);
                        }}
                        className={`cursor-zoom-in transition-all ${imageStyleClass}`}
                      />
                    ) : comparing ? (
                      <div className="flex flex-col items-center gap-2 text-[#d69ba4]">
                        <span className="h-5 w-5 animate-spin rounded-full border-2 border-[#5ef6ff]/30 border-t-[#5ef6ff]" />
                        <span className="font-mono text-[0.75rem]">Waiting for render…</span>
                      </div>
                    ) : (
                      <div className="flex flex-col items-center gap-1.5 px-4 text-center">
                        <span className="font-display text-[0.8125rem] font-bold uppercase tracking-wider text-[#b58994]">
                          No preview rendered
                        </span>
                        <span className="font-mono text-[0.6875rem] uppercase text-[#8a5d69]">
                          {targetPath ? "Ready to compare" : "Slot empty"}
                        </span>
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {focusedSlot && resultBySlot.get(focusedSlot) && (
        <div
          className="fixed inset-0 z-[60] flex items-center justify-center bg-black/92 p-6"
          onClick={() => {
            setFocusedSlot(null);
          }}
        >
          <img
            src={resultBySlot.get(focusedSlot)?.url}
            alt={`${focusedSlot} zoomed preview`}
            className="max-h-full max-w-full cursor-zoom-out rounded-[1px] border border-[#5ef6ff]/55 object-contain shadow-2xl"
          />
        </div>
      )}
    </div>
  );
}
