import { ArrowLeftRight, ChevronDown, ChevronUp, Layers, Search, Sparkles, Upload, X } from "lucide-react";
import { useMemo, useState } from "react";
import type {
  ArchProfile,
  DepthMappingStrategy,
  LoraNode,
  ModelInspectionResult,
  ModelNode,
} from "../api/types.ts";
import { hasDraggedModel, readDraggedModel } from "../lib/dragDrop.ts";
import { playSound } from "../lib/soundFx.ts";
import {
  formatArchLabel,
  formatCrossDepthTag,
  formatModelKindLabel,
  getBasename,
  getPrimaryDtype,
  isAdapterCompatibleWithArch,
} from "../utils/formatters.ts";
import { PrecisionSlider } from "./PrecisionSlider.tsx";
import { ScrubNumber, SegmentedControl, StudioPopover, StudioTooltip } from "./ui/index.ts";

export interface ModelSlotCardProps {
  slotLabel: string;
  slotKey: string;
  roleHint?: string | undefined;
  accent: "slate" | "indigo" | "cyan" | "amber";
  optional?: boolean;
  ignored?: boolean;
  architectureId: string;
  activeArch?: ArchProfile | undefined;
  allowAdapters?: boolean;
  assignedNode: ModelNode | LoraNode | undefined;
  models: readonly ModelInspectionResult[];
  showModelWeight?: boolean;
  showModelDensity?: boolean;
  defaultDensity?: number;
  onAssign: (model: ModelInspectionResult) => void;
  onClear: () => void;
  onLoraWeightChange?: ((weight: number) => void) | undefined;
  onLoraDepthStrategyChange?: ((strategy: DepthMappingStrategy) => void) | undefined;
  onLoraTargetComponentsChange?: ((components: string[] | null) => void) | undefined;
  onModelWeightChange?: ((weight: number) => void) | undefined;
  onModelDensityChange?: ((density: number | null) => void) | undefined;
}

const ACCENT_BADGE: Record<ModelSlotCardProps["accent"], string> = {
  slate: "border-[#c48d96]/50 bg-[#2b141d] text-[#eccfd5]",
  indigo: "border-[#ff4d54]/75 bg-[#ff4d54]/14 text-[#ff8388]",
  cyan: "border-[#5ef6ff]/75 bg-[#5ef6ff]/12 text-[#5ef6ff]",
  amber: "border-amber-400/70 bg-amber-500/16 text-amber-200",
};

const ACCENT_TOP_BAR: Record<ModelSlotCardProps["accent"], string> = {
  slate: "from-[#b98c97]/75 via-[#b98c97]/30 to-transparent",
  indigo: "from-[#ff4d54] via-[#ff4d54]/45 to-transparent",
  cyan: "from-[#5ef6ff] via-[#5ef6ff]/45 to-transparent",
  amber: "from-amber-400 via-amber-400/45 to-transparent",
};

const ACCENT_LED: Record<ModelSlotCardProps["accent"], string> = {
  slate: "bg-[#b98c97]",
  indigo: "ms-led-red",
  cyan: "ms-led-cyan",
  amber: "ms-led-amber",
};

export function ModelSlotCard({
  slotLabel,
  slotKey,
  roleHint,
  accent,
  optional = false,
  ignored = false,
  architectureId,
  activeArch,
  allowAdapters = false,
  assignedNode,
  models,
  showModelWeight = false,
  showModelDensity = false,
  defaultDensity = 0.5,
  onAssign,
  onClear,
  onLoraWeightChange,
  onLoraDepthStrategyChange,
  onLoraTargetComponentsChange,
  onModelWeightChange,
  onModelDensityChange,
}: ModelSlotCardProps) {
  const [dragOver, setDragOver] = useState(false);
  const [pickerOpen, setPickerOpen] = useState(false);
  const [targetsOpen, setTargetsOpen] = useState(false);
  const [search, setSearch] = useState("");
  const [showAllInPicker, setShowAllInPicker] = useState(false);

  const inspected = useMemo(
    () => (assignedNode ? models.find((m) => m.path === assignedNode.path) : undefined),
    [assignedNode, models],
  );

  const dropdownModels = useMemo(() => {
    const q = search.trim().toLowerCase();
    return models
      .filter((model) => {
        if (!model.is_valid) return false;
        if (allowAdapters) {
          if (model.model_kind !== "adapter") return false;
          if (
            !showAllInPicker &&
            !isAdapterCompatibleWithArch(model, architectureId, activeArch?.family ?? null)
          ) {
            return false;
          }
        } else {
          if (model.model_kind !== "checkpoint") return false;
          if (!showAllInPicker && model.architecture_id !== architectureId) {
            return false;
          }
        }
        if (!q) return true;
        return (
          model.filename.toLowerCase().includes(q) ||
          (model.architecture_id?.toLowerCase().includes(q) ?? false) ||
          (model.adapter_format?.toLowerCase().includes(q) ?? false)
        );
      })
      .slice(0, 80);
  }, [models, search, allowAdapters, showAllInPicker, architectureId, activeArch?.family]);

  const filename = assignedNode
    ? (assignedNode.label || getBasename(assignedNode.path))
    : null;

  const modelWeight = assignedNode?.type === "model" ? (assignedNode.weight ?? 1.0) : 1.0;
  const modelDensity = assignedNode?.type === "model" ? (assignedNode.density ?? null) : null;
  const effectiveDensity = modelDensity ?? defaultDensity;

  const crossDepthTag =
    assignedNode?.type === "lora"
      ? formatCrossDepthTag(inspected?.architecture_id, architectureId)
      : null;

  const archComponents = activeArch?.components ?? [];
  const selectedTargets =
    assignedNode?.type === "lora" ? (assignedNode.target_components ?? null) : null;
  const loraDepthStrategy: DepthMappingStrategy =
    assignedNode?.type === "lora" ? (assignedNode.depth_strategy ?? "exact") : "exact";

  const handleToggleTargetComponent = (compId: string) => {
    if (!onLoraTargetComponentsChange || archComponents.length === 0) return;
    const allIds = archComponents.map((c) => c.id);
    const currentSet = new Set(selectedTargets ?? allIds);
    if (currentSet.has(compId)) {
      if (currentSet.size <= 1) return;
      currentSet.delete(compId);
    } else {
      currentSet.add(compId);
    }
    const nextList = allIds.filter((id) => currentSet.has(id));
    onLoraTargetComponentsChange(nextList.length === allIds.length ? null : nextList);
  };

  return (
    <div
      data-testid={`slot-card-${slotKey}`}
      onDragOver={(evt) => {
        if (hasDraggedModel(evt.dataTransfer)) {
          evt.preventDefault();
          evt.dataTransfer.dropEffect = "copy";
          setDragOver(true);
        }
      }}
      onDragLeave={() => {
        setDragOver(false);
      }}
      onDrop={(evt) => {
        evt.preventDefault();
        setDragOver(false);
        const model = readDraggedModel(evt.dataTransfer);
        if (
          model &&
          model.is_valid &&
          (model.model_kind === "checkpoint" || model.model_kind === "adapter")
        ) {
          playSound("slotAssign");
          onAssign(model);
          setPickerOpen(false);
        }
      }}
      className={`relative flex min-w-0 flex-col p-3.5 transition-all ${
        dragOver
          ? "ms-chamfer-br border border-[#5ef6ff] bg-[#5ef6ff]/14 shadow-[0_0_24px_rgba(94,246,255,0.3)]"
          : assignedNode
            ? ignored
              ? "ms-well opacity-75"
              : "ms-deck ms-hud-brackets"
            : "ms-well hover:border-[#5ef6ff]/50"
      }`}
    >
      <div
        className={`pointer-events-none absolute inset-x-0 top-0 h-[2px] bg-gradient-to-r ${ACCENT_TOP_BAR[accent]}`}
        aria-hidden="true"
      />

      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2">
          <span
            aria-hidden="true"
            className={`h-2 w-2 shrink-0 ${
              assignedNode && !ignored ? ACCENT_LED[accent] : "bg-[#4f2430]"
            }`}
          />
          <span
            className={`shrink-0 whitespace-nowrap rounded-[1px] border px-2 py-0.5 font-display text-[0.75rem] font-bold uppercase tracking-[0.1em] ${ACCENT_BADGE[accent]}`}
          >
            {slotLabel}
          </span>
          {roleHint && (
            <span
              className="truncate font-mono text-[0.6875rem] font-medium uppercase tracking-wider text-[#b58994]"
              title={roleHint}
            >
              {roleHint}
            </span>
          )}
          {!roleHint && optional && !assignedNode && (
            <span className="font-mono text-[0.6875rem] uppercase text-[#966a75]">Optional</span>
          )}
          {assignedNode?.type === "lora" && (
            <span className="shrink-0 rounded-[1px] border border-amber-400/60 bg-amber-500/20 px-1.5 py-0.5 font-mono text-[0.6875rem] font-bold uppercase text-amber-200">
              {inspected?.adapter_format ?? "LoRA"}
            </span>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-1">
          <StudioPopover
            open={pickerOpen}
            onOpenChange={(open) => {
              setPickerOpen(open);
              if (open) {
                setSearch("");
              }
            }}
            side="bottom"
            align="end"
            contentClassName="w-80 max-w-[90vw] p-2.5"
            trigger={
              <button
                type="button"
                data-testid={`slot-picker-toggle-${slotKey}`}
                className="ms-btn-secondary inline-flex h-7 cursor-pointer items-center gap-1 whitespace-nowrap px-2.5 text-[0.75rem] font-bold uppercase"
              >
                {assignedNode && <ArrowLeftRight className="h-3 w-3 text-[#5ef6ff]" />}
                <span>{assignedNode ? "Swap" : "Select"}</span>
              </button>
            }
          >
            <div data-testid={`slot-dropdown-${slotKey}`}>
              <div className="flex items-center gap-1.5">
                <div className="relative min-w-0 flex-1">
                  <Search className="pointer-events-none absolute left-2 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[#ff6b70]" />
                  <input
                    type="search"
                    autoFocus
                    value={search}
                    onChange={(evt) => {
                      setSearch(evt.target.value);
                    }}
                    placeholder={allowAdapters ? "Search adapters…" : "Search checkpoints…"}
                    className="ms-input w-full rounded-[1px] py-1 pl-7 pr-2 text-[0.8125rem] placeholder:text-[#8c5d69]"
                  />
                </div>
                <button
                  type="button"
                  onClick={() => {
                    setShowAllInPicker((prev) => !prev);
                  }}
                  className={`shrink-0 cursor-pointer rounded-[1px] border px-2 py-1 font-mono text-[0.6875rem] font-semibold uppercase transition-colors ${
                    showAllInPicker
                      ? "border-[#5ef6ff]/80 bg-[#5ef6ff]/16 text-[#5ef6ff]"
                      : "border-[#ff4d54]/45 bg-[#12060b] text-[#eccfd5] hover:border-[#5ef6ff]/70"
                  }`}
                  title="Toggle between compatible architecture and all architectures"
                >
                  {showAllInPicker ? "All" : "Match"}
                </button>
              </div>
              <div className="studio-scroll mt-2 max-h-60 space-y-1 overflow-y-auto">
                {dropdownModels.length === 0 ? (
                  <div className="px-2 py-4 text-center text-[0.8125rem] text-[#b58994]">
                    No matching {allowAdapters ? "adapters" : "checkpoints"}
                  </div>
                ) : (
                  dropdownModels.map((model) => {
                    const depthTag =
                      model.model_kind === "adapter"
                        ? formatCrossDepthTag(model.architecture_id, architectureId)
                        : null;
                    return (
                      <button
                        key={model.path}
                        type="button"
                        onClick={() => {
                          onAssign(model);
                          setPickerOpen(false);
                        }}
                        className="ms-cp-hover-beam flex w-full cursor-pointer items-center justify-between gap-2 rounded-[1px] px-2 py-1.5 text-left text-[#eef4f8] hover:text-[#5ef6ff]"
                      >
                        <span className="truncate text-[0.8125rem] font-medium">
                          {model.filename || getBasename(model.path)}
                        </span>
                        <span className="shrink-0 font-mono text-[0.6875rem] uppercase text-[#5ef6ff]">
                          {depthTag
                            ? depthTag
                            : model.model_kind === "adapter"
                              ? (model.adapter_format ?? formatModelKindLabel(model.model_kind))
                              : formatArchLabel(model.architecture_id)}
                        </span>
                      </button>
                    );
                  })
                )}
              </div>
            </div>
          </StudioPopover>

          {assignedNode && (
            <button
              type="button"
              data-testid={`slot-clear-${slotKey}`}
              onClick={() => {
                playSound("slotClear");
                onClear();
              }}
              aria-label={`Clear ${slotLabel}`}
              title={`Clear ${slotLabel}`}
              className="flex h-7 w-7 cursor-pointer items-center justify-center rounded-[1px] border border-transparent text-[#d67a80] transition-colors hover:border-[#ff3b5c]/65 hover:bg-[#ff3b5c]/20 hover:text-white"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      </div>

      {assignedNode ? (
        <div className="mt-3 space-y-2.5">
          <div className="space-y-1.5">
            <StudioTooltip
              content={
                <div className="space-y-0.5">
                  <div className="font-semibold text-white">{filename}</div>
                  <div className="font-mono text-[0.6875rem] text-[#b58994] break-all">
                    {assignedNode.path}
                  </div>
                </div>
              }
            >
              <div
                className="truncate text-[0.9375rem] font-bold tracking-tight text-white"
                data-testid={`slot-value-${slotKey}`}
              >
                {filename}
              </div>
            </StudioTooltip>

            <div className="flex flex-wrap items-center gap-1.5">
              {crossDepthTag ? (
                <span
                  className="rounded-[1px] border border-[#5ef6ff]/65 bg-[#5ef6ff]/14 px-1.5 py-0.5 font-mono text-[0.6875rem] font-semibold text-[#5ef6ff]"
                  title="Cross-depth Anima adapter"
                >
                  {crossDepthTag}
                </span>
              ) : (
                inspected?.architecture_id && (
                  <span className="rounded-[1px] border border-[#5ef6ff]/45 bg-[#5ef6ff]/10 px-1.5 py-0.5 font-mono text-[0.6875rem] font-semibold uppercase text-[#8dfaff]">
                    {formatArchLabel(inspected.architecture_id)}
                  </span>
                )
              )}
              {inspected && (
                <span className="ms-oled rounded-[1px] px-1.5 py-0.5 font-mono text-[0.6875rem] font-semibold text-[#f3f7fa]">
                  {getPrimaryDtype(inspected)}
                </span>
              )}
              {inspected && inspected.key_count > 0 && (
                <span className="font-mono text-[0.6875rem] tabular-nums text-[#b58994]">
                  {String(inspected.key_count)} tensors
                </span>
              )}
            </div>
          </div>

          {assignedNode.type === "lora" && onLoraWeightChange && (
            <div className="ms-well space-y-2.5 rounded-[1px] p-2.5">
              <div className="space-y-1.5">
                <div className="flex items-center justify-between gap-2 text-[0.75rem]">
                  <span className="font-display text-[0.75rem] font-bold uppercase tracking-[0.1em] text-[#ff8388]">
                    Strength
                  </span>
                  <ScrubNumber
                    size="xs"
                    accent="amber"
                    value={assignedNode.weight}
                    min={-2}
                    max={2}
                    step={0.05}
                    decimals={2}
                    defaultValue={1.0}
                    ariaLabel={`${slotLabel} strength`}
                    onChange={onLoraWeightChange}
                  />
                </div>
                <PrecisionSlider
                  compact
                  hideValue
                  min={-2}
                  max={2}
                  step={0.05}
                  value={assignedNode.weight}
                  defaultValue={1.0}
                  accent="amber"
                  title="Adapter folding strength"
                  onChange={onLoraWeightChange}
                />
              </div>

              {crossDepthTag && onLoraDepthStrategyChange && (
                <div className="flex items-center justify-between gap-2 border-t border-[#ff4d54]/25 pt-2">
                  <span
                    className="font-mono text-[0.6875rem] font-bold uppercase tracking-wider text-[#e28489]"
                    title="Exact applies bottom-up blocks only; Interpolate stretches LoRA layers across all target blocks"
                  >
                    Depth Map
                  </span>
                  <SegmentedControl
                    ariaLabel="Anima depth mapping strategy"
                    size="xs"
                    value={loraDepthStrategy}
                    onValueChange={onLoraDepthStrategyChange}
                    options={[
                      {
                        value: "exact",
                        label: "Exact",
                        tone: "cyan",
                        dataTestId: `slot-depth-${slotKey}-exact`,
                      },
                      {
                        value: "interpolate",
                        label: "Interpolate",
                        tone: "cyan",
                        dataTestId: `slot-depth-${slotKey}-interpolate`,
                      },
                    ]}
                  />
                </div>
              )}

              {archComponents.length > 1 && onLoraTargetComponentsChange && (
                <div className="border-t border-[#ff4d54]/25 pt-2">
                  <button
                    type="button"
                    onClick={() => {
                      setTargetsOpen((prev) => !prev);
                    }}
                    className="flex w-full cursor-pointer items-center justify-between font-mono text-[0.6875rem] font-semibold text-[#d69ba4] transition-colors hover:text-[#5ef6ff]"
                  >
                    <span>
                      TARGETS:{" "}
                      <span className="text-amber-300">
                        {selectedTargets === null
                          ? "ALL"
                          : `${String(selectedTargets.length)}/${String(archComponents.length)}`}
                      </span>
                    </span>
                    {targetsOpen ? (
                      <ChevronUp className="h-3.5 w-3.5" />
                    ) : (
                      <ChevronDown className="h-3.5 w-3.5" />
                    )}
                  </button>
                  {targetsOpen && (
                    <div className="mt-1.5 flex flex-wrap gap-1">
                      {archComponents.map((comp) => {
                        const active =
                          selectedTargets === null || selectedTargets.includes(comp.id);
                        return (
                          <button
                            key={comp.id}
                            type="button"
                            onClick={() => {
                              handleToggleTargetComponent(comp.id);
                            }}
                            className={`cursor-pointer rounded-[1px] border px-1.5 py-0.5 font-mono text-[0.6875rem] font-medium transition-colors ${
                              active
                                ? "border-amber-400/65 bg-amber-500/20 text-amber-100"
                                : "border-[#ff4d54]/25 bg-[#090407] text-[#845762] line-through"
                            }`}
                          >
                            {comp.label}
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {assignedNode.type === "model" && (showModelWeight || showModelDensity) && (
            <div className="ms-well space-y-2.5 rounded-[1px] p-2.5">
              {showModelWeight && onModelWeightChange && (
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between gap-2 text-[0.75rem]">
                    <span className="font-display text-[0.75rem] font-bold uppercase tracking-[0.1em] text-[#ff8388]">
                      Weight
                    </span>
                    <ScrubNumber
                      size="xs"
                      accent="yellow"
                      value={modelWeight}
                      min={-2}
                      max={2}
                      step={0.05}
                      decimals={2}
                      defaultValue={1.0}
                      ariaLabel={`${slotLabel} weight`}
                      onChange={onModelWeightChange}
                    />
                  </div>
                  <PrecisionSlider
                    compact
                    hideValue
                    min={-2}
                    max={2}
                    step={0.05}
                    value={modelWeight}
                    defaultValue={1.0}
                    accent="yellow"
                    dataTestId={`slot-weight-${slotKey}`}
                    title="Relative task-vector weight for this model (double-click to reset to 1.00)"
                    onChange={onModelWeightChange}
                  />
                </div>
              )}

              {showModelDensity && onModelDensityChange && (
                <div
                  className={`space-y-1.5 ${
                    showModelWeight ? "border-t border-[#ff4d54]/25 pt-2" : ""
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 text-[0.75rem]">
                    <span className="font-display text-[0.75rem] font-bold uppercase tracking-[0.1em] text-[#ff8388]">
                      Density{" "}
                      {modelDensity === null && (
                        <span className="font-mono font-normal normal-case tracking-normal text-[#9d6f7b]">
                          (def)
                        </span>
                      )}
                    </span>
                    <div className="flex items-center gap-1.5">
                      {modelDensity !== null && (
                        <button
                          type="button"
                          onClick={() => {
                            onModelDensityChange(null);
                          }}
                          className="cursor-pointer rounded-[1px] border border-[#ff4d54]/40 bg-[#12060b] px-1.5 py-0.5 font-mono text-[0.625rem] font-semibold uppercase tracking-wider text-[#e28489] transition-colors hover:border-[#5ef6ff]/70 hover:text-[#5ef6ff]"
                          title="Reset to algorithm default density"
                        >
                          reset
                        </button>
                      )}
                      <ScrubNumber
                        size="xs"
                        accent="cyan"
                        value={effectiveDensity}
                        min={0}
                        max={1}
                        step={0.05}
                        decimals={2}
                        defaultValue={defaultDensity}
                        ariaLabel={`${slotLabel} density`}
                        onChange={(next) => {
                          onModelDensityChange(next);
                        }}
                      />
                    </div>
                  </div>
                  <PrecisionSlider
                    compact
                    hideValue
                    min={0}
                    max={1}
                    step={0.05}
                    value={effectiveDensity}
                    defaultValue={defaultDensity}
                    accent="cyan"
                    dataTestId={`slot-density-${slotKey}`}
                    title="Per-model keep/trim density (overrides algorithm default)"
                    onChange={(next) => {
                      onModelDensityChange(next);
                    }}
                  />
                </div>
              )}
            </div>
          )}
        </div>
      ) : (
        <button
          type="button"
          onClick={() => {
            setPickerOpen(true);
            setSearch("");
          }}
          className="ms-cp-hover-beam group/drop mt-3 flex min-h-[4.25rem] cursor-pointer flex-col items-center justify-center gap-1.5 rounded-[1px] border border-dashed border-[#ff4d54]/35 bg-[#0a0408]/90 px-3 py-3 text-center transition-all hover:border-[#5ef6ff]/80"
        >
          <span className="flex h-7 w-7 items-center justify-center rounded-[1px] border border-[#ff4d54]/40 bg-[#1a0a11] text-[#ff8388] transition-colors group-hover/drop:border-[#5ef6ff]/75 group-hover/drop:text-[#5ef6ff]">
            {allowAdapters ? (
              <Sparkles className="h-3.5 w-3.5" />
            ) : accent === "slate" ? (
              <Layers className="h-3.5 w-3.5" />
            ) : (
              <Upload className="h-3.5 w-3.5" />
            )}
          </span>
          <span className="font-mono text-[0.75rem] font-medium uppercase tracking-wider text-[#d4a5af] transition-colors group-hover/drop:text-[#5ef6ff]">
            {allowAdapters ? "Drop LoRA or choose adapter" : "Drop checkpoint or select"}
          </span>
        </button>
      )}
    </div>
  );
}
