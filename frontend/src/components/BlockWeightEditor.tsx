import { AudioWaveform, BarChart3, ChevronDown, Lock, SlidersHorizontal, Unlock } from "lucide-react";
import { useMemo, useState } from "react";
import type { ArchProfile, BlockGroup } from "../api/types.ts";
import {
  buildSmoothEqPath,
  getPresetPreviewPolyline,
  type EqPoint,
} from "../lib/equalizerGeometry.ts";
import { clampNumber } from "../lib/numeric.ts";
import { playSound } from "../lib/soundFx.ts";
import { getMethodAlphaConfig, useRecipeStore } from "../store/recipeStore.ts";
import { CURVE_PRESETS, type CurvePresetDef } from "../utils/curves.ts";
import { BlockEqualizerCanvas } from "./BlockEqualizerCanvas.tsx";
import { PrecisionSlider } from "./PrecisionSlider.tsx";
import { ScrubNumber, SegmentedControl, StudioSwitch } from "./ui/index.ts";

export interface BlockWeightEditorProps {
  activeArch: ArchProfile | undefined;
  targetNodeId?: string;
  methodId?: string;
  defaultAlpha: number;
  blockWeights: Record<string, number>;
  componentWeights: Record<string, number>;
  overrideProtectedKeys: boolean;
  allowRescaledFp16: boolean;
  preserveBaseLlmAdapter?: boolean;
}

type EqualizerViewMode = "graphic" | "sliders";

function HeaderCurvePreview({
  blocks,
  blockWeights,
  defaultAlpha,
  minAlpha,
  maxAlpha,
}: {
  blocks: readonly BlockGroup[];
  blockWeights: Record<string, number>;
  defaultAlpha: number;
  minAlpha: number;
  maxAlpha: number;
}) {
  const width = 184;
  const height = 32;
  const padX = 4;
  const padY = 4;
  const span = Math.max(0.0001, maxAlpha - minAlpha);

  const { curve, area, refY } = useMemo(() => {
    const defaultNorm = clampNumber((defaultAlpha - minAlpha) / span, 0, 1);
    const refLineY = height - padY - defaultNorm * (height - padY * 2);
    if (blocks.length === 0) {
      return { curve: "", area: "", refY: refLineY };
    }
    const pts: EqPoint[] = blocks.map((block, index) => {
      const x =
        blocks.length === 1
          ? width / 2
          : padX + (index / (blocks.length - 1)) * (width - padX * 2);
      const w = blockWeights[block.id] ?? defaultAlpha;
      const norm = clampNumber((w - minAlpha) / span, 0, 1);
      const y = height - padY - norm * (height - padY * 2);
      return { x, y };
    });
    const path = buildSmoothEqPath(pts, padY, height - padY);
    const first = pts[0];
    const last = pts[pts.length - 1];
    const areaPath =
      path && first && last
        ? `${path} L ${last.x.toFixed(1)} ${(height - padY).toFixed(1)} L ${first.x.toFixed(1)} ${(height - padY).toFixed(1)} Z`
        : "";
    return { curve: path, area: areaPath, refY: refLineY };
  }, [blocks, blockWeights, defaultAlpha, minAlpha, span]);

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${String(width)} ${String(height)}`}
      className="ms-oled shrink-0 overflow-hidden rounded-[1px]"
      aria-label="Block weight curve preview"
    >
      <defs>
        <linearGradient id="msMiniEqGrad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#5ef6ff" stopOpacity="0.34" />
          <stop offset="100%" stopColor="#5ef6ff" stopOpacity="0.02" />
        </linearGradient>
      </defs>
      <line
        x1={padX}
        y1={refY}
        x2={width - padX}
        y2={refY}
        stroke="rgba(252,238,10,0.5)"
        strokeDasharray="2 2"
        strokeWidth={1}
      />
      {area && <path d={area} fill="url(#msMiniEqGrad)" />}
      {curve && (
        <path
          d={curve}
          fill="none"
          stroke="#5ef6ff"
          strokeWidth={1.8}
          strokeLinejoin="miter"
          strokeLinecap="square"
        />
      )}
    </svg>
  );
}

function PresetCurveIcon({
  presetId,
  active,
}: {
  presetId: CurvePresetDef["id"];
  active: boolean;
}) {
  const points = useMemo(() => getPresetPreviewPolyline(presetId), [presetId]);
  return (
    <svg
      width={18}
      height={12}
      viewBox="0 0 18 12"
      aria-hidden="true"
      className="shrink-0 overflow-visible"
    >
      <polyline
        fill="none"
        stroke={active ? "#5ef6ff" : "#d67a80"}
        strokeWidth={1.6}
        strokeLinecap="square"
        strokeLinejoin="miter"
        points={points}
      />
    </svg>
  );
}

export function BlockWeightEditor({
  activeArch,
  targetNodeId,
  methodId = "weighted_sum",
  defaultAlpha,
  blockWeights,
  componentWeights,
  overrideProtectedKeys,
  allowRescaledFp16,
  preserveBaseLlmAdapter = true,
}: BlockWeightEditorProps) {
  const alphaCfg = useMemo(() => getMethodAlphaConfig(methodId), [methodId]);
  const [expanded, setExpanded] = useState(false);
  const [viewMode, setViewMode] = useState<EqualizerViewMode>("graphic");
  const [componentsOpen, setComponentsOpen] = useState(false);

  const activePresetId = useRecipeStore((s) => s.activePresetId);
  const setDefaultAlpha = useRecipeStore((s) => s.setDefaultAlpha);
  const setBlockWeight = useRecipeStore((s) => s.setBlockWeight);
  const setComponentWeight = useRecipeStore((s) => s.setComponentWeight);
  const clearComponentWeight = useRecipeStore((s) => s.clearComponentWeight);
  const applyPreset = useRecipeStore((s) => s.applyPreset);
  const applyBlockWeights = useRecipeStore((s) => s.applyBlockWeights);
  const clearBlockWeights = useRecipeStore((s) => s.clearBlockWeights);
  const setSafetyFlag = useRecipeStore((s) => s.setSafetyFlag);

  const blocks = useMemo(() => activeArch?.blocks ?? [], [activeArch]);
  const components = useMemo(() => activeArch?.components ?? [], [activeArch]);
  const protectedRules = activeArch?.protected_keys ?? [];
  const customBlockCount = Object.keys(blockWeights).length;

  const groupedBlocks = useMemo(() => {
    const groups = new Map<string, BlockGroup[]>();
    for (const block of blocks) {
      const list = groups.get(block.group);
      if (list) {
        list.push(block);
      } else {
        groups.set(block.group, [block]);
      }
    }
    return Array.from(groups.entries());
  }, [blocks]);

  return (
    <section
      data-testid="block-weight-editor"
      className="ms-deck ms-hud-brackets relative p-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2.5">
        <div className="flex flex-wrap items-center gap-2">
          <AudioWaveform className="h-4 w-4 text-[#5ef6ff]" />
          <h3 className="ms-section-label">Block Equalizer</h3>
          <span
            data-testid="block-count-badge"
            className="ms-oled rounded-[1px] px-2 py-0.5 font-mono text-[0.75rem] font-semibold tabular-nums text-[#8dfaff]"
          >
            {String(blocks.length)} BLOCKS
          </span>
          {customBlockCount > 0 && (
            <span className="rounded-[1px] border border-[#fcee0a]/65 bg-[#fcee0a]/12 px-2 py-0.5 font-mono text-[0.6875rem] font-semibold tabular-nums text-[#fcee0a]">
              {String(customBlockCount)} CUSTOM
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <HeaderCurvePreview
            blocks={blocks}
            blockWeights={blockWeights}
            defaultAlpha={defaultAlpha}
            minAlpha={alphaCfg.min}
            maxAlpha={alphaCfg.max}
          />

          {components.length > 0 && (
            <button
              type="button"
              data-testid="components-expand-toggle"
              onClick={() => {
                playSound("click");
                setComponentsOpen((prev) => !prev);
              }}
              className={`ms-chamfer-br-sm min-h-[2rem] cursor-pointer whitespace-nowrap rounded-[1px] border px-2.5 py-1 font-display text-[0.75rem] font-bold uppercase tracking-[0.08em] transition-all ${
                componentsOpen
                  ? "border-[#5ef6ff]/85 bg-[#5ef6ff]/16 text-[#5ef6ff]"
                  : "ms-btn-secondary"
              }`}
            >
              Components ({String(components.length)})
            </button>
          )}

          <button
            type="button"
            data-testid="equalizer-expand-toggle"
            onClick={() => {
              playSound("click");
              setExpanded((prev) => !prev);
            }}
            className={`ms-chamfer-br-sm flex min-h-[2rem] cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-[1px] border px-3 py-1 font-display text-[0.75rem] font-bold uppercase tracking-[0.08em] transition-all ${
              expanded
                ? "border-[#fcee0a]/85 bg-[#fcee0a]/14 text-[#fcee0a]"
                : "ms-btn-cyan"
            }`}
          >
            <span>{expanded ? "Collapse EQ" : `Expand ${String(blocks.length)} Blocks`}</span>
            <ChevronDown
              className={`h-3.5 w-3.5 transition-transform duration-200 ${expanded ? "rotate-180" : ""}`}
            />
          </button>
        </div>
      </div>

      <div className="ms-cp-divider mt-2.5" aria-hidden="true" />

      <div className="mt-3.5 grid grid-cols-1 gap-3 @[780px]:grid-cols-[24rem_1fr] @[780px]:items-center">
        <div className="ms-well rounded-[1px] px-3.5 py-2.5">
          <PrecisionSlider
            id="global-merge-alpha"
            dataTestId="global-alpha-slider"
            label={alphaCfg.label}
            value={defaultAlpha}
            min={alphaCfg.min}
            max={alphaCfg.max}
            step={0.01}
            defaultValue={alphaCfg.defaultValue}
            accent="cyan"
            showNumericInput
            decimals={2}
            onChange={(next) => {
              setDefaultAlpha(next, targetNodeId);
            }}
          />
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {CURVE_PRESETS.map((preset) => {
            const active = activePresetId === preset.id;
            return (
              <button
                key={preset.id}
                type="button"
                data-testid={`curve-preset-${preset.id}`}
                title={preset.description}
                onClick={() => {
                  playSound("step");
                  if (preset.id === "flat") {
                    clearBlockWeights(targetNodeId);
                  } else {
                    applyPreset(preset.id, blocks, targetNodeId);
                  }
                }}
                className={`ms-chamfer-br-sm inline-flex cursor-pointer items-center gap-2 whitespace-nowrap rounded-[1px] border px-2.5 py-1.5 font-display text-[0.8125rem] font-bold uppercase tracking-[0.06em] transition-all active:scale-[0.985] ${
                  active
                    ? "border-[#5ef6ff]/90 bg-gradient-to-r from-[#5ef6ff]/22 via-[#5ef6ff]/10 to-[#1a0a12] text-[#5ef6ff] shadow-[0_0_12px_rgba(94,246,255,0.22)]"
                    : "ms-cp-hover-beam border-[#ff4d54]/35 bg-[#12060b] text-[#e6b3ba] hover:border-[#5ef6ff]/75 hover:text-[#5ef6ff]"
                }`}
              >
                <PresetCurveIcon presetId={preset.id} active={active} />
                <span>{preset.label}</span>
              </button>
            );
          })}
        </div>
      </div>

      {componentsOpen && components.length > 0 && (
        <div
          data-testid="component-weights-drawer"
          className="ms-animate-in mt-3.5 space-y-2 border-t border-[#ff4d54]/25 pt-3"
        >
          <div className="font-mono text-[0.6875rem] font-bold uppercase tracking-[0.1em] text-[#ff8388]">
            Component Overrides // inherits Global {alphaCfg.shortLabel} unless customized
          </div>
          <div className="grid grid-cols-1 gap-2.5 @[600px]:grid-cols-2 @[1080px]:grid-cols-3">
            {components.map((comp) => {
              const hasOverride = comp.id in componentWeights;
              const current = componentWeights[comp.id] ?? defaultAlpha;
              return (
                <div
                  key={comp.id}
                  className="ms-well flex items-center gap-2.5 rounded-[1px] px-3 py-2"
                >
                  <div className="w-36 shrink-0">
                    <div
                      className="flex items-center gap-1.5 truncate text-[0.8125rem] font-semibold text-[#eef4f8]"
                      title={comp.pattern}
                    >
                      <span
                        aria-hidden="true"
                        className={`h-1.5 w-1.5 shrink-0 ${
                          hasOverride ? "ms-led-cyan" : "bg-[#6b3946]"
                        }`}
                      />
                      <span className="truncate">{comp.label}</span>
                    </div>
                    <div className="mt-0.5 flex items-center gap-1.5 pl-3 font-mono text-[0.6875rem] text-[#b58994]">
                      <span>{hasOverride ? "Custom" : `Global ${alphaCfg.shortLabel}`}</span>
                      {hasOverride && (
                        <button
                          type="button"
                          onClick={() => {
                            clearComponentWeight(comp.id, targetNodeId);
                          }}
                          className="cursor-pointer font-semibold text-[#5ef6ff] hover:underline"
                        >
                          reset
                        </button>
                      )}
                    </div>
                  </div>
                  <div className="min-w-0 flex-1">
                    <PrecisionSlider
                      compact
                      value={current}
                      min={alphaCfg.min}
                      max={alphaCfg.max}
                      step={0.01}
                      defaultValue={comp.default_alpha}
                      decimals={2}
                      accent={hasOverride ? "cyan" : "yellow"}
                      onChange={(next) => {
                        setComponentWeight(comp.id, next, targetNodeId);
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {expanded && (
        <div
          data-testid="block-sliders-drawer"
          className="ms-animate-in mt-4 space-y-3 border-t border-[#ff4d54]/25 pt-3.5"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <span className="font-display text-[0.8125rem] font-bold uppercase tracking-[0.1em] text-[#ff8388]">
                Per-Block Schedule
              </span>
              <span className="font-mono text-[0.75rem] tabular-nums text-[#b58994]">
                {String(blocks.length)} BANDS // {alphaCfg.min.toFixed(1)}–{alphaCfg.max.toFixed(1)}
              </span>
            </div>

            <SegmentedControl
              ariaLabel="Block equalizer view mode"
              size="xs"
              value={viewMode}
              onValueChange={setViewMode}
              options={[
                {
                  value: "graphic",
                  label: "Graphic EQ",
                  icon: <BarChart3 className="h-3.5 w-3.5" />,
                  tone: "cyan",
                  dataTestId: "eq-view-graphic",
                },
                {
                  value: "sliders",
                  label: "Sliders",
                  icon: <SlidersHorizontal className="h-3.5 w-3.5" />,
                  tone: "yellow",
                  dataTestId: "eq-view-sliders",
                },
              ]}
            />
          </div>

          {viewMode === "graphic" ? (
            <BlockEqualizerCanvas
              blocks={blocks}
              blockWeights={blockWeights}
              defaultAlpha={defaultAlpha}
              minAlpha={alphaCfg.min}
              maxAlpha={alphaCfg.max}
              shortLabel={alphaCfg.shortLabel}
              onCommitBlockWeights={(w) => {
                applyBlockWeights(w, targetNodeId);
              }}
              onResetAll={() => {
                clearBlockWeights(targetNodeId);
              }}
            />
          ) : (
            <div className="space-y-3">
              {groupedBlocks.map(([groupName, groupBlocks]) => (
                <div key={groupName} className="space-y-1.5">
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-[0.75rem] font-bold uppercase tracking-[0.12em] text-[#5ef6ff]">
                      {groupName}
                    </span>
                    <span className="font-mono text-[0.75rem] tabular-nums text-[#b58994]">
                      {String(groupBlocks.length)}
                    </span>
                  </div>
                  <div className="grid grid-cols-1 gap-2 @[560px]:grid-cols-2 @[1040px]:grid-cols-3">
                    {groupBlocks.map((block) => {
                      const hasCustom = block.id in blockWeights;
                      const weight = blockWeights[block.id] ?? defaultAlpha;
                      return (
                        <div
                          key={block.id}
                          data-testid={`block-slider-row-${block.id}`}
                          className="ms-well flex items-center gap-2 rounded-[1px] px-2.5 py-1.5"
                        >
                          <span
                            className="w-24 shrink-0 truncate font-mono text-[0.75rem] font-semibold tabular-nums text-[#eef4f8]"
                            title={`${block.label} (${block.pattern})`}
                          >
                            {block.label}
                          </span>
                          <div className="min-w-0 flex-1">
                            <PrecisionSlider
                              compact
                              hideValue
                              value={weight}
                              min={alphaCfg.min}
                              max={alphaCfg.max}
                              step={0.01}
                              defaultValue={defaultAlpha}
                              decimals={2}
                              accent={hasCustom ? "cyan" : "yellow"}
                              dataTestId={`block-slider-${block.id}`}
                              onChange={(next) => {
                                setBlockWeight(block.id, next, targetNodeId);
                              }}
                            />
                          </div>
                          <ScrubNumber
                            size="xs"
                            accent={hasCustom ? "cyan" : "yellow"}
                            value={weight}
                            min={alphaCfg.min}
                            max={alphaCfg.max}
                            step={0.01}
                            decimals={2}
                            defaultValue={defaultAlpha}
                            ariaLabel={`${block.label} weight`}
                            onChange={(next) => {
                              setBlockWeight(block.id, next, targetNodeId);
                            }}
                          />
                        </div>
                      );
                    })}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {protectedRules.length > 0 && (
        <div
          data-testid="protected-keys-section"
          className="mt-3.5 flex flex-wrap items-center justify-between gap-3 border-t border-[#ff4d54]/25 pt-3"
        >
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="mr-1 font-display text-[0.75rem] font-bold uppercase tracking-[0.12em] text-[#ff8388]">
              ICE // Safety Locks
            </span>
            {protectedRules.map((rule) => {
              const isUnlocked =
                overrideProtectedKeys ||
                (rule.id === "llm_adapter_lock" && !preserveBaseLlmAdapter);
              return (
                <span
                  key={rule.id}
                  data-testid={`protected-pill-${rule.id}`}
                  data-pattern={rule.pattern}
                  title={`Pattern: ${rule.pattern}${rule.reason ? `\n${rule.reason}` : ""}`}
                  className={`inline-flex items-center gap-1.5 rounded-[1px] border px-2.5 py-0.5 font-mono text-[0.6875rem] font-semibold uppercase ${
                    isUnlocked
                      ? "border-amber-400/65 bg-amber-500/16 text-amber-200"
                      : "border-emerald-400/55 bg-emerald-500/14 text-emerald-200"
                  }`}
                >
                  <span
                    aria-hidden="true"
                    className={`h-1.5 w-1.5 ${
                      isUnlocked ? "ms-led-amber" : "ms-led-emerald"
                    }`}
                  />
                  {isUnlocked ? <Unlock className="h-3 w-3" /> : <Lock className="h-3 w-3" />}
                  {rule.label}
                </span>
              );
            })}
          </div>

          <div className="flex flex-wrap items-center gap-4">
            {activeArch?.family === "anima" && (
              <StudioSwitch
                size="xs"
                tone="emerald"
                dataTestId="preserve-base-llm-adapter-toggle"
                checked={preserveBaseLlmAdapter}
                onCheckedChange={(checked) => {
                  setSafetyFlag("preserve_base_llm_adapter", checked);
                }}
                label="Preserve Base LLM Adapter"
                title="Keep base checkpoint llm_adapter weights untouched to preserve prompt adherence"
              />
            )}

            <StudioSwitch
              size="xs"
              tone="amber"
              dataTestId="allow-rescaled-fp16-toggle"
              checked={allowRescaledFp16}
              onCheckedChange={(checked) => {
                setSafetyFlag("allow_rescaled_fp16", checked);
              }}
              label="Allow rescaled FP16"
              title="Acknowledge rescaled FP16 checkpoints (SD1.5/SDXL)"
            />

            <StudioSwitch
              size="xs"
              tone="amber"
              dataTestId="override-protected-toggle"
              checked={overrideProtectedKeys}
              onCheckedChange={(checked) => {
                setSafetyFlag("override_protected_keys", checked);
              }}
              label="Override locks"
            />
          </div>
        </div>
      )}
    </section>
  );
}
