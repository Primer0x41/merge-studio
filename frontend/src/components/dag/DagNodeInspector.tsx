import { ArrowDown, ArrowUp, ChevronDown, ChevronUp, X } from "lucide-react";
import { useMemo, useState } from "react";
import type {
  ArchProfile,
  DitTransformerMode,
  MethodSpec,
  OutputPrefixMode,
  RecipeNode,
} from "../../api/types.ts";
import { useCatalogStore } from "../../store/catalogStore.ts";
import { getMethodAlphaConfig, useRecipeStore } from "../../store/recipeStore.ts";
import { CURVE_PRESETS } from "../../utils/curves.ts";
import {
  formatArchLabel,
  formatCrossDepthTag,
  getBasename,
  getParentDir,
  getPrimaryDtype,
} from "../../utils/formatters.ts";
import { PrecisionSlider } from "../PrecisionSlider.tsx";
import { ScrubNumber, SegmentedControl, StudioSelect, StudioSwitch } from "../ui/index.ts";
import {
  getInputRoleLabel,
  getNodeDisplayName,
  getWiredModelRoleInfo,
} from "./dagHelpers.ts";

export interface DagNodeInspectorProps {
  activeArch?: ArchProfile | undefined;
  methods: readonly MethodSpec[];
}

function formatInspectorChoice(paramName: string, choice: string): string {
  if (paramName === "rescale_mode") {
    if (choice === "analytical") return "Analytical (1/d)";
    if (choice === "l1_norm") return "L1 Norm";
  }
  return choice;
}

export function DagNodeInspector({ activeArch, methods }: DagNodeInspectorProps) {
  const models = useCatalogStore((s) => s.models);
  const recipe = useRecipeStore((s) => s.recipe);
  const selectedNodeId = useRecipeStore((s) => s.selectedNodeId);
  const setLoraWeight = useRecipeStore((s) => s.setLoraWeight);
  const setLoraDepthStrategy = useRecipeStore((s) => s.setLoraDepthStrategy);
  const setLoraTargetComponents = useRecipeStore((s) => s.setLoraTargetComponents);
  const setModelWeight = useRecipeStore((s) => s.setModelWeight);
  const setModelDensity = useRecipeStore((s) => s.setModelDensity);
  const updateMergeNodeMethod = useRecipeStore((s) => s.updateMergeNodeMethod);
  const updateMergeNodeAlpha = useRecipeStore((s) => s.updateMergeNodeAlpha);
  const updateMergeNodeParam = useRecipeStore((s) => s.updateMergeNodeParam);
  const reorderMergeNodeInputs = useRecipeStore((s) => s.reorderMergeNodeInputs);
  const setMergeInputWeight = useRecipeStore((s) => s.setMergeInputWeight);
  const setMergeInputDensity = useRecipeStore((s) => s.setMergeInputDensity);
  const setBlockWeight = useRecipeStore((s) => s.setBlockWeight);
  const setComponentWeight = useRecipeStore((s) => s.setComponentWeight);
  const clearComponentWeight = useRecipeStore((s) => s.clearComponentWeight);
  const applyPreset = useRecipeStore((s) => s.applyPreset);
  const clearBlockWeights = useRecipeStore((s) => s.clearBlockWeights);
  const disconnectEdge = useRecipeStore((s) => s.disconnectEdge);
  const setOutputNodeId = useRecipeStore((s) => s.setOutputNodeId);
  const setSafetyFlag = useRecipeStore((s) => s.setSafetyFlag);
  const setOutputConfig = useRecipeStore((s) => s.setOutputConfig);
  const removeNode = useRecipeStore((s) => s.removeNode);

  const [scheduleOpen, setScheduleOpen] = useState(false);

  const nodeMap = useMemo(
    () => new Map<string, RecipeNode>(recipe.nodes.map((n) => [n.id, n])),
    [recipe.nodes],
  );

  const selectedNode = useMemo(
    () => (selectedNodeId ? nodeMap.get(selectedNodeId) : undefined),
    [nodeMap, selectedNodeId],
  );

  const inspected = useMemo(
    () =>
      selectedNode && selectedNode.type !== "merge"
        ? models.find((m) => m.path === selectedNode.path)
        : undefined,
    [selectedNode, models],
  );

  const modelRole = useMemo(
    () =>
      selectedNode?.type === "model"
        ? getWiredModelRoleInfo(selectedNode.id, recipe.nodes, methods)
        : null,
    [selectedNode, recipe.nodes, methods],
  );

  const selectedMethodSpec = useMemo(
    () =>
      selectedNode?.type === "merge"
        ? methods.find((item) => item.id === selectedNode.method)
        : undefined,
    [methods, selectedNode],
  );

  const allDensitiesOverridden = useMemo(() => {
    if (selectedNode?.type !== "merge" || !selectedMethodSpec?.supports_per_model_density) {
      return false;
    }
    const taskIds = selectedNode.inputs.slice(1).filter((id) => {
      const n = nodeMap.get(id);
      return n !== undefined && (n.type === "model" || n.type === "merge");
    });
    if (taskIds.length === 0) return false;
    return taskIds.every((id) => {
      if (selectedNode.input_densities && id in selectedNode.input_densities) {
        return true;
      }
      const n = nodeMap.get(id);
      return n?.type === "model" && n.density !== undefined && n.density !== null;
    });
  }, [selectedNode, selectedMethodSpec, nodeMap]);

  const modelConsumerCount = useMemo(() => {
    if (selectedNode?.type !== "model") return 0;
    return recipe.nodes.filter(
      (n) => n.type === "merge" && n.inputs.includes(selectedNode.id),
    ).length;
  }, [selectedNode, recipe.nodes]);

  const archComponents = activeArch?.components ?? [];

  const moveMergeInput = (mergeId: string, inputs: string[], fromIdx: number, delta: number) => {
    const toIdx = fromIdx + delta;
    if (toIdx < 0 || toIdx >= inputs.length) return;
    const next = [...inputs];
    const item = next[fromIdx];
    const swap = next[toIdx];
    if (item === undefined || swap === undefined) return;
    next[fromIdx] = swap;
    next[toIdx] = item;
    reorderMergeNodeInputs(mergeId, next);
  };

  if (!selectedNode) {
    return (
      <div data-testid="dag-node-inspector" className="p-3">
        <div className="ms-well rounded-[1px] border-dashed px-4 py-10 text-center">
          <p className="font-display text-[0.875rem] font-bold uppercase tracking-wider text-[#ff8388]">
            No node selected
          </p>
          <p className="mt-1.5 text-[0.8125rem] leading-relaxed text-[#b58994]">
            Click any Checkpoint, LoRA, or Merge node on the DAG canvas to inspect or tune its
            settings here.
          </p>
        </div>
      </div>
    );
  }

  const crossDepthTag =
    selectedNode.type === "lora"
      ? formatCrossDepthTag(inspected?.architecture_id, recipe.architecture_id)
      : null;

  return (
    <div data-testid="dag-node-inspector" className="ms-animate-in min-w-0 space-y-3 p-3">
      <div className="ms-card ms-hud-brackets min-w-0 space-y-2 p-3">
        <div className="flex items-start justify-between gap-2">
          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-center gap-1.5">
              {selectedNode.type === "model" && modelRole && (
                <span className="rounded-[1px] border border-[#ff4d54]/70 bg-[#ff4d54]/14 px-2 py-0.5 font-display text-[0.75rem] font-bold uppercase tracking-[0.08em] text-[#ff8388]">
                  {modelRole.roleLabel}
                </span>
              )}
              {selectedNode.type === "lora" && (
                <span className="rounded-[1px] border border-amber-400/65 bg-amber-500/18 px-2 py-0.5 font-display text-[0.75rem] font-bold uppercase tracking-[0.08em] text-amber-200">
                  {inspected?.adapter_format ?? "LoRA"}
                </span>
              )}
              {selectedNode.type === "merge" && (
                <span
                  className={`rounded-[1px] border px-2 py-0.5 font-display text-[0.75rem] font-bold uppercase tracking-[0.08em] ${
                    selectedNode.id === recipe.output_node_id
                      ? "border-emerald-400/65 bg-emerald-500/18 text-emerald-200"
                      : "border-[#fcee0a]/65 bg-[#fcee0a]/12 text-[#fcee0a]"
                  }`}
                >
                  {selectedNode.id === recipe.output_node_id ? "Output Merge" : "Merge Node"}
                </span>
              )}
              {crossDepthTag ? (
                <span className="rounded-[1px] border border-[#5ef6ff]/65 bg-[#5ef6ff]/14 px-1.5 py-0.5 font-mono text-[0.6875rem] font-semibold text-[#5ef6ff]">
                  {crossDepthTag}
                </span>
              ) : (
                inspected?.architecture_id && (
                  <span className="ms-oled rounded-[1px] px-1.5 py-0.5 font-mono text-[0.6875rem] uppercase text-[#5ef6ff]">
                    {formatArchLabel(inspected.architecture_id)}
                  </span>
                )
              )}
              {inspected && (
                <span className="ms-oled rounded-[1px] px-1.5 py-0.5 font-mono text-[0.6875rem] text-[#f3f7fa]">
                  {getPrimaryDtype(inspected)}
                </span>
              )}
            </div>

            <h3
              className="mt-2 truncate text-[0.9375rem] font-bold text-white"
              title={
                selectedNode.type === "merge"
                  ? (selectedMethodSpec?.name ?? selectedNode.method)
                  : `${selectedNode.path}\nFolder: ${getParentDir(selectedNode.path)}`
              }
            >
              {selectedNode.type === "merge"
                ? (selectedMethodSpec?.name ?? selectedNode.method)
                : (selectedNode.label ?? getBasename(selectedNode.path))}
            </h3>
          </div>

          {selectedNode.id !== recipe.output_node_id && (
            <button
              type="button"
              onClick={() => {
                removeNode(selectedNode.id);
              }}
              className="shrink-0 cursor-pointer rounded-[1px] border border-[#ff3b5c]/65 bg-[#ff3b5c]/18 px-2 py-1 font-display text-[0.75rem] font-bold uppercase tracking-wider text-[#ffd0d8] transition-colors hover:bg-[#ff3b5c]/35 hover:text-white"
              title="Remove node from graph"
            >
              Remove
            </button>
          )}
        </div>

        {selectedNode.type !== "merge" && (
          <div
            className="truncate font-mono text-[0.6875rem] text-[#b58994]"
            title={selectedNode.path}
          >
            {getParentDir(selectedNode.path)}
          </div>
        )}
      </div>

      {selectedNode.type === "model" && modelRole && (
        <div className="ms-card min-w-0 space-y-3 p-3">
          {modelRole.isBaseOnly ? (
            <div className="ms-well rounded-[1px] px-3 py-2.5 text-[0.8125rem] leading-relaxed text-[#e6cbd2]">
              Wired as the <span className="font-semibold text-white">Base Anchor</span> reference
              model. Task weights and densities apply only to downstream task models.
            </div>
          ) : modelRole.showWeight || modelRole.showDensity ? (
            <>
              {modelRole.showWeight && (
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-[0.8125rem]">
                    <span className="font-display text-[0.8125rem] font-bold uppercase tracking-[0.08em] text-[#ff8388]">
                      Task Weight
                    </span>
                    <span className="font-mono font-bold tabular-nums text-[#fcee0a]">
                      {(selectedNode.weight ?? 1.0).toFixed(2)}
                    </span>
                  </div>
                  <PrecisionSlider
                    compact
                    hideValue
                    min={-2}
                    max={2}
                    step={0.05}
                    value={selectedNode.weight ?? 1.0}
                    defaultValue={1.0}
                    accent="yellow"
                    onChange={(w) => {
                      setModelWeight(selectedNode.id, w);
                    }}
                  />
                </div>
              )}

              {modelRole.showDensity && (
                <div className="space-y-1.5 border-t border-[#ff4d54]/25 pt-2.5">
                  <div className="flex items-center justify-between text-[0.8125rem]">
                    <span className="font-display text-[0.8125rem] font-bold uppercase tracking-[0.08em] text-[#ff8388]">
                      Density{" "}
                      {(selectedNode.density === undefined || selectedNode.density === null) && (
                        <span className="font-mono text-[0.6875rem] font-normal normal-case text-[#b58994]">
                          (default)
                        </span>
                      )}
                    </span>
                    <div className="flex items-center gap-2">
                      {selectedNode.density !== undefined && selectedNode.density !== null && (
                        <button
                          type="button"
                          onClick={() => {
                            setModelDensity(selectedNode.id, null);
                          }}
                          className="cursor-pointer font-mono text-[0.6875rem] font-semibold uppercase text-[#d69ba4] hover:text-[#5ef6ff]"
                        >
                          reset
                        </button>
                      )}
                      <span className="font-mono font-bold tabular-nums text-[#5ef6ff]">
                        {(selectedNode.density ?? modelRole.defaultDensity).toFixed(2)}
                      </span>
                    </div>
                  </div>
                  <PrecisionSlider
                    compact
                    hideValue
                    min={0}
                    max={1}
                    step={0.05}
                    value={selectedNode.density ?? modelRole.defaultDensity}
                    defaultValue={modelRole.defaultDensity}
                    accent="cyan"
                    onChange={(d) => {
                      setModelDensity(selectedNode.id, d);
                    }}
                  />
                </div>
              )}
              {modelConsumerCount > 1 && (
                <div className="ms-well rounded-[1px] px-2.5 py-1.5 text-[0.75rem] leading-snug text-[#d4a5af]">
                  Shared across {String(modelConsumerCount)} merge stages — tune independent per-edge
                  weights &amp; densities inside each Merge node&apos;s Input Order list.
                </div>
              )}
            </>
          ) : (
            <div className="ms-well rounded-[1px] px-3 py-2.5 text-[0.8125rem] leading-relaxed text-[#e6cbd2]">
              {modelRole.isWired
                ? "Blend ratio for this merge method is controlled by the connected Merge node's weight slider."
                : "Drag from this node's right handle to a Merge node input to wire it into your recipe."}
            </div>
          )}
        </div>
      )}

      {selectedNode.type === "lora" && (
        <div className="ms-card min-w-0 space-y-3 p-3">
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-[0.8125rem]">
              <span className="font-display text-[0.8125rem] font-bold uppercase tracking-[0.08em] text-[#ff8388]">
                Adapter Strength
              </span>
              <span className="font-mono font-bold tabular-nums text-amber-300">
                {selectedNode.weight.toFixed(2)}
              </span>
            </div>
            <PrecisionSlider
              compact
              hideValue
              min={-2}
              max={2}
              step={0.05}
              value={selectedNode.weight}
              defaultValue={1.0}
              accent="amber"
              onChange={(w) => {
                setLoraWeight(selectedNode.id, w);
              }}
            />
          </div>

          {crossDepthTag && (
            <div className="space-y-1.5 border-t border-[#ff4d54]/25 pt-2.5">
              <div className="flex items-center justify-between gap-2">
                <span className="font-display text-[0.8125rem] font-bold uppercase tracking-[0.08em] text-[#ff8388]">
                  Anima Depth Map
                </span>
                <span className="font-mono text-[0.6875rem] text-[#5ef6ff]">{crossDepthTag}</span>
              </div>
              <SegmentedControl
                ariaLabel="Anima depth map strategy"
                size="xs"
                fullWidth
                value={selectedNode.depth_strategy ?? "exact"}
                onValueChange={(mode) => {
                  setLoraDepthStrategy(selectedNode.id, mode);
                }}
                options={[
                  {
                    value: "exact",
                    label: "Exact",
                    tone: "cyan",
                    dataTestId: "inspector-depth-exact",
                  },
                  {
                    value: "interpolate",
                    label: "Interpolate",
                    tone: "cyan",
                    dataTestId: "inspector-depth-interpolate",
                  },
                ]}
              />
              <p className="text-[0.6875rem] leading-snug text-[#b58994]">
                {(selectedNode.depth_strategy ?? "exact") === "exact"
                  ? "Exact maps blocks bottom-up (0..N-1) and leaves higher target blocks untouched."
                  : "Interpolate stretches adapter blocks evenly across all target DiT blocks."}
              </p>
            </div>
          )}

          {archComponents.length > 1 && (
            <div className="space-y-1.5 border-t border-[#ff4d54]/25 pt-2.5">
              <div className="flex items-center justify-between text-[0.75rem]">
                <span className="font-display font-bold uppercase tracking-[0.08em] text-[#ff8388]">
                  Target Components
                </span>
                {selectedNode.target_components && (
                  <button
                    type="button"
                    onClick={() => {
                      setLoraTargetComponents(selectedNode.id, null);
                    }}
                    className="cursor-pointer font-mono text-[0.6875rem] uppercase text-[#5ef6ff] hover:underline"
                  >
                    select all
                  </button>
                )}
              </div>
              <div className="flex flex-wrap gap-1.5">
                {archComponents.map((comp) => {
                  const selectedSet = new Set(
                    selectedNode.target_components ?? archComponents.map((c) => c.id),
                  );
                  const active = selectedSet.has(comp.id);
                  return (
                    <button
                      key={comp.id}
                      type="button"
                      onClick={() => {
                        const allIds = archComponents.map((c) => c.id);
                        const next = new Set(selectedSet);
                        if (next.has(comp.id)) {
                          if (next.size <= 1) return;
                          next.delete(comp.id);
                        } else {
                          next.add(comp.id);
                        }
                        const list = allIds.filter((id) => next.has(id));
                        setLoraTargetComponents(
                          selectedNode.id,
                          list.length === allIds.length ? null : list,
                        );
                      }}
                      className={`cursor-pointer rounded-[1px] border px-2 py-0.5 font-mono text-[0.75rem] font-medium transition-colors ${
                        active
                          ? "border-amber-400/65 bg-amber-500/18 text-amber-100"
                          : "border-[#ff4d54]/25 bg-[#090407] text-[#845762] line-through"
                      }`}
                    >
                      {comp.label}
                    </button>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      )}

      {selectedNode.type === "merge" && (
        <div className="min-w-0 space-y-3">
          <div className="ms-card min-w-0 space-y-3 p-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-display text-[0.8125rem] font-bold uppercase tracking-[0.1em] text-[#ff8388]">
                Algorithm &amp; Weight
              </span>
              {selectedNode.id !== recipe.output_node_id && (
                <button
                  type="button"
                  onClick={() => {
                    setOutputNodeId(selectedNode.id);
                  }}
                  className="cursor-pointer rounded-[1px] border border-emerald-400/65 bg-emerald-500/16 px-2 py-0.5 font-display text-[0.75rem] font-bold uppercase tracking-wider text-emerald-200 transition-colors hover:bg-emerald-500/30"
                >
                  Set as Output
                </button>
              )}
            </div>

            <StudioSelect
              ariaLabel="Merge algorithm"
              size="md"
              value={selectedNode.method}
              onValueChange={(nextId) => {
                const spec = methods.find((item) => item.id === nextId);
                updateMergeNodeMethod(selectedNode.id, nextId, spec);
              }}
              options={methods.map((method) => ({
                value: method.id,
                label: method.name,
              }))}
              triggerClassName="w-full font-display font-bold"
            />

            {(() => {
              const alphaCfg = getMethodAlphaConfig(selectedNode.method);
              return (
                <PrecisionSlider
                  label={alphaCfg.label}
                  min={alphaCfg.min}
                  max={alphaCfg.max}
                  step={0.01}
                  value={selectedNode.schedule.default_alpha}
                  defaultValue={alphaCfg.defaultValue}
                  accent="cyan"
                  showNumericInput
                  onChange={(next) => {
                    updateMergeNodeAlpha(selectedNode.id, next);
                  }}
                />
              );
            })()}
          </div>

          <div className="ms-card min-w-0 space-y-2 p-3">
            <div className="font-display text-[0.8125rem] font-bold uppercase tracking-[0.1em] text-[#ff8388]">
              Input Order ({selectedNode.inputs.length})
            </div>
            {selectedNode.inputs.length === 0 ? (
              <div className="ms-well rounded-[1px] border-dashed px-3 py-2.5 text-[0.8125rem] text-[#b58994]">
                Drag from a Checkpoint or LoRA handle into a left port on this Merge node.
              </div>
            ) : (
              <div className="space-y-1.5">
                {selectedNode.inputs.map((inpId, idx) => {
                  const up = nodeMap.get(inpId);
                  const role = getInputRoleLabel(selectedNode.method, idx);
                  const isTaskEdge =
                    idx >= 1 &&
                    (up?.type === "model" || up?.type === "merge") &&
                    Boolean(
                      selectedMethodSpec?.supports_per_model_weights ||
                        selectedMethodSpec?.supports_per_model_density,
                    );
                  const rawDefDensity = selectedNode.params["density"];
                  const specDefDensity = selectedMethodSpec?.params.find(
                    (p) => p.name === "density",
                  )?.default;
                  const fallbackDensity =
                    typeof rawDefDensity === "number"
                      ? rawDefDensity
                      : typeof specDefDensity === "number"
                        ? specDefDensity
                        : 0.5;
                  const edgeWeight =
                    selectedNode.input_weights && inpId in selectedNode.input_weights
                      ? (selectedNode.input_weights[inpId] ?? 1.0)
                      : up?.type === "model"
                        ? (up.weight ?? 1.0)
                        : 1.0;
                  const hasCustomEdgeDensity =
                    (selectedNode.input_densities !== undefined &&
                      inpId in selectedNode.input_densities) ||
                    (up?.type === "model" && up.density !== undefined && up.density !== null);
                  const edgeDensity =
                    selectedNode.input_densities && inpId in selectedNode.input_densities
                      ? (selectedNode.input_densities[inpId] ?? fallbackDensity)
                      : up?.type === "model" && up.density !== undefined && up.density !== null
                        ? up.density
                        : fallbackDensity;
                  return (
                    <div
                      key={`${inpId}-${String(idx)}`}
                      className="ms-well min-w-0 space-y-1.5 rounded-[1px] px-2.5 py-1.5"
                    >
                      <div className="flex min-w-0 items-center justify-between gap-1.5">
                        <div className="flex min-w-0 flex-1 items-center gap-2">
                          <span className="w-11 shrink-0 font-mono text-[0.6875rem] font-bold uppercase text-[#5ef6ff]">
                            {role}
                          </span>
                          <span className="truncate text-[0.8125rem] text-[#eef4f8]">
                            {up ? getNodeDisplayName(up) : inpId}
                          </span>
                        </div>
                        <div className="flex shrink-0 items-center gap-0.5">
                          <button
                            type="button"
                            disabled={idx === 0}
                            onClick={() => {
                              moveMergeInput(selectedNode.id, selectedNode.inputs, idx, -1);
                            }}
                            className="cursor-pointer rounded-[1px] px-1.5 py-0.5 text-[0.75rem] text-[#e6cbd2] hover:bg-[#5ef6ff]/16 hover:text-[#5ef6ff] disabled:opacity-30"
                            title="Move up"
                          >
                            <ArrowUp className="h-3.5 w-3.5" />
                          </button>
                          <button
                            type="button"
                            disabled={idx === selectedNode.inputs.length - 1}
                            onClick={() => {
                              moveMergeInput(selectedNode.id, selectedNode.inputs, idx, 1);
                            }}
                            className="cursor-pointer rounded-[1px] px-1.5 py-0.5 text-[0.75rem] text-[#e6cbd2] hover:bg-[#5ef6ff]/16 hover:text-[#5ef6ff] disabled:opacity-30"
                            title="Move down"
                          >
                            <ArrowDown className="h-3.5 w-3.5" />
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              disconnectEdge(inpId, selectedNode.id);
                            }}
                            className="cursor-pointer rounded-[1px] px-1.5 py-0.5 text-[0.8125rem] text-[#d67a80] hover:bg-[#ff3b5c]/22 hover:text-white"
                            title="Disconnect"
                          >
                            <X className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </div>
                      {isTaskEdge && (
                        <div className="space-y-1.5 border-t border-[#ff4d54]/20 pt-1.5">
                          {selectedMethodSpec?.supports_per_model_weights && (
                            <div className="flex items-center gap-2">
                              <span className="w-8 shrink-0 font-mono text-[0.6875rem] font-semibold uppercase text-[#fcee0a]">
                                w
                              </span>
                              <div className="min-w-0 flex-1">
                                <PrecisionSlider
                                  compact
                                  min={-2}
                                  max={2}
                                  step={0.05}
                                  value={edgeWeight}
                                  defaultValue={1.0}
                                  accent="yellow"
                                  dataTestId={`edge-weight-${selectedNode.id}-${inpId}`}
                                  onChange={(w) => {
                                    setMergeInputWeight(selectedNode.id, inpId, w);
                                  }}
                                />
                              </div>
                            </div>
                          )}
                          {selectedMethodSpec?.supports_per_model_density && (
                            <div className="flex items-center gap-2">
                              <span className="w-8 shrink-0 font-mono text-[0.6875rem] font-semibold uppercase text-[#5ef6ff]">
                                d
                              </span>
                              <div className="min-w-0 flex-1">
                                <PrecisionSlider
                                  compact
                                  min={0}
                                  max={1}
                                  step={0.05}
                                  value={edgeDensity}
                                  defaultValue={fallbackDensity}
                                  accent="cyan"
                                  dataTestId={`edge-density-${selectedNode.id}-${inpId}`}
                                  onChange={(d) => {
                                    setMergeInputDensity(selectedNode.id, inpId, d);
                                  }}
                                />
                              </div>
                              {hasCustomEdgeDensity && (
                                <button
                                  type="button"
                                  onClick={() => {
                                    setMergeInputDensity(selectedNode.id, inpId, null);
                                  }}
                                  className="shrink-0 cursor-pointer font-mono text-[0.625rem] uppercase text-[#d69ba4] hover:text-[#5ef6ff]"
                                >
                                  reset
                                </button>
                              )}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          {selectedMethodSpec && selectedMethodSpec.params.length > 0 && (
            <div className="ms-card min-w-0 space-y-2.5 p-3">
              <div className="font-display text-[0.8125rem] font-bold uppercase tracking-[0.1em] text-[#ff8388]">
                Parameters
              </div>
              {selectedMethodSpec.params.map((param) => {
                const val = selectedNode.params[param.name] ?? param.default;
                const isOverriddenDensity = param.name === "density" && allDensitiesOverridden;
                if (param.type === "bool") {
                  const checked = Boolean(val);
                  return (
                    <div
                      key={param.name}
                      className="ms-well rounded-[1px] px-2.5 py-2"
                    >
                      <StudioSwitch
                        size="xs"
                        tone="cyan"
                        labelPosition="left"
                        checked={checked}
                        onCheckedChange={(next) => {
                          updateMergeNodeParam(selectedNode.id, param.name, next);
                        }}
                        label={param.label}
                        className="text-[0.8125rem] text-[#e9d5db]"
                      />
                    </div>
                  );
                }
                if (param.type === "choice") {
                  const rescaleOff =
                    param.name === "rescale_mode" && selectedNode.params["rescale"] === false;
                  return (
                    <div
                      key={param.name}
                      className={`flex min-w-0 flex-col gap-1 text-[0.75rem] text-[#e6cbd2] ${
                        rescaleOff ? "opacity-45" : ""
                      }`}
                      title={
                        rescaleOff
                          ? `${param.description} (Enable Rescale to activate)`
                          : param.description
                      }
                    >
                      <span className="truncate font-display text-[0.75rem] font-bold uppercase tracking-[0.08em] text-[#ff8388]">
                        {param.label}
                      </span>
                      <StudioSelect
                        ariaLabel={param.label}
                        size="sm"
                        value={String(val)}
                        disabled={rescaleOff}
                        onValueChange={(next) => {
                          updateMergeNodeParam(selectedNode.id, param.name, next);
                        }}
                        options={(param.choices ?? []).map((choice) => ({
                          value: choice,
                          label: formatInspectorChoice(param.name, choice),
                        }))}
                        triggerClassName="w-full"
                      />
                    </div>
                  );
                }
                const numVal = typeof val === "number" ? val : Number(param.default);
                const min = param.min ?? 0;
                const max = param.max ?? (param.type === "int" ? 256 : 1);
                const step = param.step ?? (param.type === "int" ? 1 : 0.05);
                if (param.type === "int" && max - min > 1000) {
                  return (
                    <div
                      key={param.name}
                      className="flex min-w-0 flex-col gap-1 text-[0.75rem] text-[#e6cbd2]"
                    >
                      <span className="truncate font-display text-[0.75rem] font-bold uppercase tracking-[0.08em] text-[#ff8388]">
                        {param.label}
                      </span>
                      <ScrubNumber
                        ariaLabel={param.label}
                        value={numVal}
                        min={min}
                        max={max}
                        step={1}
                        decimals={0}
                        defaultValue={Number(param.default)}
                        accent="cyan"
                        onChange={(next) => {
                          updateMergeNodeParam(selectedNode.id, param.name, Math.round(next));
                        }}
                        className="w-full"
                      />
                    </div>
                  );
                }
                return (
                  <div
                    key={param.name}
                    className={`ms-well min-w-0 rounded-[1px] px-2.5 py-2 ${
                      isOverriddenDensity ? "opacity-80" : ""
                    }`}
                  >
                    {isOverriddenDensity && (
                      <div className="mb-1 flex justify-end">
                        <span className="rounded-[1px] border border-[#5ef6ff]/50 bg-[#5ef6ff]/12 px-1.5 py-0.5 font-mono text-[0.625rem] font-semibold uppercase text-[#5ef6ff]">
                          all models overridden
                        </span>
                      </div>
                    )}
                    <PrecisionSlider
                      label={param.label}
                      min={min}
                      max={max}
                      step={step}
                      value={numVal}
                      defaultValue={Number(param.default)}
                      accent="cyan"
                      showNumericInput
                      decimals={param.type === "int" ? 0 : 2}
                      onChange={(next) => {
                        updateMergeNodeParam(
                          selectedNode.id,
                          param.name,
                          param.type === "int" ? Math.round(next) : next,
                        );
                      }}
                    />
                  </div>
                );
              })}
            </div>
          )}

          {activeArch && (activeArch.blocks.length > 0 || activeArch.components.length > 0) && (
            <div className="ms-card min-w-0 space-y-2.5 p-3">
              <button
                type="button"
                data-testid={`inspector-schedule-toggle-${selectedNode.id}`}
                onClick={() => {
                  setScheduleOpen((prev) => !prev);
                }}
                className="flex w-full cursor-pointer items-center justify-between gap-2 text-left"
              >
                <span className="font-display text-[0.8125rem] font-bold uppercase tracking-[0.1em] text-[#ff8388]">
                  Block &amp; Component Schedule
                </span>
                <span className="flex items-center gap-1.5 font-mono text-[0.6875rem] text-[#5ef6ff]">
                  <span>
                    {String(Object.keys(selectedNode.schedule.block_weights).length)}B /{" "}
                    {String(Object.keys(selectedNode.schedule.component_weights).length)}C
                  </span>
                  {scheduleOpen ? (
                    <ChevronUp className="h-3.5 w-3.5" />
                  ) : (
                    <ChevronDown className="h-3.5 w-3.5" />
                  )}
                </span>
              </button>

              {scheduleOpen &&
                (() => {
                  const alphaCfg = getMethodAlphaConfig(selectedNode.method);
                  return (
                    <div className="space-y-2.5 border-t border-[#ff4d54]/25 pt-2.5">
                      <div className="flex flex-wrap gap-1">
                        {CURVE_PRESETS.map((preset) => (
                          <button
                            key={preset.id}
                            type="button"
                            data-testid={`inspector-preset-${preset.id}`}
                            onClick={() => {
                              if (preset.id === "flat") {
                                clearBlockWeights(selectedNode.id);
                              } else {
                                applyPreset(preset.id, activeArch.blocks, selectedNode.id);
                              }
                            }}
                            className="cursor-pointer rounded-[1px] border border-[#ff4d54]/40 bg-[#12060b] px-2 py-0.5 font-mono text-[0.6875rem] font-semibold uppercase text-[#eccfd5] transition-colors hover:border-[#5ef6ff]/80 hover:text-[#5ef6ff]"
                          >
                            {preset.label}
                          </button>
                        ))}
                      </div>

                      {activeArch.components.length > 0 && (
                        <div className="space-y-1.5">
                          <div className="font-mono text-[0.6875rem] font-bold uppercase tracking-wider text-[#d4a5af]">
                            Components
                          </div>
                          {activeArch.components.map((comp) => {
                            const hasComp = comp.id in selectedNode.schedule.component_weights;
                            const cVal =
                              selectedNode.schedule.component_weights[comp.id] ??
                              selectedNode.schedule.default_alpha;
                            return (
                              <div
                                key={comp.id}
                                className="ms-well space-y-1 rounded-[1px] px-2 py-1.5"
                              >
                                <div className="flex items-center justify-between gap-2 text-[0.75rem]">
                                  <span className="truncate text-[#eef4f8]">{comp.label}</span>
                                  {hasComp && (
                                    <button
                                      type="button"
                                      onClick={() => {
                                        clearComponentWeight(comp.id, selectedNode.id);
                                      }}
                                      className="cursor-pointer font-mono text-[0.625rem] uppercase text-[#5ef6ff] hover:underline"
                                    >
                                      reset
                                    </button>
                                  )}
                                </div>
                                <PrecisionSlider
                                  compact
                                  min={alphaCfg.min}
                                  max={alphaCfg.max}
                                  step={0.01}
                                  value={cVal}
                                  defaultValue={comp.default_alpha}
                                  accent={hasComp ? "cyan" : "yellow"}
                                  onChange={(v) => {
                                    setComponentWeight(comp.id, v, selectedNode.id);
                                  }}
                                />
                              </div>
                            );
                          })}
                        </div>
                      )}

                      {activeArch.blocks.length > 0 && (
                        <div className="space-y-1.5">
                          <div className="flex items-center justify-between font-mono text-[0.6875rem] font-bold uppercase tracking-wider text-[#d4a5af]">
                            <span>Blocks ({String(activeArch.blocks.length)})</span>
                            {Object.keys(selectedNode.schedule.block_weights).length > 0 && (
                              <button
                                type="button"
                                onClick={() => {
                                  clearBlockWeights(selectedNode.id);
                                }}
                                className="cursor-pointer text-[#5ef6ff] hover:underline"
                              >
                                flatten
                              </button>
                            )}
                          </div>
                          <div className="studio-scroll max-h-48 space-y-1 overflow-y-auto pr-1">
                            {activeArch.blocks.map((block) => {
                              const hasBlk = block.id in selectedNode.schedule.block_weights;
                              const bVal =
                                selectedNode.schedule.block_weights[block.id] ??
                                selectedNode.schedule.default_alpha;
                              return (
                                <div
                                  key={block.id}
                                  className="ms-well flex items-center gap-2 rounded-[1px] px-2 py-1"
                                >
                                  <span className="w-12 shrink-0 font-mono text-[0.6875rem] font-semibold text-[#eef4f8]">
                                    {block.id}
                                  </span>
                                  <div className="min-w-0 flex-1">
                                    <PrecisionSlider
                                      compact
                                      min={alphaCfg.min}
                                      max={alphaCfg.max}
                                      step={0.01}
                                      value={bVal}
                                      defaultValue={selectedNode.schedule.default_alpha}
                                      accent={hasBlk ? "cyan" : "yellow"}
                                      onChange={(v) => {
                                        setBlockWeight(block.id, v, selectedNode.id);
                                      }}
                                    />
                                  </div>
                                </div>
                              );
                            })}
                          </div>
                        </div>
                      )}
                    </div>
                  );
                })()}
            </div>
          )}

          {selectedNode.id === recipe.output_node_id && (
            <div className="ms-card min-w-0 space-y-2.5 p-3">
              <div className="font-display text-[0.8125rem] font-bold uppercase tracking-[0.1em] text-[#ff8388]">
                Output &amp; DiT Overrides
              </div>

              {activeArch?.family === "anima" && (
                <div className="ms-well rounded-[1px] px-2.5 py-2">
                  <StudioSwitch
                    size="xs"
                    tone="emerald"
                    labelPosition="left"
                    checked={recipe.safety.preserve_base_llm_adapter ?? true}
                    onCheckedChange={(checked) => {
                      setSafetyFlag("preserve_base_llm_adapter", checked);
                    }}
                    label="Preserve Base LLM Adapter"
                  />
                </div>
              )}

              {(activeArch?.family === "anima" ||
                activeArch?.family === "flux" ||
                activeArch?.family === "moss_image") && (
                <div className="ms-well flex items-center justify-between gap-2 rounded-[1px] px-2.5 py-2 text-[0.75rem]">
                  <span className="text-[#e9d5db]">DiT Transformer</span>
                  <SegmentedControl
                    ariaLabel="DiT transformer mode"
                    size="xs"
                    value={recipe.output.dit_transformer_mode ?? "merge"}
                    onValueChange={(mode: DitTransformerMode) => {
                      setOutputConfig({ dit_transformer_mode: mode });
                    }}
                    options={[
                      { value: "merge", label: "Merge", tone: "cyan" },
                      { value: "omit", label: "Omit", tone: "amber" },
                    ]}
                  />
                </div>
              )}

              <div className="ms-well flex items-center justify-between gap-2 rounded-[1px] px-2.5 py-2 text-[0.75rem] text-[#e9d5db]">
                <span>Output Prefix</span>
                <StudioSelect
                  ariaLabel="Output Prefix"
                  size="xs"
                  mono
                  align="end"
                  value={recipe.output.output_prefix_mode ?? "auto"}
                  onValueChange={(next) => {
                    setOutputConfig({
                      output_prefix_mode: next as OutputPrefixMode,
                    });
                  }}
                  options={[
                    { value: "auto", label: "Auto" },
                    { value: "comfyui", label: "ComfyUI" },
                    { value: "raw", label: "RAW" },
                  ]}
                  triggerClassName="w-[6.25rem] text-[#5ef6ff]"
                />
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
