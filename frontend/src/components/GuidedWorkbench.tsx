import { Plus, Search, Sliders, Workflow } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import type { ArchProfile, MethodSpec, ModelInspectionResult, ModelNode } from "../api/types.ts";
import { useCatalogStore } from "../store/catalogStore.ts";
import {
  getPrimaryMergeNode,
  resolveWorkbenchSlots,
  type PrimarySlotKey,
  useRecipeStore,
} from "../store/recipeStore.ts";
import {
  formatArchLabel,
  formatCrossDepthTag,
  getBasename,
  isAdapterCompatibleWithArch,
} from "../utils/formatters.ts";
import { AlgorithmSelector } from "./AlgorithmSelector.tsx";
import { BlockWeightEditor } from "./BlockWeightEditor.tsx";
import { MixBalanceMeter } from "./MixBalanceMeter.tsx";
import { ModelSlotCard } from "./ModelSlotCard.tsx";
import { StudioPopover } from "./ui/index.ts";

export interface GuidedWorkbenchProps {
  activeArch: ArchProfile | undefined;
  methods: readonly MethodSpec[];
}

function getSlotHints(methodId: string): {
  base: string | undefined;
  a: string | undefined;
  b: string | undefined;
  baseIgnored: boolean;
} {
  switch (methodId) {
    case "weighted_sum":
    case "slerp":
    case "crossover":
    case "balance_attention":
    case "extract_lora":
      return { base: "Diagnostics only", a: "Primary", b: "Secondary", baseIgnored: true };
    case "nuslerp":
      return { base: "Optional base", a: "Model A", b: "Model B", baseIgnored: false };
    case "add_difference":
      return { base: "Subtract (C)", a: "Target (A)", b: "Source (B)", baseIgnored: false };
    case "clamp":
      return { base: "Ref 1", a: "Target (A)", b: "Ref 2", baseIgnored: false };
    case "lora_merge":
      return { base: "Unused", a: "Base Model", b: "LoRA Adapter", baseIgnored: true };
    default:
      return { base: "Anchor", a: "Task 1", b: "Task 2", baseIgnored: false };
  }
}

export function GuidedWorkbench({ activeArch, methods }: GuidedWorkbenchProps) {
  const models = useCatalogStore((s) => s.models);
  const recipe = useRecipeStore((s) => s.recipe);
  const workspaceEpoch = useRecipeStore((s) => s.workspaceEpoch);
  const setSlotModel = useRecipeStore((s) => s.setSlotModel);
  const replaceNodeModel = useRecipeStore((s) => s.replaceNodeModel);
  const clearSlot = useRecipeStore((s) => s.clearSlot);
  const addExtraModel = useRecipeStore((s) => s.addExtraModel);
  const addAdapterToWorkbench = useRecipeStore((s) => s.addAdapterToWorkbench);
  const removeNode = useRecipeStore((s) => s.removeNode);
  const setActiveView = useRecipeStore((s) => s.setActiveView);
  const setLoraWeight = useRecipeStore((s) => s.setLoraWeight);
  const setLoraDepthStrategy = useRecipeStore((s) => s.setLoraDepthStrategy);
  const setLoraTargetComponents = useRecipeStore((s) => s.setLoraTargetComponents);
  const setModelWeight = useRecipeStore((s) => s.setModelWeight);
  const setModelDensity = useRecipeStore((s) => s.setModelDensity);
  const setMethod = useRecipeStore((s) => s.setMethod);
  const setParam = useRecipeStore((s) => s.setParam);

  const [addMenuOpen, setAddMenuOpen] = useState(false);
  const [addQuery, setAddQuery] = useState("");
  const [addShowAll, setAddShowAll] = useState(false);

  useEffect(() => {
    if (workspaceEpoch === 0) return;
    setAddMenuOpen(false);
    setAddQuery("");
    setAddShowAll(false);
  }, [workspaceEpoch]);

  const primaryMerge = useMemo(() => getPrimaryMergeNode(recipe), [recipe]);
  const resolvedSlots = useMemo(() => resolveWorkbenchSlots(recipe), [recipe]);
  const baseNode = resolvedSlots.base;
  const modelANode = resolvedSlots.a;
  const modelBNode = resolvedSlots.b;
  const extraNodes = resolvedSlots.extras;

  const methodId = primaryMerge?.method ?? "weighted_sum";
  const activeMethod = useMemo(
    () => methods.find((item) => item.id === methodId),
    [methods, methodId],
  );

  const isLoraMerge = methodId === "lora_merge";
  const supportsExtraModels = activeMethod?.max_inputs === null;
  const showModelWeight = Boolean(activeMethod?.supports_per_model_weights);
  const showModelDensity = Boolean(activeMethod?.supports_per_model_density);
  const rawDefaultDensity = primaryMerge?.params["density"];
  const defaultDensity = typeof rawDefaultDensity === "number" ? rawDefaultDensity : 0.5;
  const rawNormalize = primaryMerge?.params["normalize"];
  const normalizeActive = typeof rawNormalize === "boolean" ? rawNormalize : true;
  const hints = useMemo(() => getSlotHints(methodId), [methodId]);

  const addCandidates = useMemo(() => {
    const q = addQuery.trim().toLowerCase();
    return models
      .filter((model) => {
        if (!model.is_valid) return false;
        if (isLoraMerge) {
          if (model.model_kind !== "adapter") return false;
          if (
            !addShowAll &&
            !isAdapterCompatibleWithArch(model, recipe.architecture_id, activeArch?.family ?? null)
          ) {
            return false;
          }
        } else {
          if (model.model_kind !== "checkpoint") return false;
          if (!addShowAll && model.architecture_id !== recipe.architecture_id) return false;
        }
        if (!q) return true;
        return (
          model.filename.toLowerCase().includes(q) ||
          (model.architecture_id?.toLowerCase().includes(q) ?? false) ||
          (model.adapter_format?.toLowerCase().includes(q) ?? false)
        );
      })
      .slice(0, 60);
  }, [models, addQuery, addShowAll, isLoraMerge, recipe.architecture_id, activeArch?.family]);

  const allDensitiesOverridden = useMemo(() => {
    if (!showModelDensity) return false;
    const taskModels = [modelANode, modelBNode, ...extraNodes].filter(
      (n): n is ModelNode => n !== undefined && n.type === "model",
    );
    if (taskModels.length === 0) return false;
    return taskModels.every((m) => m.density !== undefined && m.density !== null);
  }, [showModelDensity, modelANode, modelBNode, extraNodes]);

  const handleAssign = (slot: PrimarySlotKey, model: ModelInspectionResult) => {
    setSlotModel(slot, model);
  };

  return (
    <div
      data-testid="guided-workbench"
      className="studio-scroll @container flex-1 overflow-y-auto p-4 xl:p-5"
    >
      <div className="w-full space-y-4">
        <section className="ms-deck ms-hud-brackets relative p-4">
          <div className="flex flex-wrap items-center justify-between gap-2.5">
            <div className="flex flex-wrap items-center gap-2">
              <Sliders className="h-4 w-4 text-[#5ef6ff]" />
              <h3 className="ms-section-label">Input Channels</h3>
              {activeMethod && activeMethod.min_inputs >= 3 && (
                <span className="rounded-[1px] border border-amber-400/60 bg-amber-500/15 px-2 py-0.5 font-mono text-[0.6875rem] font-semibold uppercase text-amber-200">
                  {activeMethod.name} requires {activeMethod.min_inputs} inputs
                </span>
              )}
              {(showModelWeight || showModelDensity) && (
                <span className="inline-flex items-center gap-1.5 rounded-[1px] border border-[#5ef6ff]/50 bg-[#5ef6ff]/10 px-2 py-0.5 font-mono text-[0.6875rem] font-semibold uppercase text-[#5ef6ff]">
                  <span className="ms-led-cyan h-1.5 w-1.5" aria-hidden="true" />
                  Per-model weights{showModelDensity ? " & densities" : ""}
                </span>
              )}
            </div>

            {supportsExtraModels && (
              <StudioPopover
                open={addMenuOpen}
                onOpenChange={(open) => {
                  setAddMenuOpen(open);
                  if (open) {
                    setAddQuery("");
                  }
                }}
                side="bottom"
                align="end"
                contentClassName="w-80 max-w-[90vw] p-2.5"
                trigger={
                  <button
                    type="button"
                    data-testid="add-extra-model-button"
                    className={`ms-chamfer-br-sm inline-flex h-8 cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-[1px] border px-3 font-display text-[0.75rem] font-bold uppercase tracking-[0.08em] transition-all ${
                      isLoraMerge
                        ? "border-amber-400/70 bg-amber-500/16 text-amber-200 hover:bg-amber-500/26"
                        : "ms-btn-cyan"
                    }`}
                  >
                    <Plus className="h-3.5 w-3.5" />
                    <span>{isLoraMerge ? "Add LoRA" : "Add Task Model"}</span>
                  </button>
                }
              >
                <div>
                  <div className="flex items-center gap-1.5">
                    <div className="relative min-w-0 flex-1">
                      <Search className="pointer-events-none absolute left-2 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[#ff6b70]" />
                      <input
                        type="search"
                        autoFocus
                        value={addQuery}
                        onChange={(evt) => {
                          setAddQuery(evt.target.value);
                        }}
                        placeholder={
                          isLoraMerge
                            ? "Pick LoRA / LoHa / LoKr / DoRA…"
                            : `Pick ${formatArchLabel(recipe.architecture_id)} checkpoint…`
                        }
                        className="ms-input w-full rounded-[1px] py-1 pl-7 pr-2 text-[0.8125rem] placeholder:text-[#8c5d69]"
                      />
                    </div>
                    <button
                      type="button"
                      onClick={() => {
                        setAddShowAll((prev) => !prev);
                      }}
                      className={`shrink-0 cursor-pointer rounded-[1px] border px-2 py-1 font-mono text-[0.6875rem] font-semibold uppercase ${
                        addShowAll
                          ? "border-[#5ef6ff]/80 bg-[#5ef6ff]/16 text-[#5ef6ff]"
                          : "border-[#ff4d54]/45 bg-[#12060b] text-[#eccfd5]"
                      }`}
                      title="Toggle between matching architecture and all architectures"
                    >
                      {addShowAll ? "All" : "Match"}
                    </button>
                  </div>
                  <div className="studio-scroll mt-2 max-h-56 space-y-1 overflow-y-auto">
                    {addCandidates.length === 0 ? (
                      <div className="px-2 py-4 text-center text-[0.8125rem] text-[#b58994]">
                        No matching {isLoraMerge ? "adapters" : "checkpoints"}
                      </div>
                    ) : (
                      addCandidates.map((model) => (
                        <button
                          key={model.path}
                          type="button"
                          onClick={() => {
                            if (isLoraMerge) {
                              addAdapterToWorkbench(model);
                            } else {
                              addExtraModel(model);
                            }
                            setAddMenuOpen(false);
                          }}
                          className="ms-cp-hover-beam flex w-full cursor-pointer items-center justify-between gap-2 rounded-[1px] px-2 py-1.5 text-left text-[#eef4f8] hover:text-[#5ef6ff]"
                        >
                          <span className="truncate text-[0.8125rem] font-medium">
                            {model.filename || getBasename(model.path)}
                          </span>
                          <span className="shrink-0 font-mono text-[0.6875rem] uppercase text-[#5ef6ff]">
                            {model.model_kind === "adapter"
                              ? (formatCrossDepthTag(
                                  model.architecture_id,
                                  recipe.architecture_id,
                                ) ??
                                model.adapter_format ??
                                "LoRA")
                              : formatArchLabel(model.architecture_id)}
                          </span>
                        </button>
                      ))
                    )}
                  </div>
                </div>
              </StudioPopover>
            )}
          </div>

          <div className="ms-cp-divider mt-2.5" aria-hidden="true" />

          {(resolvedSlots.upstreamMerges.length > 0 || resolvedSlots.unwiredCount > 0) && (
            <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-[1px] border border-[#fcee0a]/50 border-l-2 border-l-[#fcee0a] bg-[#fcee0a]/8 px-3 py-2 text-[0.8125rem] text-[#eef4f8]">
              <span className="flex items-center gap-2">
                <Workflow className="h-4 w-4 shrink-0 text-[#fcee0a]" />
                {resolvedSlots.upstreamMerges.length > 0
                  ? `Multi-stage DAG active (${String(resolvedSlots.totalMergeCount)} merge stages) — showing inputs wired to the final output merge.`
                  : `${String(resolvedSlots.unwiredCount)} unwired node${resolvedSlots.unwiredCount === 1 ? "" : "s"} sitting on the DAG canvas.`}
              </span>
              <button
                type="button"
                onClick={() => {
                  setActiveView("dag");
                }}
                className="ms-chamfer-br-sm cursor-pointer rounded-[1px] border border-[#fcee0a]/75 bg-[#fcee0a]/18 px-2.5 py-1 font-display text-[0.75rem] font-bold uppercase tracking-wider text-[#fcee0a] transition-colors hover:bg-[#fcee0a] hover:text-[#090508]"
              >
                Open DAG
              </button>
            </div>
          )}

          <div className="mt-3.5 grid grid-cols-1 gap-3.5 @[560px]:grid-cols-2 @[840px]:grid-cols-3">
            <ModelSlotCard
              slotLabel="Base"
              slotKey="base"
              roleHint={hints.base}
              accent="slate"
              optional={(activeMethod?.min_inputs ?? 2) < 3}
              ignored={hints.baseIgnored}
              architectureId={recipe.architecture_id}
              activeArch={activeArch}
              assignedNode={baseNode}
              models={models}
              onAssign={(model) => {
                handleAssign("base", model);
              }}
              onClear={() => {
                clearSlot("base");
              }}
              onLoraWeightChange={
                baseNode?.type === "lora"
                  ? (w) => {
                      setLoraWeight(baseNode.id, w);
                    }
                  : undefined
              }
            />
            <ModelSlotCard
              slotLabel="Model A"
              slotKey="a"
              roleHint={hints.a}
              accent="indigo"
              architectureId={recipe.architecture_id}
              activeArch={activeArch}
              assignedNode={modelANode}
              models={models}
              showModelWeight={showModelWeight}
              showModelDensity={showModelDensity}
              defaultDensity={defaultDensity}
              onAssign={(model) => {
                handleAssign("a", model);
              }}
              onClear={() => {
                clearSlot("a");
              }}
              onLoraWeightChange={
                modelANode?.type === "lora"
                  ? (w) => {
                      setLoraWeight(modelANode.id, w);
                    }
                  : undefined
              }
              onModelWeightChange={
                modelANode?.type === "model"
                  ? (w) => {
                      setModelWeight(modelANode.id, w);
                    }
                  : undefined
              }
              onModelDensityChange={
                modelANode?.type === "model"
                  ? (d) => {
                      setModelDensity(modelANode.id, d);
                    }
                  : undefined
              }
            />
            <ModelSlotCard
              slotLabel={isLoraMerge ? "Adapter 1" : "Model B"}
              slotKey="b"
              roleHint={hints.b}
              accent={isLoraMerge ? "amber" : "cyan"}
              architectureId={recipe.architecture_id}
              activeArch={activeArch}
              allowAdapters={isLoraMerge}
              assignedNode={modelBNode}
              models={models}
              showModelWeight={showModelWeight}
              showModelDensity={showModelDensity}
              defaultDensity={defaultDensity}
              onAssign={(model) => {
                handleAssign("b", model);
              }}
              onClear={() => {
                clearSlot("b");
              }}
              onLoraWeightChange={
                modelBNode?.type === "lora"
                  ? (w) => {
                      setLoraWeight(modelBNode.id, w);
                    }
                  : undefined
              }
              onLoraDepthStrategyChange={
                modelBNode?.type === "lora"
                  ? (s) => {
                      setLoraDepthStrategy(modelBNode.id, s);
                    }
                  : undefined
              }
              onLoraTargetComponentsChange={
                modelBNode?.type === "lora"
                  ? (c) => {
                      setLoraTargetComponents(modelBNode.id, c);
                    }
                  : undefined
              }
              onModelWeightChange={
                modelBNode?.type === "model"
                  ? (w) => {
                      setModelWeight(modelBNode.id, w);
                    }
                  : undefined
              }
              onModelDensityChange={
                modelBNode?.type === "model"
                  ? (d) => {
                      setModelDensity(modelBNode.id, d);
                    }
                  : undefined
              }
            />
          </div>

          {extraNodes.length > 0 && (
            <div className="mt-3.5 grid grid-cols-1 gap-3.5 @[560px]:grid-cols-2 @[1080px]:grid-cols-3">
              {extraNodes.map((node, index) => (
                <ModelSlotCard
                  key={node.id}
                  slotLabel={
                    node.type === "lora"
                      ? `Adapter ${String(index + 2)}`
                      : `Model ${String.fromCharCode(67 + index)}`
                  }
                  slotKey={node.id}
                  roleHint={node.type === "model" ? `Task ${String(index + 3)}` : undefined}
                  accent={node.type === "lora" ? "amber" : "cyan"}
                  architectureId={recipe.architecture_id}
                  activeArch={activeArch}
                  allowAdapters={node.type === "lora"}
                  assignedNode={node}
                  models={models}
                  showModelWeight={showModelWeight}
                  showModelDensity={showModelDensity}
                  defaultDensity={defaultDensity}
                  onAssign={(model) => {
                    replaceNodeModel(node.id, model);
                  }}
                  onClear={() => {
                    removeNode(node.id);
                  }}
                  onLoraWeightChange={
                    node.type === "lora"
                      ? (w) => {
                          setLoraWeight(node.id, w);
                        }
                      : undefined
                  }
                  onLoraDepthStrategyChange={
                    node.type === "lora"
                      ? (s) => {
                          setLoraDepthStrategy(node.id, s);
                        }
                      : undefined
                  }
                  onLoraTargetComponentsChange={
                    node.type === "lora"
                      ? (c) => {
                          setLoraTargetComponents(node.id, c);
                        }
                      : undefined
                  }
                  onModelWeightChange={
                    node.type === "model"
                      ? (w) => {
                          setModelWeight(node.id, w);
                        }
                      : undefined
                  }
                  onModelDensityChange={
                    node.type === "model"
                      ? (d) => {
                          setModelDensity(node.id, d);
                        }
                      : undefined
                  }
                />
              ))}
            </div>
          )}

          <div className="mt-3.5">
            <MixBalanceMeter
              methodId={methodId}
              defaultAlpha={primaryMerge?.schedule.default_alpha ?? 0.5}
              normalize={normalizeActive}
              baseNode={baseNode}
              modelANode={modelANode}
              modelBNode={modelBNode}
              extraNodes={extraNodes}
            />
          </div>
        </section>

        <AlgorithmSelector
          methods={methods}
          selectedMethodId={methodId}
          params={primaryMerge?.params ?? {}}
          allDensitiesOverridden={allDensitiesOverridden}
          onSelectMethod={(spec) => {
            setMethod(spec.id, spec);
          }}
          onParamChange={setParam}
        />

        <BlockWeightEditor
          activeArch={activeArch}
          methodId={methodId}
          defaultAlpha={primaryMerge?.schedule.default_alpha ?? 0.5}
          blockWeights={primaryMerge?.schedule.block_weights ?? {}}
          componentWeights={primaryMerge?.schedule.component_weights ?? {}}
          overrideProtectedKeys={recipe.safety.override_protected_keys}
          allowRescaledFp16={recipe.safety.allow_rescaled_fp16}
          preserveBaseLlmAdapter={recipe.safety.preserve_base_llm_adapter ?? true}
        />
      </div>
    </div>
  );
}
