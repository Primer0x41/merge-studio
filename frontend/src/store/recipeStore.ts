import { create } from "zustand";
import type {
  BlockGroup,
  CompatibilityReport,
  ComputeConfig,
  DepthMappingStrategy,
  DiagnosticsReport,
  DryRunReport,
  LoraNode,
  MergeNode,
  MethodParamValue,
  MethodSpec,
  ModelInspectionResult,
  ModelNode,
  OutputConfig,
  OutputDtype,
  OutputMetadata,
  RecipeDocument,
  RecipeNode,
  SafetyConfig,
} from "../api/types.ts";
import { computeCurveWeights, type CurvePresetDef } from "../utils/curves.ts";
import { getBasename } from "../utils/formatters.ts";

export type PrimarySlotKey = "base" | "a" | "b";
export type ActiveView = "workbench" | "dag";

export const PRIMARY_MERGE_ID = "merge_main";
export const SLOT_NODE_IDS: Record<PrimarySlotKey, string> = {
  base: "slot_base",
  a: "slot_a",
  b: "slot_b",
};

const MAX_HISTORY = 60;

const VALID_OUTPUT_DTYPES = new Set<OutputDtype>([
  "bf16",
  "fp16",
  "fp32",
  "fp8_e4m3fn",
  "fp8_e5m2",
]);

const PAIRWISE_AB_METHODS = new Set<string>([
  "weighted_sum",
  "slerp",
  "extract_lora",
  "crossover",
  "balance_attention",
]);

const LAMBDA_METHODS = new Set<string>([
  "ties",
  "dare_linear",
  "dare_ties",
  "della",
  "breadcrumbs_ties",
  "sce",
  "task_arithmetic",
  "model_stock",
]);

export interface MethodAlphaConfig {
  mode: "alpha" | "lambda" | "strength";
  label: string;
  shortLabel: string;
  min: number;
  max: number;
  defaultValue: number;
}

export function getMethodAlphaConfig(methodId: string): MethodAlphaConfig {
  if (LAMBDA_METHODS.has(methodId)) {
    return {
      mode: "lambda",
      label: "Lambda (λ)",
      shortLabel: "λ",
      min: 0,
      max: 2,
      defaultValue: 1.0,
    };
  }
  if (methodId === "lora_merge") {
    return {
      mode: "strength",
      label: "Global Strength (α)",
      shortLabel: "α",
      min: 0,
      max: 2,
      defaultValue: 1.0,
    };
  }
  return {
    mode: "alpha",
    label: "Global Weight (α)",
    shortLabel: "α",
    min: 0,
    max: 1,
    defaultValue: 0.5,
  };
}

function clampForMethod(value: number, methodId: string): number {
  const cfg = getMethodAlphaConfig(methodId);
  return Math.round(Math.max(cfg.min, Math.min(cfg.max, value)) * 100) / 100;
}

function adaptAlphaOnMethodSwitch(
  currentAlpha: number,
  prevMethodId: string,
  nextMethodId: string,
): number {
  const prevCfg = getMethodAlphaConfig(prevMethodId);
  const nextCfg = getMethodAlphaConfig(nextMethodId);
  if (prevCfg.mode === nextCfg.mode) {
    return clampForMethod(currentAlpha, nextMethodId);
  }
  if (prevCfg.mode === "alpha" && nextCfg.mode !== "alpha") {
    if (Math.abs(currentAlpha - 0.5) < 1e-6) {
      return nextCfg.defaultValue;
    }
    return clampForMethod(currentAlpha, nextMethodId);
  }
  if (prevCfg.mode !== "alpha" && nextCfg.mode === "alpha") {
    if (Math.abs(currentAlpha - 1.0) < 1e-6) {
      return nextCfg.defaultValue;
    }
    return clampForMethod(currentAlpha, nextMethodId);
  }
  return clampForMethod(currentAlpha, nextMethodId);
}

function cloneRecipe(recipe: RecipeDocument): RecipeDocument {
  return structuredClone(recipe);
}

function omitKey<T>(record: Record<string, T>, keyToOmit: string): Record<string, T> {
  const out: Record<string, T> = {};
  for (const [k, v] of Object.entries(record)) {
    if (k !== keyToOmit) {
      out[k] = v;
    }
  }
  return out;
}

export function createDefaultRecipe(
  architectureId = "sdxl",
  defaultCompute?: ComputeConfig,
): RecipeDocument {
  return {
    architecture_id: architectureId,
    nodes: [
      {
        id: PRIMARY_MERGE_ID,
        type: "merge",
        method: "weighted_sum",
        inputs: [],
        params: {},
        input_weights: {},
        input_densities: {},
        schedule: {
          default_alpha: 0.5,
          component_weights: {},
          block_weights: {},
          regex_overrides: [],
        },
      },
    ],
    output_node_id: PRIMARY_MERGE_ID,
    safety: {
      override_protected_keys: false,
      allow_rescaled_fp16: false,
      allow_dequantize_inputs: false,
      allow_qkv_converter: false,
      heal_nonfinite: false,
      preserve_base_llm_adapter: true,
    },
    compute: defaultCompute
      ? {
          device: defaultCompute.device,
          threads: defaultCompute.threads,
        }
      : {
          device: "auto",
          threads: null,
        },
    output: {
      filename: "merged.safetensors",
      dtype: "bf16",
      embed_recipe_metadata: true,
      replacement_vae_path: null,
      allow_vae_cosine_override: false,
      strip_ema: true,
      dit_transformer_mode: "merge",
      output_prefix_mode: "auto",
      metadata: {},
    },
    ui_layout: {
      positions: {
        [PRIMARY_MERGE_ID]: { x: 460, y: 180 },
      },
    },
  };
}

function getPrimaryMerge(nodes: RecipeNode[], outputNodeId: string): MergeNode | undefined {
  const byOutput = nodes.find(
    (node): node is MergeNode => node.id === outputNodeId && node.type === "merge",
  );
  if (byOutput) return byOutput;
  const byMain = nodes.find(
    (node): node is MergeNode => node.id === PRIMARY_MERGE_ID && node.type === "merge",
  );
  if (byMain) return byMain;
  return nodes.find((node): node is MergeNode => node.type === "merge");
}

function defaultPositionForNode(nodeId: string, existingCount: number): { x: number; y: number } {
  if (nodeId === SLOT_NODE_IDS.base) return { x: 80, y: 40 };
  if (nodeId === SLOT_NODE_IDS.a) return { x: 80, y: 190 };
  if (nodeId === SLOT_NODE_IDS.b) return { x: 80, y: 340 };
  if (nodeId === PRIMARY_MERGE_ID) return { x: 460, y: 190 };
  return { x: 80, y: 460 + (existingCount % 4) * 120 };
}

function getSemanticSlotForIndex(
  methodId: string,
  index: number,
): PrimarySlotKey | "extra" {
  if (PAIRWISE_AB_METHODS.has(methodId)) {
    if (index === 0) return "a";
    if (index === 1) return "b";
    return "extra";
  }
  if (methodId === "nuslerp" || methodId === "add_difference") {
    if (index === 0) return "a";
    if (index === 1) return "b";
    if (index === 2) return "base";
    return "extra";
  }
  if (methodId === "clamp") {
    if (index === 0) return "a";
    if (index === 1) return "base";
    if (index === 2) return "b";
    return "extra";
  }
  if (methodId === "lora_merge") {
    if (index === 0) return "a";
    if (index === 1) return "b";
    return "extra";
  }
  if (index === 0) return "base";
  if (index === 1) return "a";
  if (index === 2) return "b";
  return "extra";
}

export interface ResolvedWorkbenchSlots {
  base: ModelNode | LoraNode | undefined;
  a: ModelNode | LoraNode | undefined;
  b: ModelNode | LoraNode | undefined;
  extras: Array<ModelNode | LoraNode>;
  upstreamMerges: MergeNode[];
  unwiredCount: number;
  totalMergeCount: number;
}

export function resolveWorkbenchSlots(recipe: RecipeDocument): ResolvedWorkbenchSlots {
  const merge = getPrimaryMerge(recipe.nodes, recipe.output_node_id);
  const methodId = merge?.method ?? "weighted_sum";
  const byId = new Map<string, RecipeNode>(recipe.nodes.map((node) => [node.id, node]));

  let base: ModelNode | LoraNode | undefined;
  let a: ModelNode | LoraNode | undefined;
  let b: ModelNode | LoraNode | undefined;
  const extras: Array<ModelNode | LoraNode> = [];
  const upstreamMerges: MergeNode[] = [];
  const placedIds = new Set<string>();

  const wiredInputs = merge?.inputs ?? [];

  if (methodId === "lora_merge") {
    for (const inpId of wiredInputs) {
      const node = byId.get(inpId);
      if (!node || placedIds.has(node.id)) continue;
      if (node.type === "merge") {
        upstreamMerges.push(node);
        continue;
      }
      if (node.type === "model") {
        if (!a) {
          a = node;
        } else {
          extras.push(node);
        }
        placedIds.add(node.id);
      } else {
        if (!b) {
          b = node;
        } else {
          extras.push(node);
        }
        placedIds.add(node.id);
      }
    }

    const slotBase = byId.get(SLOT_NODE_IDS.base);
    if (slotBase && slotBase.type === "model" && !placedIds.has(slotBase.id)) {
      base = slotBase;
      placedIds.add(slotBase.id);
    }
  } else {
    const canonicalOrder: readonly string[] = PAIRWISE_AB_METHODS.has(methodId)
      ? [SLOT_NODE_IDS.a, SLOT_NODE_IDS.b]
      : methodId === "nuslerp" || methodId === "add_difference"
        ? [SLOT_NODE_IDS.a, SLOT_NODE_IDS.b, SLOT_NODE_IDS.base]
        : methodId === "clamp"
          ? [SLOT_NODE_IDS.a, SLOT_NODE_IDS.base, SLOT_NODE_IDS.b]
          : [SLOT_NODE_IDS.base, SLOT_NODE_IDS.a, SLOT_NODE_IDS.b];

    const canonicalPositions = canonicalOrder.map((id) => wiredInputs.indexOf(id));
    const allCanonicalPresent = canonicalPositions.every((pos) => pos >= 0);
    const explicitDagReorder =
      allCanonicalPresent &&
      canonicalPositions.some((pos, i) => i > 0 && pos < (canonicalPositions[i - 1] ?? -1));

    // Preserve explicit Workbench slot assignments (slot_base / slot_a / slot_b) even when
    // earlier slots are still empty, unless all primary slots were explicitly reordered in DAG.
    if (!explicitDagReorder) {
      for (const inpId of wiredInputs) {
        const node = byId.get(inpId);
        if (!node || placedIds.has(node.id) || node.type === "merge") continue;
        if (node.id === SLOT_NODE_IDS.base && !base) {
          base = node;
          placedIds.add(node.id);
        } else if (node.id === SLOT_NODE_IDS.a && !a) {
          a = node;
          placedIds.add(node.id);
        } else if (node.id === SLOT_NODE_IDS.b && !b) {
          b = node;
          placedIds.add(node.id);
        }
      }
    }

    wiredInputs.forEach((inpId, idx) => {
      const node = byId.get(inpId);
      if (!node || placedIds.has(node.id)) return;
      if (node.type === "merge") {
        upstreamMerges.push(node);
        return;
      }

      const semantic = getSemanticSlotForIndex(methodId, idx);
      if (semantic === "base" && !base) {
        base = node;
        placedIds.add(node.id);
      } else if (semantic === "a" && !a) {
        a = node;
        placedIds.add(node.id);
      } else if (semantic === "b" && !b) {
        b = node;
        placedIds.add(node.id);
      } else {
        extras.push(node);
        placedIds.add(node.id);
      }
    });

    if (!base && PAIRWISE_AB_METHODS.has(methodId)) {
      const slotBase = byId.get(SLOT_NODE_IDS.base);
      if (slotBase && slotBase.type === "model" && !placedIds.has(slotBase.id)) {
        base = slotBase;
        placedIds.add(slotBase.id);
      }
    }
  }

  const allWiredIds = new Set<string>();
  let totalMergeCount = 0;
  for (const node of recipe.nodes) {
    if (node.type === "merge") {
      totalMergeCount += 1;
      for (const inpId of node.inputs) {
        allWiredIds.add(inpId);
      }
    }
  }

  let unwiredCount = 0;
  for (const node of recipe.nodes) {
    if (node.type === "merge" || placedIds.has(node.id) || allWiredIds.has(node.id)) {
      continue;
    }
    // Don't warn about dormant Workbench slot_b checkpoint preserved during lora_merge
    if (methodId === "lora_merge" && node.id === SLOT_NODE_IDS.b && node.type === "model") {
      continue;
    }
    unwiredCount += 1;
  }

  return {
    base,
    a,
    b,
    extras,
    upstreamMerges,
    unwiredCount,
    totalMergeCount,
  };
}

function buildInputsFromResolvedSlots(
  slots: ResolvedWorkbenchSlots,
  methodId: string,
): string[] {
  const upstreamMergeIds = slots.upstreamMerges.map((m) => m.id);
  const pushUnique = (target: string[], id: string | undefined) => {
    if (id && !target.includes(id)) {
      target.push(id);
    }
  };

  if (methodId === "lora_merge") {
    const out: string[] = [];
    const baseCkpt = [slots.a, slots.base, slots.b, ...slots.extras].find(
      (n): n is ModelNode => n !== undefined && n.type === "model",
    );
    const firstBase = upstreamMergeIds[0] ?? baseCkpt?.id;
    pushUnique(out, firstBase);
    for (const candidate of [slots.b, slots.a, slots.base, ...slots.extras]) {
      if (candidate?.type === "lora") {
        pushUnique(out, candidate.id);
      }
    }
    return out;
  }

  if (PAIRWISE_AB_METHODS.has(methodId)) {
    const out: string[] = [...upstreamMergeIds];
    for (const candidate of [slots.a, slots.b]) {
      if (candidate?.type === "model") {
        pushUnique(out, candidate.id);
      }
    }
    return out.slice(0, 2);
  }

  if (methodId === "nuslerp" || methodId === "add_difference") {
    const out: string[] = [...upstreamMergeIds];
    for (const candidate of [slots.a, slots.b, slots.base]) {
      if (candidate?.type === "model") {
        pushUnique(out, candidate.id);
      }
    }
    return out.slice(0, 3);
  }

  if (methodId === "clamp") {
    const out: string[] = [...upstreamMergeIds];
    for (const candidate of [slots.a, slots.base, slots.b]) {
      if (candidate?.type === "model") {
        pushUnique(out, candidate.id);
      }
    }
    return out.slice(0, 3);
  }

  const out: string[] = [];
  if (slots.base?.type === "model") {
    pushUnique(out, slots.base.id);
  } else if (upstreamMergeIds[0]) {
    pushUnique(out, upstreamMergeIds[0]);
  }
  for (const candidate of [slots.a, slots.b, ...slots.extras]) {
    if (candidate?.type === "model") {
      pushUnique(out, candidate.id);
    }
  }
  for (const mergeId of upstreamMergeIds) {
    pushUnique(out, mergeId);
  }
  return out;
}

export function rebuildPrimaryInputs(
  nodes: RecipeNode[],
  currentInputs: string[],
  methodId: string,
): string[] {
  const existingMerge = nodes.find((n): n is MergeNode => n.type === "merge");
  const syntheticRecipe: RecipeDocument = {
    architecture_id: "sdxl",
    nodes: existingMerge
      ? nodes.map((n) => (n.id === existingMerge.id ? { ...existingMerge, inputs: currentInputs } : n))
      : nodes,
    output_node_id: existingMerge?.id ?? PRIMARY_MERGE_ID,
    safety: {
      override_protected_keys: false,
      allow_rescaled_fp16: false,
      allow_dequantize_inputs: false,
      allow_qkv_converter: false,
      heal_nonfinite: false,
      preserve_base_llm_adapter: true,
    },
    compute: { device: "auto", threads: null },
    output: {
      filename: "merged.safetensors",
      dtype: "bf16",
      embed_recipe_metadata: true,
      replacement_vae_path: null,
      allow_vae_cosine_override: false,
      strip_ema: true,
      dit_transformer_mode: "merge",
      output_prefix_mode: "auto",
      metadata: {},
    },
    ui_layout: { positions: {} },
  };
  const slots = resolveWorkbenchSlots(syntheticRecipe);
  return buildInputsFromResolvedSlots(slots, methodId);
}

function buildDefaultParams(spec: MethodSpec | undefined): Record<string, MethodParamValue> {
  if (!spec) {
    return {};
  }
  const params: Record<string, MethodParamValue> = {};
  for (const param of spec.params) {
    params[param.name] = param.default;
  }
  return params;
}

function promoteNodeId(
  draft: RecipeDocument,
  fromId: string,
  toId: string,
): void {
  if (fromId === toId) return;
  if (draft.nodes.some((n) => n.id === toId)) return;

  for (const node of draft.nodes) {
    if (node.id === fromId) {
      node.id = toId;
    }
    if (node.type === "merge") {
      node.inputs = node.inputs.map((inp) => (inp === fromId ? toId : inp));
      if (node.input_weights && fromId in node.input_weights) {
        const val = node.input_weights[fromId];
        const nextW = omitKey(node.input_weights, fromId);
        if (val !== undefined) nextW[toId] = val;
        node.input_weights = nextW;
      }
      if (node.input_densities && fromId in node.input_densities) {
        const val = node.input_densities[fromId];
        const nextD = omitKey(node.input_densities, fromId);
        if (val !== undefined) nextD[toId] = val;
        node.input_densities = nextD;
      }
    }
  }
  if (fromId in draft.ui_layout.positions) {
    const pos = draft.ui_layout.positions[fromId];
    const nextPositions = omitKey(draft.ui_layout.positions, fromId);
    if (pos !== undefined) nextPositions[toId] = pos;
    draft.ui_layout.positions = nextPositions;
  }
}

export function getPrimaryMergeNode(recipe: RecipeDocument): MergeNode | undefined {
  return getPrimaryMerge(recipe.nodes, recipe.output_node_id);
}

export function getSlotNode(
  recipe: RecipeDocument,
  slot: PrimarySlotKey,
): ModelNode | LoraNode | undefined {
  return resolveWorkbenchSlots(recipe)[slot];
}

export function getExtraInputNodes(recipe: RecipeDocument): Array<ModelNode | LoraNode> {
  return resolveWorkbenchSlots(recipe).extras;
}

export function countRequiredInputsMissing(
  recipe: RecipeDocument,
  methodSpec: MethodSpec | undefined,
): number {
  const merge = getPrimaryMergeNode(recipe);
  if (!merge) {
    return methodSpec?.min_inputs ?? 2;
  }
  const validNodeIds = new Set(
    recipe.nodes
      .filter((node) => {
        if (node.type === "merge") return true;
        return node.path.trim().length > 0;
      })
      .map((node) => node.id),
  );
  const populated = merge.inputs.filter((id) => validNodeIds.has(id)).length;
  const minRequired = methodSpec?.min_inputs ?? 2;
  return Math.max(0, minRequired - populated);
}

export function canExecuteRecipe(
  recipe: RecipeDocument,
  methodSpec: MethodSpec | undefined,
  compatibilityReport: CompatibilityReport | null,
  validating: boolean,
): boolean {
  if (validating) return false;
  if (recipe.output.filename.trim().length === 0) return false;
  if (countRequiredInputsMissing(recipe, methodSpec) > 0) return false;
  if (!compatibilityReport) return false;
  return compatibilityReport.status === "ok" || compatibilityReport.status === "warning";
}

export interface RecipeState {
  recipe: RecipeDocument;
  past: RecipeDocument[];
  future: RecipeDocument[];
  activeView: ActiveView;
  selectedNodeId: string | null;
  activePresetId: CurvePresetDef["id"] | null;
  workspaceEpoch: number;
  defaultCompute: ComputeConfig;
  computeUserModified: boolean;

  compatibilityReport: CompatibilityReport | null;
  validating: boolean;
  validationError: string | null;
  dryRunReport: DryRunReport | null;
  diagnosticsReport: DiagnosticsReport | null;
  dryRunning: boolean;
  analyzing: boolean;

  setActiveView: (view: ActiveView) => void;
  setSelectedNodeId: (nodeId: string | null) => void;
  setCompatibilityReport: (report: CompatibilityReport | null) => void;
  setValidating: (validating: boolean) => void;
  setValidationError: (error: string | null) => void;
  setDryRunReport: (report: DryRunReport | null) => void;
  setDiagnosticsReport: (report: DiagnosticsReport | null) => void;
  setDryRunning: (running: boolean) => void;
  setAnalyzing: (analyzing: boolean) => void;

  setArchitecture: (archId: string, defaultOutputDtype?: string) => void;
  setSlotModel: (slot: PrimarySlotKey, model: ModelInspectionResult) => void;
  replaceNodeModel: (nodeId: string, model: ModelInspectionResult) => void;
  clearSlot: (slot: PrimarySlotKey) => void;
  addExtraModel: (model: ModelInspectionResult) => void;
  addAdapterToWorkbench: (model: ModelInspectionResult) => void;
  addDagModelNode: (model: ModelInspectionResult, x?: number, y?: number) => void;
  removeNode: (nodeId: string) => void;
  setLoraWeight: (nodeId: string, weight: number) => void;
  setLoraDepthStrategy: (nodeId: string, strategy: DepthMappingStrategy) => void;
  setLoraTargetComponents: (nodeId: string, components: string[] | null) => void;
  setModelWeight: (nodeId: string, weight: number) => void;
  setModelDensity: (nodeId: string, density: number | null) => void;
  setModelLabel: (nodeId: string, label: string) => void;

  setMethod: (methodId: string, spec?: MethodSpec) => void;
  setParam: (name: string, value: MethodParamValue) => void;
  setDefaultAlpha: (alpha: number) => void;
  setBlockWeight: (blockId: string, alpha: number) => void;
  setComponentWeight: (componentId: string, alpha: number) => void;
  clearComponentWeight: (componentId: string) => void;
  applyPreset: (presetId: CurvePresetDef["id"], blocks: readonly BlockGroup[]) => void;
  applyBlockWeights: (weights: Record<string, number>) => void;
  clearBlockWeights: () => void;

  setSafetyFlag: (key: keyof SafetyConfig, value: boolean) => void;
  setOutputConfig: (partial: Partial<OutputConfig>) => void;
  setReplacementVae: (vaePath: string | null) => void;
  setOutputMetadata: (partial: Partial<OutputMetadata>) => void;
  setStripEma: (strip: boolean) => void;
  setComputeConfig: (partial: Partial<ComputeConfig>) => void;
  applyBackendComputeDefaults: (defaults: ComputeConfig) => void;

  updateNodePosition: (nodeId: string, x: number, y: number) => void;
  connectNodes: (sourceId: string, targetId: string) => void;
  disconnectEdge: (sourceId: string, targetId: string) => void;
  addDagMergeNode: (methodId?: string, spec?: MethodSpec) => void;
  setOutputNodeId: (nodeId: string) => void;
  autoLayoutDag: () => void;
  updateMergeNodeMethod: (nodeId: string, methodId: string, spec?: MethodSpec) => void;
  updateMergeNodeParam: (nodeId: string, name: string, value: MethodParamValue) => void;
  updateMergeNodeAlpha: (nodeId: string, alpha: number) => void;
  reorderMergeNodeInputs: (nodeId: string, inputs: string[]) => void;

  undo: () => void;
  redo: () => void;
  loadRecipe: (recipe: RecipeDocument) => void;
  resetWorkspace: () => void;
}

let extraCounter = 1;
let loraCounter = 1;
let mergeCounter = 1;

function nextExtraId(nodes: readonly RecipeNode[]): string {
  const existing = new Set(nodes.map((n) => n.id));
  while (existing.has(`slot_extra_${String(extraCounter)}`)) {
    extraCounter += 1;
  }
  const id = `slot_extra_${String(extraCounter)}`;
  extraCounter += 1;
  return id;
}

function nextLoraId(nodes: readonly RecipeNode[]): string {
  const existing = new Set(nodes.map((n) => n.id));
  while (existing.has(`slot_lora_${String(loraCounter)}`)) {
    loraCounter += 1;
  }
  const id = `slot_lora_${String(loraCounter)}`;
  loraCounter += 1;
  return id;
}

function nextMergeId(nodes: readonly RecipeNode[]): string {
  const existing = new Set(nodes.map((n) => n.id));
  while (existing.has(`merge_${String(mergeCounter)}`)) {
    mergeCounter += 1;
  }
  const id = `merge_${String(mergeCounter)}`;
  mergeCounter += 1;
  return id;
}

function commit(
  state: RecipeState,
  updater: (draft: RecipeDocument) => void,
  options?: { clearReports?: boolean; clearPreset?: boolean },
): Partial<RecipeState> {
  const previous = cloneRecipe(state.recipe);
  const next = cloneRecipe(state.recipe);
  updater(next);

  const past = [...state.past, previous];
  if (past.length > MAX_HISTORY) {
    past.shift();
  }

  return {
    recipe: next,
    past,
    future: [],
    ...(options?.clearReports !== false ? { compatibilityReport: null, validationError: null } : {}),
    ...(options?.clearPreset ? { activePresetId: null } : {}),
  };
}

export const useRecipeStore = create<RecipeState>((set) => ({
  recipe: createDefaultRecipe("sdxl"),
  past: [],
  future: [],
  activeView: "workbench",
  selectedNodeId: PRIMARY_MERGE_ID,
  activePresetId: "flat",
  workspaceEpoch: 0,
  defaultCompute: { device: "auto", threads: null },
  computeUserModified: false,

  compatibilityReport: null,
  validating: false,
  validationError: null,
  dryRunReport: null,
  diagnosticsReport: null,
  dryRunning: false,
  analyzing: false,

  setActiveView: (activeView) => {
    set({ activeView });
  },
  setSelectedNodeId: (selectedNodeId) => {
    set({ selectedNodeId });
  },
  setCompatibilityReport: (compatibilityReport) => {
    set({ compatibilityReport });
  },
  setValidating: (validating) => {
    set({ validating });
  },
  setValidationError: (validationError) => {
    set({ validationError });
  },
  setDryRunReport: (dryRunReport) => {
    set({ dryRunReport });
  },
  setDiagnosticsReport: (diagnosticsReport) => {
    set({ diagnosticsReport });
  },
  setDryRunning: (dryRunning) => {
    set({ dryRunning });
  },
  setAnalyzing: (analyzing) => {
    set({ analyzing });
  },

  setArchitecture: (archId, defaultOutputDtype) => {
    set((state) => {
      if (state.recipe.architecture_id === archId) {
        return state;
      }
      return {
        ...commit(
          state,
          (draft) => {
            draft.architecture_id = archId;
            if (
              defaultOutputDtype &&
              VALID_OUTPUT_DTYPES.has(defaultOutputDtype as OutputDtype)
            ) {
              draft.output.dtype = defaultOutputDtype as OutputDtype;
            }
            // Clear stale cross-architecture replacement VAE & DiT omit flag on arch switch
            draft.output.replacement_vae_path = null;
            draft.output.allow_vae_cosine_override = false;
            draft.output.dit_transformer_mode = "merge";
            const merge = getPrimaryMerge(draft.nodes, draft.output_node_id);
            if (merge) {
              merge.schedule.block_weights = {};
              merge.schedule.component_weights = {};
            }
          },
          { clearReports: true, clearPreset: true },
        ),
        dryRunReport: null,
        diagnosticsReport: null,
      };
    });
  },

  setSlotModel: (slot, model) => {
    set((state) =>
      commit(state, (draft) => {
        const slots = resolveWorkbenchSlots(draft);
        const existingInSlot = slots[slot];
        const isAdapter = model.model_kind === "adapter";
        const label = model.filename || getBasename(model.path);

        let nodeId: string;
        if (isAdapter) {
          if (existingInSlot && existingInSlot.type === "lora") {
            nodeId = existingInSlot.id;
          } else {
            nodeId = nextLoraId(draft.nodes);
          }
        } else {
          if (existingInSlot && existingInSlot.type === "model") {
            nodeId = existingInSlot.id;
          } else {
            const preferred = SLOT_NODE_IDS[slot];
            const occupying = draft.nodes.find((n) => n.id === preferred);
            nodeId = occupying && occupying.type === "lora" ? nextExtraId(draft.nodes) : preferred;
          }
        }

        const node: ModelNode | LoraNode = isAdapter
          ? {
              id: nodeId,
              type: "lora",
              path: model.path,
              weight: existingInSlot?.type === "lora" ? existingInSlot.weight : 1.0,
              label,
              depth_strategy:
                existingInSlot?.type === "lora" ? (existingInSlot.depth_strategy ?? "exact") : "exact",
              target_components:
                existingInSlot?.type === "lora" ? (existingInSlot.target_components ?? null) : null,
            }
          : {
              id: nodeId,
              type: "model",
              path: model.path,
              weight: existingInSlot?.type === "model" ? (existingInSlot.weight ?? 1.0) : 1.0,
              density: existingInSlot?.type === "model" ? (existingInSlot.density ?? null) : null,
              label,
            };

        const existingIdx = draft.nodes.findIndex((item) => item.id === nodeId);
        if (existingIdx >= 0) {
          draft.nodes[existingIdx] = node;
        } else {
          draft.nodes.push(node);
        }

        if (!draft.ui_layout.positions[nodeId]) {
          draft.ui_layout.positions[nodeId] = defaultPositionForNode(
            isAdapter ? SLOT_NODE_IDS.b : nodeId,
            draft.nodes.length,
          );
        }

        const merge = getPrimaryMerge(draft.nodes, draft.output_node_id);
        if (merge) {
          if (isAdapter && merge.method !== "lora_merge") {
            const prevMethod = merge.method;
            merge.method = "lora_merge";
            merge.params = {};
            merge.schedule.default_alpha = adaptAlphaOnMethodSwitch(
              merge.schedule.default_alpha,
              prevMethod,
              "lora_merge",
            );
          }
          const updatedSlots: ResolvedWorkbenchSlots = {
            ...slots,
            [slot]: node,
          };
          merge.inputs = buildInputsFromResolvedSlots(updatedSlots, merge.method);
        }
      }),
    );
  },

  replaceNodeModel: (nodeId, model) => {
    set((state) =>
      commit(state, (draft) => {
        const existingIdx = draft.nodes.findIndex((item) => item.id === nodeId);
        if (existingIdx < 0) return;
        const existing = draft.nodes[existingIdx];
        if (!existing || existing.type === "merge") return;
        const label = model.filename || getBasename(model.path);
        const replacement: ModelNode | LoraNode =
          model.model_kind === "adapter"
            ? {
                id: nodeId,
                type: "lora",
                path: model.path,
                weight: existing.type === "lora" ? existing.weight : 1.0,
                label,
                depth_strategy:
                  existing.type === "lora" ? (existing.depth_strategy ?? "exact") : "exact",
                target_components:
                  existing.type === "lora" ? (existing.target_components ?? null) : null,
              }
            : {
                id: nodeId,
                type: "model",
                path: model.path,
                weight: existing.type === "model" ? (existing.weight ?? 1.0) : 1.0,
                density: existing.type === "model" ? (existing.density ?? null) : null,
                label,
              };
        draft.nodes[existingIdx] = replacement;
      }),
    );
  },

  clearSlot: (slot) => {
    set((state) =>
      commit(state, (draft) => {
        const slots = resolveWorkbenchSlots(draft);
        const targetNode = slots[slot];
        if (!targetNode) return;
        const nodeId = targetNode.id;
        draft.nodes = draft.nodes.filter((node) => node.id !== nodeId);
        for (const node of draft.nodes) {
          if (node.type === "merge") {
            node.inputs = node.inputs.filter((id) => id !== nodeId);
            if (node.input_weights) {
              node.input_weights = omitKey(node.input_weights, nodeId);
            }
            if (node.input_densities) {
              node.input_densities = omitKey(node.input_densities, nodeId);
            }
          }
        }
        draft.ui_layout.positions = omitKey(draft.ui_layout.positions, nodeId);
      }),
    );
  },

  addExtraModel: (model) => {
    set((state) =>
      commit(state, (draft) => {
        const slots = resolveWorkbenchSlots(draft);
        const isAdapter = model.model_kind === "adapter";
        const id = isAdapter ? nextLoraId(draft.nodes) : nextExtraId(draft.nodes);
        const label = model.filename || getBasename(model.path);
        const node: ModelNode | LoraNode = isAdapter
          ? {
              id,
              type: "lora",
              path: model.path,
              weight: 1.0,
              label,
              depth_strategy: "exact",
              target_components: null,
            }
          : { id, type: "model", path: model.path, weight: 1.0, density: null, label };
        draft.nodes.push(node);
        draft.ui_layout.positions[id] = defaultPositionForNode(id, draft.nodes.length);
        const merge = getPrimaryMerge(draft.nodes, draft.output_node_id);
        if (merge) {
          if (isAdapter && merge.method !== "lora_merge") {
            const prevMethod = merge.method;
            merge.method = "lora_merge";
            merge.params = {};
            merge.schedule.default_alpha = adaptAlphaOnMethodSwitch(
              merge.schedule.default_alpha,
              prevMethod,
              "lora_merge",
            );
          }
          const updatedSlots: ResolvedWorkbenchSlots = {
            ...slots,
            extras: [...slots.extras, node],
          };
          merge.inputs = buildInputsFromResolvedSlots(updatedSlots, merge.method);
        }
      }),
    );
  },

  addAdapterToWorkbench: (model) => {
    set((state) =>
      commit(state, (draft) => {
        const slots = resolveWorkbenchSlots(draft);
        const label = model.filename || getBasename(model.path);
        const assignedId = nextLoraId(draft.nodes);
        const loraNode: LoraNode = {
          id: assignedId,
          type: "lora",
          path: model.path,
          weight: 1.0,
          label,
          depth_strategy: "exact",
          target_components: null,
        };
        draft.nodes.push(loraNode);
        draft.ui_layout.positions[assignedId] = defaultPositionForNode(
          assignedId,
          draft.nodes.length,
        );

        const nextSlots: ResolvedWorkbenchSlots =
          !slots.b || slots.b.type !== "lora"
            ? { ...slots, b: loraNode }
            : { ...slots, extras: [...slots.extras, loraNode] };

        const merge = getPrimaryMerge(draft.nodes, draft.output_node_id);
        if (merge) {
          if (merge.method !== "lora_merge") {
            const prevMethod = merge.method;
            merge.method = "lora_merge";
            merge.params = {};
            merge.schedule.default_alpha = adaptAlphaOnMethodSwitch(
              merge.schedule.default_alpha,
              prevMethod,
              "lora_merge",
            );
          }
          merge.inputs = buildInputsFromResolvedSlots(nextSlots, merge.method);
        }
      }),
    );
  },

  addDagModelNode: (model, x, y) => {
    set((state) =>
      commit(state, (draft) => {
        const isAdapter = model.model_kind === "adapter";
        const id = isAdapter ? nextLoraId(draft.nodes) : nextExtraId(draft.nodes);
        const label = model.filename || getBasename(model.path);
        const node: ModelNode | LoraNode = isAdapter
          ? {
              id,
              type: "lora",
              path: model.path,
              weight: 1.0,
              label,
              depth_strategy: "exact",
              target_components: null,
            }
          : { id, type: "model", path: model.path, weight: 1.0, density: null, label };
        draft.nodes.push(node);
        const fallback = defaultPositionForNode(id, draft.nodes.length);
        draft.ui_layout.positions[id] = {
          x: Math.round(x ?? fallback.x),
          y: Math.round(y ?? fallback.y),
        };
      }),
    );
  },

  removeNode: (nodeId) => {
    set((state) => {
      if (nodeId === state.recipe.output_node_id) {
        return state;
      }
      return commit(state, (draft) => {
        draft.nodes = draft.nodes.filter((node) => node.id !== nodeId);
        for (const node of draft.nodes) {
          if (node.type === "merge") {
            node.inputs = node.inputs.filter((id) => id !== nodeId);
            if (node.input_weights) {
              node.input_weights = omitKey(node.input_weights, nodeId);
            }
            if (node.input_densities) {
              node.input_densities = omitKey(node.input_densities, nodeId);
            }
          }
        }
        draft.ui_layout.positions = omitKey(draft.ui_layout.positions, nodeId);
      });
    });
  },

  setLoraWeight: (nodeId, weight) => {
    const clamped = Math.round(Math.max(-2, Math.min(2, weight)) * 100) / 100;
    set((state) =>
      commit(
        state,
        (draft) => {
          const node = draft.nodes.find((item) => item.id === nodeId);
          if (node && node.type === "lora") {
            node.weight = clamped;
          }
        },
        { clearReports: false },
      ),
    );
  },

  setLoraDepthStrategy: (nodeId, strategy) => {
    set((state) =>
      commit(state, (draft) => {
        const node = draft.nodes.find((item) => item.id === nodeId);
        if (node && node.type === "lora") {
          node.depth_strategy = strategy;
        }
      }),
    );
  },

  setLoraTargetComponents: (nodeId, components) => {
    set((state) =>
      commit(state, (draft) => {
        const node = draft.nodes.find((item) => item.id === nodeId);
        if (node && node.type === "lora") {
          node.target_components = components && components.length > 0 ? [...components] : null;
        }
      }),
    );
  },

  setModelWeight: (nodeId, weight) => {
    const clamped = Math.round(Math.max(-2, Math.min(2, weight)) * 100) / 100;
    set((state) =>
      commit(
        state,
        (draft) => {
          const node = draft.nodes.find((item) => item.id === nodeId);
          if (node && node.type === "model") {
            node.weight = clamped;
          }
          for (const item of draft.nodes) {
            if (item.type === "merge" && item.inputs.includes(nodeId)) {
              item.input_weights = { ...(item.input_weights ?? {}), [nodeId]: clamped };
            }
          }
        },
        { clearReports: false },
      ),
    );
  },

  setModelDensity: (nodeId, density) => {
    const normalized =
      density === null ? null : Math.round(Math.max(0, Math.min(1, density)) * 100) / 100;
    set((state) =>
      commit(
        state,
        (draft) => {
          const node = draft.nodes.find((item) => item.id === nodeId);
          if (node && node.type === "model") {
            node.density = normalized;
          }
          for (const item of draft.nodes) {
            if (item.type === "merge" && item.inputs.includes(nodeId)) {
              const currentD = item.input_densities ?? {};
              item.input_densities =
                normalized === null
                  ? omitKey(currentD, nodeId)
                  : { ...currentD, [nodeId]: normalized };
            }
          }
        },
        { clearReports: false },
      ),
    );
  },

  setModelLabel: (nodeId, label) => {
    set((state) =>
      commit(
        state,
        (draft) => {
          const node = draft.nodes.find((item) => item.id === nodeId);
          if (node && node.type !== "merge") {
            node.label = label;
          }
        },
        { clearReports: false },
      ),
    );
  },

  setMethod: (methodId, spec) => {
    set((state) => {
      let nextSelectedNodeId = state.selectedNodeId;
      const patch = commit(state, (draft) => {
        const merge = getPrimaryMerge(draft.nodes, draft.output_node_id);
        if (!merge) return;

        const prevMethod = merge.method;
        const slots = resolveWorkbenchSlots(draft);

        if (
          slots.base &&
          slots.base.type === "model" &&
          slots.base.id !== SLOT_NODE_IDS.base &&
          (PAIRWISE_AB_METHODS.has(methodId) || methodId === "lora_merge")
        ) {
          const oldId = slots.base.id;
          promoteNodeId(draft, oldId, SLOT_NODE_IDS.base);
          if (nextSelectedNodeId === oldId) {
            nextSelectedNodeId = SLOT_NODE_IDS.base;
          }
        }

        const refreshedSlots = resolveWorkbenchSlots(draft);
        if (prevMethod === "lora_merge" && methodId !== "lora_merge") {
          const savedSlotB = draft.nodes.find(
            (n): n is ModelNode => n.id === SLOT_NODE_IDS.b && n.type === "model",
          );
          if (savedSlotB && (!refreshedSlots.b || refreshedSlots.b.type !== "model")) {
            refreshedSlots.b = savedSlotB;
          }
        } else if (prevMethod !== "lora_merge" && methodId === "lora_merge") {
          const existingLoras = draft.nodes.filter(
            (n): n is LoraNode => n.type === "lora",
          );
          if (existingLoras.length > 0) {
            refreshedSlots.b = existingLoras[0];
            refreshedSlots.extras = existingLoras.slice(1);
          }
        }
        merge.method = methodId;
        merge.params = buildDefaultParams(spec);
        merge.schedule.default_alpha = adaptAlphaOnMethodSwitch(
          merge.schedule.default_alpha,
          prevMethod,
          methodId,
        );
        merge.inputs = buildInputsFromResolvedSlots(refreshedSlots, methodId);
      });
      return { ...patch, selectedNodeId: nextSelectedNodeId };
    });
  },

  setParam: (name, value) => {
    set((state) =>
      commit(
        state,
        (draft) => {
          const merge = getPrimaryMerge(draft.nodes, draft.output_node_id);
          if (!merge) return;
          merge.params[name] = value;
        },
        { clearReports: false },
      ),
    );
  },

  setDefaultAlpha: (alpha) => {
    set((state) =>
      commit(
        state,
        (draft) => {
          const merge = getPrimaryMerge(draft.nodes, draft.output_node_id);
          if (!merge) return;
          merge.schedule.default_alpha = clampForMethod(alpha, merge.method);
        },
        { clearReports: false },
      ),
    );
  },

  setBlockWeight: (blockId, alpha) => {
    set((state) =>
      commit(
        state,
        (draft) => {
          const merge = getPrimaryMerge(draft.nodes, draft.output_node_id);
          if (!merge) return;
          merge.schedule.block_weights[blockId] = clampForMethod(alpha, merge.method);
        },
        { clearReports: false, clearPreset: true },
      ),
    );
  },

  setComponentWeight: (componentId, alpha) => {
    set((state) =>
      commit(
        state,
        (draft) => {
          const merge = getPrimaryMerge(draft.nodes, draft.output_node_id);
          if (!merge) return;
          merge.schedule.component_weights[componentId] = clampForMethod(alpha, merge.method);
        },
        { clearReports: false },
      ),
    );
  },

  clearComponentWeight: (componentId) => {
    set((state) =>
      commit(
        state,
        (draft) => {
          const merge = getPrimaryMerge(draft.nodes, draft.output_node_id);
          if (!merge) return;
          merge.schedule.component_weights = omitKey(
            merge.schedule.component_weights,
            componentId,
          );
        },
        { clearReports: false },
      ),
    );
  },

  applyPreset: (presetId, blocks) => {
    set((state) => {
      const merge = getPrimaryMerge(state.recipe.nodes, state.recipe.output_node_id);
      const baseAlpha = merge?.schedule.default_alpha ?? 0.5;
      const weights = computeCurveWeights(presetId, blocks, baseAlpha);
      return {
        ...commit(
          state,
          (draft) => {
            const target = getPrimaryMerge(draft.nodes, draft.output_node_id);
            if (!target) return;
            target.schedule.block_weights = weights;
          },
          { clearReports: false },
        ),
        activePresetId: presetId,
      };
    });
  },

  applyBlockWeights: (weights) => {
    set((state) => ({
      ...commit(
        state,
        (draft) => {
          const merge = getPrimaryMerge(draft.nodes, draft.output_node_id);
          if (!merge) return;
          merge.schedule.block_weights = { ...weights };
        },
        { clearReports: false },
      ),
      activePresetId: null,
    }));
  },

  clearBlockWeights: () => {
    set((state) => ({
      ...commit(
        state,
        (draft) => {
          const merge = getPrimaryMerge(draft.nodes, draft.output_node_id);
          if (!merge) return;
          merge.schedule.block_weights = {};
        },
        { clearReports: false },
      ),
      activePresetId: "flat",
    }));
  },

  setSafetyFlag: (key, value) => {
    set((state) =>
      commit(state, (draft) => {
        draft.safety[key] = value;
      }),
    );
  },

  setOutputConfig: (partial) => {
    set((state) =>
      commit(
        state,
        (draft) => {
          draft.output = { ...draft.output, ...partial };
        },
        {
          clearReports:
            "replacement_vae_path" in partial ||
            "allow_vae_cosine_override" in partial ||
            "dit_transformer_mode" in partial ||
            "output_prefix_mode" in partial ||
            "dtype" in partial,
        },
      ),
    );
  },

  setReplacementVae: (vaePath) => {
    set((state) =>
      commit(state, (draft) => {
        draft.output.replacement_vae_path = vaePath && vaePath.trim() ? vaePath : null;
        if (!draft.output.replacement_vae_path) {
          draft.output.allow_vae_cosine_override = false;
        }
      }),
    );
  },

  setOutputMetadata: (partial) => {
    set((state) =>
      commit(
        state,
        (draft) => {
          draft.output.metadata = { ...(draft.output.metadata ?? {}), ...partial };
        },
        { clearReports: false },
      ),
    );
  },

  setStripEma: (strip) => {
    set((state) =>
      commit(
        state,
        (draft) => {
          draft.output.strip_ema = strip;
        },
        { clearReports: false },
      ),
    );
  },

  setComputeConfig: (partial) => {
    set((state) => ({
      ...commit(
        state,
        (draft) => {
          draft.compute = { ...draft.compute, ...partial };
        },
        { clearReports: false },
      ),
      computeUserModified: true,
    }));
  },

  applyBackendComputeDefaults: (defaults) => {
    set((state) => {
      const sameDefaults =
        state.defaultCompute.device === defaults.device &&
        state.defaultCompute.threads === defaults.threads;
      const shouldHydrate =
        !state.computeUserModified &&
        (state.recipe.compute.device !== defaults.device ||
          state.recipe.compute.threads !== defaults.threads);
      if (sameDefaults && !shouldHydrate) {
        return state;
      }
      const nextDefaults: ComputeConfig = {
        device: defaults.device,
        threads: defaults.threads,
      };
      if (!shouldHydrate) {
        return { defaultCompute: nextDefaults };
      }
      return {
        defaultCompute: nextDefaults,
        recipe: {
          ...state.recipe,
          compute: { ...nextDefaults },
        },
      };
    });
  },

  updateNodePosition: (nodeId, x, y) => {
    set((state) => ({
      recipe: {
        ...state.recipe,
        ui_layout: {
          positions: {
            ...state.recipe.ui_layout.positions,
            [nodeId]: { x: Math.round(x), y: Math.round(y) },
          },
        },
      },
    }));
  },

  connectNodes: (sourceId, targetId) => {
    if (sourceId === targetId) return;
    set((state) =>
      commit(state, (draft) => {
        const source = draft.nodes.find((node) => node.id === sourceId);
        const target = draft.nodes.find((node) => node.id === targetId);
        if (!source || !target || target.type !== "merge") return;
        if (target.inputs.includes(sourceId)) return;

        if (target.method === "lora_merge" && source.type !== "lora") {
          const firstLoraIdx = target.inputs.findIndex((id) => {
            const n = draft.nodes.find((item) => item.id === id);
            return n?.type === "lora";
          });
          if (firstLoraIdx >= 0) {
            target.inputs.splice(firstLoraIdx, 0, sourceId);
          } else {
            target.inputs.push(sourceId);
          }
        } else {
          target.inputs.push(sourceId);
        }

        if (source.type === "model") {
          if (source.weight !== undefined && source.weight !== 1.0) {
            target.input_weights = { ...(target.input_weights ?? {}), [sourceId]: source.weight };
          }
          if (source.density !== undefined && source.density !== null) {
            target.input_densities = {
              ...(target.input_densities ?? {}),
              [sourceId]: source.density,
            };
          }
        }
      }),
    );
  },

  disconnectEdge: (sourceId, targetId) => {
    set((state) =>
      commit(state, (draft) => {
        const target = draft.nodes.find((node) => node.id === targetId);
        if (!target || target.type !== "merge") return;
        target.inputs = target.inputs.filter((id) => id !== sourceId);
        if (target.input_weights) {
          target.input_weights = omitKey(target.input_weights, sourceId);
        }
        if (target.input_densities) {
          target.input_densities = omitKey(target.input_densities, sourceId);
        }
      }),
    );
  },

  addDagMergeNode: (methodId = "weighted_sum", spec) => {
    set((state) =>
      commit(state, (draft) => {
        const id = nextMergeId(draft.nodes);
        const alphaCfg = getMethodAlphaConfig(methodId);
        const mergeNode: MergeNode = {
          id,
          type: "merge",
          method: methodId,
          inputs: [],
          params: buildDefaultParams(spec),
          input_weights: {},
          input_densities: {},
          schedule: {
            default_alpha: alphaCfg.defaultValue,
            component_weights: {},
            block_weights: {},
            regex_overrides: [],
          },
        };
        draft.nodes.push(mergeNode);
        const mergeIndex = draft.nodes.filter((n) => n.type === "merge").length;
        draft.ui_layout.positions[id] = {
          x: 360 + ((mergeIndex - 1) % 3) * 60,
          y: 70 + ((mergeIndex - 1) % 5) * 155,
        };
      }),
    );
  },

  setOutputNodeId: (nodeId) => {
    set((state) => {
      const target = state.recipe.nodes.find((n) => n.id === nodeId);
      if (!target || target.type !== "merge" || state.recipe.output_node_id === nodeId) {
        return state;
      }
      return commit(state, (draft) => {
        draft.output_node_id = nodeId;
      });
    });
  },

  autoLayoutDag: () => {
    set((state) => {
      const inputs = state.recipe.nodes.filter((n) => n.type !== "merge");
      const merges = state.recipe.nodes.filter((n) => n.type === "merge");
      const positions: Record<string, Record<string, number>> = {};
      inputs.forEach((node, index) => {
        positions[node.id] = { x: 60, y: 60 + index * 155 };
      });
      merges.forEach((node, index) => {
        const isOutput = node.id === state.recipe.output_node_id;
        positions[node.id] = {
          x: isOutput ? 490 : 330,
          y: 120 + index * 175,
        };
      });
      return {
        recipe: {
          ...state.recipe,
          ui_layout: { positions },
        },
      };
    });
  },

  updateMergeNodeMethod: (nodeId, methodId, spec) => {
    set((state) =>
      commit(state, (draft) => {
        const target = draft.nodes.find((node) => node.id === nodeId);
        if (!target || target.type !== "merge") return;
        const prevMethod = target.method;
        target.method = methodId;
        target.params = buildDefaultParams(spec);
        target.schedule.default_alpha = adaptAlphaOnMethodSwitch(
          target.schedule.default_alpha,
          prevMethod,
          methodId,
        );
        if (methodId === "lora_merge") {
          const nonLoras: string[] = [];
          const loras: string[] = [];
          for (const inpId of target.inputs) {
            const n = draft.nodes.find((item) => item.id === inpId);
            if (n?.type === "lora") {
              loras.push(inpId);
            } else {
              nonLoras.push(inpId);
            }
          }
          target.inputs = [...nonLoras, ...loras];
        }
      }),
    );
  },

  updateMergeNodeParam: (nodeId, name, value) => {
    set((state) =>
      commit(
        state,
        (draft) => {
          const target = draft.nodes.find((node) => node.id === nodeId);
          if (!target || target.type !== "merge") return;
          target.params[name] = value;
        },
        { clearReports: false },
      ),
    );
  },

  updateMergeNodeAlpha: (nodeId, alpha) => {
    set((state) =>
      commit(
        state,
        (draft) => {
          const target = draft.nodes.find((node) => node.id === nodeId);
          if (!target || target.type !== "merge") return;
          target.schedule.default_alpha = clampForMethod(alpha, target.method);
        },
        { clearReports: false },
      ),
    );
  },

  reorderMergeNodeInputs: (nodeId, inputs) => {
    set((state) =>
      commit(state, (draft) => {
        const target = draft.nodes.find((node) => node.id === nodeId);
        if (!target || target.type !== "merge") return;
        const validIds = new Set(draft.nodes.map((n) => n.id));
        target.inputs = inputs.filter((id) => validIds.has(id) && id !== nodeId);
      }),
    );
  },

  undo: () => {
    set((state) => {
      if (state.past.length === 0) return state;
      const previous = state.past[state.past.length - 1];
      if (!previous) return state;
      return {
        recipe: previous,
        past: state.past.slice(0, -1),
        future: [cloneRecipe(state.recipe), ...state.future].slice(0, MAX_HISTORY),
        compatibilityReport: null,
      };
    });
  },

  redo: () => {
    set((state) => {
      if (state.future.length === 0) return state;
      const next = state.future[0];
      if (!next) return state;
      return {
        recipe: next,
        past: [...state.past, cloneRecipe(state.recipe)].slice(-MAX_HISTORY),
        future: state.future.slice(1),
        compatibilityReport: null,
      };
    });
  },

  loadRecipe: (recipe) => {
    set((state) => ({
      recipe: cloneRecipe(recipe),
      past: [...state.past, cloneRecipe(state.recipe)].slice(-MAX_HISTORY),
      future: [],
      compatibilityReport: null,
      dryRunReport: null,
      diagnosticsReport: null,
      computeUserModified: true,
    }));
  },

  resetWorkspace: () => {
    extraCounter = 1;
    loraCounter = 1;
    mergeCounter = 1;
    set((state) => ({
      recipe: createDefaultRecipe(state.recipe.architecture_id, state.defaultCompute),
      past: [...state.past, cloneRecipe(state.recipe)].slice(-MAX_HISTORY),
      future: [],
      selectedNodeId: PRIMARY_MERGE_ID,
      activePresetId: "flat",
      compatibilityReport: null,
      validating: false,
      validationError: null,
      dryRunReport: null,
      diagnosticsReport: null,
      dryRunning: false,
      analyzing: false,
      computeUserModified: false,
      workspaceEpoch: state.workspaceEpoch + 1,
    }));
  },
}));

export function resetRecipeStoreForTests(architectureId = "sdxl"): void {
  extraCounter = 1;
  loraCounter = 1;
  mergeCounter = 1;
  useRecipeStore.setState({
    recipe: createDefaultRecipe(architectureId),
    past: [],
    future: [],
    activeView: "workbench",
    selectedNodeId: PRIMARY_MERGE_ID,
    activePresetId: "flat",
    workspaceEpoch: 0,
    defaultCompute: { device: "auto", threads: null },
    computeUserModified: false,
    compatibilityReport: null,
    validating: false,
    validationError: null,
    dryRunReport: null,
    diagnosticsReport: null,
    dryRunning: false,
    analyzing: false,
  });
}
