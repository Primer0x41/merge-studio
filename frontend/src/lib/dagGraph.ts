import type {
  ComputeConfig,
  DepthMappingStrategy,
  DitTransformerMode,
  LoraNode,
  MergeNode,
  MethodParamValue,
  MethodSpec,
  ModelNode,
  OutputConfig,
  OutputDtype,
  OutputMetadata,
  OutputPrefixMode,
  RecipeDocument,
  RecipeNode,
  RegexOverride,
  SafetyConfig,
  WeightSchedule,
} from "../api/types.ts";

const VALID_DTYPES = new Set<OutputDtype>(["bf16", "fp16", "fp32", "fp8_e4m3fn", "fp8_e5m2"]);
const VALID_DEVICES = new Set<ComputeConfig["device"]>(["auto", "cuda", "cpu"]);
const VALID_DIT_MODES = new Set<DitTransformerMode>(["merge", "omit"]);
const VALID_PREFIX_MODES = new Set<OutputPrefixMode>(["auto", "comfyui", "raw"]);
const VALID_DEPTH_STRATEGIES = new Set<DepthMappingStrategy>(["exact", "interpolate"]);

const DEFAULT_MAX_INPUTS: Readonly<Record<string, number | null>> = {
  weighted_sum: 2,
  slerp: 2,
  nuslerp: 3,
  add_difference: 3,
  clamp: 3,
  extract_lora: 2,
  crossover: 2,
  balance_attention: 2,
};

export interface DagConnectionCheck {
  valid: boolean;
  reason?: string;
  replaceIndex?: number;
}

export function wouldCreateCycle(
  nodes: readonly RecipeNode[],
  sourceId: string,
  targetId: string,
): boolean {
  if (sourceId === targetId) return true;
  const byId = new Map<string, RecipeNode>(nodes.map((n) => [n.id, n]));
  const visited = new Set<string>();
  const stack: string[] = [sourceId];

  while (stack.length > 0) {
    const currentId = stack.pop();
    if (!currentId || visited.has(currentId)) continue;
    if (currentId === targetId) return true;
    visited.add(currentId);
    const node = byId.get(currentId);
    if (node?.type === "merge") {
      for (const inpId of node.inputs) {
        if (!visited.has(inpId)) {
          stack.push(inpId);
        }
      }
    }
  }
  return false;
}

function parseTargetSlotIndex(targetHandle: string | null | undefined): number | null {
  if (!targetHandle) return null;
  const match = /^in-(\d+)$/.exec(targetHandle);
  if (!match || !match[1]) return null;
  const parsed = Number.parseInt(match[1], 10);
  return Number.isFinite(parsed) && parsed >= 0 ? parsed : null;
}

export function validateDagConnection(
  sourceId: string,
  targetId: string,
  targetHandle: string | null | undefined,
  nodes: readonly RecipeNode[],
  methods: readonly MethodSpec[] = [],
): DagConnectionCheck {
  if (!sourceId || !targetId) {
    return { valid: false, reason: "Missing source or target node." };
  }
  if (wouldCreateCycle(nodes, sourceId, targetId)) {
    return { valid: false, reason: "Connection would create a cycle in the DAG." };
  }

  const byId = new Map<string, RecipeNode>(nodes.map((n) => [n.id, n]));
  const source = byId.get(sourceId);
  const target = byId.get(targetId);
  if (!source || !target || target.type !== "merge") {
    return { valid: false, reason: "Target must be a Merge node." };
  }

  const slotIdx = parseTargetSlotIndex(targetHandle);
  const isReplacing = slotIdx !== null && slotIdx < target.inputs.length;
  if (target.inputs.includes(sourceId)) {
    return { valid: false, reason: "Input is already connected to this Merge node." };
  }

  if (target.method === "lora_merge") {
    if (isReplacing) {
      if (slotIdx === 0 && source.type === "lora") {
        return {
          valid: false,
          reason: "LoRA Fold base input (slot 0) must be a checkpoint or upstream Merge node.",
        };
      }
      if (slotIdx > 0 && source.type !== "lora") {
        return {
          valid: false,
          reason: "LoRA Fold adapter slots accept only LoRA/LoHa/LoKr/DoRA adapters.",
        };
      }
    } else if (source.type !== "lora") {
      const hasBase = target.inputs.some((id) => {
        const up = byId.get(id);
        return up !== undefined && up.type !== "lora";
      });
      if (hasBase) {
        return {
          valid: false,
          reason: "LoRA Fold already has a base checkpoint wired; drag onto slot 0 to replace it.",
        };
      }
    }
  } else {
    if (source.type === "lora") {
      return {
        valid: false,
        reason: "Adapters can only connect to a 'LoRA / Adapter Fold' merge node.",
      };
    }
    if (target.method === "balance_attention" && source.type === "merge") {
      return {
        valid: false,
        reason: "Balance Attention requires direct checkpoint inputs for Q/K/V/O head alignment.",
      };
    }
  }

  if (!isReplacing) {
    const spec = methods.find((m) => m.id === target.method);
    const maxInputs =
      spec !== undefined
        ? spec.max_inputs
        : target.method in DEFAULT_MAX_INPUTS
          ? (DEFAULT_MAX_INPUTS[target.method] ?? null)
          : null;
    if (maxInputs !== null && target.inputs.length >= maxInputs) {
      return {
        valid: false,
        reason: `Merge node accepts at most ${String(maxInputs)} inputs (drag onto an existing port to replace).`,
      };
    }
  }

  return isReplacing ? { valid: true, replaceIndex: slotIdx } : { valid: true };
}

function estimateNodeHeight(node: RecipeNode): number {
  if (node.type === "merge") {
    return 185 + Math.max(1, node.inputs.length + 1) * 38;
  }
  if (node.type === "lora") {
    return 165;
  }
  return 140;
}

export function computeTopologicalDagLayout(
  nodes: readonly RecipeNode[],
  outputNodeId: string,
): Record<string, Record<string, number>> {
  const byId = new Map<string, RecipeNode>(nodes.map((n) => [n.id, n]));
  const depthMemo = new Map<string, number>();

  const computeDepth = (nodeId: string, visiting: Set<string>): number => {
    const cached = depthMemo.get(nodeId);
    if (cached !== undefined) return cached;
    const node = byId.get(nodeId);
    if (!node || node.type !== "merge") {
      depthMemo.set(nodeId, 0);
      return 0;
    }
    if (visiting.has(nodeId)) {
      return 1;
    }
    visiting.add(nodeId);
    let maxUpstream = 0;
    for (const inpId of node.inputs) {
      if (byId.has(inpId)) {
        maxUpstream = Math.max(maxUpstream, computeDepth(inpId, visiting));
      }
    }
    visiting.delete(nodeId);
    const depth = maxUpstream + 1;
    depthMemo.set(nodeId, depth);
    return depth;
  };

  let maxDepth = 0;
  for (const node of nodes) {
    const d = computeDepth(node.id, new Set<string>());
    maxDepth = Math.max(maxDepth, d);
  }

  const hasNonMerge = nodes.some((n) => n.type !== "merge");
  const targetOutputCol = Math.max(maxDepth, hasNonMerge ? 1 : 0);
  if (byId.has(outputNodeId)) {
    depthMemo.set(outputNodeId, targetOutputCol);
  }

  const columns = new Map<number, RecipeNode[]>();
  for (const node of nodes) {
    const col = depthMemo.get(node.id) ?? (node.type === "merge" ? 1 : 0);
    const list = columns.get(col);
    if (list) {
      list.push(node);
    } else {
      columns.set(col, [node]);
    }
  }

  const colSpacingX = 420;
  const startX = 60;
  const startY = 60;
  const gapY = 36;

  const positions: Record<string, Record<string, number>> = {};
  const sortedCols = Array.from(columns.keys()).sort((a, b) => a - b);

  const colHeights = new Map<number, number>();
  let maxColHeight = 0;
  for (const col of sortedCols) {
    const colNodes = columns.get(col) ?? [];
    let totalH = 0;
    colNodes.forEach((n, idx) => {
      totalH += estimateNodeHeight(n);
      if (idx > 0) totalH += gapY;
    });
    colHeights.set(col, totalH);
    maxColHeight = Math.max(maxColHeight, totalH);
  }

  for (const col of sortedCols) {
    const colNodes = columns.get(col) ?? [];
    if (col > 0) {
      colNodes.sort((a, b) => {
        const avgY = (n: RecipeNode): number => {
          if (n.type !== "merge" || n.inputs.length === 0) return Number.MAX_SAFE_INTEGER;
          let sum = 0;
          let cnt = 0;
          for (const inpId of n.inputs) {
            const p = positions[inpId];
            if (p && typeof p["y"] === "number") {
              sum += p["y"];
              cnt += 1;
            }
          }
          return cnt > 0 ? sum / cnt : Number.MAX_SAFE_INTEGER;
        };
        return avgY(a) - avgY(b);
      });
    }

    const colH = colHeights.get(col) ?? 0;
    let cursorY = startY + Math.max(0, Math.round((maxColHeight - colH) / 2));
    const x = startX + col * colSpacingX;
    for (const node of colNodes) {
      positions[node.id] = { x, y: cursorY };
      cursorY += estimateNodeHeight(node) + gapY;
    }
  }

  return positions;
}

function asRecord(val: unknown): Record<string, unknown> | null {
  return typeof val === "object" && val !== null && !Array.isArray(val)
    ? (val as Record<string, unknown>)
    : null;
}

function parseNumberRecord(raw: unknown): Record<string, number> {
  const obj = asRecord(raw);
  if (!obj) return {};
  const out: Record<string, number> = {};
  for (const [k, v] of Object.entries(obj)) {
    if (typeof v === "number" && Number.isFinite(v)) {
      out[k] = v;
    }
  }
  return out;
}

function parseParamsRecord(raw: unknown): Record<string, MethodParamValue> {
  const obj = asRecord(raw);
  if (!obj) return {};
  const out: Record<string, MethodParamValue> = {};
  for (const [k, v] of Object.entries(obj)) {
    if (
      (typeof v === "number" && Number.isFinite(v)) ||
      typeof v === "boolean" ||
      typeof v === "string"
    ) {
      out[k] = v;
    }
  }
  return out;
}

function parseSchedule(raw: unknown): WeightSchedule {
  const obj = asRecord(raw);
  if (!obj) {
    return {
      default_alpha: 0.5,
      component_weights: {},
      block_weights: {},
      regex_overrides: [],
    };
  }
  const defaultAlpha =
    typeof obj["default_alpha"] === "number" && Number.isFinite(obj["default_alpha"])
      ? obj["default_alpha"]
      : 0.5;
  const regexOverrides: RegexOverride[] = [];
  if (Array.isArray(obj["regex_overrides"])) {
    for (const item of obj["regex_overrides"]) {
      const rec = asRecord(item);
      if (
        rec &&
        typeof rec["pattern"] === "string" &&
        typeof rec["alpha"] === "number" &&
        Number.isFinite(rec["alpha"])
      ) {
        regexOverrides.push({ pattern: rec["pattern"], alpha: rec["alpha"] });
      }
    }
  }
  return {
    default_alpha: defaultAlpha,
    component_weights: parseNumberRecord(obj["component_weights"]),
    block_weights: parseNumberRecord(obj["block_weights"]),
    regex_overrides: regexOverrides,
  };
}

function parseRecipeNode(raw: unknown): RecipeNode | null {
  const obj = asRecord(raw);
  if (!obj) return null;
  const id = typeof obj["id"] === "string" ? obj["id"].trim() : "";
  const type = obj["type"];
  if (!id) return null;

  if (type === "model") {
    if (typeof obj["path"] !== "string") return null;
    const node: ModelNode = {
      id,
      type: "model",
      path: obj["path"],
      weight:
        typeof obj["weight"] === "number" && Number.isFinite(obj["weight"]) ? obj["weight"] : 1.0,
      density:
        typeof obj["density"] === "number" && Number.isFinite(obj["density"])
          ? obj["density"]
          : null,
      label: typeof obj["label"] === "string" ? obj["label"] : null,
    };
    return node;
  }

  if (type === "lora") {
    if (typeof obj["path"] !== "string") return null;
    const rawDepth = obj["depth_strategy"];
    const depthStrategy: DepthMappingStrategy =
      typeof rawDepth === "string" && VALID_DEPTH_STRATEGIES.has(rawDepth as DepthMappingStrategy)
        ? (rawDepth as DepthMappingStrategy)
        : "exact";
    const rawTargets = obj["target_components"];
    const targetComponents = Array.isArray(rawTargets)
      ? rawTargets.filter((x): x is string => typeof x === "string")
      : null;
    const node: LoraNode = {
      id,
      type: "lora",
      path: obj["path"],
      weight:
        typeof obj["weight"] === "number" && Number.isFinite(obj["weight"]) ? obj["weight"] : 1.0,
      label: typeof obj["label"] === "string" ? obj["label"] : null,
      depth_strategy: depthStrategy,
      target_components: targetComponents && targetComponents.length > 0 ? targetComponents : null,
    };
    return node;
  }

  if (type === "merge") {
    const method =
      typeof obj["method"] === "string" && obj["method"].trim()
        ? obj["method"].trim()
        : "weighted_sum";
    const inputs = Array.isArray(obj["inputs"])
      ? obj["inputs"].filter((x): x is string => typeof x === "string")
      : [];
    const node: MergeNode = {
      id,
      type: "merge",
      method,
      inputs,
      params: parseParamsRecord(obj["params"]),
      input_weights: parseNumberRecord(obj["input_weights"]),
      input_densities: parseNumberRecord(obj["input_densities"]),
      schedule: parseSchedule(obj["schedule"]),
    };
    return node;
  }

  return null;
}

export function normalizeRecipeDocument(
  raw: unknown,
  defaultCompute: ComputeConfig = { device: "auto", threads: null },
): RecipeDocument {
  const obj = asRecord(raw);
  if (!obj) {
    throw new Error("Recipe file must be a JSON object.");
  }
  const archId = typeof obj["architecture_id"] === "string" ? obj["architecture_id"].trim() : "";
  if (!archId) {
    throw new Error("Recipe JSON is missing a valid 'architecture_id'.");
  }
  if (!Array.isArray(obj["nodes"])) {
    throw new Error("Recipe JSON is missing a valid 'nodes' array.");
  }

  const nodes: RecipeNode[] = [];
  const seenIds = new Set<string>();
  for (const item of obj["nodes"]) {
    const parsed = parseRecipeNode(item);
    if (!parsed) {
      throw new Error("Recipe JSON contains an invalid node entry.");
    }
    if (seenIds.has(parsed.id)) {
      throw new Error(`Recipe JSON contains duplicate node id '${parsed.id}'.`);
    }
    seenIds.add(parsed.id);
    nodes.push(parsed);
  }

  let outputNodeId =
    typeof obj["output_node_id"] === "string" ? obj["output_node_id"].trim() : "";
  if (!outputNodeId || !seenIds.has(outputNodeId)) {
    const firstMerge = nodes.find((n) => n.type === "merge");
    if (!firstMerge) {
      const fallbackMerge: MergeNode = {
        id: outputNodeId || "merge_main",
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
      };
      nodes.push(fallbackMerge);
      outputNodeId = fallbackMerge.id;
    } else {
      outputNodeId = firstMerge.id;
    }
  }

  const rawSafety = asRecord(obj["safety"]);
  const safety: SafetyConfig = {
    override_protected_keys: Boolean(rawSafety?.["override_protected_keys"] ?? false),
    allow_rescaled_fp16: Boolean(rawSafety?.["allow_rescaled_fp16"] ?? false),
    allow_dequantize_inputs: Boolean(rawSafety?.["allow_dequantize_inputs"] ?? false),
    allow_qkv_converter: Boolean(rawSafety?.["allow_qkv_converter"] ?? false),
    heal_nonfinite: Boolean(rawSafety?.["heal_nonfinite"] ?? false),
    preserve_base_llm_adapter:
      typeof rawSafety?.["preserve_base_llm_adapter"] === "boolean"
        ? rawSafety["preserve_base_llm_adapter"]
        : true,
  };

  const rawCompute = asRecord(obj["compute"]);
  const rawDev = rawCompute?.["device"];
  const device: ComputeConfig["device"] =
    typeof rawDev === "string" && VALID_DEVICES.has(rawDev as ComputeConfig["device"])
      ? (rawDev as ComputeConfig["device"])
      : defaultCompute.device;
  const rawThreads = rawCompute?.["threads"];
  const threads =
    typeof rawThreads === "number" && Number.isFinite(rawThreads) && rawThreads > 0
      ? Math.round(rawThreads)
      : defaultCompute.threads;
  const compute: ComputeConfig = { device, threads };

  const rawOutput = asRecord(obj["output"]);
  const rawDtype = rawOutput?.["dtype"];
  const dtype: OutputDtype =
    typeof rawDtype === "string" && VALID_DTYPES.has(rawDtype as OutputDtype)
      ? (rawDtype as OutputDtype)
      : "bf16";
  const rawDitMode = rawOutput?.["dit_transformer_mode"];
  const ditMode: DitTransformerMode =
    typeof rawDitMode === "string" && VALID_DIT_MODES.has(rawDitMode as DitTransformerMode)
      ? (rawDitMode as DitTransformerMode)
      : "merge";
  const rawPrefixMode = rawOutput?.["output_prefix_mode"];
  const prefixMode: OutputPrefixMode =
    typeof rawPrefixMode === "string" && VALID_PREFIX_MODES.has(rawPrefixMode as OutputPrefixMode)
      ? (rawPrefixMode as OutputPrefixMode)
      : "auto";
  const rawMeta = asRecord(rawOutput?.["metadata"]);
  const metadata: OutputMetadata = {
    ...(typeof rawMeta?.["title"] === "string" ? { title: rawMeta["title"] } : {}),
    ...(typeof rawMeta?.["author"] === "string" ? { author: rawMeta["author"] } : {}),
    ...(typeof rawMeta?.["version"] === "string" ? { version: rawMeta["version"] } : {}),
    ...(typeof rawMeta?.["license"] === "string" ? { license: rawMeta["license"] } : {}),
    ...(typeof rawMeta?.["description"] === "string"
      ? { description: rawMeta["description"] }
      : {}),
  };

  const output: OutputConfig = {
    filename:
      typeof rawOutput?.["filename"] === "string" && rawOutput["filename"].trim().length > 0
        ? rawOutput["filename"]
        : "merged.safetensors",
    dtype,
    embed_recipe_metadata:
      typeof rawOutput?.["embed_recipe_metadata"] === "boolean"
        ? rawOutput["embed_recipe_metadata"]
        : true,
    replacement_vae_path:
      typeof rawOutput?.["replacement_vae_path"] === "string" &&
      rawOutput["replacement_vae_path"].trim().length > 0
        ? rawOutput["replacement_vae_path"]
        : null,
    allow_vae_cosine_override: Boolean(rawOutput?.["allow_vae_cosine_override"] ?? false),
    strip_ema: typeof rawOutput?.["strip_ema"] === "boolean" ? rawOutput["strip_ema"] : true,
    dit_transformer_mode: ditMode,
    output_prefix_mode: prefixMode,
    metadata,
  };

  const rawLayout = asRecord(obj["ui_layout"]);
  const rawPositions = asRecord(rawLayout?.["positions"]);
  const positions: Record<string, Record<string, number>> = {};
  if (rawPositions) {
    for (const [nodeId, coords] of Object.entries(rawPositions)) {
      const c = asRecord(coords);
      if (
        c &&
        typeof c["x"] === "number" &&
        Number.isFinite(c["x"]) &&
        typeof c["y"] === "number" &&
        Number.isFinite(c["y"])
      ) {
        positions[nodeId] = { x: c["x"], y: c["y"] };
      }
    }
  }
  const hasAllPositions = nodes.every((n) => n.id in positions);
  const finalPositions = hasAllPositions
    ? positions
    : { ...computeTopologicalDagLayout(nodes, outputNodeId), ...positions };

  return {
    architecture_id: archId,
    nodes,
    output_node_id: outputNodeId,
    safety,
    compute,
    output,
    ui_layout: { positions: finalPositions },
  };
}
