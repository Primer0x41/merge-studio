import type { MethodSpec, RecipeNode } from "../../api/types.ts";
import { SLOT_NODE_IDS } from "../../store/recipeStore.ts";
import { getBasename } from "../../utils/formatters.ts";

const TASK_BASE_FIRST_METHODS = new Set<string>([
  "ties",
  "dare_linear",
  "dare_ties",
  "della",
  "breadcrumbs_ties",
  "sce",
  "task_arithmetic",
  "model_stock",
  "lora_merge",
]);

const BASE_THIRD_METHODS = new Set<string>(["add_difference", "nuslerp"]);

const WEIGHT_METHODS = new Set<string>([
  "ties",
  "dare_linear",
  "dare_ties",
  "della",
  "breadcrumbs_ties",
  "task_arithmetic",
  "model_stock",
]);

const DENSITY_METHODS = new Set<string>([
  "ties",
  "dare_linear",
  "dare_ties",
  "della",
  "breadcrumbs_ties",
]);

export function getInputRoleLabel(methodId: string, index: number): string {
  switch (methodId) {
    case "weighted_sum":
    case "slerp":
    case "crossover":
    case "balance_attention":
    case "extract_lora":
      return index === 0 ? "A" : "B";
    case "nuslerp":
      return index === 0 ? "A" : index === 1 ? "B" : "Base";
    case "add_difference":
      return index === 0 ? "A" : index === 1 ? "B" : "Base";
    case "clamp":
      return index === 0 ? "A" : index === 1 ? "Ref 1" : "Ref 2";
    case "lora_merge":
      return index === 0 ? "Base" : `LoRA ${String(index)}`;
    default:
      return index === 0 ? "Base" : `Task ${String(index)}`;
  }
}

export function isBaseAnchorPosition(methodId: string, index: number): boolean {
  if (TASK_BASE_FIRST_METHODS.has(methodId)) {
    return index === 0;
  }
  if (BASE_THIRD_METHODS.has(methodId)) {
    return index === 2;
  }
  return false;
}

export function getNodeDisplayName(node: RecipeNode): string {
  if (node.type === "merge") return `${node.method} (${node.id})`;
  return node.label ?? getBasename(node.path);
}

export interface WiredModelRoleInfo {
  roleLabel: string;
  roleAccent: "slate" | "indigo" | "cyan" | "emerald";
  isBaseOnly: boolean;
  isWired: boolean;
  showWeight: boolean;
  showDensity: boolean;
  defaultDensity: number;
}

export function getWiredModelRoleInfo(
  nodeId: string,
  nodes: readonly RecipeNode[],
  methods: readonly MethodSpec[],
): WiredModelRoleInfo {
  const usages: Array<{
    methodId: string;
    index: number;
    role: string;
    isBase: boolean;
    defaultDensity: number;
  }> = [];

  for (const node of nodes) {
    if (node.type !== "merge") continue;
    const idx = node.inputs.indexOf(nodeId);
    if (idx === -1) continue;
    const rawDensity = node.params["density"];
    const spec = methods.find((m) => m.id === node.method);
    const specDensity = spec?.params.find((p) => p.name === "density")?.default;
    const defaultDensity =
      typeof rawDensity === "number"
        ? rawDensity
        : typeof specDensity === "number"
          ? specDensity
          : 0.5;
    usages.push({
      methodId: node.method,
      index: idx,
      role: getInputRoleLabel(node.method, idx),
      isBase: isBaseAnchorPosition(node.method, idx),
      defaultDensity,
    });
  }

  if (usages.length === 0) {
    if (nodeId === SLOT_NODE_IDS.base) {
      return {
        roleLabel: "Base",
        roleAccent: "slate",
        isBaseOnly: false,
        isWired: false,
        showWeight: false,
        showDensity: false,
        defaultDensity: 0.5,
      };
    }
    if (nodeId === SLOT_NODE_IDS.a) {
      return {
        roleLabel: "Model A",
        roleAccent: "indigo",
        isBaseOnly: false,
        isWired: false,
        showWeight: false,
        showDensity: false,
        defaultDensity: 0.5,
      };
    }
    if (nodeId === SLOT_NODE_IDS.b) {
      return {
        roleLabel: "Model B",
        roleAccent: "cyan",
        isBaseOnly: false,
        isWired: false,
        showWeight: false,
        showDensity: false,
        defaultDensity: 0.5,
      };
    }
    return {
      roleLabel: "Checkpoint",
      roleAccent: "indigo",
      isBaseOnly: false,
      isWired: false,
      showWeight: false,
      showDensity: false,
      defaultDensity: 0.5,
    };
  }

  const allBase = usages.every((u) => u.isBase);
  if (allBase) {
    return {
      roleLabel: "Base Anchor",
      roleAccent: "slate",
      isBaseOnly: true,
      isWired: true,
      showWeight: false,
      showDensity: false,
      defaultDensity: 0.5,
    };
  }

  const supportsWeight = (methodId: string): boolean => {
    const spec = methods.find((m) => m.id === methodId);
    return spec?.supports_per_model_weights ?? WEIGHT_METHODS.has(methodId);
  };
  const supportsDensity = (methodId: string): boolean => {
    const spec = methods.find((m) => m.id === methodId);
    return spec?.supports_per_model_density ?? DENSITY_METHODS.has(methodId);
  };

  const primaryUsage = usages.find((u) => !u.isBase) ?? usages[0];
  const showWeight = usages.some((u) => !u.isBase && supportsWeight(u.methodId));
  const showDensity = usages.some((u) => !u.isBase && supportsDensity(u.methodId));
  const densityUsage = usages.find((u) => !u.isBase && supportsDensity(u.methodId));
  const defaultDensity = densityUsage?.defaultDensity ?? primaryUsage?.defaultDensity ?? 0.5;

  const rawRole = primaryUsage?.role ?? "Checkpoint";
  const roleLabel =
    rawRole === "A" ? "Model A" : rawRole === "B" ? "Model B" : rawRole;
  const roleAccent: WiredModelRoleInfo["roleAccent"] =
    rawRole === "A" || rawRole === "Task 1"
      ? "indigo"
      : rawRole === "B" || rawRole.startsWith("Task ")
        ? "cyan"
        : "emerald";

  return {
    roleLabel,
    roleAccent,
    isBaseOnly: false,
    isWired: true,
    showWeight,
    showDensity,
    defaultDensity,
  };
}
